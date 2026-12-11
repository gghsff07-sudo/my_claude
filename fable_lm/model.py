"""Decoder-only transformer LM, implemented from scratch in PyTorch.

DESIGN.md §1: pre-LN blocks, causal self-attention, learned absolute positions,
GELU FF, tied input/output embeddings. Configurable size so the same code runs a
tiny smoke-test model and the ~3.3M default.

v0.5.0 added opt-in modern architecture switches — RMSNorm, SwiGLU, rotary
position embeddings (RoPE), untied output embeddings and working dropout —
without touching the default architecture.

v0.6.0 adds, still opt-in and still default-off:
- grouped-query attention (`n_kv_heads`), the LLaMA-2/3 style KV-cache saver;
- `attn_impl="sdpa"`: torch.scaled_dot_product_attention instead of the
  hand-written matmul+softmax (faster, same math to float tolerance);
- document-aware training: `segments` produce a block-diagonal attention mask
  and per-document positions, so packed windows never attend across documents;
- label smoothing and gradient checkpointing for the training loop.

Every switch defaults to the shipped v0.4.x architecture: old checkpoints load
unchanged and same-seed construction is bit-identical to the previous release.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

NORM_TYPES = ("layernorm", "rmsnorm")
FFN_TYPES = ("gelu", "swiglu")
POS_TYPES = ("learned", "rope")
ATTN_IMPLS = ("eager", "sdpa")


@dataclass
class ModelConfig:
    vocab_size: int = 2048
    context_len: int = 512
    n_layers: int = 4
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 768
    dropout: float = 0.0  # off by default: tiny corpus, CPU training
    # ---- v0.5.0 architecture switches (defaults = the shipped architecture) ----
    norm_type: str = "layernorm"   # "layernorm" | "rmsnorm"
    ffn_type: str = "gelu"         # "gelu" | "swiglu"
    pos_type: str = "learned"      # "learned" | "rope"
    rope_theta: float = 10000.0    # RoPE base frequency
    tie_embeddings: bool = True    # False = a separate output head
    # ---- v0.6.0 switches (defaults keep the shipped architecture) ----
    n_kv_heads: int | None = None  # grouped-query attention; None = n_heads
    attn_impl: str = "eager"       # "eager" | "sdpa"

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.context_len <= 0:
            raise ValueError(f"context_len must be positive, got {self.context_len}")
        if self.n_layers < 0:
            raise ValueError(f"n_layers must be >= 0, got {self.n_layers}")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {self.n_heads}")
        if self.d_model <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be positive and divisible by n_heads={self.n_heads}"
            )
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.norm_type not in NORM_TYPES:
            raise ValueError(f"norm_type must be one of {NORM_TYPES}, got {self.norm_type!r}")
        if self.ffn_type not in FFN_TYPES:
            raise ValueError(f"ffn_type must be one of {FFN_TYPES}, got {self.ffn_type!r}")
        if self.pos_type not in POS_TYPES:
            raise ValueError(f"pos_type must be one of {POS_TYPES}, got {self.pos_type!r}")
        if self.pos_type == "rope" and (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("RoPE needs an even head dimension (d_model / n_heads)")
        if self.rope_theta <= 0:
            raise ValueError(f"rope_theta must be positive, got {self.rope_theta}")
        if self.attn_impl not in ATTN_IMPLS:
            raise ValueError(
                f"attn_impl must be one of {ATTN_IMPLS}, got {self.attn_impl!r}"
            )
        if self.n_kv_heads is not None:
            if self.n_kv_heads <= 0:
                raise ValueError(f"n_kv_heads must be positive, got {self.n_kv_heads}")
            if self.n_heads % self.n_kv_heads != 0:
                raise ValueError(
                    f"n_kv_heads={self.n_kv_heads} must divide n_heads={self.n_heads}"
                )
            if self.n_kv_heads > self.n_heads:
                raise ValueError(
                    f"n_kv_heads={self.n_kv_heads} cannot exceed n_heads={self.n_heads}"
                )

    @property
    def kv_heads(self) -> int:
        """Number of key/value heads: n_kv_heads when set, otherwise n_heads."""
        return self.n_heads if self.n_kv_heads is None else self.n_kv_heads

    def param_count(self) -> int:
        """Exact parameter count for this config.

        Defaults reproduce the v0.4.x formula exactly (learned positions,
        LayerNorm, biased GELU FFN, tied head). Modern switches are counted
        with their real shapes: RMSNorm has a weight only, SwiGLU is three
        bias-free matrices, RoPE removes the position table, GQA shrinks the
        K/V projections, and an untied head adds a full vocab x d_model matrix.
        """
        d, L, V, C, F_ = self.d_model, self.n_layers, self.vocab_size, self.context_len, self.d_ff
        d_head = d // self.n_heads
        d_kv = self.kv_heads * d_head

        tok = V * d  # token embedding
        pos = C * d if self.pos_type == "learned" else 0  # learned positions

        ln = 2 * d if self.norm_type == "layernorm" else d  # weight (+ bias)
        # qkv (no bias) covers q (d) + k,v (d_kv each); proj is d x d
        attn = d * (d + 2 * d_kv) + d * d
        if self.ffn_type == "gelu":
            ff = 2 * d * F_ + F_ + d  # fc weight+bias, proj weight+bias
        else:  # swiglu: gate + up + down, all bias-free
            ff = 3 * d * F_
        per_block = 2 * ln + attn + ff

        head = 0 if self.tie_embeddings else V * d
        return tok + pos + L * per_block + ln + head  # + final norm


class RMSNorm(nn.Module):
    """Root-mean-square norm: x / sqrt(mean(x^2) + eps) * weight.

    No mean subtraction and no bias — the LLaMA-style norm. The math is done in
    fp32 and cast back to the input dtype so bf16 autocast stays stable.
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)

    def extra_repr(self) -> str:
        return f"dim={self.weight.numel()}, eps={self.eps}"


class FableKVCache:
    """Per-layer key/value cache for incremental generation.

    Each layer stores its (k, v) tensors of shape (B, kv_heads, T_kv, d_head).
    update() concatenates the new keys/values onto the stored ones and returns
    the full tensors, so attention over the new tokens sees the whole past.
    """

    def __init__(self, n_layers: int):
        self.kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_layers

    def seq_len(self) -> int:
        first = self.kv[0] if self.kv else None
        return 0 if first is None else first[0].size(2)

    def update(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prev = self.kv[layer_idx]
        if prev is not None:
            pk, pv = prev
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        self.kv[layer_idx] = (k, v)
        return k, v

    def reset(self) -> None:
        """Drop the cached past (the caller can then prefill again)."""
        self.kv = [None] * len(self.kv)

    def bytes(self) -> int:
        """Approximate bytes held by the cache (2 tensors per layer, fp32)."""
        total = 0
        for entry in self.kv:
            if entry is not None:
                k, v = entry
                total += k.numel() * k.element_size() + v.numel() * v.element_size()
        return total


def _segment_positions(segments: torch.Tensor) -> torch.Tensor:
    """Position index within each document segment, shape (B, T).

    Segment ids restart the position counter: the first token of every segment
    gets position 0. Padding has its own id (-1), so it also starts at 0.
    """
    B, T = segments.shape
    new_segment = torch.ones_like(segments, dtype=torch.bool)
    if T > 1:
        new_segment[:, 1:] = segments[:, 1:] != segments[:, :-1]
    idx = torch.arange(T, device=segments.device).expand(B, T)
    # last_start[i] = index where the current segment began; i - last_start is
    # therefore the within-document position (0 at every segment start).
    starts = torch.where(new_segment, idx, torch.zeros_like(idx))
    last_start = starts.cummax(dim=1).values
    return idx - last_start


def _segment_attention_mask(segments: torch.Tensor) -> torch.Tensor:
    """Block-diagonal causal keep-mask, shape (B, 1, T, T).

    Query i may attend key j iff they belong to the same segment AND j <= i.
    This is what makes packed windows safe: tokens from one document can never
    read another document in the same window.
    """
    B, T = segments.shape
    same = segments[:, :, None] == segments[:, None, :]  # (B, T, T)
    causal = torch.ones(T, T, dtype=torch.bool, device=segments.device).tril()
    return (same & causal)[:, None, :, :]


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0, "d_model must divide into n_heads"
        self.n_heads = cfg.n_heads
        self.n_kv = cfg.kv_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.d_kv = self.n_kv * self.d_head
        self.qkv = nn.Linear(cfg.d_model, cfg.d_model + 2 * self.d_kv, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.use_rope = cfg.pos_type == "rope"
        self.rope_theta = cfg.rope_theta
        self.use_sdpa = cfg.attn_impl == "sdpa"

    def _apply_rope(
        self, q: torch.Tensor, k: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate (B, nh, T, dh) queries/keys by their positions.

        Half-split (GPT-NeoX style): the first and second halves of each head
        are treated as the real/imaginary parts of a complex rotation, so a
        pair of tokens is scored by their relative distance, not their absolute
        position. `pos` is (T,) or (B, T): the latter lets packed documents
        each start their rotary positions at zero.
        """
        dh = self.d_head
        assert dh % 2 == 0, "RoPE requires an even head dimension"
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, dh, 2, device=q.device, dtype=torch.float32) / dh)
        )
        if pos.ndim == 1:
            pos = pos[None, :]
        freqs = pos[..., None].to(torch.float32) * inv_freq  # (B, T, dh/2)
        cos = freqs.cos().to(q.dtype)[:, None, :, :]  # (B, 1, T, dh/2)
        sin = freqs.sin().to(q.dtype)[:, None, :, :]

        def rotate(x: torch.Tensor) -> torch.Tensor:
            x1, x2 = x.chunk(2, dim=-1)
            return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

        return rotate(q), rotate(k)

    def forward(
        self,
        x: torch.Tensor,
        cache: FableKVCache | None = None,
        layer_idx: int = 0,
        pos: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)  # (B, T, d_model + 2*d_kv)
        q, k, v = qkv.split([C, self.d_kv, self.d_kv], dim=2)
        # (B, nh, T, dh); k/v use the (smaller) kv-head count
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_kv, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_kv, self.d_head).transpose(1, 2)

        if self.use_rope:
            if pos is None:
                pos = torch.arange(T, device=x.device)
            q, k = self._apply_rope(q, k, pos)

        if cache is not None:
            k, v = cache.update(layer_idx, k, v)  # (B, n_kv, T_kv, dh)
            past = k.size(2) - T

        if self.n_kv != self.n_heads:
            # grouped-query attention: each KV head is shared by n_heads/n_kv
            # query heads (LLaMA-2 style). Cache keeps the compact KV tensors.
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        if attn_mask is not None:
            keep = attn_mask
            if keep.dim() == 3:  # (B, T, T) -> (B, 1, T, T)
                keep = keep[:, None]
        elif cache is not None:
            # token i (absolute past+i) may see j <= past+i, i.e. j > i+past masked
            keep = ~torch.triu(
                torch.ones(T, k.size(2), dtype=torch.bool, device=x.device),
                diagonal=1 + past,
            )
        else:
            keep = ~torch.triu(
                torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1
            )

        if self.use_sdpa:
            mask_add = torch.zeros(keep.shape, dtype=q.dtype, device=q.device)
            mask_add = mask_add.masked_fill(~keep, float("-inf"))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_add)
        else:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, nh, T, T_kv)
            att = att.masked_fill(~keep, float("-inf"))
            att = F.softmax(att, dim=-1)
            y = att @ v  # (B, nh, T, dh)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class FeedForward(nn.Module):
    """Classic GELU FFN (bias on both projections) — the shipped architecture."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, cfg.d_ff)
        self.proj = nn.Linear(cfg.d_ff, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(F.gelu(self.fc(x)))


class SwiGLU(nn.Module):
    """Gated FFN: down(silu(gate(x)) * up(x)), all matrices bias-free.

    d_ff keeps its meaning of "intermediate hidden size", so the parameter
    count is 3 * d_model * d_ff — roughly 4x the classic FFN for the same
    d_ff. Modern recipes use ~8/3 * d_model to compensate.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def _norm(cfg: ModelConfig) -> nn.Module:
    return nn.LayerNorm(cfg.d_model) if cfg.norm_type == "layernorm" else RMSNorm(cfg.d_model)


def _ffn(cfg: ModelConfig) -> nn.Module:
    return FeedForward(cfg) if cfg.ffn_type == "gelu" else SwiGLU(cfg)


class Block(nn.Module):
    """Pre-LN transformer block: x + attn(ln(x)), then x + ff(ln(x))."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = _norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = _norm(cfg)
        self.ff = _ffn(cfg)
        self.drop_p = cfg.dropout

    def forward(
        self,
        x: torch.Tensor,
        cache: FableKVCache | None = None,
        layer_idx: int = 0,
        pos: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # dropout is applied only when configured, so the default (p=0) path
        # never touches the RNG and stays bit-identical to v0.4.x
        attn_out = self.attn(self.ln1(x), cache, layer_idx, pos, attn_mask)
        if self.drop_p > 0.0:
            attn_out = F.dropout(attn_out, p=self.drop_p, training=self.training)
        x = x + attn_out
        ff_out = self.ff(self.ln2(x))
        if self.drop_p > 0.0:
            ff_out = F.dropout(ff_out, p=self.drop_p, training=self.training)
        return x + ff_out


class FableLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # learned absolute positions; absent entirely for RoPE models
        self.pos_emb = (
            nn.Embedding(cfg.context_len, cfg.d_model) if cfg.pos_type == "learned" else None
        )
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = _norm(cfg)
        # output head: tied to tok_emb by default, a separate matrix when asked
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.tok_emb.weight
        self.grad_ckpt = False  # runtime switch (training only), not an arch field
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def set_grad_checkpointing(self, enabled: bool = True) -> "FableLM":
        """Trade compute for activation memory: recompute each block in backward."""
        self.grad_ckpt = bool(enabled)
        return self

    def _embed(self, idx: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb(pos)
        return x

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        segments: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """idx: (B, T) int64. Returns (logits (B,T,V), loss) — loss None w/o targets.

        `segments` (B, T) int64 marks which document each token belongs to.
        When given, attention is restricted to the same segment (and causal),
        and both learned positions and RoPE restart at 0 for every document.
        This is the correct way to train on packed windows: without it, the
        first tokens of document B can read the tail of document A.
        """
        B, T = idx.shape
        assert T <= self.cfg.context_len, f"T={T} > context_len={self.cfg.context_len}"
        if segments is not None:
            if segments.shape != idx.shape:
                raise ValueError(
                    f"segments shape {tuple(segments.shape)} must match idx {tuple(idx.shape)}"
                )
            segments = segments.to(idx.device)
            pos = _segment_positions(segments)
            attn_mask = _segment_attention_mask(segments)
        else:
            pos = torch.arange(T, device=idx.device)
            attn_mask = None
        x = self._embed(idx, pos)
        use_ckpt = self.grad_ckpt and self.training and torch.is_grad_enabled()
        for blk in self.blocks:
            if use_ckpt:
                x = _grad_checkpoint(blk, x, None, 0, pos, attn_mask, use_reentrant=False)
            else:
                x = blk(x, pos=pos, attn_mask=attn_mask)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
                label_smoothing=label_smoothing,
            )
        return logits, loss

    def forward_with_cache(
        self, idx: torch.Tensor, cache: FableKVCache | None = None
    ) -> tuple[torch.Tensor, FableKVCache]:
        """Cached forward for incremental generation.

        idx: (B, T) int64 of NEW tokens only; cache carries the past. Positions
        continue from the cache length, so prefill + step tokens see exactly the
        positions an uncached forward over the full sequence would use. Returns
        (logits (B,T,V), cache) — pass the returned cache back in for the next
        chunk. Reuses the same blocks; only the attention mask and position
        offset differ. When cache is None this is a prefill over idx.
        """
        B, T = idx.shape
        past = cache.seq_len() if cache is not None else 0
        assert T + past <= self.cfg.context_len, (
            f"T+past={T + past} > context_len={self.cfg.context_len}; "
            "crop the input or restart the cache"
        )
        pos = torch.arange(past, past + T, device=idx.device)
        x = self._embed(idx, pos)
        if cache is None:
            cache = FableKVCache(self.cfg.n_layers)
        for i, blk in enumerate(self.blocks):
            x = blk(x, cache, i, pos)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits, cache

    def num_params(self, non_embedding: bool = False) -> int:
        """Parameter count. `non_embedding=True` removes token/position/output
        embedding tables (for the tied head the shared table is counted once)."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if self.pos_emb is not None:
                n -= self.pos_emb.weight.numel()
            if not self.cfg.tie_embeddings:
                n -= self.head.weight.numel()
        return n

    def config_dict(self) -> dict:
        return asdict(self.cfg)
