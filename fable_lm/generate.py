"""Sampling / generation logic for the miniature (DESIGN.md §5).

Two layers:
- generate_stream(): the core loop. KV-cached by default (use_cache=True), so
  each new token costs one single-token forward instead of a full re-run of
  the context. Yields every sampled token as a (1, 1) tensor — including the
  eos token when generation stops on one.
- generate(): collects the stream into the familiar (1, T + n) tensor.

Sampling: temperature, top-p, top-k, repetition penalty. The penalty follows
the HF convention (positive logits divided, negative logits multiplied), so
fable_lm.chat and the HF wrapper's model.generate() behave the same way.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from fable_lm.model import FableLM
from fable_lm.tokenizer import SPECIAL_IDS


def _apply_repetition_penalty(
    logits: torch.Tensor, seen_ids: set[int], penalty: float
) -> torch.Tensor:
    """HF GenerationMixin semantics: positive logits are divided by the
    penalty, negative logits multiplied (dividing a negative logit would
    *raise* its probability). Modifies logits in place; returns them."""
    if seen_ids:
        idx = torch.tensor(sorted(seen_ids), dtype=torch.long, device=logits.device)
        vals = logits[0, idx]
        logits[0, idx] = torch.where(vals > 0, vals / penalty, vals * penalty)
    return logits


def _apply_logit_bias(
    logits: torch.Tensor, logit_bias: dict[int, float] | None
) -> torch.Tensor:
    """Add a fixed per-token bias (OpenAI `logit_bias` semantics)."""
    if logit_bias:
        for token_id, bias in logit_bias.items():
            logits[0, int(token_id)] += float(bias)
    return logits


def _apply_typical_p(logits: torch.Tensor, typical_p: float) -> torch.Tensor:
    """Locally typical sampling (Meister et al., 2022).

    Keeps only tokens whose negative log-probability is close to the
    distribution's entropy, cutting the tail of improbable tokens. The kept
    set is the smallest one whose cumulative probability reaches typical_p;
    at least one token always survives.
    """
    if typical_p <= 0.0:
        return logits
    normalized = F.log_softmax(logits, dim=-1)
    probs = normalized.exp()
    entropy = -(normalized * probs).nansum(dim=-1, keepdim=True)
    shifted = torch.abs(-normalized - entropy)
    sorted_shifted, sorted_idx = torch.sort(shifted, dim=-1, descending=False)
    sorted_logits = logits.gather(-1, sorted_idx)
    cumulative = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    last = (cumulative < typical_p).sum(dim=-1, keepdim=True)
    last = last.clamp(max=shifted.size(-1) - 1)
    keep_sorted = sorted_shifted <= sorted_shifted.gather(-1, last)
    remove = torch.ones_like(logits, dtype=torch.bool).scatter(-1, sorted_idx, ~keep_sorted)
    return logits.masked_fill(remove, float("-inf"))


def _sample_next(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float = 0.0,
    typical_p: float = 0.0,
    logit_bias: dict[int, float] | None = None,
) -> torch.Tensor:
    """Pick the next token id from (1, V) logits. Returns (1, 1).

    Filters apply in the order: logit_bias, temperature, typical_p, min_p,
    top-k, top-p. min_p keeps only tokens whose probability is at least min_p
    times the probability of the most likely token (a relative floor, so it
    adapts to how peaked the distribution is). typical_p keeps the locally
    typical set; at temperature <= 0 the bias still applies, then argmax wins.
    """
    if logit_bias:
        logits = _apply_logit_bias(logits, logit_bias)
    if temperature <= 0:  # greedy path
        return torch.argmax(logits, dim=-1, keepdim=True)
    logits = logits / max(1e-5, temperature)
    if typical_p > 0.0:
        logits = _apply_typical_p(logits, typical_p)
    if min_p > 0.0:
        probs = F.softmax(logits, dim=-1)
        floor = min_p * probs.max(dim=-1, keepdim=True).values
        logits = logits.masked_fill(probs < floor, float("-inf"))
    if top_k and top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        mask = cum - probs > top_p  # keep tokens up to and incl. first crossing
        sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate_stream(
    model: FableLM,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_p: float = 0.9,
    top_k: int = 50,
    repetition_penalty: float = 1.2,
    eos_ids: tuple[int, ...] = (),
    use_cache: bool = True,
    min_p: float = 0.0,
    typical_p: float = 0.0,
    logit_bias: dict[int, float] | None = None,
) -> Iterator[torch.Tensor]:
    """Yield each newly sampled token as a (1, 1) int64 tensor.

    Stops at any eos_id (the eos token is yielded, then the stream ends) or
    when max_new_tokens is reached. When the context fills up, the cache is
    restarted from the last context_len tokens (same crop semantics as the
    uncached path). idx: (1, T) int64; the caller sees T + n tokens total.
    """
    model.eval()
    eos_set = set(eos_ids) or {SPECIAL_IDS["<|eos|>"]}
    ctx = model.cfg.context_len
    idx = idx[:, -ctx:] if idx.size(1) > ctx else idx  # over-long prompt: keep the tail

    # prefill: one forward over the whole prompt (or a single uncached forward)
    if use_cache:
        logits, cache = model.forward_with_cache(idx)
    else:
        logits, _ = model(idx)
        cache = None
    logits = logits[:, -1, :].float()  # (1, V)

    for _ in range(max_new_tokens):
        logits = _apply_logit_bias(logits, logit_bias)
        if repetition_penalty != 1.0:
            logits = _apply_repetition_penalty(logits, set(idx[0].tolist()), repetition_penalty)
        nxt = _sample_next(logits, temperature, top_k, top_p, min_p, typical_p)
        idx = torch.cat([idx, nxt], dim=1)
        yield nxt
        if int(nxt[0, 0]) in eos_set:
            return
        # next-token logits: cached single-token step, or full recompute
        if use_cache:
            if cache.seq_len() + 1 > ctx:  # context full — restart from the tail
                logits, cache = model.forward_with_cache(idx[:, -ctx:])
            else:
                logits, cache = model.forward_with_cache(nxt, cache)
        else:
            logits, _ = model(idx[:, -ctx:])
        logits = logits[:, -1, :].float()


@torch.no_grad()
def generate(
    model: FableLM,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_p: float = 0.9,
    top_k: int = 50,
    repetition_penalty: float = 1.2,
    eos_ids: tuple[int, ...] = (),
    use_cache: bool = True,
    min_p: float = 0.0,
    typical_p: float = 0.0,
    logit_bias: dict[int, float] | None = None,
) -> torch.Tensor:
    """Autoregressive sampling with temperature, top-p, top-k, min_p, typical_p,
    logit bias and repetition penalty. Stops at any eos_id (which is kept in the
    output) or when the context is full. idx: (1, T) int64; returns (1, T + n)."""
    out = idx
    for nxt in generate_stream(
        model,
        idx,
        max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        eos_ids=eos_ids,
        use_cache=use_cache,
        min_p=min_p,
        typical_p=typical_p,
        logit_bias=logit_bias,
    ):
        out = torch.cat([out, nxt], dim=1)
    return out


def build_prompt_tokens(
    tokenizer,
    system: str,
    history: list[tuple[str, str]],
    new_user: str,
) -> list[int]:
    """Assemble the chat prompt: <system>...</system> + User:/Assistant: turns.

    The trailing 'Assistant:' cue is NOT added here; callers append it via
    cue_tokens() so generation starts from the cue itself.
    """
    ids: list[int] = []
    if system:
        ids.extend(tokenizer.encode(f"<system>{system}</system>\n"))
    for role, text in history:
        ids.extend(tokenizer.encode(f"{role.capitalize()}: {text}\n"))
    if new_user is not None:
        ids.extend(tokenizer.encode(f"User: {new_user}\n"))
    return ids


def cue_tokens(tokenizer) -> list[int]:
    return tokenizer.encode("Assistant:")


def extract_assistant_text(tokenizer, out_ids: list[int], stop: tuple[str, ...] = ()) -> str:
    """Take generated ids, strip specials, and cut at a new 'User:' marker if
    the model hallucinated one (plus any caller-supplied stop string)."""
    text = tokenizer.decode(out_ids)
    for marker in ("<|eos|>", "<|doc|>", "<|pad|>"):
        text = text.replace(marker, "")
    for s in stop:
        if s and s in text:
            text = text.split(s)[0]
    if "User:" in text:
        text = text.split("User:")[0]
    return text.strip()


@dataclass
class BatchGeneration:
    """Result of generate_batch(): tokens (B, n) plus a finish reason per row.

    Rows that stop on eos are padded with <|pad|> after the eos token.
    """

    tokens: torch.Tensor
    finish_reason: list[str]


@torch.no_grad()
def generate_batch(
    model: FableLM,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_p: float = 0.9,
    top_k: int = 50,
    repetition_penalty: float = 1.2,
    eos_ids: tuple[int, ...] = (),
    use_cache: bool = True,
    min_p: float = 0.0,
    typical_p: float = 0.0,
    logit_bias: dict[int, float] | None = None,
    pad_id: int | None = None,
) -> BatchGeneration:
    """Batched sampling for equal-length prompts (B, T).

    Each row keeps its own repetition counts and stops independently on eos.
    Greedy rows match single-sequence generate(); sampled rows share the global
    RNG stream, so their draws are interleaved rather than identical to n
    separate calls.
    """
    model.eval()
    B, T = idx.shape
    if T == 0:
        raise ValueError("batch prompts must contain at least one token")
    pad = SPECIAL_IDS["<|pad|>"] if pad_id is None else int(pad_id)
    # finished rows still pass through the batched forward; keep the filler
    # inside the embedding table (tiny test configs use vocab < 256)
    feed_pad = pad if 0 <= pad < model.cfg.vocab_size else 0
    eos_set = set(eos_ids) or {SPECIAL_IDS["<|eos|>"]}
    ctx = model.cfg.context_len
    idx = idx[:, -ctx:]
    logits, cache = model.forward_with_cache(idx)
    logits = logits[:, -1, :].float()  # (B, V)
    seen = [Counter(row.tolist()) for row in idx]
    finished = [False] * B
    reasons = ["length"] * B
    tokens: list[torch.Tensor] = []

    for _ in range(max_new_tokens):
        next_ids = torch.full((B, 1), feed_pad, dtype=torch.long, device=idx.device)
        out_ids = torch.full((B, 1), pad, dtype=torch.long, device=idx.device)
        for b in range(B):
            if finished[b]:
                continue
            row = _apply_logit_bias(logits[b : b + 1], logit_bias)
            if repetition_penalty != 1.0:
                row = _apply_repetition_penalty(row, set(seen[b]), repetition_penalty)
            token = _sample_next(row, temperature, top_k, top_p, min_p, typical_p)
            next_ids[b] = token[0, 0]
            out_ids[b] = token[0, 0]
            seen[b][int(token[0, 0])] += 1
            if int(token[0, 0]) in eos_set:
                finished[b] = True
                reasons[b] = "stop"
        tokens.append(out_ids)
        idx = torch.cat([idx, next_ids], dim=1)
        if all(finished):
            break
        if cache.seq_len() + 1 > ctx:
            logits, cache = model.forward_with_cache(idx[:, -ctx:])
        else:
            logits, cache = model.forward_with_cache(next_ids, cache)
        logits = logits[:, -1, :].float()

    out = torch.cat(tokens, dim=1) if tokens else torch.zeros(
        (B, 0), dtype=torch.long, device=idx.device
    )
    return BatchGeneration(tokens=out, finish_reason=reasons)
