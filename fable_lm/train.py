"""Training loop for the miniature (DESIGN.md §4).

Usage:
    python -m fable_lm.train --steps 600 --run-name run1

Includes: AdamW with weight decay on matrix params, linear warmup + cosine
decay to a configurable floor (or linear / constant / warmup-stable-decay),
global-norm gradient clipping, gradient accumulation, optional bf16 autocast,
optional gradient checkpointing, document-aware packing, label smoothing,
periodic and best checkpoints (model + optimizer state, so --resume continues
training rather than restarting the optimizer), CSV + stdout logging, and
early stopping on val loss.

v0.6.0 exposes the full architecture on the command line: --n-layers,
--d-model, --n-heads, --d-ff, --dropout, --rope-theta, --kv-heads, --attn-impl
and --context-len. A resumed run always rebuilds the checkpoint's
architecture and context length, so the flags cannot silently change it.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from fable_lm.data import (
    build_packed_stream,
    build_token_stream,
    is_dialogue,
    load_documents,
    split_docs,
)
from fable_lm.model import ATTN_IMPLS, FableLM, ModelConfig
from fable_lm.tokenizer import SPECIAL_IDS, ByteBPETokenizer

REPO = Path(__file__).resolve().parents[1]
SCHEDULES = ("cosine", "linear", "constant", "wsd")


class TokenWindowDataset(Dataset):
    """Fixed-length windows; targets are inputs shifted left, pad masked."""

    def __init__(self, windows: list[list[int]]):
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int):
        w = self.windows[i]
        x = torch.tensor(w, dtype=torch.long)
        y = torch.tensor(w, dtype=torch.long)
        y = torch.roll(y, shifts=-1, dims=0)
        # the shifted-in last position and any pad target are not supervised
        y[y == SPECIAL_IDS["<|pad|>"]] = -100
        y[-1] = -100
        return x, y


class PackedTokenWindowDataset(Dataset):
    """Packed windows plus segment ids for document-aware attention.

    In addition to masking pad targets, the target at every document boundary
    is masked: the last token of document A must not be trained to predict the
    first token of document B, even though B follows it in the window.
    """

    def __init__(self, windows: list[tuple[list[int], list[int]]]):
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int):
        window, segments = self.windows[i]
        x = torch.tensor(window, dtype=torch.long)
        y = torch.roll(x, shifts=-1, dims=0)
        y[y == SPECIAL_IDS["<|pad|>"]] = -100
        y[-1] = -100
        seg = torch.tensor(segments, dtype=torch.long)
        boundary = seg[:-1] != seg[1:]
        boundary_idx = torch.nonzero(boundary).squeeze(1)
        y[boundary_idx] = -100
        return x, y, seg


def get_lr(
    step: int,
    warmup: int,
    total_steps: int,
    peak: float,
    min_ratio: float = 0.1,
    schedule: str = "cosine",
    wsd_stable_frac: float = 0.4,
) -> float:
    """Linear warmup, then the selected decay schedule.

    cosine:  smooth cosine to min_ratio * peak (the v0.2-0.5 default).
    linear:  straight line to the floor.
    constant: stay at peak after warmup.
    wsd:     warmup-stable-decay — peak until `wsd_stable_frac` of the
             post-warmup run, then a linear decay to the floor (MiniCPM style).
    """
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
    if step < warmup:
        return peak * (step + 1) / warmup
    frac = (step - warmup) / max(1, total_steps - warmup)
    frac = min(1.0, frac)
    if schedule == "constant":
        return peak
    if schedule == "linear":
        return peak * (min_ratio + (1.0 - min_ratio) * (1.0 - frac))
    if schedule == "wsd":
        stable = min(1.0, max(0.0, wsd_stable_frac))
        if frac <= stable:
            return peak
        decay = (frac - stable) / max(1e-9, 1.0 - stable)
        return peak * (min_ratio + (1.0 - min_ratio) * (1.0 - decay))
    return peak * (min_ratio + (1.0 - min_ratio) * 0.5 * (1 + math.cos(math.pi * frac)))


@torch.no_grad()
def evaluate(model: FableLM, loader: DataLoader, device: torch.device) -> float:
    """Token-weighted mean val loss (a short final batch must not count as much
    as a full one, which the old batch-mean average did). Handles both plain
    (x, y) batches and packed (x, y, segments) batches."""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch in loader:
        x, y = batch[0], batch[1]
        segments = batch[2] if len(batch) > 2 else None
        x, y = x.to(device), y.to(device)
        if segments is not None:
            segments = segments.to(device)
        _, loss = model(x, y, segments=segments)
        n = int((y != -100).sum())
        total_loss += loss.item() * n
        total_tokens += n
    model.train()
    return total_loss / max(1, total_tokens)


def pick_device(name: str) -> torch.device:
    """--device auto picks cuda > mps > cpu; an explicit name is used as-is."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_ckpt(
    path: Path,
    model: FableLM,
    opt: torch.optim.Optimizer,
    cfg: ModelConfig,
    step: int,
    best_val: float,
    tok_path: Path,
) -> None:
    """One checkpoint format for best/step/final: model, optimizer state, config."""
    torch.save(
        {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "cfg": asdict(cfg),
            "step": step,
            "best_val": best_val,
            "tokenizer": str(tok_path),
        },
        path,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the Fable miniature")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=200)
    ap.add_argument("--patience", type=int, default=5,
                    help="early stop after N vals w/o improvement")
    ap.add_argument("--run-name", type=str, default="run1")
    ap.add_argument("--vocab-size", type=int, default=2048)
    ap.add_argument("--fresh-tokenizer", action="store_true",
                    help="retrain the BPE tokenizer even if data/tokenizer.json exists "
                         "(use after adding corpus documents)")
    ap.add_argument("--data-mult", type=int, default=1, help="repeat corpus N times (more windows)")
    ap.add_argument("--dialogue-mult", type=int, default=1,
                    help="extra repetition for dialogue docs (upweights chat style)")
    ap.add_argument("--data-dir", action="append", default=None, metavar="DIR",
                    help="extra corpus directory of *.txt/*.md (repeatable)")
    ap.add_argument("--val-frac", type=float, default=0.1,
                    help="fraction of documents held out for validation")
    ap.add_argument("--split-seed", type=int, default=42,
                    help="document-level train/val split seed")
    ap.add_argument("--resume", type=str, default="", help="checkpoint path to resume from")
    ap.add_argument("--accum", type=int, default=1,
                    help="gradient accumulation micro-batches per optimizer step")
    ap.add_argument("--amp", action="store_true",
                    help="bf16 autocast for the forward pass (no GradScaler needed)")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="recompute blocks in backward: slower, much less activation memory")
    ap.add_argument("--threads", type=int, default=2,
                    help="torch CPU threads (0 = let torch pick)")
    ap.add_argument("--device", type=str, default="auto",
                    help="auto | cpu | cuda | mps")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1,
                    help="cosine/linear floor as a fraction of peak lr")
    ap.add_argument("--schedule", choices=SCHEDULES, default="cosine",
                    help="post-warmup lr schedule")
    ap.add_argument("--wsd-stable-frac", type=float, default=0.4,
                    help="for --schedule wsd: fraction of post-warmup at peak lr")
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="cross-entropy label smoothing (0 = off)")
    ap.add_argument("--norm-type", choices=["layernorm", "rmsnorm"], default="layernorm",
                    help="block/final norm (default: classic LayerNorm)")
    ap.add_argument("--ffn-type", choices=["gelu", "swiglu"], default="gelu",
                    help="feed-forward variant (default: classic GELU)")
    ap.add_argument("--pos-type", choices=["learned", "rope"], default="learned",
                    help="position embeddings (default: learned absolute)")
    ap.add_argument("--rope-theta", type=float, default=10000.0,
                    help="RoPE base frequency (only with --pos-type rope)")
    ap.add_argument("--no-tie-embeddings", action="store_true",
                    help="use a separate output head instead of tied embeddings")
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=768)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--kv-heads", type=int, default=None,
                    help="grouped-query attention: number of KV heads (default = n-heads)")
    ap.add_argument("--attn-impl", choices=ATTN_IMPLS, default="eager",
                    help="eager (bit-identical default) or sdpa (torch fused attention)")
    ap.add_argument("--context-len", type=int, default=512)
    ap.add_argument("--pack-docs", action="store_true",
                    help="pack documents into windows with block-diagonal attention "
                         "(no cross-document attention; recommended over the "
                         "default sequential windows)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    # ---------- architecture (a resume always rebuilds the checkpoint) ----------
    resume_ck = None
    resume_cfg = None
    if args.resume:
        resume_ck = torch.load(args.resume, map_location=device, weights_only=True)
        resume_cfg = ModelConfig(**resume_ck["cfg"])
        print(f"resume: {args.resume} -> {resume_cfg.n_layers}L d{resume_cfg.d_model}, "
              f"ctx {resume_cfg.context_len}")
    ctx = resume_cfg.context_len if resume_cfg is not None else args.context_len

    # ---------- data ----------
    docs = load_documents(args.data_dir or None)
    if not docs:
        raise SystemExit("No corpus documents found — run from the repo root.")
    train_docs, val_docs = split_docs(
        docs, val_frac=args.val_frac, seed=args.split_seed
    )
    train_texts = [t for _, t in train_docs]
    val_texts = [t for _, t in val_docs]
    if args.dialogue_mult > 1:
        # upweight chat-format data: repeat dialogue docs from the TRAIN split
        # only — val must stay fully held-out (no copies of val docs in train)
        extra = [t for n, t in train_docs if is_dialogue(n)]
        train_texts = train_texts + extra * (args.dialogue_mult - 1)
    print(f"corpus: {len(docs)} documents ({len(train_texts)} train / "
          f"{len(val_texts)} val texts)")

    tok_path = REPO / "data" / "tokenizer.json"
    if tok_path.is_file() and not args.fresh_tokenizer:
        tokenizer = ByteBPETokenizer.load(tok_path)
        print(f"tokenizer: loaded {tok_path.name} (vocab {tokenizer.vocab_size})")
    else:
        if tok_path.is_file():
            print("tokenizer: retraining (the old one is in git history)")
        print("training tokenizer on train split ...")
        tokenizer = ByteBPETokenizer()
        tokenizer.train(train_texts, vocab_size=args.vocab_size, verbose=True)
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(tok_path)
        print(f"tokenizer: saved {tok_path} (vocab {tokenizer.vocab_size})")

    if resume_cfg is not None and resume_cfg.vocab_size != tokenizer.vocab_size:
        raise SystemExit(
            f"cannot resume: checkpoint vocab {resume_cfg.vocab_size} != tokenizer "
            f"vocab {tokenizer.vocab_size} (drop --fresh-tokenizer or retrain "
            f"with --vocab-size {resume_cfg.vocab_size})"
        )

    if args.pack_docs:
        train_windows = build_packed_stream(train_texts, tokenizer, ctx) * args.data_mult
        val_windows = build_packed_stream(val_texts, tokenizer, ctx)
        train_ds: Dataset = PackedTokenWindowDataset(train_windows)
        val_ds: Dataset = PackedTokenWindowDataset(val_windows)
        print(f"packing: document-aware windows (block-diagonal attention), ctx {ctx}")
    else:
        train_windows = build_token_stream(train_texts, tokenizer, ctx) * args.data_mult
        val_windows = build_token_stream(val_texts, tokenizer, ctx)
        train_ds = TokenWindowDataset(train_windows)
        val_ds = TokenWindowDataset(val_windows)
    if not train_windows:
        raise SystemExit("no training windows — corpus smaller than one context window")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    print(f"windows: {len(train_ds)} train x{args.data_mult}, {len(val_ds)} val (ctx {ctx})")

    # ---------- model ----------
    if resume_cfg is not None:
        cfg = resume_cfg
    else:
        cfg = ModelConfig(
            vocab_size=tokenizer.vocab_size, context_len=ctx,
            n_layers=args.n_layers, d_model=args.d_model, n_heads=args.n_heads,
            d_ff=args.d_ff, dropout=args.dropout,
            norm_type=args.norm_type, ffn_type=args.ffn_type, pos_type=args.pos_type,
            rope_theta=args.rope_theta, tie_embeddings=not args.no_tie_embeddings,
            n_kv_heads=args.kv_heads, attn_impl=args.attn_impl,
        )
    model = FableLM(cfg).to(device)
    if args.grad_ckpt:
        model.set_grad_checkpointing(True)
    print(f"model: {model.num_params():,} params ({cfg.n_layers}L x d{cfg.d_model} x "
          f"ff{cfg.d_ff}, {cfg.norm_type}/{cfg.ffn_type}/{cfg.pos_type}, "
          f"kv{cfg.kv_heads}/{cfg.n_heads}, {cfg.attn_impl}, "
          f"{'tied' if cfg.tie_embeddings else 'untied'} head"
          f"{', grad-ckpt' if args.grad_ckpt else ''})")

    # ---------- optimizer (before resume: the moments are restored into it) ----------
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    start_step, best_val = 0, float("inf")
    if resume_ck is not None:
        ck = resume_ck
        model.load_state_dict(ck["model"])
        start_step, best_val = ck["step"] + 1, ck.get("best_val", float("inf"))
        if ck.get("opt"):
            opt.load_state_dict(ck["opt"])  # AdamW moments survive a resume
        print(f"resumed from {args.resume} at step {start_step} "
              f"(optimizer state {'restored' if ck.get('opt') else 'reset'})")

    run_dir = REPO / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = REPO / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    log_path = run_dir / "log.csv"
    new_log = not log_path.exists()
    log_f = open(log_path, "a", newline="")
    logger = csv.writer(log_f)
    if new_log:
        logger.writerow(["step", "lr", "train_loss", "val_loss", "val_ppl",
                         "tokens_per_s", "elapsed_s"])

    # machine-readable record of exactly how this run was configured
    (run_dir / "config.json").write_text(json.dumps(
        {**vars(args), "device": str(device), "params": model.num_params(),
         "vocab_size": tokenizer.vocab_size, "torch": torch.__version__},
        indent=2))
    use_amp = args.amp and device.type in ("cpu", "cuda")

    # ---------- loop ----------
    print(f"training {args.steps} steps: lr {args.lr}, warmup {args.warmup}, "
          f"schedule {args.schedule}, clip {args.clip}, "
          f"label_smoothing {args.label_smoothing}")
    model.train()
    t0 = time.time()
    step = start_step
    it = iter(train_loader)
    bad_vals = 0
    while step < args.steps:
        lr = get_lr(step, args.warmup, args.steps, args.lr, args.min_lr_ratio,
                    args.schedule, args.wsd_stable_frac)
        for g in opt.param_groups:
            g["lr"] = lr

        # gradient accumulation: `accum` micro-batches per optimizer step, each
        # micro-batch loss scaled by 1/accum so the gradient is the mean
        opt.zero_grad(set_to_none=True)
        micro_losses = []
        for _ in range(args.accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_loader)
                batch = next(it)
            x, y = batch[0], batch[1]
            segments = batch[2] if len(batch) > 2 else None
            x, y = x.to(device), y.to(device)
            if segments is not None:
                segments = segments.to(device)
            ctx_mgr = (
                torch.autocast(device_type=device.type, dtype=torch.bfloat16)
                if use_amp else nullcontext()
            )
            with ctx_mgr:
                _, loss = model(x, y, segments=segments,
                                label_smoothing=args.label_smoothing)
            (loss / args.accum).backward()
            micro_losses.append(loss.item())
        train_loss = sum(micro_losses) / len(micro_losses)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()

        tokens_per_s = ((step - start_step + 1) * args.accum * args.batch_size * ctx
                        / max(1e-9, time.time() - t0))

        if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
            val_loss = evaluate(model, val_loader, device)
            val_ppl = math.exp(min(20.0, val_loss))
            logger.writerow([step + 1, f"{lr:.2e}", f"{train_loss:.4f}",
                             f"{val_loss:.4f}", f"{val_ppl:.2f}", f"{tokens_per_s:.0f}",
                             f"{time.time()-t0:.1f}"])
            log_f.flush()
            star = ""
            if val_loss < best_val:
                best_val, bad_vals, star = val_loss, 0, " *best*"
                save_ckpt(ckpt_dir / "best.pt", model, opt, cfg, step, best_val, tok_path)
            else:
                bad_vals += 1
            print(f"step {step+1:5d} | lr {lr:.2e} | train {train_loss:.4f} | "
                  f"val {val_loss:.4f} (ppl {val_ppl:.2f}) | gnorm {gnorm:.2f} "
                  f"| {tokens_per_s:.0f} tok/s{star}")
            if bad_vals >= args.patience:
                print(f"early stop: {args.patience} vals without improvement")
                break
        step += 1

        if (step + 1) % args.ckpt_every == 0:
            save_ckpt(ckpt_dir / f"step{step+1:06d}.pt", model, opt, cfg,
                      step, best_val, tok_path)

    save_ckpt(ckpt_dir / "final.pt", model, opt, cfg, step, best_val, tok_path)
    log_f.close()
    print(f"done: best val loss {best_val:.4f} (ppl {math.exp(min(20, best_val)):.2f}); "
          f"checkpoints in {ckpt_dir}; log {log_path}")


if __name__ == "__main__":
    main()
