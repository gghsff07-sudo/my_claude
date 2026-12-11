"""Reproducible generation-speed benchmark for the fable_lm library.

Measures the wall-clock time of the chat reply path — greedy, sampled, and
multi-turn — with the shipped checkpoint, 3 trials each, median reported.

Usage:
    python -m fable_lm.bench [checkpoint] [--threads N] [--trials N] [--json]
    fable-bench [checkpoint]                       (installed console entry point)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]


def bench(fn, n: int = 3):
    times, out = [], None
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2], out


def main() -> None:
    from fable_lm.chat import DEFAULT_SYSTEM, load_model, reply

    ap = argparse.ArgumentParser(description="Benchmark generation speed")
    ap.add_argument("checkpoint", nargs="?", default=str(REPO / "models" / "fable-mini-final.pt"),
                    help="checkpoint to load (default: the shipped fp16 model)")
    ap.add_argument("--threads", type=int, default=2,
                    help="torch CPU threads (0 = let torch pick)")
    ap.add_argument("--trials", type=int, default=3, help="trials per benchmark; median reported")
    ap.add_argument("--json", action="store_true", help="emit a JSON object instead of text")
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    model, tok = load_model(ckpt)

    def greedy_100():
        return reply(model, tok, [], "Hello, who are you?", DEFAULT_SYSTEM,
                     temperature=0.0, top_p=1.0, max_new=100)

    def sample_100():
        return reply(model, tok, [], "what should I make for dinner tonight?",
                     DEFAULT_SYSTEM, temperature=0.8, top_p=0.9, max_new=100)

    def multi_turn_60():
        history = [("user", "hi"), ("assistant", "Hello! How can I help?")]
        return reply(model, tok, history, "tell me more", DEFAULT_SYSTEM,
                     temperature=0.8, top_p=0.9, max_new=60)

    results = {}
    for label, fn in (("greedy_100", greedy_100),
                      ("sample_100", sample_100),
                      ("multi_turn_60", multi_turn_60)):
        med, out = bench(fn, args.trials)
        toks = len(tok.encode(out))
        results[label] = {"median_s": round(med, 3), "tokens": toks,
                           "tokens_per_s": round(toks / med, 1)}
        if not args.json:
            print(f"{label:16s} median {med:6.2f}s  ({toks / med:6.1f} tok/s out)")

    if args.json:
        print(json.dumps({"checkpoint": str(ckpt), "threads": args.threads,
                          "trials": args.trials, **results}, indent=2))


if __name__ == "__main__":
    main()
