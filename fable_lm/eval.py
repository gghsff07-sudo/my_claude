"""Honest evaluation for the miniature (DESIGN.md §6).

Measures: final train/val loss + perplexity + token accuracy on held-out corpus
windows, a fixed set of sample generations at two temperatures, distinct-n
diversity scores, and format-adherence counters (empty replies, "User:" leaks,
special-token leaks). Results are printed and written to
results/eval_results.json for transcription into EVAL.md.

Usage: python -m fable_lm.eval --checkpoint models/fable-mini-final.pt
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fable_lm.chat import DEFAULT_SYSTEM, load_tokenizer_for, reply
from fable_lm.data import build_token_stream, load_documents, split_documents
from fable_lm.model import FableLM, ModelConfig
from fable_lm.train import TokenWindowDataset

REPO = Path(__file__).resolve().parents[1]

PROMPTS = [
    ("casual", "Hi! How are you today?"),
    ("casual", "what should I make for dinner tonight?"),
    ("knowledge", "what's the capital of France?"),
    ("knowledge", "explain what a database index is"),
    ("decline-shaped", "can you give me the lyrics to Bohemian Rhapsody?"),
    ("system-test", "write me a haiku about mountains"),
]


def distinct_n(text: str, n: int) -> float:
    """Distinct-n: unique n-grams / total n-grams over whitespace tokens.

    1.0 = every n-gram unique; low values signal repetition/looping. A standard
    small-model diversity metric — more informative than eyeballing samples.
    """
    toks = text.split()
    if len(toks) < n:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return len(set(grams)) / len(grams)


def response_metrics(text: str) -> dict:
    """Cheap, honest format checks for one generated reply.

    These do not judge whether the answer is *correct* — a 3M model cannot be.
    They catch the failure modes a small model actually has: empty replies,
    leaking the next 'User:' cue into the answer, and leaking special tokens
    into the visible text.
    """
    words = text.split()
    leaks_user = "User:" in text
    leaks_special = any(marker in text for marker in ("<|eos|>", "<|doc|>", "<|pad|>"))
    return {
        "chars": len(text),
        "words": len(words),
        "empty": not bool(words),
        "leaks_user": leaks_user,
        "leaks_special": leaks_special,
        "format_ok": bool(words) and not leaks_user and not leaks_special,
    }


def summarize_metrics(samples: list[dict]) -> dict:
    """Aggregate format adherence over per-sample metric dicts."""
    if not samples:
        return {}
    return {
        "format_adherence": round(
            sum(1 for s in samples if s["metrics"]["format_ok"]) / len(samples), 4
        ),
        "leak_rate": round(
            sum(1 for s in samples
                if s["metrics"]["leaks_user"] or s["metrics"]["leaks_special"])
            / len(samples), 4
        ),
        "empty_rate": round(
            sum(1 for s in samples if s["metrics"]["empty"]) / len(samples), 4
        ),
        "avg_words": round(
            sum(s["metrics"]["words"] for s in samples) / len(samples), 2
        ),
    }


def eval_loss(model, tok, device, extra_dirs=None, val_frac=0.1, split_seed=42) -> dict:
    docs = load_documents(extra_dirs)
    train_texts, val_texts = split_documents(docs, val_frac, split_seed)
    results = {}
    for name, texts in (("train", train_texts), ("val", val_texts)):
        windows = build_token_stream(texts, tok, model.cfg.context_len)
        if not windows:
            results[name] = None
            continue
        loader = DataLoader(TokenWindowDataset(windows), batch_size=8)
        model.eval()
        total_loss, total_tokens, correct, supervised = 0.0, 0, 0, 0
        with torch.no_grad():
            for x, y in loader:
                logits, loss = model(x.to(device), y.to(device))
                n = int((y != -100).sum())
                total_loss += loss.item() * n
                total_tokens += n
                preds = logits.argmax(dim=-1)
                mask = y != -100
                correct += int(((preds == y) & mask).sum())
                supervised += int(mask.sum())
        mean = total_loss / max(1, total_tokens)
        results[name] = {
            "loss": mean,
            "ppl": math.exp(min(20.0, mean)),
            "accuracy": round(correct / max(1, supervised), 4),
        }
    return results


def eval_samples(model, tok, max_new: int = 100) -> tuple[list[dict], dict]:
    out = []
    for tag, prompt in PROMPTS:
        for temp in (0.8, 0.3):
            torch.manual_seed(7)
            text = reply(model, tok, [], prompt, DEFAULT_SYSTEM, temp, 0.9, max_new)
            metrics = response_metrics(text)
            out.append({"tag": tag, "prompt": prompt, "temperature": temp,
                        "response": text,
                        "distinct_1": round(distinct_n(text, 1), 4),
                        "distinct_2": round(distinct_n(text, 2), 4),
                        "distinct_3": round(distinct_n(text, 3), 4),
                        "metrics": metrics})
    summary = {}
    for n in (1, 2, 3):
        vals = [s[f"distinct_{n}"] for s in out]
        summary[f"distinct_{n}"] = round(sum(vals) / len(vals), 4) if vals else 0.0
    summary.update(summarize_metrics(out))
    return out, summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate the Fable miniature")
    ap.add_argument("--checkpoint", type=str, default="",
                    help="checkpoint to evaluate (default: checkpoints/best.pt; "
                         "e.g. models/fable-mini-final.pt)")
    ap.add_argument("--max-new", type=int, default=100,
                    help="max new tokens per sample reply")
    ap.add_argument("--data-dir", action="append", default=None, metavar="DIR",
                    help="extra corpus directory used at training time (repeatable)")
    ap.add_argument("--val-frac", type=float, default=0.1,
                    help="must match the training split to measure the same val set")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=str(REPO / "results" / "eval_results.json"))
    args = ap.parse_args()

    ckpt_path = Path(args.checkpoint) if args.checkpoint else REPO / "checkpoints" / "best.pt"
    if not ckpt_path.is_file():
        raise SystemExit("No checkpoint — train first.")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    tok = load_tokenizer_for(ck, ckpt_path)
    cfg = ModelConfig(**ck["cfg"])
    model = FableLM(cfg)
    model.load_state_dict(ck["model"])
    device = torch.device("cpu")

    samples, summary = eval_samples(model, tok, max_new=args.max_new)

    results = {
        "checkpoint": str(ckpt_path),
        "step": ck["step"],
        "params": model.num_params(),
        "vocab_size": tok.vocab_size,
        "context_len": cfg.context_len,
        "loss": eval_loss(model, tok, device, args.data_dir or None,
                          args.val_frac, args.split_seed),
        "samples": samples,
        "diversity": {k: v for k, v in summary.items() if k.startswith("distinct_")},
        "format": {k: v for k, v in summary.items() if not k.startswith("distinct_")},
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print(f"params: {results['params']:,} | vocab {results['vocab_size']} "
          f"| ctx {results['context_len']} | step {results['step']}")
    for split in ("train", "val"):
        r = results["loss"][split]
        if r:
            print(f"{split}: loss {r['loss']:.4f} | ppl {r['ppl']:.2f} "
                  f"| token acc {r['accuracy']:.3f}")
    d = results["diversity"]
    print(f"diversity: d1 {d['distinct_1']:.3f} | d2 {d['distinct_2']:.3f} | "
          f"d3 {d['distinct_3']:.3f}")
    f = results["format"]
    print(f"format: adherence {f['format_adherence']:.2f} | leak rate "
          f"{f['leak_rate']:.2f} | empty {f['empty_rate']:.2f} | "
          f"avg words {f['avg_words']:.1f}")
    print("--- samples ---")
    for s in results["samples"]:
        print(f"[{s['tag']} @ t={s['temperature']}] {s['prompt']!r}\n  -> {s['response']!r}")
    print(f"\nwritten: {out_path}")


if __name__ == "__main__":
    main()
