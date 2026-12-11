"""Chat CLI for the Fable miniature (DESIGN.md §5).

REPL:   python -m fable_lm.chat
Single: python -m fable_lm.chat --prompt "hello"

Tokens stream to the terminal as they are sampled (--no-stream to disable).
Commands: /help, /temp X, /topp X, /topk N, /minp X, /typical X, /maxnew N,
/seed N, /system TEXT, /stop [TEXT], /save FILE, /load FILE, /reset, /quit.
Malformed commands print a usage hint instead of crashing.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from fable_lm.generate import (
    build_prompt_tokens,
    cue_tokens,
    extract_assistant_text,
    generate_stream,
)
from fable_lm.model import FableLM, ModelConfig
from fable_lm.tokenizer import SPECIAL_IDS, ByteBPETokenizer

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SYSTEM = (
    "You are a concise, warm assistant. Answer in a few short sentences, "
    "decline briefly with an alternative when you can't help, and say when "
    "you don't know."
)

USAGE = {
    "temp": "/temp X      set temperature (e.g. 0.8)",
    "topp": "/topp X      set top-p (e.g. 0.9)",
    "topk": "/topk N      set top-k (e.g. 50, 0 disables)",
    "minp": "/minp X      set min-p (e.g. 0.05, 0 disables)",
    "typical": "/typical X  set typical-p (e.g. 0.9, 0 disables)",
    "maxnew": "/maxnew N    set max new tokens per reply (e.g. 128)",
    "seed": "/seed N      set the sampling seed",
    "system": "/system TEXT set the system prompt",
    "stop": "/stop TEXT   set a stop string (no argument clears it)",
    "save": "/save FILE   save the conversation so far",
    "load": "/load FILE   load a saved conversation",
    "reset": "/reset      clear the conversation history",
    "quit": "/quit       leave the chat",
}

USAGE_TEXT = "commands: " + ", ".join(sorted(USAGE)) + " (/help for details)"


def _tokenizer_candidates(ck: dict, ckpt_path: Path) -> list[Path]:
    """Where to look for the tokenizer, most specific first.

    The checkpoint stores the tokenizer path as it was at training time — an
    absolute path on the training machine. When the repo (or the checkpoint)
    moves, that path no longer exists, so we fall back to the repo-relative
    location and next to the checkpoint itself.
    """
    cands: list[Path] = []
    stored = ck.get("tokenizer")
    if stored:
        p = Path(stored)
        if p.is_absolute():
            cands.append(p)
            # same relative position, resolved against this repo instead
            cands.append(REPO / "data" / p.name)
        else:
            cands.append(ckpt_path.parent / p)
            cands.append(REPO / p)
    cands.append(REPO / "data" / "tokenizer.json")
    return cands


def load_tokenizer_for(ck: dict, ckpt_path: Path) -> ByteBPETokenizer:
    """Load the tokenizer a checkpoint was trained with.

    The checkpoint stores the tokenizer path as it was at training time — an
    absolute path on the training machine. When the repo (or the checkpoint)
    moves, that path no longer exists, so we fall back to the repo-relative
    location and next to the checkpoint itself. Raises SystemExit with a
    clear message when nothing is found.
    """
    for cand in _tokenizer_candidates(ck, ckpt_path):
        if cand.is_file():
            try:
                return ByteBPETokenizer.load(cand)
            except (ValueError, KeyError, OSError):
                continue  # try the next candidate
    raise SystemExit(
        "tokenizer not found — expected data/tokenizer.json in the repo "
        f"(checkpoint points at {ck.get('tokenizer')!r})"
    )


def save_conversation(path: str | Path, system: str, history: list[tuple[str, str]]) -> None:
    """Write system prompt + turns to a small text file.

    Format: an optional `system: ...` first line, then `user: ...` /
    `assistant: ...` lines. Old files (v0.5.0 `/save`, no system line) still
    load because the reader accepts both cases and capitalized role names.
    """
    p = Path(path).expanduser()
    if p.parent and not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if system:
        lines.append(f"system: {system}")
    for role, text in history:
        lines.append(f"{role}: {text}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_conversation(path: str | Path) -> tuple[str, list[tuple[str, str]]]:
    """Read a saved conversation. Returns (system, history); raises
    FileNotFoundError/SystemExit with a clear message for a malformed file."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"no saved conversation at {p}")
    system = ""
    history: list[tuple[str, str]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        low = line.lower()
        if low.startswith("system:"):
            system = line[len("system:"):].strip()
            continue
        for role in ("user", "assistant"):
            if low.startswith(role + ":"):
                history.append((role, line[len(role) + 1:].strip()))
                break
        else:
            raise SystemExit(f"{p}: unrecognized line {line!r} (expected system/user/assistant)")
    return system, history


def load_model(ckpt_path: Path | str | None = None):
    ckpt_path = Path(ckpt_path) if ckpt_path else REPO / "checkpoints" / "best.pt"
    if not ckpt_path.is_file():
        raise SystemExit(
            f"No checkpoint at {ckpt_path} — train first: python -m fable_lm.train"
        )
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    tok = load_tokenizer_for(ck, ckpt_path)
    cfg = ModelConfig(**ck["cfg"])
    if tok.vocab_size != cfg.vocab_size:
        raise SystemExit(
            f"tokenizer vocab {tok.vocab_size} != model vocab {cfg.vocab_size} "
            f"({ckpt_path}); a wrong tokenizer would produce invalid token ids"
        )
    model = FableLM(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"loaded {ckpt_path.name}: {model.num_params():,} params, "
          f"step {ck.get('step', '?')}, val loss {ck.get('best_val', float('nan')):.4f}")
    return model, tok


def _prompt_ids(model, tok, history, user_text, system, max_new):
    prompt = build_prompt_tokens(tok, system, history, user_text)
    prompt += cue_tokens(tok)
    # crop to context, leaving room for the reply. Guard the edge case where
    # max_new >= context_len - 1: the old -(ctx - max_new - 1) slice turned
    # positive and kept a long prompt; now we keep the last ctx tokens and let
    # generation's cache-restart handle the overflow.
    ctx = model.cfg.context_len
    budget = ctx - min(max_new, ctx - 1) - 1
    if budget > 0:
        prompt = prompt[-budget:]
    else:
        prompt = prompt[-ctx:]
    return torch.tensor([prompt], dtype=torch.long)


def chat_prompt_ids(model, tok, history, user_text, system, max_new):
    """Public wrapper around _prompt_ids for callers outside the REPL."""
    return _prompt_ids(model, tok, history, user_text, system, max_new)


def reply(model, tok, history, user_text, system, temperature, top_p, max_new,
          top_k: int = 50, min_p: float = 0.0, stop: tuple[str, ...] = ("User:",),
          typical_p: float = 0.0):
    """Generate one assistant turn, stopping early on eos or any stop string."""
    idx = _prompt_ids(model, tok, history, user_text, system, max_new)
    new_ids: list[int] = []
    for nxt in generate_stream(
        model,
        idx,
        max_new_tokens=max_new,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        typical_p=typical_p,
        eos_ids=(SPECIAL_IDS["<|eos|>"],),
    ):
        new_ids.append(int(nxt[0, 0]))
        if stop and any(s and s in tok.decode(new_ids) for s in stop):
            break
    return extract_assistant_text(tok, new_ids, stop=stop)


def reply_stream(model, tok, history, user_text, system, temperature, top_p, max_new,
                 top_k: int = 50, min_p: float = 0.0, stop: tuple[str, ...] = ("User:",),
                 typical_p: float = 0.0):
    """Generator yielding text deltas as tokens are sampled; the return value
    (StopIteration.value) is the final cleaned assistant text, as reply().

    Decoding is done on the full id prefix each step; a trailing partial
    multibyte character can still change once the next byte arrives, so the
    delta is computed against the longest stable common prefix.
    """
    idx = _prompt_ids(model, tok, history, user_text, system, max_new)
    new_ids: list[int] = []
    prev = ""
    for nxt in generate_stream(
        model,
        idx,
        max_new_tokens=max_new,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        typical_p=typical_p,
        eos_ids=(SPECIAL_IDS["<|eos|>"],),
    ):
        new_ids.append(int(nxt[0, 0]))
        text = extract_assistant_text(tok, new_ids, stop=stop)
        if stop and any(s and s in tok.decode(new_ids) for s in stop):
            break
        if not text.startswith(prev):
            # the previously shown tail was a partial character that got
            # completed: re-emit from the common prefix
            common = os.path.commonprefix([prev, text])
            text = common + text[len(common):]
            prev = common
        delta = text[len(prev):]
        if delta:
            yield delta
        prev = text
    return extract_assistant_text(tok, new_ids, stop=stop)


def parse_command(line: str) -> tuple[str, str] | None:
    """Parse a REPL slash command.

    Returns ("error", "usage...") for malformed commands, (name, arg) for
    valid ones, and None for ordinary chat input. Never raises.
    """
    if not line.startswith("/"):
        return None
    parts = line.split(" ", 1)
    name = parts[0][1:].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    if name in ("help", "reset", "quit"):
        return name, ""
    # /stop with no argument is the documented way to clear the stop string
    if name == "stop" and not arg:
        return name, ""
    if name in ("temp", "topp", "topk", "minp", "typical", "maxnew", "seed",
                "system", "save", "load", "stop"):
        if not arg:
            return "error", f"usage: {USAGE[name]}"
        if name in ("temp", "topp", "minp", "typical") and _to_float(arg) is None:
            return "error", f"usage: {USAGE[name]} (a number, e.g. 0.8)"
        if name in ("topk", "maxnew", "seed") and _to_int(arg) is None:
            return "error", f"usage: {USAGE[name]} (an integer)"
        return name, arg
    return "error", f"unknown command {line!r} — {USAGE_TEXT}"


def _to_float(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None


def _to_int(s: str) -> int | None:
    try:
        return int(s)
    except ValueError:
        return None


def _run_repl(model, tok, args, system, history) -> None:
    print(f"Fable miniature chat — {USAGE_TEXT} (tokens stream as they are sampled)")
    while True:
        try:
            user = input("\nUser> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue

        cmd = parse_command(user)
        if cmd is not None:
            name, arg = cmd
            if name == "error":
                print(arg)
                continue
            if name == "quit":
                break
            if name == "help":
                for line in USAGE.values():
                    print(f"  {line}")
                continue
            if name == "reset":
                history.clear()
                print("history cleared")
                continue
            if name == "temp":
                value = _to_float(arg)
                if value < 0:
                    print("temperature must be >= 0 (0 = greedy)")
                    continue
                args.temperature = value
                print(f"temperature = {args.temperature}")
                continue
            if name == "topp":
                value = _to_float(arg)
                if not 0 < value <= 1:
                    print("top_p must be in (0, 1]")
                    continue
                args.top_p = value
                print(f"top_p = {args.top_p}")
                continue
            if name == "topk":
                value = _to_int(arg)
                if value < 0:
                    print("top_k must be >= 0 (0 disables)")
                    continue
                args.top_k = value
                print(f"top_k = {args.top_k}")
                continue
            if name == "minp":
                value = _to_float(arg)
                if not 0 <= value <= 1:
                    print("min_p must be in [0, 1] (0 disables)")
                    continue
                args.min_p = value
                print(f"min_p = {args.min_p}")
                continue
            if name == "typical":
                value = _to_float(arg)
                if not 0 <= value <= 1:
                    print("typical_p must be in [0, 1] (0 disables)")
                    continue
                args.typical_p = value
                print(f"typical_p = {args.typical_p}")
                continue
            if name == "maxnew":
                n = _to_int(arg)
                if n < 1:
                    print("max new tokens must be at least 1")
                    continue
                args.max_new = n
                print(f"max new tokens = {n}")
                continue
            if name == "seed":
                torch.manual_seed(_to_int(arg))
                print(f"seed = {arg}")
                continue
            if name == "system":
                system = arg
                print(f"system prompt set ({len(system)} chars)")
                continue
            if name == "stop":
                args.stop = arg
                print(f"stop string = {arg!r}" if arg else "stop string cleared")
                continue
            if name == "save":
                save_conversation(arg, system, history)
                print(f"saved to {Path(arg).expanduser()}")
                continue
            if name == "load":
                try:
                    system, history = load_conversation(arg)
                except (FileNotFoundError, SystemExit) as e:
                    print(e)
                else:
                    print(f"loaded {len(history)} turns from {Path(arg).expanduser()}")
                continue

        print("Assistant:", end=" ", flush=True)
        stop = (args.stop,) if args.stop else ()
        if args.no_stream:
            text = reply(model, tok, history, user, system,
                         args.temperature, args.top_p, args.max_new,
                         top_k=args.top_k, min_p=args.min_p, stop=stop,
                         typical_p=args.typical_p)
            print(text)
        else:
            gen = reply_stream(model, tok, history, user, system,
                               args.temperature, args.top_p, args.max_new,
                               top_k=args.top_k, min_p=args.min_p, stop=stop,
                               typical_p=args.typical_p)
            while True:
                try:
                    delta = next(gen)
                except StopIteration as halt:
                    text = halt.value
                    break
                print(delta, end="", flush=True)
            print()
        history.append(("user", user))
        history.append(("assistant", text))


def main() -> None:
    ap = argparse.ArgumentParser(description="Chat with the Fable miniature")
    ap.add_argument("--prompt", type=str, default="", help="single-shot mode")
    ap.add_argument("--system", type=str, default=DEFAULT_SYSTEM)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=50,
                    help="top-k sampling (0 disables)")
    ap.add_argument("--min-p", type=float, default=0.0,
                    help="min-p sampling: keep tokens with p >= min_p * max_p (0 disables)")
    ap.add_argument("--typical-p", type=float, default=0.0,
                    help="locally typical sampling (0 disables)")
    ap.add_argument("--stop", type=str, default="User:",
                    help="stop string that ends a reply (empty string disables)")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--no-stream", action="store_true", help="print the reply only when finished")
    ap.add_argument("--seed", type=int, default=42, help="sampling seed")
    ap.add_argument("--checkpoint", type=str, default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    model, tok = load_model(args.checkpoint or None)
    history: list[tuple[str, str]] = []
    system = args.system

    if args.prompt:
        stop = (args.stop,) if args.stop else ()
        print(reply(model, tok, history, args.prompt, system,
                    args.temperature, args.top_p, args.max_new, top_k=args.top_k,
                    min_p=args.min_p, stop=stop, typical_p=args.typical_p))
        return

    _run_repl(model, tok, args, system, history)


if __name__ == "__main__":
    main()
