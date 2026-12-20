"""Corpus building and dataset for the miniature (DESIGN.md §3).

Corpus = repo documents (doc/, research/, STUDY.md, DESIGN.md) + synthetic
Fable-style dialogues (data/dialogues/*.txt), joined with <|doc|> separators.
Documents are chunked to context_len; the split is at the document level,
deterministic (seed 42), 90/10 train/val.
"""

from __future__ import annotations

import random
from pathlib import Path

from fable_lm.tokenizer import SPECIAL_IDS

REPO = Path(__file__).resolve().parents[1]

CORPUS_FILES = [
    REPO / "doc" / "Claude-Fable-5.1.md",
    REPO / "research" / "README.md",
    REPO / "research" / "fable-5.1-document-analysis.md",
    REPO / "research" / "fable-5.2-delta-assumptions.md",
    REPO / "research" / "system-card.md",
    REPO / "STUDY.md",
    REPO / "DESIGN.md",
]


def load_documents(extra_dirs: list[str | Path] | None = None) -> list[tuple[str, str]]:
    """Return [(name, text)] for every corpus file that exists.

    `extra_dirs` (v0.6.0) adds every *.txt / *.md under the given directories
    to the corpus, so a user can train on their own text without editing the
    source. Missing directories raise FileNotFoundError: a typo in --data-dir
    must not silently train on the repo text only.
    """
    docs: list[tuple[str, str]] = []
    for path in CORPUS_FILES:
        if path.is_file():
            docs.append((path.name, path.read_text(encoding="utf-8")))
    dialogues_dir = REPO / "data" / "dialogues"
    if dialogues_dir.is_dir():
        for path in sorted(dialogues_dir.glob("*.txt")):
            docs.append((path.name, path.read_text(encoding="utf-8")))
    for extra in extra_dirs or []:
        folder = Path(extra)
        if not folder.is_dir():
            raise FileNotFoundError(f"extra data directory not found: {folder}")
        for path in sorted(list(folder.glob("*.txt")) + list(folder.glob("*.md"))):
            docs.append((path.name, path.read_text(encoding="utf-8")))
    return docs


def dedupe_documents(docs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Drop later documents whose text is an exact duplicate of an earlier one.

    Names are kept from the first occurrence. Duplicate text is a real risk
    when --data-dir points at overlapping folders; training on copies silently
    upweights them.
    """
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for name, text in docs:
        if text in seen:
            continue
        seen.add(text)
        out.append((name, text))
    return out


def corpus_stats(docs: list[tuple[str, str]], tokenizer=None) -> dict:
    """Cheap corpus quality report.

    With a tokenizer it also reports total/average/longest token counts, which
    is the number that actually determines the number of training windows.
    """
    texts = [t for _, t in docs]
    stats: dict = {
        "documents": len(docs),
        "dialogue_documents": sum(1 for n, _ in docs if is_dialogue(n)),
        "bytes": sum(len(t.encode("utf-8")) for t in texts),
        "duplicate_texts": len(texts) - len(set(texts)),
        "longest_document_bytes": max((len(t.encode("utf-8")) for t in texts), default=0),
    }
    if tokenizer is not None:
        token_counts = [len(tokenizer.encode(t)) for t in texts]
        stats.update({
            "tokens": sum(token_counts),
            "avg_tokens_per_document": round(sum(token_counts) / max(1, len(token_counts)), 1),
            "longest_document_tokens": max(token_counts, default=0),
        })
    return stats


def is_dialogue(name: str) -> bool:
    """True for the synthetic dialogue docs (data/dialogues/NN_*.txt)."""
    return name[:2].isdigit()


def split_docs(
    docs: list[tuple[str, str]], val_frac: float = 0.1, seed: int = 42
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Document-level split keeping names: (train_docs, val_docs).

    Dialogues are small and numerous, so a seeded shuffle at the document
    level gives both sides a fair mix of genres. Callers that upweight
    dialogue data must draw the extra copies from the TRAIN side only, so
    val stays held-out.
    """
    rng = random.Random(seed)
    idx = list(range(len(docs)))
    rng.shuffle(idx)
    n_val = max(1, int(len(docs) * val_frac)) if len(docs) > 1 else 0
    val_idx = set(idx[:n_val])
    train = [d for i, d in enumerate(docs) if i not in val_idx]
    val = [d for i, d in enumerate(docs) if i in val_idx]
    return train, val


def split_documents(
    docs: list[tuple[str, str]], val_frac: float = 0.1, seed: int = 42
) -> tuple[list[str], list[str]]:
    """split_docs without the names (backward-compatible text-only view)."""
    train_docs, val_docs = split_docs(docs, val_frac, seed)
    return [t for _, t in train_docs], [t for _, t in val_docs]


def build_token_stream(
    texts: list[str], tokenizer, context_len: int
) -> list[list[int]]:
    """Encode each text, append <|doc|>, and chunk to context_len sequences.

    Returns a list of fixed-length token windows (all exactly context_len long;
    the final partial window is padded with <|pad|> and its pad targets are
    masked to -100 by the Dataset).
    """
    ids: list[int] = []
    for t in texts:
        ids.extend(tokenizer.encode(t))
        ids.append(SPECIAL_IDS["<|doc|>"])
    pad = SPECIAL_IDS["<|pad|>"]
    windows: list[list[int]] = []
    for start in range(0, len(ids), context_len):
        window = ids[start : start + context_len]
        if len(window) < context_len:
            window = window + [pad] * (context_len - len(window))
        windows.append(window)
    return windows


def build_packed_stream(
    texts: list[str], tokenizer, context_len: int
) -> list[tuple[list[int], list[int]]]:
    """Document-aware packed windows: [(token_window, segment_ids)].

    Every document is encoded with a trailing <|doc|> and tagged with its own
    segment id. Windows are then cut from the concatenated stream; a window can
    hold several documents (and a long document can span several windows).

    The segment ids are what makes packing safe: pass them to FableLM.forward
    (segments=...) and attention is restricted to the same document, while
    positions restart at zero for every document. Without that mask, the first
    tokens of document B could read the tail of document A in the same window.

    The final window is padded with <|pad|> and given segment id -1. A dataset
    must also mask the target at every document boundary (the last token of a
    document must not be trained to predict the first token of the next one).
    """
    ids: list[int] = []
    segs: list[int] = []
    doc = SPECIAL_IDS["<|doc|>"]
    for segment_id, text in enumerate(texts):
        doc_ids = tokenizer.encode(text) + [doc]
        ids.extend(doc_ids)
        segs.extend([segment_id] * len(doc_ids))
    pad = SPECIAL_IDS["<|pad|>"]
    windows: list[tuple[list[int], list[int]]] = []
    for start in range(0, len(ids), context_len):
        window = ids[start : start + context_len]
        segment = segs[start : start + context_len]
        n_pad = context_len - len(window)
        if n_pad:
            window = window + [pad] * n_pad
            segment = segment + [-1] * n_pad
        windows.append((window, segment))
    return windows


def main() -> None:
    """Corpus inspection CLI.

    Usage:
        python -m fable_lm.data --stats
        python -m fable_lm.data --stats --data-dir ~/notes --tokenizer data/tokenizer.json
        python -m fable_lm.data --stats --json
    """
    import argparse
    import json

    from fable_lm.tokenizer import ByteBPETokenizer

    ap = argparse.ArgumentParser(description="Inspect the Fable corpus")
    ap.add_argument("--stats", action="store_true", help="print corpus statistics")
    ap.add_argument("--data-dir", action="append", default=None, metavar="DIR",
                    help="extra corpus directory of *.txt/*.md (repeatable)")
    ap.add_argument("--tokenizer", type=str, default="",
                    help="tokenizer path; adds token counts to the stats")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of text")
    args = ap.parse_args()

    docs = load_documents(args.data_dir or None)
    tokenizer = ByteBPETokenizer.load(args.tokenizer) if args.tokenizer else None
    stats = corpus_stats(docs, tokenizer)
    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        for key, value in stats.items():
            print(f"{key}: {value:,}" if isinstance(value, int) else f"{key}: {value}")


if __name__ == "__main__":
    main()
