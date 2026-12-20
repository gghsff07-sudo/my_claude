"""Tests for the named document split and the dialogue upweighting (v0.2.0)."""

import pytest

from fable_lm.data import (
    corpus_stats,
    dedupe_documents,
    is_dialogue,
    load_documents,
    split_docs,
    split_documents,
)
from fable_lm.tokenizer import ByteBPETokenizer


def test_split_docs_matches_split_documents():
    """split_docs is split_documents with names — same seeded assignment."""
    docs = load_documents()
    train_docs, val_docs = split_docs(docs)
    train_texts, val_texts = split_documents(docs)
    assert [t for _, t in train_docs] == train_texts
    assert [t for _, t in val_docs] == val_texts
    names = {n for n, _ in train_docs} | {n for n, _ in val_docs}
    assert names == {n for n, _ in docs}


def test_is_dialogue():
    assert is_dialogue("01_casual.txt")
    assert is_dialogue("11_practical.txt")
    assert not is_dialogue("STUDY.md")
    assert not is_dialogue("Claude-Fable-5.1.md")
    assert not is_dialogue("README.md")


def test_dialogue_upweight_does_not_leak_val_into_train():
    """v0.1.0 bug: --dialogue-mult repeated ALL dialogue docs (train AND val
    side) into train, so val was no longer held out. The fixed recipe draws
    extra copies from the train split only."""
    docs = load_documents()
    train_docs, val_docs = split_docs(docs)

    dialogue_mult = 6
    extra = [t for n, t in train_docs if is_dialogue(n)]
    upweighted_train = [t for _, t in train_docs] + extra * (dialogue_mult - 1)

    # no val document text may appear in the upweighted train set
    leaked = {t for _, t in val_docs} & set(upweighted_train)
    assert not leaked, "val docs leaked into train after upweighting"

    # and the upweighting still does its job: dialogues are repeated
    n_train_dialogues = sum(1 for n, _ in train_docs if is_dialogue(n))
    assert len(extra) == n_train_dialogues
    assert upweighted_train.count(extra[0]) == dialogue_mult


def test_load_documents_extra_dirs(tmp_path):
    extra = tmp_path / "my_data"
    extra.mkdir()
    (extra / "custom.md").write_text("custom corpus document", encoding="utf-8")
    docs = load_documents([extra])
    names = [n for n, _ in docs]
    assert "custom.md" in names
    assert any(t == "custom corpus document" for _, t in docs)
    # a typo in --data-dir must fail loudly, not silently train on less data
    with pytest.raises(FileNotFoundError):
        load_documents([tmp_path / "does-not-exist"])


def test_dedupe_documents_keeps_first_occurrence():
    docs = [("a.txt", "same"), ("b.txt", "same"), ("c.txt", "different")]
    assert dedupe_documents(docs) == [("a.txt", "same"), ("c.txt", "different")]


def test_corpus_stats_counts_and_duplicates():
    docs = [("01_casual.txt", "hello world"), ("notes.md", "hello world"),
            ("02_more.txt", "byte-level text")]
    stats = corpus_stats(docs)
    assert stats["documents"] == 3
    assert stats["dialogue_documents"] == 2
    assert stats["duplicate_texts"] == 1
    assert stats["bytes"] == sum(len(t.encode()) for _, t in docs)
    assert stats["longest_document_bytes"] == len("byte-level text".encode())
    assert "tokens" not in stats


def test_corpus_stats_with_tokenizer():
    tok = ByteBPETokenizer()
    docs = [("01_a.txt", "hello world"), ("02_b.txt", "hello world again")]
    stats = corpus_stats(docs, tok)
    assert stats["tokens"] == sum(len(tok.encode(t)) for _, t in docs)
    assert stats["avg_tokens_per_document"] > 0
    assert stats["longest_document_tokens"] == max(len(tok.encode(t)) for _, t in docs)
