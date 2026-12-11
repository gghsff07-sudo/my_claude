"""Tests for the distinct-n diversity metric and format metrics in fable_lm.eval."""

import torch

from fable_lm.eval import distinct_n, eval_loss, response_metrics, summarize_metrics
from fable_lm.model import FableLM, ModelConfig
from fable_lm.tokenizer import ByteBPETokenizer


def test_distinct_1_all_unique():
    assert distinct_n("a b c d e", 1) == 1.0


def test_distinct_1_repetitive():
    assert abs(distinct_n("a a a a", 1) - 0.25) < 1e-9


def test_distinct_2_mixed():
    # grams: (a,b) (b,a) (a,b) -> 2 unique of 3
    assert abs(distinct_n("a b a b", 2) - 2 / 3) < 1e-9


def test_distinct_n_short_text_is_zero():
    assert distinct_n("hello", 2) == 0.0  # fewer tokens than n
    assert distinct_n("", 1) == 0.0


def test_distinct_n_longer_text():
    text = "the cat sat on the mat the cat sat"
    toks = text.split()
    grams = [tuple(toks[i : i + 2]) for i in range(len(toks) - 1)]
    expected = len(set(grams)) / len(grams)
    assert abs(distinct_n(text, 2) - expected) < 1e-9


def test_response_metrics_clean_text():
    m = response_metrics("Hello! How can I help you today?")
    assert m["format_ok"] and not m["empty"]
    assert not m["leaks_user"] and not m["leaks_special"]
    assert m["words"] == 7


def test_response_metrics_catches_leaks_and_empty():
    empty = response_metrics("   ")
    assert empty["empty"] and not empty["format_ok"]
    leak_user = response_metrics("Sure!\nUser: next question")
    assert leak_user["leaks_user"] and not leak_user["format_ok"]
    leak_special = response_metrics("Hello <|eos|> world")
    assert leak_special["leaks_special"] and not leak_special["format_ok"]


def test_summarize_metrics_aggregates():
    samples = [
        {"metrics": response_metrics("clean answer")},
        {"metrics": response_metrics("")},
        {"metrics": response_metrics("oops User:")},
    ]
    s = summarize_metrics(samples)
    assert s["format_adherence"] == round(1 / 3, 4)
    assert s["empty_rate"] == round(1 / 3, 4)
    assert s["leak_rate"] == round(1 / 3, 4)  # only the "User:" sample leaks


def test_eval_loss_reports_token_accuracy():
    tok = ByteBPETokenizer()
    tok.train(["hello world " * 20], vocab_size=300)
    cfg = ModelConfig(vocab_size=tok.vocab_size, context_len=16, n_layers=1,
                      d_model=16, n_heads=2, d_ff=16)
    model = FableLM(cfg).eval()
    res = eval_loss(model, tok, torch.device("cpu"))
    for split in ("train", "val"):
        r = res[split]
        assert 0.0 <= r["accuracy"] <= 1.0
        assert r["loss"] > 0 and r["ppl"] >= 1.0
