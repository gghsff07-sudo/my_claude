"""Tests for the v0.5.0 sampling and stop-string upgrades."""

import torch

from fable_lm.chat import parse_command, reply
from fable_lm.generate import _sample_next, extract_assistant_text, generate
from fable_lm.model import FableLM, ModelConfig
from fable_lm.tokenizer import ByteBPETokenizer


def _tiny():
    tok = ByteBPETokenizer()
    cfg = ModelConfig(vocab_size=tok.vocab_size, context_len=48,
                      n_layers=1, d_model=16, n_heads=2, d_ff=16)
    torch.manual_seed(0)
    return tok, FableLM(cfg).eval()


def test_min_p_keeps_only_the_peak_token():
    """With logits [2, 0, 0], p(token 0) ~ 0.79; min_p=0.5 raises the floor to
    ~0.39, so only token 0 can be sampled."""
    logits = torch.tensor([[2.0, 0.0, 0.0]])
    torch.manual_seed(0)
    picks = {
        int(_sample_next(logits.clone(), 1.0, 0, 1.0, min_p=0.5)[0, 0])
        for _ in range(20)
    }
    assert picks == {0}


def test_min_p_zero_keeps_the_full_distribution():
    logits = torch.tensor([[2.0, 0.0, 0.0]])
    torch.manual_seed(0)
    picks = {
        int(_sample_next(logits.clone(), 1.0, 0, 1.0, min_p=0.0)[0, 0])
        for _ in range(200)
    }
    assert 0 in picks
    assert len(picks) > 1  # the tail is reachable without the min-p floor


def test_min_p_respects_greedy_temperature():
    logits = torch.tensor([[0.0, 5.0, 0.0]])
    out = _sample_next(logits.clone(), 0.0, 0, 1.0, min_p=0.9)
    assert int(out[0, 0]) == 1


def test_generate_accepts_min_p():
    tok, model = _tiny()
    idx = torch.tensor([tok.encode("hello")], dtype=torch.long)
    out = generate(model, idx, 6, temperature=1.0, min_p=0.2)
    assert out.shape[1] == idx.shape[1] + 6


def test_extract_assistant_text_cuts_on_custom_stop():
    tok = ByteBPETokenizer()
    ids = tok.encode("one two STOP three")
    text = extract_assistant_text(tok, ids, stop=("STOP",))
    assert text == "one two"


def test_extract_assistant_text_without_stop_keeps_text():
    tok = ByteBPETokenizer()
    ids = tok.encode("plain answer")
    assert extract_assistant_text(tok, ids) == "plain answer"


def test_reply_stop_string_never_leaks_into_output():
    tok, model = _tiny()
    torch.manual_seed(1)
    text = reply(model, tok, [], "hi", "", 0.8, 0.9, 12,
                 stop=("User:", "STOP"))
    assert isinstance(text, str)
    assert "User:" not in text and "STOP" not in text


def test_reply_with_no_stop_still_returns_text():
    tok, model = _tiny()
    torch.manual_seed(2)
    a = reply(model, tok, [], "hi", "", 0.8, 0.9, 8, stop=())
    torch.manual_seed(2)
    b = reply(model, tok, [], "hi", "", 0.8, 0.9, 8, stop=())
    assert isinstance(a, str) and a == b


def test_parse_command_accepts_minp_and_stop():
    assert parse_command("/minp 0.05") == ("minp", "0.05")
    assert parse_command("/stop User:") == ("stop", "User:")
    # v0.6.0: /stop with no argument clears the stop string (was an error)
    assert parse_command("/STOP") == ("stop", "")
    assert parse_command("/minp abc")[0] == "error"
