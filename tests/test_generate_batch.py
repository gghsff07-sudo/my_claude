"""Tests for batched generation (v0.7.0)."""

import torch

from fable_lm.generate import BatchGeneration, generate, generate_batch
from fable_lm.model import FableLM, ModelConfig
from fable_lm.tokenizer import SPECIAL_IDS


def _model():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=64, context_len=32, n_layers=1,
                      d_model=16, n_heads=2, d_ff=16)
    return FableLM(cfg).eval()


def test_generate_batch_greedy_matches_single():
    model = _model()
    prompts = torch.randint(0, 64, (2, 6))
    batch = generate_batch(
        model, prompts, max_new_tokens=5, temperature=0.0, top_p=1.0,
        top_k=0, repetition_penalty=1.0, eos_ids=(257,),
    )
    assert isinstance(batch, BatchGeneration)
    assert batch.tokens.shape == (2, 5)
    for b in range(2):
        single = generate(
            model, prompts[b:b + 1], max_new_tokens=5, temperature=0.0,
            top_p=1.0, top_k=0, repetition_penalty=1.0, eos_ids=(257,),
        )
        assert torch.equal(batch.tokens[b], single[0, prompts.size(1):])


def test_generate_batch_stops_rows_independently():
    model = _model()
    ids = torch.tensor([[5, 6], [7, 8]])
    with torch.no_grad():
        first = model(ids)[0][:, -1, :].argmax(dim=-1)
    batch = generate_batch(
        model, ids, max_new_tokens=3, temperature=0.0, top_p=1.0,
        top_k=0, repetition_penalty=1.0, eos_ids=(int(first[0]),),
    )
    assert batch.finish_reason[0] == "stop"
    assert batch.tokens[0, 0] == first[0]
    assert torch.all(batch.tokens[0, 1:] == SPECIAL_IDS["<|pad|>"])
    assert batch.finish_reason[1] in ("stop", "length")


def test_generate_batch_rejects_empty_prompt():
    model = _model()
    try:
        generate_batch(model, torch.zeros((2, 0), dtype=torch.long), 3)
    except ValueError:
        pass
    else:
        raise AssertionError("empty prompt must raise")
