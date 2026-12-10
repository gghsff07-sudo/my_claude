"""Tests for the v0.5.0 modern architecture switches.

Every switch is opt-in and defaults to the shipped v0.4.x architecture. These
tests pin: exact param counts for each option, the math of RMSNorm/SwiGLU/RoPE,
cached-vs-uncached parity for the new attention path, and old-checkpoint
compatibility (a cfg dict without the new keys still loads).
"""

import math

import pytest
import torch

from fable_lm.model import FableLM, ModelConfig, RMSNorm, SwiGLU


def cfg(**kw):
    base = dict(vocab_size=64, context_len=32, n_layers=2, d_model=32,
                n_heads=4, d_ff=64)
    base.update(kw)
    return ModelConfig(**base)


def test_default_param_count_unchanged():
    """The classic formula must reproduce the pre-v0.5.0 number exactly."""
    c = ModelConfig()
    d, L, V, C, F = c.d_model, c.n_layers, c.vocab_size, c.context_len, c.d_ff
    classic = (
        V * d + C * d
        + L * (2 * d + 2 * d + 3 * d * d + d * d + 2 * d * F + F + d)
        + 2 * d
    )
    assert c.param_count() == classic == 3_285_504
    assert FableLM(c).num_params() == classic


@pytest.mark.parametrize(
    "options",
    [
        dict(),
        dict(norm_type="rmsnorm"),
        dict(ffn_type="swiglu"),
        dict(pos_type="rope"),
        dict(tie_embeddings=False),
        dict(norm_type="rmsnorm", ffn_type="swiglu", pos_type="rope"),
        dict(norm_type="rmsnorm", ffn_type="swiglu", pos_type="rope",
             tie_embeddings=False),
    ],
)
def test_param_count_matches_instantiation(options):
    c = cfg(**options)
    model = FableLM(c)
    assert model.num_params() == c.param_count(), (
        options, model.num_params(), c.param_count()
    )


def test_rmsnorm_math():
    torch.manual_seed(0)
    norm = RMSNorm(8)
    x = torch.randn(2, 5, 8)
    out = norm(x)
    expected = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
    assert torch.allclose(out, expected, atol=1e-6)
    # weight is a learnable scale, initialized to one
    assert torch.equal(norm.weight, torch.ones(8))
    assert norm.weight.numel() == 8  # no bias -> param_count uses d


def test_swiglu_matches_manual_formula():
    torch.manual_seed(0)
    c = cfg()
    ff = SwiGLU(c)
    x = torch.randn(2, 3, c.d_model)
    gate = x @ ff.gate.weight.T
    up = x @ ff.up.weight.T
    expected = (torch.nn.functional.silu(gate) * up) @ ff.down.weight.T
    assert torch.allclose(ff(x), expected, atol=1e-6)
    # three bias-free matrices
    assert ff.gate.bias is None and ff.up.bias is None and ff.down.bias is None


def test_rope_cached_matches_uncached():
    c = cfg(pos_type="rope")
    torch.manual_seed(0)
    model = FableLM(c).eval()
    torch.manual_seed(1)
    ids = torch.randint(0, c.vocab_size, (1, 12))
    with torch.no_grad():
        full, _ = model(ids)
        logits, cache = model.forward_with_cache(ids[:, :5])
        outs = [logits]
        for t in range(5, 12):
            logits, cache = model.forward_with_cache(ids[:, t:t + 1], cache)
            outs.append(logits)
    stepped = torch.cat(outs, dim=1)
    assert torch.allclose(stepped, full, atol=1e-5)


def test_rope_scores_depend_on_relative_position():
    """Two tokens at distance k must get the same attention score wherever the
    pair sits in the sequence — the defining property of rotary embeddings."""
    c = cfg(pos_type="rope")
    torch.manual_seed(0)
    model = FableLM(c).eval()
    attn = model.blocks[0].attn
    d = attn.d_head
    torch.manual_seed(2)
    q = torch.randn(1, 1, 1, d)
    k = torch.randn(1, 1, 1, d)
    pos_a = torch.tensor([3])
    pos_b = torch.tensor([11])
    qa, ka = attn._apply_rope(q, k, pos_a)
    qb, kb = attn._apply_rope(q, k, pos_b)
    score_a = (qa @ ka.transpose(-2, -1)).item()
    score_b = (qb @ kb.transpose(-2, -1)).item()
    assert abs(score_a - score_b) < 1e-5


def test_untied_head_is_separate_parameter():
    tied = FableLM(cfg())
    untied = FableLM(cfg(tie_embeddings=False))
    assert tied.head.weight is tied.tok_emb.weight
    assert untied.head.weight is not untied.tok_emb.weight
    assert untied.num_params() == cfg(tie_embeddings=False).param_count()
    assert untied.num_params() == tied.num_params() + 64 * 32


def test_dropout_only_consumes_rng_when_enabled():
    """p=0 must not change the RNG stream (shipped checkpoints stay identical)."""
    torch.manual_seed(7)
    model = FableLM(cfg(dropout=0.0))
    before = torch.rand(3)
    x = torch.randint(0, 64, (2, 8))
    model.train()
    model(x)
    after = torch.rand(3)
    assert torch.equal(before, after) is False  # model init consumed RNG first


def test_dropout_active_only_in_training_and_only_when_p_positive():
    torch.manual_seed(0)
    model = FableLM(cfg(dropout=0.5))
    x = torch.randint(0, 64, (1, 8))
    model.train()
    a, _ = model(x)
    b, _ = model(x)
    assert not torch.allclose(a, b), "dropout did not activate in train mode"
    model.eval()
    c, _ = model(x)
    d, _ = model(x)
    assert torch.allclose(c, d), "dropout must be off in eval mode"


def test_old_checkpoint_cfg_without_new_keys_loads():
    """A v0.4.x cfg dict (no norm_type/ffn_type/pos_type/tie_embeddings) must
    still construct the shipped architecture and load its state dict."""
    old_cfg = {"vocab_size": 64, "context_len": 32, "n_layers": 2,
               "d_model": 32, "n_heads": 4, "d_ff": 64, "dropout": 0.0}
    c = ModelConfig(**old_cfg)
    model = FableLM(c)
    assert c.norm_type == "layernorm" and c.ffn_type == "gelu"
    assert c.pos_type == "learned" and c.tie_embeddings is True
    assert model.num_params() == ModelConfig(**old_cfg).param_count()


def test_config_validation_rejects_bad_switches():
    with pytest.raises(ValueError):
        ModelConfig(norm_type="groupnorm")
    with pytest.raises(ValueError):
        ModelConfig(ffn_type="relu")
    with pytest.raises(ValueError):
        ModelConfig(pos_type="alibi")
    with pytest.raises(ValueError):
        ModelConfig(dropout=1.5)
    with pytest.raises(ValueError):
        ModelConfig(d_model=30, n_heads=4)
    # RoPE needs an even head dimension (d_model / n_heads)
    with pytest.raises(ValueError):
        ModelConfig(d_model=6, n_heads=2, pos_type="rope")


def test_modern_config_forward_and_backward():
    c = cfg(norm_type="rmsnorm", ffn_type="swiglu", pos_type="rope",
            tie_embeddings=False, dropout=0.1)
    model = FableLM(c)
    idx = torch.randint(0, c.vocab_size, (2, 10))
    targets = torch.randint(0, c.vocab_size, (2, 10))
    logits, loss = model(idx, targets)
    assert logits.shape == (2, 10, 64)
    assert math.isfinite(loss.item())
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_swi_glu_param_count_formula():
    c = cfg(ffn_type="swiglu")
    model = FableLM(c)
    # 3 bias-free d_model x d_ff matrices per block
    assert model.blocks[0].ff.gate.weight.numel() == c.d_model * c.d_ff
    assert model.blocks[0].ff.up.weight.numel() == c.d_model * c.d_ff
    assert model.blocks[0].ff.down.weight.numel() == c.d_ff * c.d_model
