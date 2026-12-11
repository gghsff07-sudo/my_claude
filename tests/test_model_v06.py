"""Tests for the v0.6.0 model upgrades.

GQA, SDPA, packed-document masks/positions, label smoothing and gradient
checkpointing. All switches are opt-in: the default architecture must stay
bit-identical to the shipped checkpoint.
"""

import pytest
import torch

from fable_lm.model import (
    FableLM,
    ModelConfig,
    _segment_attention_mask,
    _segment_positions,
)


def cfg(**kw):
    base = dict(vocab_size=64, context_len=32, n_layers=2, d_model=32,
                n_heads=4, d_ff=64)
    base.update(kw)
    return ModelConfig(**base)


# ---------------------------------------------------------------------------
# grouped-query attention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_kv", [1, 2, 4])
def test_gqa_param_count_matches_instantiation(n_kv):
    c = cfg(n_kv_heads=n_kv)
    model = FableLM(c)
    assert model.num_params() == c.param_count()
    # qkv shrinks by the missing k/v projections, proj is unchanged
    expected_qkv = c.d_model * (c.d_model + 2 * n_kv * (c.d_model // c.n_heads))
    assert model.blocks[0].attn.qkv.weight.numel() == expected_qkv


def test_gqa_full_kv_heads_is_the_default_architecture():
    """n_kv_heads == n_heads must reproduce the classic model exactly."""
    torch.manual_seed(0)
    classic = FableLM(cfg())
    torch.manual_seed(0)
    gqa = FableLM(cfg(n_kv_heads=4))
    assert classic.config_dict() != gqa.config_dict()  # the field differs
    for (k1, v1), (k2, v2) in zip(classic.state_dict().items(), gqa.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)
    torch.manual_seed(1)
    ids = torch.randint(0, 64, (2, 9))
    with torch.no_grad():
        a, _ = classic(ids)
        b, _ = gqa(ids)
    assert torch.equal(a, b)


def test_gqa_cached_matches_uncached():
    c = cfg(n_kv_heads=1, pos_type="rope")
    torch.manual_seed(0)
    model = FableLM(c).eval()
    torch.manual_seed(1)
    ids = torch.randint(0, 64, (1, 10))
    with torch.no_grad():
        full, _ = model(ids)
        logits, cache = model.forward_with_cache(ids[:, :4])
        outs = [logits]
        for t in range(4, 10):
            logits, cache = model.forward_with_cache(ids[:, t:t + 1], cache)
            outs.append(logits)
    stepped = torch.cat(outs, dim=1)
    assert torch.allclose(stepped, full, atol=1e-5)


def test_gqa_cache_stores_compact_kv_heads():
    c = cfg(n_kv_heads=1)
    model = FableLM(c).eval()
    ids = torch.randint(0, 64, (2, 6))
    _, cache = model.forward_with_cache(ids)
    k, v = cache.kv[0]
    assert k.shape == (2, 1, 6, c.d_model // c.n_heads)
    assert v.shape == k.shape


# ---------------------------------------------------------------------------
# scaled_dot_product_attention
# ---------------------------------------------------------------------------


def test_sdpa_matches_eager():
    torch.manual_seed(0)
    eager = FableLM(cfg(attn_impl="eager")).eval()
    sdpa = FableLM(cfg(attn_impl="sdpa")).eval()
    sdpa.load_state_dict(eager.state_dict())
    torch.manual_seed(2)
    ids = torch.randint(0, 64, (2, 13))
    with torch.no_grad():
        a, _ = eager(ids)
        b, _ = sdpa(ids)
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max().item()


def test_sdpa_cached_matches_uncached():
    model = FableLM(cfg(attn_impl="sdpa")).eval()
    torch.manual_seed(3)
    ids = torch.randint(0, 64, (1, 11))
    with torch.no_grad():
        full, _ = model(ids)
        logits, cache = model.forward_with_cache(ids[:, :3])
        outs = [logits]
        for t in range(3, 11):
            logits, cache = model.forward_with_cache(ids[:, t:t + 1], cache)
            outs.append(logits)
    assert torch.allclose(torch.cat(outs, dim=1), full, atol=1e-5)


def test_sdpa_backward_is_finite():
    model = FableLM(cfg(attn_impl="sdpa"))
    ids = torch.randint(0, 64, (2, 8))
    targets = torch.randint(0, 64, (2, 8))
    logits, loss = model(ids, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_default_attention_impl_is_eager():
    assert ModelConfig().attn_impl == "eager"
    assert FableLM(ModelConfig()).blocks[0].attn.use_sdpa is False


# ---------------------------------------------------------------------------
# packed documents
# ---------------------------------------------------------------------------


def test_segment_positions_restart_at_every_document():
    segs = torch.tensor([[0, 0, 0, 1, 1, 2, -1, -1]])
    pos = _segment_positions(segs)
    assert pos.tolist() == [[0, 1, 2, 0, 1, 0, 0, 1]]


def test_segment_mask_blocks_cross_document_attention():
    segs = torch.tensor([[0, 0, 0, 1, 1, 1]])
    keep = _segment_attention_mask(segs)[0, 0]
    # causal within a document
    for i in range(6):
        for j in range(6):
            same_doc = segs[0, i] == segs[0, j]
            assert bool(keep[i, j]) == (same_doc and j <= i)
    # a later document can never read an earlier one
    assert not keep[3, 0] and not keep[5, 2]


@pytest.mark.parametrize("pos_type", ["learned", "rope"])
def test_packed_document_matches_standalone_forward(pos_type):
    """The defining property: document B in a packed window sees exactly what it
    would see alone, because it cannot attend document A and its positions
    restart at zero."""
    c = cfg(pos_type=pos_type)
    torch.manual_seed(0)
    model = FableLM(c).eval()
    torch.manual_seed(1)
    doc_a = torch.randint(0, 64, (4,))
    doc_b = torch.randint(0, 64, (4,))
    packed = torch.cat([doc_a, doc_b])[None]
    segments = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    with torch.no_grad():
        packed_logits, _ = model(packed, segments=segments)
        alone_logits, _ = model(doc_b[None])
    assert torch.allclose(packed_logits[0, 4:], alone_logits[0], atol=1e-5)


def test_packed_forward_and_backward_work():
    model = FableLM(cfg())
    ids = torch.randint(0, 64, (2, 8))
    targets = torch.randint(0, 64, (2, 8))
    segments = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]]).repeat(2, 1)
    logits, loss = model(ids, targets, segments=segments)
    assert logits.shape == (2, 8, 64)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_segments_shape_mismatch_is_rejected():
    model = FableLM(cfg())
    ids = torch.randint(0, 64, (1, 8))
    with pytest.raises(ValueError):
        model(ids, segments=torch.zeros(1, 7, dtype=torch.long))


# ---------------------------------------------------------------------------
# label smoothing + gradient checkpointing
# ---------------------------------------------------------------------------


def test_label_smoothing_is_applied_and_finite():
    torch.manual_seed(0)
    model = FableLM(cfg())
    ids = torch.randint(0, 64, (2, 8))
    targets = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        _, plain = model(ids, targets)
        _, smooth = model(ids, targets, label_smoothing=0.1)
    assert torch.isfinite(smooth)
    assert not torch.allclose(plain, smooth)
    # the default is exactly the old behavior
    _, default = model(ids, targets, label_smoothing=0.0)
    assert torch.equal(plain, default)


def test_grad_checkpointing_matches_plain_forward_and_backward():
    torch.manual_seed(0)
    plain = FableLM(cfg(dropout=0.0))
    ckpt = FableLM(cfg(dropout=0.0))
    ckpt.load_state_dict(plain.state_dict())
    ckpt.set_grad_checkpointing(True)
    ids = torch.randint(0, 64, (2, 8))
    targets = torch.randint(0, 64, (2, 8))

    plain.train()
    logits_a, loss_a = plain(ids, targets)
    loss_a.backward()
    ckpt.train()
    logits_b, loss_b = ckpt(ids, targets)
    loss_b.backward()

    assert torch.allclose(logits_a, logits_b, atol=1e-6)
    assert torch.allclose(loss_a, loss_b, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(plain.named_parameters(), ckpt.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6), n1


def test_grad_checkpointing_flag_is_runtime_only():
    model = FableLM(cfg())
    assert model.config_dict() == {
        "vocab_size": 64, "context_len": 32, "n_layers": 2, "d_model": 32,
        "n_heads": 4, "d_ff": 64, "dropout": 0.0, "norm_type": "layernorm",
        "ffn_type": "gelu", "pos_type": "learned", "rope_theta": 10000.0,
        "tie_embeddings": True, "n_kv_heads": None, "attn_impl": "eager",
    }
    model.set_grad_checkpointing(True)
    assert model.grad_ckpt is True


def test_non_embedding_params_exclude_all_tables():
    tied = FableLM(cfg())
    untied = FableLM(cfg(tie_embeddings=False))
    emb = tied.tok_emb.weight.numel() + tied.pos_emb.weight.numel()
    assert tied.num_params(non_embedding=True) == tied.num_params() - emb
    # untied head is a separate output table and must be subtracted too
    extra = untied.head.weight.numel()
    assert untied.num_params(non_embedding=True) == untied.num_params() - emb - extra


def test_config_rejects_bad_v06_switches():
    with pytest.raises(ValueError):
        ModelConfig(attn_impl="flash")
    with pytest.raises(ValueError):
        ModelConfig(d_model=32, n_heads=4, n_kv_heads=3)  # does not divide
    with pytest.raises(ValueError):
        ModelConfig(d_model=32, n_heads=4, n_kv_heads=8)  # exceeds n_heads
    with pytest.raises(ValueError):
        ModelConfig(d_model=32, n_heads=4, n_kv_heads=0)
