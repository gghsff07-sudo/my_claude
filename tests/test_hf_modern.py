"""HF wrapper parity for the v0.5.0 modern architecture switches.

The HF modeling file mirrors fable_lm's modules, so the same weights must give
the same logits for RMSNorm / SwiGLU / RoPE configs too — not just for the
classic shipped architecture.
"""

import pytest
import torch

from fable_lm.model import FableLM, ModelConfig
from hf_fable import FableConfig, FableLMHeadModel


def _pair(**opts):
    mc = ModelConfig(vocab_size=64, context_len=32, n_layers=2,
                     d_model=32, n_heads=4, d_ff=64, **opts)
    torch.manual_seed(0)
    core = FableLM(mc).eval()

    hf_opts = {k: v for k, v in opts.items() if k not in ("n_kv_heads", "tie_embeddings")}
    hf_opts["num_key_value_heads"] = opts.get("n_kv_heads")
    hf_opts["tie_word_embeddings"] = opts.get("tie_embeddings", True)
    fc = FableConfig(
        vocab_size=64, max_position_embeddings=32, num_hidden_layers=2,
        hidden_size=32, num_attention_heads=4, intermediate_size=64, **hf_opts,
    )
    torch.manual_seed(0)
    hf = FableLMHeadModel(fc).eval()
    missing, unexpected = hf.load_state_dict(core.state_dict(), strict=False)
    assert unexpected == [], unexpected
    allowed_missing = set() if opts.get("tie_embeddings") is False else {"head.weight"}
    assert set(missing) <= allowed_missing, missing
    return core, hf


@pytest.mark.parametrize("opts", [
    dict(norm_type="rmsnorm"),
    dict(ffn_type="swiglu"),
    dict(pos_type="rope"),
    dict(norm_type="rmsnorm", ffn_type="swiglu", pos_type="rope"),
    dict(tie_embeddings=False),
    dict(n_kv_heads=1),
    dict(n_kv_heads=2, pos_type="rope", tie_embeddings=False),
])
def test_modern_hf_logits_match_core(opts):
    core, hf = _pair(**opts)
    torch.manual_seed(1)
    ids = torch.randint(0, 64, (2, 11))
    with torch.no_grad():
        core_logits, _ = core(ids)
        hf_logits = hf(input_ids=ids).logits
    assert torch.allclose(core_logits, hf_logits, atol=1e-5), (
        (core_logits - hf_logits).abs().max().item()
    )


def test_modern_hf_generate_uses_cache_and_rope():
    from fable_lm.generate import generate

    core, hf = _pair(pos_type="rope")
    torch.manual_seed(2)
    ids = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        out = hf.generate(ids, max_new_tokens=4, do_sample=False,
                          pad_token_id=256, eos_token_id=257)
    core_out = generate(core, ids, 4, temperature=0.0, top_p=1.0, top_k=0,
                        repetition_penalty=1.0, eos_ids=(257,))
    assert out.shape == (1, 10)
    assert torch.equal(out, core_out), (out, core_out)


def test_hf_config_defaults_are_classic():
    cfg = FableConfig()
    assert cfg.norm_type == "layernorm"
    assert cfg.ffn_type == "gelu"
    assert cfg.pos_type == "learned"
    assert cfg.rope_theta == 10000.0
    assert cfg.num_key_value_heads is None
    assert cfg.tie_word_embeddings is True
    assert cfg.n_kv_heads == cfg.num_attention_heads


def test_convert_script_handles_untied_gqa(tmp_path):
    """The v0.6.0 export path must keep a real head for untied checkpoints and
    serialize the GQA head count, with full logits parity after the round trip."""
    import json
    from dataclasses import asdict

    from safetensors import safe_open

    from scripts.convert_to_hf import convert, verify_parity

    c = ModelConfig(vocab_size=64, context_len=512, n_layers=2, d_model=32,
                    n_heads=4, d_ff=64, n_kv_heads=1, tie_embeddings=False)
    torch.manual_seed(0)
    core = FableLM(c).eval()
    ck = {"model": core.state_dict(), "cfg": asdict(c), "step": 1,
          "best_val": 4.0, "tokenizer": ""}
    ckpt = tmp_path / "model.pt"
    torch.save(ck, ckpt)
    out = tmp_path / "hf"

    convert(ckpt, out, fp16=False, tokenizer_dir=None)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["num_key_value_heads"] == 1
    assert cfg["tie_word_embeddings"] is False
    with safe_open(out / "model.safetensors", framework="pt") as f:
        assert "head.weight" in f.keys()
    assert verify_parity(ckpt, out, n_samples=2) < 1e-4
