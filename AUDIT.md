# Audit and v0.5.0 upgrade report

**Repo**: `gghsff07-sudo/my_claude` · **Audited commit**: `cec34e2` (v0.4.1)
**Method**: full read of `fable_lm/`, `hf_fable/`, `scripts/`, `tests/`, config and
docs; baseline test run; ruff; secret scan of the working tree and git history;
checkpoint restore + HF conversion parity; live chat and HTTP smoke tests.

## Baseline (before any change)

| Check | Result |
| --- | --- |
| Test suite (fresh clone, no artifacts) | 90 passed, 11 skipped (HF tests skip until `scripts/restore_checkpoint.py` + `convert_to_hf.py` run) |
| Test suite after restoring artifacts | 101 collected, all passing |
| `ruff check .` | clean |
| Secrets in tree / history | none (`.env` was untracked in commit `7a5ee8a`; only a local DB URL) |
| Shipped checkpoint | loads, 3,285,504 params, step 399, best val loss 5.0893 |

The codebase was already in good shape: leak-free document split, KV-cache
parity tests, tokenizer round-trip tests, `weights_only=True` on the chat load
path, a real CI workflow, and honest evaluation docs. The findings below are the
issues that remained.

## Findings

Fourteen findings, all resolved in this release. Severity: **Medium** = incorrect
behavior in a common path or a security-hardening gap; **Low** = polish, accuracy
of docs, or robustness. There were no High-severity findings.

| # | Severity | Area | Finding | Resolution |
| --- | --- | --- | --- | --- |
| A1 | Medium | `fable_lm/model.py` | `ModelConfig.dropout` was accepted and serialized but never applied anywhere — a silent no-op for anyone enabling it. | Dropout applied to attention and FF outputs when `p > 0`; `p=0` never touches the RNG, so shipped weights stay bit-identical. |
| A2 | Medium | `fable_lm/model.py` | No config validation: `d_model` not divisible by `n_heads`, negative sizes, or an unknown switch produced confusing downstream failures. | `ModelConfig.__post_init__` validates every field and switch. |
| A3 | Medium | `fable_lm/train.py` | CPU threads were hardcoded to 2 and the device to CPU; larger machines could not use their cores/GPU. | `--threads` (0 = auto), `--device auto|cpu|cuda|mps`. |
| A4 | Medium | `fable_lm/train.py`, `eval.py` | Validation loss averaged per-batch means, so a short final batch counted as much as a full one. | Token-weighted mean (`sum(loss * n_supervised) / sum(n_supervised)`) in both. |
| A5 | Medium | `fable_lm/scale.py` | AdamW applied 0.1 weight decay to LayerNorm weights and biases, unlike `train.py`'s recipe; ladder numbers were not measuring the same optimizer. | Same decay/no-decay parameter groups and betas as `train.py`. |
| A6 | Medium | `scripts/restore_checkpoint.py`, `convert_to_hf.py`, `to_fp16.py` | `torch.load(..., weights_only=False)` on checkpoint files — unnecessary pickle exposure. | All three use `weights_only=True`; restore and conversion re-verified. |
| A7 | Medium | `fable_lm/generate.py`, `chat.py` | No stop-string support: every reply ran to `max_new` even after the model emitted `User:` (the text was only cut afterwards), wasting compute and making the CLI slower than needed. | `stop` strings end generation early; exposed as `--stop` and `/stop`; `min_p` sampling added (`--min-p`, `/minp`). |
| A8 | Medium | `hf_fable/` | The HF wrapper implemented only the classic architecture; a checkpoint trained with any new option would have been exported with silently wrong architecture. | `FableConfig` carries `norm_type`/`ffn_type`/`pos_type`/`rope_theta`; the HF modules implement RMSNorm, SwiGLU and RoPE; parity tested. Untied-head export is explicitly rejected with a clear message. |
| A9 | Low | `fable_lm/chat.py` | `/save` created parent directories only for relative paths; an absolute path with a missing parent crashed the REPL. | Parents are created for absolute paths too. |
| A10 | Low | `fable_lm/chat.py` | `/temp -1`, `/topp 5`, `/topk -3` were accepted and silently produced odd sampling behavior. | Range validation with an explanatory message. |
| A11 | Low | `fable_lm/attempt.py` | A child timeout raised an uncaught `TimeoutExpired` and lost the recorded outcome. | Timeout is recorded as a normal outcome (`timed out after ...`). |
| A12 | Low | `README.md` | Test count was stale (claimed 91; the suite collected 101). | Updated to the real count (147 after this upgrade). |
| A13 | Low | Repo tooling | Dev dependencies (`pytest`, `ruff`) were only reachable through the `dev` extra; `requirements.txt` is the runtime/HF pin list. | Added `requirements-dev.txt`. |
| A14 | Gap | Product | There was no way to use the model from another process or language without going through HF Hub remote code. | Added `fable_lm/serve.py`: a stdlib-only OpenAI-compatible server (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, SSE streaming) plus `fable-serve`. |

Not changed, deliberately:

- `app.py` loads the model at import time. Refactoring it would change the
  Gradio Space entry contract; it is documented and not on the library path.
- The 3.3M checkpoint and all shipped artifacts are untouched; the upgrade is
  backward compatible by construction and verified below.
- CI still runs on Python 3.12 only. A version matrix would be nice but cannot
  be validated from this sandbox, so it was left alone rather than added blind.

## The v0.5.0 upgrade

### 1. Modern architecture switches (opt-in, defaults unchanged)

`ModelConfig` gains `norm_type` (`layernorm`/`rmsnorm`), `ffn_type`
(`gelu`/`swiglu`), `pos_type` (`learned`/`rope`), `rope_theta`,
`tie_embeddings`, plus working `dropout`.

- `RMSNorm`: fp32 math, weight-only, LLaMA-style.
- `SwiGLU`: `down(silu(gate(x)) * up(x))`, three bias-free matrices.
- `RoPE`: half-split rotary embeddings applied to Q/K with absolute positions;
  the KV cache passes the correct offset, so cached generation is exact.
- Untied output head: a separate vocab × d_model matrix.
- `param_count()` is exact for every combination and tested against real
  instantiation (including the default, which still equals 3,285,504).

Backward compatibility: every switch defaults to the shipped architecture, so
`ModelConfig(**old_cfg)` still works and the shipped checkpoint loads unchanged.
The HF wrapper implements the same switches and is bit-identical to the core
model on the same weights.

### 2. Training controls

`--accum` (gradient accumulation), `--amp` (bf16 autocast), `--threads`,
`--device`, `--min-lr-ratio`, and `--norm-type/--ffn-type/--pos-type/
--no-tie-embeddings`. Each run writes `runs/<name>/config.json` recording the
exact configuration. `--resume` now rebuilds the checkpoint's architecture
instead of trusting the current flags.

### 3. Sampling

`min_p` (relative probability floor) and stop strings in `generate`, `reply`,
and the CLI; stop strings cut generation early and are excluded from the reply.

### 4. OpenAI-compatible local server

`fable_lm/serve.py` uses only the standard library:

- `GET /health`, `GET /v1/models`
- `POST /v1/chat/completions` (non-streaming and SSE `stream: true`)
- `POST /v1/completions` (non-streaming and SSE)
- OpenAI-shaped ids, choices, usage and error objects; one generation at a time
  behind a lock while HTTP handling stays multi-threaded.

## Verification after the upgrade

| Check | Result |
| --- | --- |
| `python -m pytest tests/` | **147 passed** (was 90 + 11 skipped) |
| `python -m ruff check .` | clean |
| Shipped checkpoint restore | `checkpoints/best.pt`, step 399, best val 5.0893 |
| HF conversion parity (classic checkpoint) | max abs delta logits **0.0** at T = 7, 33, 128, 512 |
| HF wrapper, modern configs | logits match `fable_lm.FableLM`; greedy `generate()` matches the core cached path for RoPE |
| Chat smoke test | loads `models/fable-mini-final.pt`, streams a reply |
| Server smoke test | `/health` and `/v1/chat/completions` return valid JSON on the shipped model |
| Default-architecture param count | 3,285,504 (unchanged, asserted in tests) |
| Old cfg dict without new keys | constructs and loads (tested) |

## Honest limits

- The model is still a 3.3M-parameter miniature trained on ~0.5 MB of text;
  none of the new machinery changes what it can say.
- The modern switches are implementation-correct and tested, but no modern
  checkpoint has been trained or shipped — that is a data/compute decision, not
  a code one.
- HF export of untied-head checkpoints is intentionally rejected (the wrapper
  assumes tied embeddings); tied modern configs export normally.
- The HTTP server is a local/single-user demo, not a production serving stack:
  no auth, no batching across requests, no TLS.
