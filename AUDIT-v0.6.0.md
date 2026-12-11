# Audit and v0.6.0 upgrade report

**Repo**: `gghsff07-sudo/my_claude` · **Audited commit**: `c05894f` (v0.5.0)
**Method**: full read of `fable_lm/`, `hf_fable/`, `scripts/`, `tests/`, config and
docs; baseline test run; ruff; checkpoint restore; HF conversion parity; live
chat, server, training and resume smoke tests; evaluation with the new metrics.

## Baseline (before any change)

| Check | Result |
| --- | --- |
| Test suite (fresh artifacts present) | 147 passed |
| `ruff check .` | clean |
| Shipped checkpoint | loads, 3,285,504 params, step 399, best val loss 5.0893 |
| HF artifact | `hf_model/` loads, parity 0.0 |
| Live chat / server | works |

The v0.5.0 codebase was in good shape: leak-free document split, KV-cache
parity tests, tokenizer round-trip tests, `weights_only=True` on load paths, a
real CI workflow, honest evaluation docs, and a working OpenAI-compatible server.
The findings below are what remained.

## Findings

Twenty-one findings, all resolved in this release. Severity: **Medium** =
incorrect behavior in a common path, a correctness gap, or a security/robustness
hole; **Low** = polish, accuracy of docs, or missing ergonomics. There were no
High-severity findings.

| # | Severity | Area | Finding | Resolution |
| --- | --- | --- | --- | --- |
| A1 | Medium | `fable_lm/data.py`, `model.py`, `train.py` | Training windows were cut from a concatenated stream, so a window could contain the end of document A and the start of document B, and causal attention could read across that boundary (cross-document leakage). | `--pack-docs` builds windows with segment ids; `FableLM.forward(..., segments=...)` applies a block-diagonal causal mask and restarts positions per document; `PackedTokenWindowDataset` masks the target at every boundary. Tested against the standalone-document forward. |
| A2 | Medium | `fable_lm/train.py` | Context length was hardcoded to 512 and `--resume` used that value even when the checkpoint had a different context length. | `--context-len`; resume rebuilds the checkpoint config first and uses its context length; data/model/eval all share it. |
| A3 | Medium | `fable_lm/model.py`, `train.py` | No gradient checkpointing: activation memory scaled with depth and blocked larger models on small machines. | `--grad-ckpt` recomputes blocks in backward; output and gradient parity tested. |
| A4 | Medium | `fable_lm/serve.py` | Unsupported OpenAI fields (`tools`, `n != 1`, `logprobs`, `response_format`, ...) were silently ignored, so clients believed a feature worked when it did not. | They return 400 with a clear "unsupported parameter(s)" message. |
| A5 | Medium | `fable_lm/serve.py` | Request bodies were unbounded and the socket had no timeout: a single large/slow request could exhaust memory or hold a worker. | `--max-body-mb` (default 1 MB, 413 response) and `--timeout` (default 30 s). |
| A6 | Medium | `fable_lm/serve.py` | No authentication and no CORS: the local API was open to anything that could reach the port, and browser clients could not call it. | Optional bearer auth (`--api-key` / `$FABLE_API_KEY`, `/health` stays open) and `--cors` with OPTIONS preflight. |
| A7 | Medium | `fable_lm/chat.py` | `load_model` never compared tokenizer vocab to model vocab; a wrong tokenizer would produce invalid ids only at generation time. | Explicit vocab check with a clear `SystemExit` before loading weights. |
| A8 | Medium | `hf_fable/`, `scripts/convert_to_hf.py` | The HF wrapper implemented only tied embeddings; an untied-head checkpoint was rejected at export instead of being representable. | `tie_word_embeddings` in `FableConfig`, separate head in the wrapper, real `head.weight` kept in safetensors; parity test for untied export. |
| A9 | Medium | `fable_lm/model.py`, `hf_fable/` | No grouped-query attention, so the KV cache and K/V projections could not be shrunk for modern variants. | `n_kv_heads` in `ModelConfig`, GQA in the core attention with compact KV cache and repeat-interleave; `num_key_value_heads` in the HF wrapper; parity tests. |
| A10 | Low | `fable_lm/train.py` | Model size (layers/d_model/heads/d_ff/dropout/RoPE theta) was only changeable by editing code or a scale preset. | Full architecture flags plus `--kv-heads` and `--attn-impl` on `fable-train`. |
| A11 | Low | `fable_lm/train.py` | Only warmup+cosine was available; no linear, constant, or warmup-stable-decay schedule. | `--schedule {cosine,linear,constant,wsd}` and `--wsd-stable-frac`, with schedule-shape tests. |
| A12 | Low | `fable_lm/train.py` | No label smoothing, a standard small-data regularizer. | `--label-smoothing` wired into the loss; tested for a finite, different loss. |
| A13 | Low | `fable_lm/chat.py` | `/stop` with no argument was an error even though the help text said it clears the stop string. | `/stop` now clears; a value still sets it. |
| A14 | Low | `fable_lm/chat.py` | `/save` dropped the system prompt and there was no way to restore a conversation. | `/save` writes the system line; `/load FILE` restores it; old v0.5 files still load. |
| A15 | Low | `fable_lm/eval.py` | Evaluation had diversity but no format metrics and no token accuracy, so "does the reply stay in format?" was eyeballed. | Empty/leak/special-token counters, aggregate adherence/leak/empty rates, token accuracy; CLI flags for data split and output. |
| A16 | Low | `fable_lm/tokenizer.py` | No batch/tokenize/vocab API and every repeated word re-scanned its merges. | `encode_batch`, `tokenize`, `get_vocab`, `__len__`, a word→ids cache, versioned save, clear decode errors. |
| A17 | Low | `fable_lm/model.py` | `num_params(non_embedding=True)` subtracted only the position table even for an untied head, misreporting non-embedding size. | Excludes token, position and (when untied) output tables; tested tied and untied. |
| A18 | Low | `scripts/convert_to_hf.py` | `verify_parity` sampled T=512 even for a tiny-context checkpoint, so parity could not run on small configs. | Sample lengths are clamped to the model context. |
| A19 | Low | `fable_lm/bench.py` | The benchmark parsed `sys.argv` directly: no `--help`, no thread/trial control, no JSON output. | argparse with `[checkpoint]`, `--threads`, `--trials`, `--json`. |
| A20 | Low | `README.md` | Test count was stale (147 vs the real 212). | Updated, along with the v0.6.0 feature inventory. |
| A21 | Gap | Product | There was no way to add a corpus without editing repo code, and a typo in a data path failed silently. | `--data-dir DIR` (repeatable) on train and eval; a missing directory raises `FileNotFoundError`. |

Not changed, deliberately:

- **The shipped 3.3M checkpoint is untouched.** Every switch defaults to the
  v0.4.x architecture; old cfg dicts load unchanged and the default parameter
  count is still 3,285,504. No modern checkpoint has been trained or shipped —
  that is a data/compute decision, not a code one.
- **The default training recipe keeps sequential windows.** `--pack-docs` is
  opt-in so the v0.3.0 recipe and all published numbers remain reproducible; the
  README recommends packing for new training.
- **The HTTP server is still a local/single-user demo.** Auth, CORS, body caps,
  timeouts, metrics and usage streaming are now available, but there is no
  cross-request batching, TLS, or persistent session store.
- **CI still runs Python 3.12 only.** A version matrix would be nice but cannot
  be validated from this sandbox, so it was left alone rather than added blind.

## The v0.6.0 upgrade

### 1. Architecture and attention

- **Grouped-query attention** (`n_kv_heads`): each KV head is shared by
  `n_heads / n_kv` query heads; the KV cache stores only `n_kv` heads.
  `param_count()` is exact and tested for `n_kv` ∈ {1, 2, 4}.
- **SDPA** (`attn_impl="sdpa"`): `torch.scaled_dot_product_attention` with an
  explicit additive mask; logits match eager to 1e-5 and cached decoding matches
  the uncached path. Default remains `eager`.
- **Packed documents**: `segments` → block-diagonal causal mask + per-document
  positions; RoPE handles a (B, T) position tensor; a boundary token's loss is
  masked. A packed document produces the same logits as the same document
  presented alone (learned and RoPE).
- **Label smoothing** and **gradient checkpointing** on the training path.

### 2. Training controls

`--schedule cosine|linear|constant|wsd`, `--label-smoothing`, `--grad-ckpt`,
`--pack-docs`, `--data-dir`, `--val-frac`, `--split-seed`, `--context-len`, and
the full architecture flags. Resume rebuilds the checkpoint architecture and
context length and refuses a tokenizer/model vocab mismatch.

### 3. Sampling and chat

`typical_p` (locally typical sampling), `logit_bias`, `seed` per request in the
server; `--typical-p` and `/typical` in chat. `/stop` now clears with no
argument; `/load` restores a saved conversation (including the system prompt).

### 4. Hardened server

Bearer auth, CORS + preflight, 1 MB body cap (413), socket timeout, per-request
`--max-tokens`, `GET /v1/models/{id}`, `/metrics` counters, and
`stream_options.include_usage`. Unsupported OpenAI fields return 400.

### 5. Evaluation and export

Format-adherence metrics (empty, `User:` leak, special-token leak, aggregate
rates) and token accuracy joined loss/ppl. The HF wrapper now supports untied
heads and GQA; `convert_to_hf.py` exports them with parity, instead of
rejecting.

## Verification after the upgrade

| Check | Result |
| --- | --- |
| `python -m pytest tests/` | **212 passed** (was 147) |
| `python -m ruff check .` | clean |
| Shipped checkpoint restore | `checkpoints/best.pt`, step 399, best val 5.0893 |
| Default param count | 3,285,504 (unchanged, asserted in tests) |
| HF conversion parity (classic checkpoint) | max abs delta logits **0.0** at T = 7, 33, 128, 512 |
| HF wrapper, modern configs | RMSNorm/SwiGLU/RoPE, untied head and GQA logits match `fable_lm.FableLM` |
| Packed-document parity | document B in a packed window equals the standalone forward (learned + RoPE) |
| GQA cache | compact `n_kv` heads, cached logits match uncached |
| SDPA | logits match eager to 1e-5; cached matches uncached; backward finite |
| Eval, shipped model | train loss 4.3757 (ppl 79.50, token acc 0.231); val loss 5.0893 (ppl 162.28, token acc 0.171); format adherence 1.00, leak rate 0.00, empty 0.00 |
| End-to-end train smoke | 2 steps with packing + grad-ckpt + wsd + label smoothing + GQA + SDPA + extra data dir; validates and saves |
| Resume smoke | resumed at step 400 with ctx 512; one optimizer step trains |
| Server tests | 19 pass: auth, 413, model retrieve, unsupported 400, SSE usage, CORS, metrics, max-token cap, seed reproducibility |

## Honest limits

- The model is still a 3.3M-parameter miniature trained on ~0.5 MB of text;
  none of the new machinery changes what it can say. Samples remain word soup,
  even though every reply stays in the expected format.
- The modern architecture paths (GQA, SDPA, packing, schedules) are
  implementation-correct and tested, but no modern checkpoint has been trained
  or shipped — that needs a larger corpus and a real training budget.
- The server is a local demo, not a production serving stack: no TLS, no
  cross-request batching, no persistence, single generation at a time.
- The default training recipe is intentionally unchanged, including its
  cross-document attention; use `--pack-docs` for new training.
