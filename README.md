# Fable 5.2 (miniature)

A small language model and chat interface built from scratch to follow the
observable design and behavior of "Claude Fable 5.2", scaled down to run on
2 CPUs and 4 GB RAM. **It does not match the real model's capability — it is a
faithful, well-documented miniature.** See `research/system-card.md` for the
model's honest capability summary.

**v0.7.0** adds batched generation (`generate_batch`) and a corpus inspection CLI, on top of v0.6.0's grouped-query attention (GQA), optional `sdpa` attention,
document-aware packed training (no cross-document attention), four LR
schedules, label smoothing, gradient checkpointing, the full architecture on
the `fable-train` command line, typical-p and logit-bias sampling, a hardened
OpenAI-compatible server (bearer auth, CORS, body cap, metrics, usage
streaming), format-adherence eval metrics, and untied-head/GQA support in the
Hugging Face export. Every default is unchanged, so the shipped 3.3M
checkpoint still loads and behaves identically (218 tests).

## What's here

| Piece | Where |
| --- | --- |
| Research notes (Fable 5.1 doc analysis, 5.2 assumptions, system card) | `research/` |
| Behavior study (what to imitate, ranked by fidelity) | `STUDY.md` |
| Design (architecture, trait→implementation map, assumptions) | `DESIGN.md` |
| Byte-level BPE tokenizer (from scratch, batch/tokenize/vocab API) | `fable_lm/tokenizer.py` |
| Decoder-only transformer (RMSNorm/SwiGLU/RoPE/GQA/SDPA/untied head optional) | `fable_lm/model.py` |
| Corpus builder, extra data dirs, document-aware packed windows | `fable_lm/data.py` |
| Training loop (4 schedules, grad accumulation, bf16, grad checkpointing, packing, label smoothing) | `fable_lm/train.py` |
| Batched generation + corpus inspection (`generate_batch`, `python -m fable_lm.data --stats`) | `fable_lm/generate.py`, `fable_lm/data.py` |
| Chat CLI (temperature, top-p, top-k, min-p, typical-p, stop strings, `/save`/`/load`) | `fable_lm/chat.py` |
| OpenAI-compatible local server (auth, CORS, SSE usage, metrics) | `fable_lm/serve.py` |
| Evaluation (loss, ppl, token accuracy, diversity, format adherence) | `fable_lm/eval.py` → `EVAL.md` |
| Synthetic Fable-style dialogues (training data) | `data/dialogues/` |
| Shipped checkpoint (fp16, ~7.6 MB) | `models/fable-mini-final.pt` |
| Tests (218: tokenizer, model, GQA/SDPA, packing, data, training, generation, chat, server, HF compat, scale ladder) | `tests/` |
| HF wrapper (config, modeling — self-contained remote code) | `hf_fable/` |
| HF conversion scripts (weights, tokenizer, upload, Space) | `scripts/` |
| HF-format model folder (Hub artifact) | `hf_model/` (weights gitignored) |
| HF audit + per-step results log | `HF_NOTES.md` |
| Gradio demo (Hub id or local path, streaming) | `app.py` + `space/README.md` |
| Colab notebook (load via transformers) | `notebooks/fable_mini_colab.ipynb` |
| Packaging (entry points, extras), license, CI, changelog | `pyproject.toml`, `LICENSE`, `.github/`, `CHANGELOG.md`, `Makefile` |
| Audit reports (findings + verification) | `AUDIT.md` (v0.5.0), `AUDIT-v0.6.0.md` |

## Setup

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[hf,dev]"   # or: make setup
python -m pytest tests/ -q             # 218 tests
```

Installing is optional (everything also runs as `python -m fable_lm.*` from the
repo root) but gives the `fable-train` / `fable-chat` / `fable-eval` /
`fable-bench` / `fable-scale` / `fable-attempt` / `fable-serve` commands.
Dev tooling alone: `python -m pip install -r requirements-dev.txt`.

Python 3.12, PyTorch 2.15.0+cpu. The HF side additionally needs
`transformers==5.23.0`, `safetensors`, `tokenizers` (see `requirements.txt`).

## Usage

```bash
# train from scratch (tokenizer is trained automatically and cached)
python -m fable_lm.train --steps 600 --run-name run1

# train with the chat data upweighted — the v0.3.0 shipped recipe (run3),
# leak-free: extra dialogue copies come from the train split only
python -m fable_lm.train --steps 800 --run-name run3 --dialogue-mult 6 --data-mult 2 --fresh-tokenizer

# train a modern variant, packed documents, and memory-saving checkpointing
python -m fable_lm.train --steps 600 --run-name modern1 \
    --norm-type rmsnorm --ffn-type swiglu --pos-type rope \
    --kv-heads 2 --attn-impl sdpa --pack-docs --grad-ckpt \
    --schedule wsd --label-smoothing 0.05 --accum 4 --amp

# the full architecture is on the CLI (all optional)
python -m fable_lm.train --n-layers 6 --d-model 384 --n-heads 6 --d-ff 1536 \
    --context-len 512 --dropout 0.05 --rope-theta 500000

# add your own corpus without editing the repo (repeatable)
python -m fable_lm.train --data-dir ~/notes --data-dir ~/drafts

# chat (streaming REPL: /temp, /topp, /topk, /minp, /typical, /maxnew,
# /seed, /system, /stop, /save, /load, /reset, /help, /quit)
python -m fable_lm.chat

# single shot
python -m fable_lm.chat --prompt "hello" --temperature 0.3 --top-k 40 --typical-p 0.9

# OpenAI-compatible local server (stdlib only)
python -m fable_lm.serve --port 8000
python -m fable_lm.serve --cors --api-key secret --max-tokens 256
curl -s localhost:8000/v1/models
curl -s -X POST localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'Authorization: Bearer secret' \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":32}'

# evaluate any checkpoint
python -m fable_lm.eval --checkpoint models/fable-mini-final.pt

# generation-speed benchmark
python -m fable_lm.bench --json

# corpus quality report (documents, duplicates, tokens)
python -m fable_lm.data --stats --tokenizer data/tokenizer.json

# 30B scale-up automation: plan the whole ladder, train every rung that fits
python -m fable_lm.scale --target 30b            # trains until the hardware ceiling
python -m fable_lm.scale --target 30b --dry-run  # plan only — safe for 30B itself
python -m fable_lm.scale --target 30b --safety 0.85        # squeeze: biggest trainable rungs
python -m fable_lm.scale --target 30b --only 99m --steps 120 --save-ckpt

# the 30B construction attempt, for the record (dies at layer 2/49 here)
python -m fable_lm.attempt        # results/attempt_30b.json
```

The chat CLI loads `checkpoints/best.pt` by default; `--checkpoint` takes any
other path (e.g. `models/fable-mini-final.pt`, the shipped fp16 copy).
Generation is KV-cached (one single-token forward per token, 3-5× faster than
re-running the context each step) and tokens stream to the terminal as they
are sampled (`--no-stream` restores the batch print).

### Document-aware packing (v0.6.0)

Default training windows are cut from a concatenated stream, so a window can
contain the end of document A and the start of document B, and attention can
read across that boundary. `--pack-docs` switches to packed windows that carry
segment ids: attention becomes block-diagonal, positions restart at zero for
every document, and the loss at every document boundary is masked. It is
opt-in so the shipped recipe and all old numbers stay reproducible; for new
training it is the recommended setting.

### Serving hardening (v0.6.0)

The server is a local, single-user demo, but it is no longer naive: bearer
auth (`--api-key` / `$FABLE_API_KEY`, health stays open), CORS (`--cors`), a
request-body cap (`--max-body-mb`, default 1 MB), a socket timeout, a
per-request generation cap (`--max-tokens`), `/metrics` counters, model
retrieval (`/v1/models/{id}`), and streaming usage
(`stream_options: {"include_usage": true}`). Unsupported OpenAI parameters
(`tools`, `n != 1`, `logprobs`, `response_format`, ...) return 400 instead of
being silently ignored.

## Scaling to 30B (and the honest hardware math)

`fable_lm/scale.py` automates parameter scale-up toward any target, 30B
included: a rung ladder (3.3M → 15M → 59M → 99M → 154M → 344M → 1.2B → 4.1B →
30B, densified near the memory ceiling) where each rung's parameter count
comes from `ModelConfig.param_count()` and is cross-checked against real
instantiation when the rung trains, peak-RAM is estimated before anything is
allocated (the activation term is calibrated against the OOM-kill and RSS
measurements of the v0.4.0 runs), the batch auto-fits (8→4→2→1), and rungs
that cannot fit are marked BLOCKED with their exact requirement. The
**30B preset is real and verified: 49 layers × d_model 7168 × 56 heads ×
d_ff 28672 = 30,233,097,216 parameters exactly.**

What no software can change: a 30B model needs ~483 GB of RAM just for fp32
AdamW training state (16 bytes/parameter) plus activations, and cluster-scale
compute. `fable_lm/attempt.py` records the direct construction attempt on
this machine: the child process is SIGKILLed by the OOM killer during layer
2 of 49 — layer 1 alone (635M params) resident pushed RSS to 2.6 GB
(`results/attempt_30b.json` holds the full trace). The squeeze ladder
(`--safety 0.85`) trains every rung that physically fits;
`results/scale_ladder.json` holds the measured stops. The 30B rung is
plannable (`--dry-run`, never instantiated) but not trainable here. The
shipped model in `models/` is unchanged by all of this; the ladder is a
capability, not a new artifact.

## Hugging Face

The model is on the Hub and loadable like any HF model (verified: Hub weights
are bit-identical to the original checkpoint, max |Δlogits| = 0.0):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("dev-sandakelum/fable-mini", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("dev-sandakelum/fable-mini", trust_remote_code=True)

messages = [{"role": "system", "content": "You are a concise, warm assistant."},
            {"role": "user", "content": "Hi!"}]
enc = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                              return_dict=True, return_tensors="pt")
out = model.generate(enc.input_ids, max_new_tokens=64, do_sample=True,
                     temperature=0.8, top_p=0.9, repetition_penalty=1.2,
                     pad_token_id=256, eos_token_id=257)
print(tok.decode(out[0][enc.input_ids.shape[1]:]))
```

- **Repo**: https://huggingface.co/dev-sandakelum/fable-mini
  (model card with YAML metadata, honest eval, usage snippet).
- **Files**: `config.json` + `auto_map` (remote code `configuration_fable.py` /
  `modeling_fable.py`, also usable locally without remote code via `import hf_fable`),
  `model.safetensors` (fp32; tied `head.weight` dropped and re-tied on load),
  `generation_config.json`, `tokenizer.json` / `tokenizer_config.json` /
  `special_tokens_map.json` / `chat_template.jinja`.
- **Parity**: logits of the HF wrapper vs `fable_lm.FableLM` are bit-identical
  on the same weights (max |Δ| = 0.0, fp32, T ∈ {7, 33, 128, 512}); tokenizer
  ids identical on 40/40 corpus + edge-case texts; chat template renders
  exactly `fable_lm`'s prompt format (`<system>…</system>` + `User:`/`Assistant:` turns).
- **v0.6.0**: the wrapper also supports untied heads (`tie_word_embeddings: false`)
  and grouped-query attention (`num_key_value_heads`); parity tests cover both,
  and `scripts/convert_to_hf.py` exports them instead of rejecting.
- **`generate()`** supports `temperature`, `top_p`, `top_k`, `max_new_tokens`,
  `repetition_penalty` with a `DynamicCache` KV cache; greedy `generate()` equals
  manual cached argmax stepping (tested).

### Converting weights

```bash
# .pt checkpoint -> hf_model/ (config.json, model.safetensors, generation_config.json)
python scripts/convert_to_hf.py                          # fp32, parity-checked
python scripts/convert_to_hf.py --checkpoint models/fable-mini-final.pt --fp16

# repo tokenizer -> HF fast tokenizer files (+ corpus-wide parity verification)
python scripts/convert_tokenizer_to_hf.py
```

### Uploading to the Hub

```bash
export HF_TOKEN=hf_...           # or put it in .env (gitignored; see .env.example)
python scripts/push_to_hub.py --repo-id dev-sandakelum/fable-mini --dry-run
python scripts/push_to_hub.py --repo-id dev-sandakelum/fable-mini [--private]
```

The script checks the token, verifies the repo owner matches the token identity,
and only uploads the allowlisted artifact files. This exact flow was used for the
live upload (commit `feb6b86f`).

### Deploying the Space

```bash
python app.py                   # local: loads Hub repo id (or --model hf_model)
python scripts/deploy_space.py --repo-id dev-sandakelum/fable-mini-demo
```

`app.py` is a Gradio Blocks chat (streaming via `TextIteratorStreamer`,
sampling sliders, system-prompt box) that loads through plain transformers.
`space/README.md` carries the Space metadata (`sdk: gradio`, `app_file: app.py`,
pinned `requirements.txt`).

**Known limitation (documented honestly)**: creating a Gradio Space on the free
tier currently returns HTTP 402 — HF requires a PRO subscription for
Gradio/Docker Spaces on free cpu-basic. The Space is fully packaged and the
deploy script works (verified dry-run); hosting it needs a PRO subscription or
a static Space. The demo itself runs locally: `python app.py`.

A Colab notebook that loads the model through transformers is at
`notebooks/fable_mini_colab.ipynb` (also in `download/`).

## Architecture summary

Decoder-only transformer, pre-LN, causal self-attention, learned absolute
positions, GELU feed-forward, tied input/output embeddings.

Shipped config: vocab 2048 (byte-level BPE, 1789 merges), context 512,
4 layers, d_model 256, 4 heads, d_ff 768 — **3,285,504 parameters**.

`ModelConfig` also accepts opt-in modern switches — `norm_type="rmsnorm"`,
`ffn_type="swiglu"`, `pos_type="rope"`, `tie_embeddings=False`, `dropout>0`,
`n_kv_heads` (grouped-query attention) and `attn_impl="sdpa"` — and
`param_count()` stays exact for every combination (tested against real
instantiation). The defaults reproduce the shipped architecture exactly, so old
checkpoints load unchanged; `fable_lm.train` exposes them as `--norm-type`,
`--ffn-type`, `--pos-type`, `--no-tie-embeddings`, `--kv-heads`, `--attn-impl`
and the size flags (`--n-layers`, `--d-model`, `--n-heads`, `--d-ff`,
`--context-len`).

Trained with AdamW (lr 3e-4, wd 0.1 on matrices), 100-step linear warmup,
cosine decay to 10% (or `linear`, `constant`, `wsd` via `--schedule`), gradient-norm
clip 1.0, batch 8×512 tokens, gradient accumulation and optional bf16/gradient
checkpointing.

Generation uses a from-scratch KV cache (`FableKVCache`): prefill the prompt,
then one single-token forward per sampled token — greedy cached output is
verified identical to the uncached path, and CPU generation is 3-5× faster
(~350-530 tok/s on 2 threads vs ~80-110 before; see `scripts/bench_generation.py`).

## Known limitations

- **Tiny corpus, memorization**: trained on ~0.5 MB of repo text; run3's
  train/val gap (4.38 vs 5.09) is narrower than run2's (3.62 vs 4.16) — more
  data and the leak-free split mean less memorization, but the model still
  mostly fits register, not language. Samples remain in-corpus word soup.
- **No real capabilities**: no reliable QA, reasoning, tool use, or memory.
  The Fable behaviors in `STUDY.md` are imitated as *format* only; `EVAL.md`
  shows what that actually looks like.
- **Safety**: the miniature has **no** reliable safety behavior. Dialogue data
  contains refusal *styles*, but a 3.3M model cannot be trusted to refuse
  anything. Do not use it for anything real.
- **Context**: 512 tokens; longer conversations are cropped from the left.
- **Speed**: ~4.2k tokens/s training throughput on 2 CPUs; generation
  ~330-455 tok/s (KV-cached; see `scripts/bench_generation.py`).
- **Packing is opt-in**: the default training recipe is byte-identical to
  v0.3.0, including its cross-document attention; use `--pack-docs` for new
  training.

## Next steps

- Train and ship a modern checkpoint (RMSNorm/SwiGLU/RoPE/GQA) with
  `--pack-docs` once a larger corpus exists; the code path is tested end to end
  but no such checkpoint has been shipped yet.
- More (and more diverse) dialogue data — the v0.3.0 doubling moved the
  honest val number from 4.16 (leaked) to 5.09 (clean) without breaking the
  register, so data remains the highest-leverage lever.
- A second model trained *without* the system-prompt document, to separate
  "XML-soup register" from "chat register".
- Batched server inference (today one generation runs at a time behind a lock).

## Provenance and honesty

The only primary source about Fable is `doc/Claude-Fable-5.1.md` (a system-prompt
style document for "Claude Fable 5.1"). **No Fable 5.2 research notes, system
card, or benchmarks were available** — every 5.2-specific choice is a labeled
ASSUMPTION in `research/fable-5.2-delta-assumptions.md` and `DESIGN.md` §7.
All evaluation numbers in `EVAL.md` are measured on this machine, on this corpus.
