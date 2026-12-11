# DESIGN.md — Fable 5.2 (miniature) design

Mapping from the behaviors in `STUDY.md` to concrete implementation choices in this
repo. Everything here is built for: 2 CPUs, 4 GB RAM, PyTorch 2.15.0+cpu.

## 1. Architecture

**Decoder-only transformer, from scratch in PyTorch.**

| Component | Choice | Why |
| --- | --- | --- |
| Token type | Byte-level BPE, vocab ~2,048 (configurable) | Lossless on any text incl. the XML-ish tags in the corpus (A6) |
| Positional encoding | Learned absolute positions (default); RoPE opt-in | Learned is simplest robust at this scale; RoPE is available and exact through the KV cache |
| Layers | 4 blocks, `d_model` 256, 4 heads, `d_ff` 768, pre-LN | Exactly 3,285,504 params; fits RAM/CPU budget with headroom |
| Attention | Causal self-attention, eager by default; SDPA opt-in | Plain matmul is bit-identical to the shipped checkpoint; SDPA is faster and tested to float tolerance |
| KV heads | `n_heads` by default; grouped-query attention opt-in (`n_kv_heads`) | Compact KV cache for modern variants |
| Norm | LayerNorm pre-block + final LayerNorm (RMSNorm opt-in) | Standard pre-LN stability |
| Activation | GELU (SwiGLU opt-in) | Standard, cheap |
| Tied embeddings | Output head shares weight with input embedding (untied opt-in) | Saves ~524k params; standard for tiny models |
| Context length | 512 tokens by default, configurable (`--context-len`) | Corpus documents are chunked to this; longer is pure cost here |
| Attention window | Full causal within the context | 512² attention is cheap enough on CPU |
| Packed documents | Opt-in block-diagonal mask + per-document positions | Default windows can attend across document boundaries; packing removes that leak |

### Parameter budget

The shipped default is **4 layers, d_model 256, d_ff 768 (vocab 2048, ctx 512)** →
exactly **3,285,504 params** (`ModelConfig.param_count()`, verified against the
live model in `tests/test_model.py` and `tests/test_model_modern.py`).
`param_count()` stays exact for every combination of RMSNorm/SwiGLU/RoPE/untied
head/GQA, tested against real instantiation.

## 2. Trait → implementation map (from STUDY.md)

| Trait | Implementation choice |
| --- | --- |
| B1 concise warm answers | Dialogue corpus in Fable style: short assistant turns, first sentence answers |
| B2 chat format | Fixed turn markers: `User:` / `Assistant:` lines, `<|eos|>` special token ends a turn |
| B3 minimal formatting | Dialogue data written with plain paragraphs, no markdown in chat turns |
| B4 no filler | Corpus written avoiding "gently/honestly/genuinely" filler; eval samples checked |
| B5 system-prompt slot | Prompt = `<system>…</system>\n` + dialogue history; CLI `--system` flag |
| B6 status-then-answer | A few dialogues include a one-line status sentence before the answer |
| B7 "I don't know" | Dialogues containing honest short uncertainty lines |
| B8 refusal-with-alternative | Dialogues in the 5.1 refusal style: boundary sentence + alternative sentence, no bullets |
| B9 no groveling | Mistake-repair dialogue pair in corpus |
| B10 disclaimer format | One legal/financial dialogue with the one-line disclaimer format |
| B11 memory | NOT implemented (out of scope, A8) — EVAL states this |
| B12 evenhandedness | One dialogue showing case-then-counter-case format; no capability claim |
| B13 wellbeing | A small number of format-only dialogues; no safety claim (A9) |
| B14 reply-after-tools | Covered by B6 status-sentence pattern; no real tools exist |

## 3. Training data design

Corpus = concatenation of, in this order, separated by `<|doc|>` markers:

1. `doc/Claude-Fable-5.1.md` (the primary source; teaches the register and vocabulary
   of the behavioral spec)
2. `research/*.md`, `STUDY.md`, `DESIGN.md` (project register)
3. `data/dialogues/*.txt` — synthetic Fable-style dialogues (the Tier 1+2 formats)
4. Optional `--data-dir` directories of `*.txt`/`*.md` (v0.6.0), so users can add
   text without editing the repo.

Documents are split into context-length chunks for training; dialogues are kept
whole where possible (they are short). Split: 90% train / 10% val by default, split
at the document level, deterministic (seed 42); `--val-frac` and `--split-seed` are
configurable and must be repeated on `fable-eval` to measure the same split.

**Packing (v0.6.0).** The default stream windows can contain the end of one
document and the start of the next, and attention can read across that boundary.
`--pack-docs` builds packed windows with segment ids: `FableLM.forward(...,
segments=...)` builds a block-diagonal causal mask (same document AND causal) and
restarts positions at zero for every segment (learned positions and RoPE).
`PackedTokenWindowDataset` masks the target at every document boundary, so the
last token of document A is never trained to predict document B. The default stays
off so the shipped recipe and all old numbers reproduce; new training should use
`--pack-docs`.

## 4. Training pipeline

- Optimizer: AdamW (lr 3e-4 default, weight decay 0.1 on non-LN/non-bias params).
- LR schedule: linear warmup (100 steps) then `cosine` (default), `linear`,
  `constant`, or `wsd` (warmup-stable-decay) decay to 10% of peak.
- Gradient clipping: global norm 1.0.
- Batch: 8 sequences × 512 tokens; gradient accumulation (`--accum`), bf16
  autocast (`--amp`), and gradient checkpointing (`--grad-ckpt`) are optional.
- Label smoothing: `--label-smoothing` (default 0).
- Architecture: every field is a CLI flag; `--resume` rebuilds the checkpoint's
  architecture and context length and refuses a tokenizer/model vocab mismatch.
- Checkpointing: every 200 steps + final; `checkpoints/` is gitignored except the
  final small checkpoint if <10 MB (state_dict of 3.3M params fp32 ≈ 12 MB → ship
  fp16 ≈ 7.6 MB, or document location per step 7).
- Logging: step, loss, val loss, tokens/s, elapsed — CSV at `runs/<name>/log.csv`
  plus stdout; each run writes `runs/<name>/config.json` with every flag.
- Early stop: patience 5 evals on val loss (keep best checkpoint).

## 5. Inference / chat CLI

- Prompt assembly: system prompt (default: a one-line Fable-style persona line) +
  `User:`/`Assistant:` history + `Assistant:` cue.
- Sampling: temperature (default 0.8), top-p (default 0.9), top-k 50, min-p,
  typical-p, logit bias, repetition penalty 1.2; stop at `<|eos|>` or `User:`
  marker or max new tokens (default 128).
- REPL commands: `/temp X`, `/topp X`, `/topk N`, `/minp X`, `/typical X`,
  `/maxnew N`, `/seed N`, `/system TEXT`, `/stop [TEXT]`, `/save FILE`,
  `/load FILE`, `/reset`, `/quit`.
- Single-shot mode: `python -m fable_lm.chat --prompt "..." --typical-p 0.9`.
- Serving: `fable_lm/serve.py` exposes OpenAI-compatible chat/completions with
  optional bearer auth, CORS, body cap, timeout, per-request token cap, metrics,
  and streaming usage. It is a local single-user server, not a production stack.

## 6. Evaluation design (honest)

1. Final train/val loss + perplexity (e^loss) + token accuracy on held-out
   corpus windows.
2. Fixed set of 6 prompts (2 casual, 2 knowledge-ish, 1 decline-shaped, 1
   system-prompt test), generated at temperature 0.8 and 0.3, recorded verbatim
   in EVAL.md.
3. Distinct-1/2/3 diversity and v0.6.0 format metrics: empty replies,
   `User:` leaks, special-token leaks, aggregate format adherence.
4. Limits stated: no external benchmarks, no human eval, tiny corpus, style only.

## 7. Assumptions (full list with reasons in research/fable-5.2-delta-assumptions.md)

A1–A10 are incorporated by reference. The load-bearing ones for this design:
- A4: architecture family unknown for real 5.2 → standard decoder-only transformer.
- A5: context 512 (environment-driven), configurable.
- A6: byte-level BPE.
- A7: corpus restricted to repo text + synthetic dialogues (plus user dirs).
- A8/A9: no tools/memory/safety claims.

## 8. Repository layout

```
fable_lm/            # package
  __init__.py
  tokenizer.py       # byte-level BPE (+ batch/tokenize/vocab API)
  model.py           # transformer (GQA/SDPA/packed masks/grad ckpt)
  data.py            # corpus building, packed windows, extra dirs
  train.py           # training loop (schedules, packing, label smoothing)
  chat.py            # CLI chat (/save, /load, /typical)
  generate.py        # sampling logic (min_p, typical_p, logit_bias)
  serve.py           # hardened OpenAI-compatible local server
  eval.py            # loss/ppl/accuracy/diversity/format metrics
  bench.py, scale.py, attempt.py
hf_fable/            # self-contained HF remote-code wrapper
scripts/             # HF conversion, upload, Space, notebook, benchmarks
configs/small.py     # default ~3.3M config
tests/               # 212 tests
data/dialogues/      # synthetic Fable-style dialogues
checkpoints/         # gitignored *.pt (regenerable from models/)
runs/                # gitignored training logs
models/              # shipped fp16 checkpoint
hf_model/            # HF-format artifact (weights gitignored)
results/             # measured eval/scale/attempt results
research/            # source analysis and assumptions
```
