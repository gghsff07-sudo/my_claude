# PROGRESS — running checklist

Steps are marked done when **committed and pushed**.

## Push blocker (RESOLVED)

The initially provided PAT had Contents: read-only (pushes returned 403). The
token's permissions were later updated on GitHub's side; pushes now work.

## Checklist

- [x] Step 0: repo setup — remote added, remote `main` merged (unrelated histories), torch 2.15.0+cpu installed
- [x] Step 1: `research/` — 5.1 document analysis, 5.2 delta assumptions, miniature system card
- [x] Step 2: `STUDY.md` — behaviors/traits to imitate
- [x] Step 3: `DESIGN.md` — architecture, context length, assumptions
- [x] Step 4: byte-level BPE tokenizer + 7 tests
- [x] Step 5: transformer + 7 tests (3,285,504 params exact)
- [x] Step 6: training pipeline + 11 dialogue files + smoke tests (24 tests total)
- [x] Step 7: run1 (600 steps, val 5.0214/ppl 151.6) + run2 (dialogue-upweighted, val 4.1600/ppl 64.07); fp16 checkpoint shipped in `models/`
- [x] Step 8: chat CLI (temperature, top-p, system prompt, REPL commands) + tests
- [x] Step 9: `EVAL.md` — honest evals with limits, verbatim samples, scorecard
- [x] Step 10: `README.md` + deliverables in `download/`

**All steps complete.**

## v0.2.0 (2026-11-25) — audit-driven upgrade

- [x] Full-code audit: 10 findings (train/val leak, checkpoint portability, gradio
      history bug, dead --model flag, REPL crashes, rep-penalty semantics, resume
      dropping optimizer state, CSV header, torch.load hardening, no KV cache)
- [x] KV-cached generation (3.6-4.2x faster), streaming REPL, distinct-n eval,
      packaging (pyproject, entry points), LICENSE, CI, Makefile, CHANGELOG
- [x] 53 -> 76 tests, ruff clean; HF parity 0.0 and eval numbers preserved

## v0.3.0 (2026-11-25) — data upgrade + retrain

- [x] 12 new dialogue files (12-23): multi-turn context, clarifications,
      corrections, comparisons, step-by-step, definitions, summaries,
      brainstorming, smalltalk, closings, boundaries, hedging (~doubles dialogue corpus)
- [x] Code: top_k exposed in CLI + reply(), /topk + /maxnew commands,
      eval --checkpoint, train --fresh-tokenizer, fable-bench entry point,
      prompt-crop hardening for max_new >= context_len
- [x] Retrain run3: fresh tokenizer + leak-free dialogue upweighting
- [x] Artifacts regenerated: fp16 model, HF folder, eval results, logs

## v0.4.0 (2026-11-25) — 30B scale-up automation

- [x] 30B preset: 49L x d7168 x h56 x ff28672 = 30,233,097,216 params exactly
      (arithmetic-verified; cross-checked against instantiation on small rungs)
- [x] fable_lm/scale.py + fable-scale: ladder automation, RAM gating, batch
      auto-fit, OOM-tolerant stop, dry-run planning, results/scale_ladder.*
- [x] 12 new tests (91 total); shipped 3.3M model and artifacts unchanged
- [x] Measured on this box: trains 3.3M (4548 tok/s) / 15M (1270) / 59M
      (430, batch auto-fit) rungs, blocks at 344M (~5.95 GB peak vs 1.57 GB
      budget); 30B needs ~492 GB peak + cluster GPUs; first 59M attempt was
      OOM-killed (SIGKILL) at the 75% budget — gate now 50%, incremental writes

## v0.4.1 (2026-11-25) — "train it to 30B": attempt + squeeze

- [x] fable_lm/attempt.py + fable-attempt: real 30B construction attempt in
      a child process (SIGKILL is uncatchable, so the parent records the
      death) — killed constructing layer 2/49; layer 1 = 635M params took
      RSS to 2.6 GB; trace in results/attempt_30b.json
- [x] Squeeze rungs 99m/154m + calibrated activation term (12 -> 30,
      back-fit to the v0.4.0 OOM/RSS data); --batch now actually pins the
      batch (was declared but dead); --only RUNG + --save-ckpt added
- [x] Squeeze ladder (safety 0.85): trains up to 99m @batch2 (249 tok/s,
      3.09 GB RSS), 154m blocked (3.21 GB vs 2.77 budget); 150-step ceiling
      train at batch 2 was OOM-killed (marginal), re-run at batch 1
- [x] 10 new tests (101 total); shipped model unchanged


## v0.5.0 (2026-12-11) — audit-driven modernization

- [x] Full audit: 14 findings (dropout no-op, missing config
      validation, hardcoded threads/device, batch-mean val loss, scale optimizer
      mismatch, /save absolute paths, REPL range checks, weights_only hardening,
      attempt timeout, stale docs, dev deps, HF export of new options) — AUDIT.md
- [x] Model: opt-in RMSNorm / SwiGLU / RoPE / untied head / working dropout;
      param_count exact for every combination; defaults bit-identical to v0.4.1
- [x] Training: --accum, --amp, --threads, --device, --min-lr-ratio, architecture
      flags, per-run config.json, resume rebuilds the checkpoint architecture
- [x] Sampling: min_p + stop strings in generate/reply/CLI
- [x] fable_lm/serve.py + fable-serve: OpenAI-compatible HTTP server with SSE
- [x] HF wrapper: same modern switches, parity-tested; untied export guarded
- [x] 46 new tests (147 total), ruff clean; shipped checkpoint + HF parity 0.0

## v0.6.0 (2026-12-12) — training quality, inference switches, hardened server

- [x] Full audit: 21 findings (cross-document attention leak, hardcoded context,
      no grad checkpointing, silent unsupported server params, unbounded bodies,
      no auth/CORS, tokenizer/model vocab mismatch, untied/GQA export gap, stale
      stop/save/eval/tokenizer APIs) — AUDIT-v0.6.0.md
- [x] Model: GQA (n_kv_heads), optional SDPA, document-aware packed masks and
      positions, label smoothing, gradient checkpointing; defaults bit-identical
- [x] Training: full architecture CLI, --context-len, --data-dir, --pack-docs,
      four LR schedules, --label-smoothing, --grad-ckpt, vocab-mismatch guard
- [x] Sampling/chat: typical_p, logit_bias, seed, /typical, /load, /stop fix
- [x] Server: bearer auth, CORS, body cap (413), timeout, max-token cap,
      /v1/models/{id}, /metrics, stream usage, unsupported params -> 400
- [x] Eval: token accuracy + format adherence/leak metrics; re-measured the
      shipped model (val 5.0893, acc 0.171, adherence 1.00)
- [x] HF: untied head + GQA export support, artifact rebuilt, parity 0.0
- [x] 65 new tests (212 total), ruff clean; shipped checkpoint unchanged

## v0.7.0 (2026-12-21) — batched generation + corpus inspection

- [x] Re-audit of v0.6.0: no correctness regression; gaps were batched
      generation and corpus quality visibility — AUDIT-v0.7.0.md
- [x] generate_batch(): equal-length prompts, independent eos, exact greedy
      parity with generate(), pad filler kept inside tiny vocabularies
- [x] dedupe_documents() + corpus_stats() + `python -m fable_lm.data --stats`
- [x] 6 new tests (218 total), ruff clean; checkpoint and eval unchanged
