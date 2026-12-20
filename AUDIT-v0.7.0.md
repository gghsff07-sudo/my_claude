# Audit and v0.7.0 upgrade report

**Repo**: `gghsff07-sudo/my_claude` · **Audited commit**: `7080fd7` (v0.6.0)
**Upgrade commit**: recorded at push time · **Date**: 2026-12-21

## Baseline

The repository was already at v0.6.0: 212 tests, ruff clean, shipped checkpoint
unchanged, HF logits parity 0.0. The re-audit found no correctness regression in
the v0.6.0 code paths. The remaining practical gaps were:

1. **No batched generation.** Multi-sample evaluation and the server's `n > 1`
   path had to loop single prompts, paying prefill once per sample.
2. **No corpus quality report.** `--data-dir` could point at overlapping
   folders; duplicate documents silently upweighted text, and there was no way
   to see token counts before training.
3. **Tiny-vocab batch padding.** A batched implementation must not feed an
   out-of-vocab pad id into the embedding table when tests use vocab < 256.

## The v0.7.0 upgrade

- `fable_lm.generate.generate_batch()` — equal-length prompts are prefilled
  together, sampled row by row with independent repetition counts, and stopped
  independently on eos. Finished rows are padded after their eos. Greedy output
  is identical to single-sequence `generate()` (tested).
- `fable_lm.data.dedupe_documents()` — exact-text deduplication that keeps the
  first document name.
- `fable_lm.data.corpus_stats()` and `python -m fable_lm.data --stats` —
  document/dialogue counts, bytes, duplicate texts, longest document, and token
  counts when `--tokenizer` is given. `--json` and repeatable `--data-dir` are
  supported.
- Batch generation keeps its internal filler inside the embedding table, so
  vocabularies smaller than the pad id no longer index out of range.

## Verification

| Check | Result |
| --- | --- |
| `python -m pytest tests/` | **218 passed** (was 212) |
| `python -m ruff check .` | clean |
| Batched greedy vs single generation | identical tokens |
| Independent eos stopping | finished row padded, other row continues |
| Corpus CLI | `documents: 30`, `tokens: 119,758`, `duplicate_texts: 0` on this repo |
| Shipped checkpoint | unchanged (step 399, best val 5.0893) |

## Honest limits

- Batched sampling shares the global RNG stream: sampled rows are interleaved
  rather than identical to separate single calls. Greedy rows are exact.
- `generate_batch` requires equal-length prompts; left-padding with an attention
  mask is not implemented.
- The model, tokenizer, checkpoint and evaluation numbers are unchanged. No new
  checkpoint was trained.
