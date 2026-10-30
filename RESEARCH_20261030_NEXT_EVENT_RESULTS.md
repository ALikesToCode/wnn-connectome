# Frozen-state next-event probe — results

## Decision

**The preregistered probe completed and failed its promotion gate.** Neither
endpoint qualifies. Do not start downstream model training or an upload from
this recipe. This is a negative result for the fixed feature dictionary and
learner, not a causal ceiling, a proof of irreducible noise, or a transfer estimate.

Protocol: `RESEARCH_20261030_NEXT_EVENT.md`, committed as `1a2bbab` before fitting.
Implementation/evaluation head: `72b05cd`. The run began October 30 and finished
October 31, 2026, local time. Runtime: 572.91 seconds on the RTX 5090, with two
CPU threads and a 15% per-process GPU-memory cap.

## Completed measurement

- Frozen two-layer `gru128_ens6_e6/last.pt`; no backbone or teacher updates.
- 258 state/prediction columns and the existing 365 raw causal feature columns.
- 822 chain-purged valid-A fitting sequences, 779 known chains. Of 210,432
  uniformly sampled fitting rows, 209,870 had observed next-event targets and
  562 were right-censored. Axis fitting, normalization and hyperparameter
  selection were repeated inside three whole-chain inner folds.
- All four arms selected weight decay .01 using only A. The full fit was saved
  before evaluation. No evaluation-dependent refit or retry was performed.
- B: 937 sequences, 902 chains, 18,581,834 observed post-warmup rows;
  65,403 additional post-warmup rows were right-censored. The primary quiet
  class-3 population contains 4,585,786 observed rows in 339 chains.
- Train holdout: 200 sequences, 198 chains, 3,963,391 observed post-warmup rows;
  16,809 were right-censored. Primary population: 1,321,413 rows in 83 chains.
  The 200 reserved confirmation sequences and their chains were excluded.
- No 16-row horizon cutoff. Exact-zero projected jumps: zero in both evaluation
  cohorts. Class labels and future-event distances were evaluation strata only.

## Primary result

Losses are unweighted direction log loss and fitting-standardized **signed**
projected-jump MSE. Direction refers to the fitted statistical jump axis, not
an asserted physical price direction. Lower losses are better.

| Arm | B direction | B size | Holdout direction | Holdout size |
|---|---:|---:|---:|---:|
| S | 0.21857246 | 0.23502116 | 0.24727260 | 0.27092951 |
| F | 0.21890645 | 0.23068785 | 0.24602989 | 0.26252341 |
| S+F | 0.22414693 | 0.23602250 | 0.25964440 | 0.26451142 |
| S+permuted-F | 0.22483353 | 0.24448591 | 0.25499741 | 0.28397396 |

Paired gain = S loss minus S+F loss; positive is improvement. Intervals are
the preregistered [.0125,.9875] whole-chain bootstrap quantiles, using 10,000
shared paired draws. Their lower bounds control the two endpoints and two
cohorts by the stated Bonferroni rule.

| Endpoint | B gain [interval] | Holdout gain [interval] |
|---|---|---|
| Direction | -0.00557447 [-0.00763253, -0.00350498] | -0.01237180 [-0.02080161, -0.00388582] |
| Signed size | -0.00100134 [-0.00290512, +0.00081058] | +0.00641809 [-0.00202157, +0.01596348] |

Direction worsens in both primary cohorts, with intervals entirely below zero.
Size fails the B point-gain condition and neither cohort has a positive lower
bound. The size placebo comparison is positive in both cohorts, but cannot
rescue the failed comparison with S. Direction also fails the all-row guard in
both cohorts. All-row size improves by +0.00433008 on B and +0.01517358 on
holdout; this does not replace the frozen primary population.

F-only size point losses are lower than S on both cohorts, while adding F to S
fails this learner's gate. Consequently this experiment does not establish that
F contains no conditional information. It establishes that the fixed combined
readout did not deliver the required robust primary improvement. No alternative
learner, feature search or endpoint switch was run after opening these results.

## Pipeline isolation and verification

`connectome/pipeline_isolation.py` and `scripts/pipeline_preflight.py` implement
the synthetic preflight requested in Gap 2: whole-chain 2x2 partitions, explicit
fitting roles, immutable recipe/content/ancestor hashes, fold-local statistics,
fixed-final checkpoint policy, locked outer-label access and six pooled global
metric moments. The synthetic CLI passed with 30 expected access rejections;
pooled moments matched direct concatenated scoring. Corruption tests also cover
stale teacher targets, incorrect ancestors, outer fitting and score access.

This is **declared-lineage infrastructure**, not a data-access sandbox. Existing
training scripts have not been wired into a genuine nested full-model run.
Such a run remains NOT RUN: this probe did not earn a downstream candidate.
Known-chain isolation also cannot undo historical research exposure.

Verification at `72b05cd`:

- 86 focused new tests passed; independent axis/held-chain and whole-sequence
  permutation checks found no invalidating issue.
- Full repository suite: **1,696 passed, 2 existing warnings, 273.24 seconds**.
  Warnings concern NumPy non-writable arrays and LightGBM sliced arrays.
- Ruff and whitespace checks passed for all new Python files.
- Reaggregating the saved chain-loss archive independently reproduced the
  bootstrap intervals, draw digests and failed gate. Saved fit, loss-archive
  and partition hashes matched the result receipt.
- All changed handwritten Python files are below 500 lines; none exceeds 1,000.

Commands, each heavy job run through `blade-testlock`:

```bash
env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -u -m scripts.next_event_probe \
  --out runs/next_event_20261030 --device cuda
env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -m pytest -q
PYTHONPATH=. .venv/bin/python scripts/pipeline_preflight.py --out <new-receipt.json>
```

The probe refuses an existing output directory, preserving the first run.
Retained local evidence:

- `runs/next_event_20261030/{partitions.json,fit.json,fit.pt,B.json,holdout.json,losses.npz,result.json}`
- `runs/next_event_20261030.log` and `.exit` (exit 0).
- `runs/next_event_regression_20261030.log` and `.exit` (exit 0).
- `runs/pipeline_preflight_20261030.json` (synthetic PASS).
- `runs/next_event_20261030/comparison.html` (paired primary gains and intervals).

Result SHA256: `14501e202ceab4ad1e1773f5a83ce0a19527c93068819beed02da023f6b240c7`.
Regression-log SHA256: `e8a870815c90bff3194e1d82527a3fa48e5e7f34eb6c45cb5f9752ee3b78c7b2`.
Raw data files were memory-mapped read-only; the receipt records their dimensions,
dtypes and sequence-map hashes, rather than a fresh complete hash of the large X files.

## Next-thread handoff

Gap 1 now has a reproducible direct measurement. Gap 2 has tested synthetic
safeguards; actual trainer integration and a full 2x2 nested training run remain
unperformed. Cross-fitted downstream residual fits, matched-seed confirmation,
hidden-mask robustness, new CPU export/runtime checks and upload are all NOT RUN
because the first promotion gate failed. No production model or submission
artifact changed. No new leaderboard standing was verified.

Preserve this negative result. Any future experiment needs a separately frozen
hypothesis and budget, with the reused-cohort limitation retained. New-period or
organizer-hidden evidence is still necessary for independent transfer claims;
neither this local test nor the new guardrails establish leaderboard improvement.
