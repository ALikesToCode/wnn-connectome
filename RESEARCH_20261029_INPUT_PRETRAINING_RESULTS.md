# Staged input-prediction result

The fixed seed-zero screen fails. Input pretraining predicts future inputs well,
but its downstream P3-weighted target score is below both label-training controls.
Do not run confirmation seeds, open the reserved cohort or B, tune this recipe,
export it, or allocate a submission. First place remains unachieved.

The [protocol](RESEARCH_20261029_INPUT_PRETRAINING.md) was committed before fitting.
It uses 10,051 fitting sequences, purged of every known chain touching the original
400 training reference sequences or any validation sequence. The screen contains
200 sequences / 198 chains. Another 200 sequences / 198 chains remain unused by
this experiment. These reference sequences are research-exposed, not globally fresh.

## Final-checkpoint measurements

Input-only training completed two epochs / 3,120 updates. On screening inputs,
aggregate normalized MSE is **0.55194829**, versus **1.26117880** for persistence and
**1.26117906** for the fitting-mean baseline. Both one-percent improvement conditions
pass: relative error reduction is about **56.2%**. This establishes input-prediction
skill, not useful target information or a competition gain.

The target evaluation uses FP32 with TF32 disabled, rows 99 onward, clipping to
[-2,2], and global weighted Pearson averaged over the two targets. P3 weights are
P3 times absolute clipped labels; all-row weights omit P3. These are training
screening scores, not validation B or public leaderboard scores.

| Seed-zero arm | P3 mean | P3 t0 | P3 t1 | All-row mean |
|---|---:|---:|---:|---:|
| BASE: 4 label epochs | 0.66924248 | 0.65523860 | 0.68324635 | 0.45001633 |
| EXTRA: 2 label epochs, then 4 label epochs | 0.67062615 | 0.65875364 | 0.68249866 | 0.45098240 |
| SSL: 2 input epochs, then 4 label epochs | 0.66812229 | 0.65351348 | 0.68273110 | 0.45203444 |

| SSL minus control | P3 mean difference | Shared-chain 95% interval | All-row mean difference |
|---|---:|---:|---:|
| BASE | -0.00112019 | [-0.00547170, +0.00290786] | +0.00201811 |
| EXTRA | -0.00250387 | [-0.00958002, +0.00327922] | +0.00105204 |

The required P3 mean gain was at least +0.001 against **each** control, with neither
target worse. SSL loses both target scores against BASE and loses t0 by 0.00524016
against EXTRA. Its all-row mean passes, but cannot override the P3 conditions.
Every statistic is finite and nondegenerate. The 10,000 common chain draws use seed
2026102906 and have zero invalid target correlations.

The wide intervals include zero; this single-seed screen does not establish that
self-supervision is generally harmful. It rejects advancement of this fixed
staged objective. No horizon, channel, epoch or validation-based rescue was run.
The observed all-row/P3 difference also prevents treating aggregate input skill as
a surrogate for the competition objective.

## Execution and verification

All five stages completed between 13:15:55 and 13:29:19 UTC on October 29, using
GPU 0, two compute threads, memory fraction 0.30, the shared test lock, and a 16 GiB
host-memory limit. Source and protocol hashes were checked before every stage.
The production target head remained bitwise unchanged during input pretraining;
the recurrent weights changed. No training log contains validation scores.

| Run | Updates | Elapsed including its evaluation |
|---|---:|---:|
| Input pretraining | 3,120 | 146.21 s |
| BASE | 6,240 | 158.48 s |
| EXTRA first stage | 3,120 | 92.82 s |
| EXTRA final stage | 6,240 | 196.15 s |
| SSL final stage | 6,240 | 210.08 s |

Total wall time is **803.74 seconds**, with 24,960 optimizer updates across stages.
SSL's two stages take 356.29 seconds and EXTRA's take 288.97 seconds. They match
updates and recurrent forward rows, not exact compute or wall time. Shared-machine
load also affects elapsed time. The service reports a 12.5 GiB host-memory peak;
peak GPU allocation was not instrumented. Final screen evaluation takes 9.34 seconds.

The full suite at `72e17ab` passes **1,076 tests in 216.90 seconds**, with the same
two existing NumPy-readability and LightGBM-subset warnings. The focused evaluator
suite passes 49 tests and Ruff. Independent synthetic checks cover causal prefixes,
target alignment, preserved production head, checkpoint reload, exact weighted
correlations, batch ordering, and shared-chain resampling.

Review found two evaluator correspondence gaps, fixed before reading target scores:
confirmation now reconstructs statistics and decisions from saved moments, and
target arms verify their fixed label-only settings, initializer and update count.
New tests reject stale passing summaries, missing moments, changed chain/mode
identities, and incorrect initializer/teacher/validation settings. No changed
hand-written source exceeds 1,000 lines; the existing trainer is 841 lines.

Reproduction and receipts under `runs/r12_input_pretraining/`:

- `cohort.json`: frozen partition, SHA256
  `9303d3ac3c62535ced248ba07cb256e8302847d55b2e09166dbb534d2f78c7b7`.
- `execute_seed0.py`, `execution_seed0.json`, `execution_seed0.jsonl`: fixed commands,
  source hashes, resource settings, return codes and timings.
- `execution_verified.json`: unchanged-source, initialization and cohort checks.
- `screen.json` and `screen.npz`: scores, gates, checkpoint hashes and per-sequence moments.
- `full-suite.log` and `screen-evaluation.log`: verification and evaluation output.
- Per-stage logs and `runs/r12_input_{pre,base,extra_pre,extra,ssl}_s0/` retain final
  checkpoints and metadata; input-group descriptive losses are in `screen.json`.

No new official score was read and no submission was uploaded. A fresh public-page
fetch returned no content, so the last authenticated standing remains the 11:01 UTC
record: best 0.66442, rank 84/5574, first 0.67450. The existing three reserved slots
remain unallocated by this work.
