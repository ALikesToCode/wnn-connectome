# Learned error-feedback memory result

The fixed adapter fails the accuracy gate in both evaluation cohorts. DELTA beats
the matched MEMORY control, but both reduce the unchanged base model's score.
The entire 95 percent interval for DELTA minus BASE is negative in both cohorts.
Park this rank-eight, 512-row frozen-base adapter: no parameter sweep, B evaluation,
full-training continuation, export or submission follows. First place is unachieved.

The [protocol](RESEARCH_20261029_FAST_MEMORY.md) was committed as `7eef993` before
feasibility or real-data fitting. Its SHA256 remains
`4ea2743abf298f2c90c9da4383075a8371b4009ca25b0ef772ad57e13c859a80`.
The final training/evaluation source is `1329e12`.

## Feasibility passes, accuracy does not

Synthetic controls verify the manual recurrence, causal prefixes, sequence and
512-row resets, exact initial base predictions, finite gradients and learning of
previous-key/current-value associations. The synthetic fitting budget was 160
Adam steps at lr 0.02 on 64 windows of 48 rows. MSE falls from 0.09399 to 0.00383
for DELTA and 0.00945 for MEMORY. This checks trainability; it does not validate the
real-data budget or establish a financial signal.

The first runtime implementation failed: MEMORY added 2.74489 microseconds per
row, or 18.742 percent. Its receipt is retained. An equivalent implementation
batches key/value projections after each completed block; it preserves the
per-row predictions and passes parity again. The final timing measurement uses
five alternating paired repeats of 200,000 synthetic rows per mode, after 100,000
warmup rows, on core 4 with one compute thread. All pairs, including outliers and
negative differences, are retained. Negative pairs reflect timing noise.

| Mode | Median additional microseconds/row | Relative overhead | Fixed limit |
|---|---:|---:|---|
| DELTA | 0.57017 | 3.824% | <=2 microseconds and <=10%: pass |
| MEMORY | 0.93851 | 5.954% | <=2 microseconds and <=10%: pass |

Maximum full-wrapper parity error is 2.09e-7, below 1e-5. Adaptive state uses
800 bytes; total state and scratch use 23,852 bytes. These synthetic local timings
are not official scorer measurements. The final benchmark receipt SHA256 is
`c383b553d5cfbc52cb21e2eecca1dd113c6c69ab1099481c65feed08643c72b1`.

## Fixed real-data comparison

The four cohorts each contain 256 sequences, with 197/217/188/204 known chains
for fit0/eval0/fit1/eval1. They are mutually chain-disjoint and drawn only from
R12's purged fitting population. R12's screening/reserved sets and all validation
sequences remain unused. The frozen base previously fitted these sequences:
only the adapter's fitting and evaluation populations are disjoint.

Each adapter receives four sampled reset-aligned windows per fitting sequence,
six epochs and 96 updates, using identical initialization and batch orders.
All four final checkpoints were saved and reloaded before evaluation values were
used. Evaluation samples sixteen windows per sequence with inclusion weight 2.5.
Padding and original warmup rows carry no weight. Base predictions retain the
complete original sequence prefix; only the adapter resets every 512 rows.

Scores are clipped global weighted Pearson, averaged over the two targets, in
FP32 with TF32 disabled. Primary weights are P3 times absolute clipped labels.
All-row weights omit P3. These are training-period diagnostics, not B or public
scores. Window moments are summed by sequence before whole chains are resampled.
Each cohort uses 10,000 shared draws, seed 2026102915, with no invalid statistics.

| Cohort | BASE P3 | DELTA P3 | MEMORY P3 | BASE all-row | DELTA all-row | MEMORY all-row |
|---|---:|---:|---:|---:|---:|---:|
| eval0 | 0.66430695 | 0.65337885 | 0.64170338 | 0.46669515 | 0.44721404 | 0.42473934 |
| eval1 | 0.65267716 | 0.64738787 | 0.63449389 | 0.44950060 | 0.43768562 | 0.40405970 |

| Comparison | P3 mean difference | Shared-chain 95% interval | All-row difference |
|---|---:|---:|---:|
| eval0 DELTA minus BASE | -0.01092810 | [-0.01699758, -0.00536902] | -0.01948111 |
| eval1 DELTA minus BASE | -0.00528930 | [-0.00942145, -0.00171966] | -0.01181499 |
| eval0 DELTA minus MEMORY | +0.01167547 | [+0.00749117, +0.01623896] | +0.02247470 |
| eval1 DELTA minus MEMORY | +0.01289398 | [+0.00698838, +0.01847384] | +0.03362592 |

Both cohorts pass every MEMORY-relative condition and fail every BASE-relative
condition. Against BASE, DELTA target differences are -0.00877603/-0.01308016 in
eval0 and -0.00320287/-0.00737572 in eval1; both targets miss the -0.0005 floor.
Fitting loss decreases in all four runs while evaluation scores deteriorate.
The correction term limits damage relative to MEMORY, but does not supply a
useful improvement over the existing predictor.

This rejects the fixed adapter, not all learned memory or jointly trained
representations. The intervals condition on one initialization, sampled windows,
the selected cohorts and a previously fitted base. They do not quantify new-period
transfer, model-seed uncertainty or the accumulated research-selection effect.

## Verification and retained evidence

The full source suite passes **1,221 tests in 210.91 seconds**, with the same two
existing NumPy-readability and LightGBM-subset warnings. The new runner's 33
focused tests and Ruff also pass. An independent calculation materializes each
sampled chain's summed moments and uses a different Pearson formula; scores and
intervals agree within 8.1e-16, with identical decisions and manifest identities.
Changed hand-written source files remain below 1,000 lines; the largest changed
existing source is the 841-line trainer.

Cache construction completed in 15.19 seconds with a 6.9 GiB service memory peak.
Fitting plus evaluation ran from 14:28:43 to 14:29:11 UTC, taking 28.72 seconds.
The combined verification/execution service reports 5.1 GiB peak host memory.
GPU 0 used a 0.30 process memory fraction, two compute threads and the shared test
lock. Peak GPU allocation was not instrumented. No production artifact changed.

Receipts under `runs/r13_fast_memory/`:

- `bench.json`, `bench_optimized.json`: failed and passing timing/parity records.
- `plan.json`: immutable cohort/window manifest, SHA256
  `ff181dd0e3b5bb1153440e547fd401d131344b848fbae806925bc19a4fd2b198`.
- `existence/evaluation.json`, `.npz`: all scores, gates, per-sequence moments,
  initialization, batch-order, source, cache and checkpoint hashes.
- `existence/fit{0,1}_{delta,memory}/`: final checkpoints, logs and run metadata.
- `execution.json`, `full-suite.log`, `existence.log`: commands, UTC times, exit
  codes and log hashes. Successful command execution is separate from the failed
  accuracy decision.
- `independent_check.py`, `independent_check.json`: independent reconstruction.
- `cache_manifest.json`: source and array metadata retained after removing the
  4.5 GiB generated cache. Both services were inactive and no open cache files
  were found. The cache can be regenerated from the frozen plan and source.

The best last-verified public score remains 0.66442, rank 84/5574 at 11:01 UTC,
against first place 0.67450. This experiment creates no new public result and
uses none of the three reserved daily submission slots.
