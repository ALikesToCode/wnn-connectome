# Event-size improvement did not produce a qualified competition model

## Final decision

**The frozen competition-target screen fails.** The signed-event size improvement
from the preceding screen remains a verified positive subtask result, but this
fixed downstream calibration does not turn it into a stronger target predictor.
Do not promote, export or upload this candidate. The best existing submission
artifact is unchanged; no new leaderboard standing was checked.

The agreed research round is complete: residual readouts and target-associated
projections were tested, and the one qualifying endpoint received its separately
preregistered, cross-fitted competition-target test. This is not a claim that all
possible research directions are exhausted or that the current score is a ceiling.

Protocol: `RESEARCH_20261031_EVENT_TARGET.md`, committed as `cd9e262` before fitting.
Implementation/evaluation head: `c55df0b`. The actual target run took 457.059 seconds
on the RTX 5090, with two effective BLAS/OpenMP threads and a 15% GPU-memory cap.
Execution and independent verification both exited zero.

## Actual target scores

These are mean dataset-global weighted Pearson correlations over the two targets,
with organizer-compatible float32 clipping. B uses its true scored mask. The train
holdout has no true scored mask, so its primary metric uses the existing **P3 soft
mask proxy**. Compare predictors within each column; the columns are not the same
population or weighting scheme.

| Predictor | B, true scored mask | Train holdout, P3 proxy |
|---|---:|---:|
| Unchanged backbone | 0.68236243 | 0.67659458 |
| State-only calibration | 0.67580077 | 0.66883281 |
| Event-feature candidate | 0.67569128 | 0.66883318 |
| Shuffled-feature calibration | 0.67578968 | 0.66875589 |

Candidate-minus-control changes, with the frozen [.025,.975] paired whole-chain
bootstrap intervals (10,000 shared draws):

| Control | B change [interval] | Holdout proxy change [interval] |
|---|---|---|
| Unchanged backbone | -0.00667116 [-0.01004084, -0.00380170] | -0.00776140 [-0.01076282, -0.00450501] |
| State-only calibration | -0.00010949 [-0.00019528, -0.00004024] | +0.00000038 [-0.00013165, +0.00014955] |
| Shuffled-feature calibration | -0.00009840 [-0.00019675, -0.00001507] | +0.00007729 [-0.00008498, +0.00024969] |

B fails the +0.0005 practical-gain requirement and all three primary comparisons.
Holdout fails the unchanged-backbone comparison; its state/placebo improvements
are not established by their intervals. Target-wise, all-row and quiet-class-3
nondegradation guards also fail. No missing or degenerate score is responsible
for the rejection: both bootstrap populations are valid.

### What this does and does not diagnose

The state-only calibration already causes most of the absolute score decline.
Adding the event feature loses further on B and is inconclusive on holdout.
Therefore neither the calibrated predictor nor the feature's incremental effect
qualifies. This is a failed fixed linear downstream recipe, **not proof that the
signed-event signal is useless in every model**. This test does not separately
identify fitting-population shift, regularization choice, approximation error or
nonlinear target relationships as the cause.

Do not reinterpret the event MSE gains as WP gains. The event-size screen passed
on unweighted observed-next-event quiet class-3 rows; the target screen evaluates
the actual target correlations on every required post-warmup row, including rows
whose next event is censored.

## Fitting and population accounting

- The energy axis and final event-size heads were reused unchanged from the
  verified preceding experiment. Direction and aligned-target heads were excluded.
- The 656 readout-A sequences supplied 167,936 uniformly sampled rows: 167,411
  observed event targets and 525 censored rows. Calibration fitting used the
  observed pool; all post-warmup rows were retained during evaluation.
- Three whole-chain folds within readout A generated out-of-fold event features. Each event
  correction used its own two-fold nuisance offsets. There was no calibration
  hyperparameter search: ridge 0.1 and event shrinkage 0.25 were fixed in advance.
- **All 12 reconstructed event heads exactly match the preceding experiment's
  corresponding inner-fit weights, target statistics and input-normalization
  hashes.** This covers nine base/nuisance heads and three feature corrections.
  Receipt: `runs/event_target_20261031/oof_reproduction_check.json`.
- B: 937 sequences, 902 chains, 18,647,237 post-warmup rows; 1,762,331 true scored
  rows and 778,630 primary-weighted quiet class-3 rows.
- Holdout: 200 sequences, 198 chains, 3,980,200 post-warmup rows with positive P3
  weights, including 1,329,255 quiet class-3 rows. Reserved sequences and their
  known chains remain excluded from this holdout.

Only the added event and calibration fitting stages are isolated here. Historical
backbone/P3 fitting and research selection were not redone inside fresh outer
folds. These remain research-exposed cohorts, not an independent temporal-transfer
estimate or the full-pipeline nested validation requested in the earlier audit.

## Verification and evidence

- **1,765 repository tests passed**, 2 existing warnings, 238.61 seconds.
  Warnings concern non-writable NumPy arrays and LightGBM sliced arrays.
- The 22 new target-screen tests cover analytic weighted ridge recovery, exclusion
  of held-chain event labels, unscored-label invariance, placebo noninput behavior,
  clipping/true-mask/P3 conventions, inclusion of censored rows, pooled Pearson
  moments, promotion guards and corrupted-archive rejection.
- CUDA cross-fitting and exact calibration-checkpoint round-trip passed using
  synthetic data. The earlier representative-size CUDA test remains valid for the
  unchanged scalar-head implementation. This is not a production CPU export test.
- Ruff and whitespace checks passed. No frozen source changed during the run.
- An independent verifier regrouped sequence moments, used a separate raw
  covariance formula and direct chain draws rather than the production scorer's
  frequency-matrix implementation, and reproduced scores, intervals and **every
  decision check**. All saved artifact and source hashes matched.
- The comparison chart's values were checked directly against both verified JSON
  results. Its single-series theme color passed palette/contrast checks for the
  host's light and dark surfaces. Dark desktop and light mobile renders had no
  horizontal overflow; values and intervals match the saved result receipts.
  Receipt: `runs/event_target_20261031/visual_check.json`.

Retained local evidence:

- `runs/event_target_20261031/{partitions.json,fit.json,fit.pt,oof.npz,B.json,holdout.json,moments.npz,result.json,independent_check.json,oof_reproduction_check.json,comparison.html,visual_check.json}`
- `runs/event_target_20261031.log` and `.exit`.
- `runs/event_target_verify_20261031.log` and `.exit`.
- `runs/event_target_cuda_20261031.{json,log,exit}`.
- `runs/event_target_regression_20261031.{log,exit}`.
- Preceding event-screen evidence and interpretation:
  `RESEARCH_20261031_RESIDUAL_EVENT_RESULTS.md`.

Result SHA256: `ff7956a3686acf7b080e3879d7f3c9414a361cd6aa109632bbb8097df60eb815`.
Fit SHA256: `5206860eb2ee1a91d1393014960781060df43237485db00650295818aa7e3885`.
OOF archive SHA256: `40a5aa50829c0f282419c97a8ea95cf36a0231e3650174d792290f878370eab6`.
Moment archive SHA256: `4e21dbe82c18f83bfdf1187262d82bf82a3c5c2590a2e9e173d916d12b116e4c`.

Reproduction commands, run from the private repository with the shown sources:

```bash
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  blade-testlock .venv/bin/python -u -m scripts.event_target_probe --out <new-directory> --device cuda
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  blade-testlock .venv/bin/python -u -m scripts.verify_event_target <new-directory>
```

The runner rejects an existing output directory and verifies the exact signed-size
prerequisite before fitting. A reproduction is not permission for a new recipe or
for additional evaluation-dependent selection.

## Not run and next-thread handoff

Matched-seed confirmation, genuine nested full-pipeline retraining, new production
export/parity/one-CPU timing and public upload are **NOT RUN**, because the actual
competition-target prerequisite failed. No existing artifact was replaced. There
were no new dependency installations, exported source copies or extra worktrees.
Temporary CUDA serialization directories were removed; evidence is retained.
Shared dependencies and caches were left alone while other processes used the
repository. Pre-existing untracked files were not staged or changed.

Continue from branch `research/next-event-residual-20261031`. Retain the passed
signed-event-size result as a research finding, but reject this target-calibration
recipe. Do not sweep penalties, blends or endpoints against B to rescue it. Any
future experiment needs a distinct, justified hypothesis and a separately frozen
budget; independent new-period or organizer-hidden evidence is still needed for
transfer claims. No verified path to first place has been established.
