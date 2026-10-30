# Residual event screen — one endpoint earns a downstream test

## Decision

**Signed energy-axis event size passes the frozen gate.** Direction and both
target-associated projections fail. The previous joint-readout experiment remains
failed; this is a different preregistered learner and independently fitted
projection pool, not a revision of its result.

This is incremental event-prediction utility for the specified learners, not a
competition-score gain, independent transfer estimate or submission qualification.
Only the signed-size endpoint advances to a separately frozen competition-target
screen. Failed direction/aligned endpoints are not inputs to that next screen.

Protocol: `RESEARCH_20261031_RESIDUAL_EVENT.md`, initial freeze `5739393`, pre-fit
review clarifications `f39745c`. Implementation/evaluation head: `27b0d38`.
Run time: 918.152 seconds on the RTX 5090, FP32, TF32 disabled, two effective BLAS/
OpenMP threads and a 15% per-process GPU-memory cap. No source changed during the
run. Both execution and independent verification exited zero.

## Fixed experiment and results

The 822 purged valid-A sequences were assigned by chain to 166 projection-only
sequences and 656 readout sequences before fitting. Sampling yielded 209,870
observed targets and 562 censored rows: 42,459 projection rows and 167,411 readout
rows. Projection chains never entered readout/correction fitting or normalization.
Three whole-chain selection folds repeated two-fold nuisance cross-fitting.

A selected feature-correction shrinkage of 0.25 for all four endpoints; state-only
and permuted-feature corrections selected zero throughout. Consequently the three
selected control predictions coincide, and their comparisons below are identical.
This is not evidence that an unshrunk placebo has exactly zero effect.

Primary population: observed-next-event, post-warmup quiet class-3 rows. Positive
numbers below mean **control loss minus feature-correction loss**, not WP gain.
Intervals use the frozen [0.00625, 0.99375] chain-bootstrap quantiles, 10,000 paired
draws, with the stated eight-family Bonferroni/intersection-union advancement rule.

| Endpoint | B loss improvement [interval] | Holdout loss improvement [interval] | Advances |
|---|---|---|---|
| Energy direction | -0.00233479 [-0.00323756, -0.00148685] | -0.00210930 [-0.00492867, +0.00071924] | No |
| Signed energy size | +0.00135361 [+0.00071913, +0.00199414] | +0.00462619 [+0.00157809, +0.00818350] | **Yes** |
| Aligned t0 | -0.00279376 [-0.00446280, -0.00114373] | -0.00519499 [-0.01092300, +0.00013656] | No |
| Aligned t1 | -0.00377106 [-0.00559186, -0.00198889] | -0.00597572 [-0.01202915, -0.00033306] | No |

Signed-size primary MSE changes from 0.22768277 to 0.22632916 on B and from
0.26708990 to 0.26246372 on holdout. Its all-row MSE gains are +0.00419574 and
+0.00849356 respectively. It clears every primary comparison and all-row guard.
All four endpoints have nonconstant targets and nondegenerate paired draws.

B: 18,581,834 observed post-warmup rows and 65,403 censored rows across 902 chains;
primary 4,585,786 observed rows in 339 chains. Holdout: 3,963,391 observed rows and
16,809 censored rows across 198 chains; primary 1,321,413 rows in 83 chains. The
archive also retains eligible/observed/censored counts for scored rows and every
class. No future event-distance bucket is imputed for censored rows.

## Verification

- Full repository suite: **1,743 passed, 2 existing warnings**, 248.09 seconds.
  Warnings concern NumPy non-writable arrays and LightGBM sliced arrays.
- Ruff and whitespace checks passed for the new implementation.
- A synthetic CUDA test exercised 210,432 rows, 258 state columns and 623
  correction columns under the memory cap. Peak allocated memory: 647,796,224
  bytes. Checkpoint reload reproduced GPU predictions exactly; maximum CPU/GPU
  discrepancy was 2.086162567138672e-7. This is probe parity, not a production
  one-vCPU deployment benchmark.
- Pre-fit reviews led to full-sequence placebo donor extraction for both fitting
  and selection, explicit target/bootstrap degeneracy checks, complete censoring
  accounting, precise offset/score units and narrower projection claims.
- The independent verifier does not import the experiment's statistics code. It
  regrouped sequence archives into chains, reconstructed target bounds/censoring,
  used chain multiplicity matrices to reconstruct pooled-loss bootstrap intervals,
  matched draw digests and reproduced the single-endpoint pass. Saved artifact and
  frozen source hashes matched.

Evidence retained:

- `runs/residual_event_20261031/{partitions.json,fit.json,fit.pt,B.json,holdout.json,losses.npz,result.json,independent_check.json}`
- `runs/residual_event_20261031.log` and `.exit`.
- `runs/residual_event_verify_20261031.log` and `.exit`.
- `runs/residual_event_cuda_20261031.{json,log,exit}`.
- `runs/residual_event_regression_20261031.{log,exit}`.

Result SHA256: `b1ef55603f0d1827e3df307e318f44869b8cf831f80b7cbf90cace6db558b71a`.
Fit SHA256: `6b55dd62cb89cffb2fe49c196e6e9be6deef78688a9d1a36e91dc53562d4ee62`.
Loss archive SHA256: `957c5e904159907cda39b37bd9107f830d3fe6feeecb870523c84122e3c208eb`.

## Limits and next action

The fixed event-size learner found a useful correction on reused research
cohorts. It does not establish conditional independence, an energy-axis information
bound, causally recoverable financial profit or an improvement on the weighted
Pearson competition metric. Independent projections are not necessarily
orthogonal to the frozen prediction after projection onto raw jumps.

The next action is a frozen, cross-fitted target-residual calibration screen using
only the passed signed-size correction, with state-only and row-shuffled controls.
No new backbone/teacher training, nested full-model run, export, submission or
leaderboard check has occurred in this experiment. The current best submission
artifact is unchanged. A successful local target screen would still need matched
seeds, full-pipeline isolation, deployment checks and organizer-hidden evidence.

## Follow-up completed

The separately frozen competition-target screen has now completed and failed its
advancement gate. The event-size improvement above is preserved, but its fixed
linear target calibration is not a qualified model. See
`RESEARCH_20261031_EVENT_TARGET_RESULTS.md` for actual target scores, independent
verification, unperformed downstream stages and the next-thread handoff. Do not
rerun the target screen as if it were still pending.
