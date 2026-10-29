# Fixed-horizon student diagnostic

Pre-registered on 2026-10-29 before computing the new student bucket scores.
Keep this protocol unchanged after evaluation; write the outcome separately.

## Question and evidence limits

The event-clock proposal predicts that longer fixed lookahead overreaches on dense
rows but helps when an informative event is farther away. Its exploratory table
compared LA16 and LA64 teachers, not the matched causal students. A better privileged
teacher alone does not establish an improvement that a causal student can learn.

Use the existing `gru128_la32a1/last.pt` and `gru128_la64a1/last.pt`. Both metadata
files describe four epochs, seed 0, batch 128, chunk 1000, learning rate 0.002,
weight decay 0.0001, warmup fraction 0.03, plain two-layer GRU128, and distillation
alpha 1. The declared target is the intended difference. Current checkpoint and
metadata hashes cannot establish unrecorded historical training bytes or eliminate
teacher checkpoint selection effects. No additional model is fitted for this check.

The 400 fixed training holdout sequences were excluded from these backbone fits,
but have already been used to fit direction classifiers, stacked trees and residual
probes. Call them a **research-exposed, training-sequence-excluded reference set**.
The split is sequence-random, not chain-disjoint from training. Chain resampling
addresses known dependence within the evaluation cohort, not all dependence or
research selection. This one seed pair cannot estimate variability across models.

The exploratory teacher table has two bin-boundary errors: distances 16 and 64
were assigned to the following bins. It also excluded rows with no observed future
event while describing weight shares using only target 0. Do not carry its numbers
over as an exact corrected estimate. No fresh validation-B lookup is part of this test.

## Fixed observations and metrics

- Cohort: `holdout_split(10607, 400, seed=0)`, sorted sequence IDs. No subsampling.
- Inference: both final checkpoints, FP32, TF32 disabled, batch 64, chunk 1000,
  two CPU compute threads and at most 30% of GPU memory. Process models serially.
- Event at row `j`: any exact change in raw input columns `0:22` from `j-1`.
  Row zero is not an event. The next event is strictly after the prediction row.
  Do not infer a physical price interpretation from anonymous input columns.
- Primary rows: `t=99..19935`, inclusive, so every row has 64 rows of observable
  follow-up. Use the same eligibility rule in both models and every primary bucket.
- Buckets: observed next-event distance **1-16**, **17-64**, **greater than 64**,
  and **no observed next event**. The last is right-censored, not an invented long
  distance. The final 64 rows and warmup are excluded and reported separately.
- Primary weights: `P3 * abs(clip(Y,-2,2))`, without a floor. Clip predictions to
  [-2,2] and compute global weighted Pearson separately for the two targets;
  their arithmetic mean is the score. Pool moments before calculating correlation.
- Report each target, each bucket, class tables and an all-row-weight counterpart.
  The all-row counterpart is descriptive and cannot rescue a primary failure.
  Weight shares use both target-specific mass and combined mass, including explicit
  right-censor and excluded-tail accounting; do not average per-sequence correlations.
- Class IDs are the sorted distinct values of `round(train_tick,6)`, numbered 0-3.
  This metadata was derived from labels. It is an oracle reporting stratum, not proof
  of a deployable X-only classifier. Class 3 is the sole predeclared within-class check.
- Save per-sequence six moments, sequence/chain/class IDs, row counts, signatures
  and the full decision receipt. Verify input and source signatures before inference.
  Large input files may use size/mtime/shape/dtype fingerprints; explicitly distinguish
  those from content hashes and record hashes of the evaluated cohort's actual bytes.

## Decision fixed before results

Let `D_dense` and `D_middle` be LA64-minus-LA32 mean-target score differences in
the 1-16 and 17-64 buckets. Let `C = D_middle - D_dense`. Use **10,000** bootstrap
draws with seed **2026102904**, resampling known recording chains with replacement.
Every draw uses identical chain multiplicities across models, buckets, targets and
the class-3 check. Use percentile 2.5% and 97.5% endpoints. Count degenerate draws;
an undefined required score or interval is inconclusive and cannot pass.

All four conditions are necessary to spend a training run on this rationale:

1. `D_dense < 0`, with the interval's upper endpoint below zero.
2. `D_middle > 0`, with the interval's lower endpoint above zero.
3. `C >= 0.002`, with the interval's lower endpoint above zero.
4. The same middle-minus-dense contrast **within class 3** has lower endpoint above
   zero. This checks that class composition alone does not explain the pooled contrast.

The 0.002 contrast is a resource-allocation threshold, not a measured expectation.
A positive contrast with both buckets losing supports heterogeneous harm, not the
proposed useful tradeoff. Per-target or other-class signs cannot rescue a failure.
Any failed condition retires this dense-overreach rationale. Do not change buckets,
thresholds, class, checkpoints or data split in response to the outcome. This does
not prove that every event-clock teacher or end-to-end representation must fail.

A pass permits pre-registering one matched teacher comparison. Both arms must use
the same causal encoder and gathered-latent head; only future-index selection changes.
Do not compare four legacy input-shifted TCNs against a gathered GRU. Class-constant
horizons must be computed from fitting inputs only, with identical cap and boundary
rules. Select final checkpoints, not the legacy teacher's best all-valid checkpoint.
The teacher protocol, student gate and cost must be frozen before that training.

No diagnostic outcome itself qualifies a submission. Today's three remaining slots
stay reserved for a model that separately passes robustness, export parity and the
roughly 40-minute standalone CPU limit. First place remains unachieved.

## Research grounding

[Yang et al. (2022)](https://arxiv.org/abs/2209.08754) report a non-monotone relationship
between privileged-feature strength and student performance in ranking experiments
and linear-model analysis. This supports testing the student directly; it does not
establish the event-clock mechanism under outcome-weighted recurrent regression.
Their reported ranking comparison also selects the best checkpoint by test NDCG;
that selection protocol is not adopted here.

[Strimel et al. (2023)](https://proceedings.mlr.press/v202/strimel23a.html) study adaptive
future context for streaming speech recognition, with an accuracy/latency tradeoff.
Their model retains future access at inference. It is not evidence that an event-based
privileged teacher improves a strictly causal student here. Focused source retrieval
found no directly matched result establishing that claim. Newer speech/LLM exposure
papers are adjacent evidence, not competition-specific validation.

Evidence motivating this protocol is retained under
`/home/mysterious/storage/scratch/connectome-fable-r5/`. The executable manifest and
research retrieval receipt go under `runs/r11_first_place/`. Keep all model, code and
data artifacts local; no upload, repository push or participant sharing is involved.
