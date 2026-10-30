# Frozen-state next-event probe — preregistration

This protocol implements Gap 1 of `RESEARCH_20261030_MISSING_WORK.md`.
It is frozen before fitting or opening evaluation event losses. These are
research-exposed cohorts, not an independent transfer estimate.

## Inputs and partitions

- Frozen `runs/gru128_ens6_e6/last.pt`, with no backbone or teacher updates.
  Advance from sequence reset on every row, including warmup, in FP32.
- S is both GRU layers' row outputs and the two predictions (258 columns).
- F is the existing, unchanged 365-column dictionary in
  `scripts/gbdt_features.py`: raw columns, differences, group EMAs and absolute
  difference EMAs, event ages/counts, and log position. No feature search.
- Fit on valid A after removing every known chain in B or the entire standard
  400-sequence train holdout. Use `runs/probes/chain_ids_m2.npy`.
- Evaluate once on valid B and the train holdout **excluding** the 200 reserved
  confirmation IDs in `runs/r12_input_pretraining/cohort.json`. The earlier audit
  proposed all 400; excluding reserved IDs preserves the existing research
  boundary. Also exclude any remaining holdout chain containing a reserved ID.
  Record exact IDs, purges and chain intersections before reading values.
- Label-derived tick classes are evaluation strata only, never learner inputs,
  sampling criteria, fitting weights or hyperparameter selection criteria.

## Labels and sampling

For row t, find the first price-block change at u strictly greater than t in
columns 0:22. The target jump is X[u,0:22] - X[u-1,0:22]. There is no horizon
cutoff. A trailing row with no later event is right-censored; count it but do
not assign an observed target. Quiet means **no current i0 price-block change**;
this includes rows with updates elsewhere.

Fit the uncentered leading jump-energy axis using every eighth i0 event in
the first 128 sorted fitting sequences. Orient its largest absolute loading
positive. Refit the axis inside every inner fold, without held-chain jumps.
Direction is projected jump > 0 (exact zero belongs to the nonpositive class).
Signed projected size is the second endpoint. Standardize size with fitting
rows' mean and population standard deviation only. Record exact zeros.

For fitting, draw 256 distinct post-warmup rows per sequence uniformly with
seed 20261030 and the sequence ID, before observing next-event availability.
Exclude censored sampled rows afterward. Use every post-warmup observed row
for evaluation, with no sampling or P3 weighting. Uniform fitting sampling
limits compute; this is a finite probe, not a conditional-information bound.

## Fixed learner and controls

Fit S, F, S+F, and S+permuted-F using identical learner and selection budgets.
The learner is a 64-unit SiLU hidden layer and a two-output linear head.
Optimize equally weighted binary cross entropy and standardized signed-size
MSE with AdamW, learning rate .001, batch 2048, 20 fixed epochs.
Choose weight decay from (0, .01) on three deterministic whole-chain inner
folds by pooled held-row combined loss; refit on all A with the selected value.
Feature means/scales and size normalization are fitted separately in every
inner fitting fold. Clip standardized feature values to [-8,8]. No outer
checkpoint selection, early stopping, calibration or seed search.

F is jointly deranged within each sequence with a fixed independent seed for
training and evaluation. In evaluation derange all rows before applying any
target-availability or stratum mask; this is a noncausal placebo, not a candidate
feature. Preserve S and all targets. Save permutation digests and singleton
counts; do not use a trivial unchanged-row shuffle.

## Outcomes and gate

Primary population: quiet class-3 post-warmup rows with an observed next
event. Report each arm's direction log loss and standardized signed-size MSE.
Also report all observed rows, B's true scored-mask subset, each tick class,
and next-event distance buckets 1, 2–8, 9–32, 33–128, and >128.
Report counts of eligible, observed and censored rows independently of losses.

Aggregate paired loss sums and counts by whole recording chain. Use 10,000
paired chain-bootstrap draws, seed 20261030, shared by arms and endpoints.
Positive gain means S loss minus S+F loss. For the two endpoints and two
cohorts, use Bonferroni simultaneous one-sided 98.75% lower bounds (bootstrap
quantile .0125); report the corresponding [.0125,.9875] intervals. This is a
conservative explicit alternative to Holm correction. Do not average chain
losses equally: resampled sums are divided by resampled row counts.

An endpoint passes only when both cohorts have positive primary gains and
simultaneous lower bounds above zero, all-row gains are nonnegative on both,
and S+F also beats S+permuted-F with the same positive lower bounds in both
primary populations. A missing/degenerate population fails closed. Either
endpoint can qualify. Save all conditions, not just the aggregate decision.

A pass opens a separate cross-fitted downstream target-residual experiment.
It does not qualify an upload. A failure stops this feature/learner recipe;
do not train another backbone or reinterpret F-only accuracy as incremental
signal. Full-pipeline isolation preflight is implemented independently; actual
nested training, matched seeds, CPU export and upload remain conditional on
earning a downstream candidate.

Record source/checkpoint/partition hashes, selected hyperparameters, fitted
normalization and head weights, chain loss sums/counts, and command/exit receipts.
Leave the best submission artifact unchanged until all promotion gates pass.
