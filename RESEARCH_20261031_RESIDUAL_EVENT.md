# Residual readout and target-aligned event screen — preregistration

## Scope and frozen decisions

This is a new, bounded experiment, not a retry that changes the failed
`RESEARCH_20261030_NEXT_EVENT.md` decision. Two hypotheses are fixed before any
new outer loss is opened:

1. Independent scalar residual readouts can use F without relearning or
   damaging the frozen state-only event predictor.
2. For target-associated jump projections, F has incremental predictive utility
   beyond the specified S learners. Missing information in the energy axis is a
   motivation, not an identified result: there is no energy-conditioned comparator.

Neither hypothesis is established by this protocol. The current submission and
backbone remain unchanged. These are reused research cohorts, not fresh transfer
evidence. No feature dictionary search, extra seeds, threshold changes or outer
checkpoint selection follows a failed screen.

## Populations and independent projection fitting

Reuse `next_event_data.partitions`: chain-purged valid A, valid B, and the standard
train holdout with reserved IDs and their chains excluded. The frozen backbone is
`gru128_ens6_e6/last.pt`. S comprises both hidden layers and predictions; F is the
unchanged 365-column `gbdt_features` causal dictionary. Advance every sequence
from reset, including warmup. Future jumps are labels only.

Reuse the fixed 256 uniformly sampled rows per fitting sequence, seed 20261030,
selected before target availability. Account separately for censoring. Before
reading labels, assign the A chains to five deterministic groups with seed
20261031; group zero is the **projection pool**, the rest the **readout pool**.
Projection-pool rows never fit a readout, correction, readout/correction
normalization or shrinkage selector. Projection normalization uses its own pool. This deliberately sacrifices some fitting data so every projection is
independent even of nuisance cross-fitting and inner-selection held chains.

Fit three jump projections only on the projection pool:

- Energy: the existing leading uncentered 22-column jump-energy axis, stride-eight
  event Grams from at most the first 128 projection sequences, deterministic sign.
- Aligned t0 and t1: first fit a weighted affine calibration from the frozen
  prediction to each clipped target; then ridge-regress its residual on the
  standardized 22-column next-event jump plus an unpenalized intercept. Weights
  are the true scored mask times absolute clipped target. Fit jump means/scales
  with those same weights. Ridge penalty is fixed at 0.01 on the normalized
  weighted normal equations (not a sum whose penalty depends on sample count).
  Convert the slopes back to native jump coordinates. Projection targets are
  `jump @ slope`; constants are immaterial because each regression readout fits
  its own training-only target location and scale. No projection sign search.

A zero-weight, nonfinite or effectively zero projection fails closed. Save all
projection coefficients, calibration coefficients, fitting chain/sequence IDs,
normalization, and sample-count receipts. The label-derived tick class and future
event distance are evaluation strata only, never sampling or inference inputs.

## Four endpoints, four arms

Endpoints are energy-direction binary log loss, standardized signed energy-size
MSE, standardized aligned-t0 MSE and standardized aligned-t1 MSE. They are trained
independently; no shared multi-loss hidden layer.

For every endpoint, fit a state-only 64-unit SiLU MLP with scalar output, AdamW,
learning rate 0.001, weight decay 0.01, 20 final epochs, batch 2048, seed 20261031.
Input means/scales and regression target scaling use that fit's rows only;
standardized inputs are clipped to [-8,8]. Regression predictions are converted
back to native target units at the public prediction boundary.

The four arms are:

1. `base`: this state-only readout, unchanged.
2. `state_correction`: base plus a state-only correction.
3. `feature_correction`: base plus a state-and-F correction.
4. `permuted_correction`: base plus a state-and-permuted-F correction.

Corrections are 32-unit SiLU scalar MLPs with zero-initialized final weights and
bias, otherwise the same optimizer, epochs and batch budget. The state-only arm
pads its F coordinates with zero, so all correction arms have equal parameter
counts. Direction corrections are added to the frozen base logit; regression
corrections are added in the base fit's standardized target units. The base is
never updated by correction fitting.

For correction training, obtain base offsets out of fold using two whole-chain
nuisance folds within the allowed readout-fitting pool. Each nuisance base fits
its own input/target statistics; convert its outputs to native units before
assembling offsets. Convert regression offsets to the enclosing correction fit's
coordinates: `(nuisance_native_prediction - enclosing_mean) / enclosing_scale`.
Its targets use the same enclosing mean/scale. Direction offsets are logits,
never probabilities. The independent projection pool is unchanged. Fit the final
base on all allowed fitting rows; the possible cross-fit-to-refit difference is
a limitation, tested out of sample rather than assumed harmless.

For each arm and endpoint choose shrinkage from (0, 0.25, 0.5, 1) by summed held-row
loss across three whole-chain selection folds in the readout pool. Every selection
fold repeats the complete base/nuisance/correction fitting process without its
held chains. Shrinkage zero is the first tie choice and is exactly the no-correction
prediction. Final models repeat fitting on the complete readout pool with the
selected shrinkages. No hyperparameter other than this fixed shrinkage grid is
searched. Inner-selection MSE uses each selection-training fit's target scale,
so its pooled criterion is the sum of fold-standardized held-row losses. Outer
MSE uses the one final readout-fitting scale per endpoint, shared across all arms
and both cohorts. The budget is 48 scalar base fits and 48 scalar correction fits.
The calibrated label residual is weighted-orthogonal to the frozen prediction;
its projection onto unresidualized jumps need not remain orthogonal. There is no
claim of removing dependence on the prediction or on all of S from the projected
endpoint. Equal parameter counts do not imply equal effective capacity.

F is jointly deranged within each complete sequence before any sampling or
censoring, using the existing derangement function. Training uses seed 20261031;
inner selection and outer evaluation use seed 20261032. Retain both sampled
placebo arrays during extraction, so inner selection uses the same full-sequence
donor population as outer evaluation. It is a noncausal negative control, not a
deployable predictor. All allowed folds keep complete sequences and chains.

## Evaluation, family control and advancement

Save the complete fit and selected shrinkages before either outer evaluation.
Evaluate every observed post-warmup row on B and the nonreserved train holdout.
Primary stratum is quiet class 3. Also report all rows, true scored-mask rows,
each class and the existing event-distance strata. Save eligible, observed and
censored counts for all rows, quiet class 3, scored rows and each class. Censored
rows have no assignable finite event-distance bucket; account for them separately
rather than pretending their future distance is observed.

Pool loss sums and counts by complete known chain. Use 10,000 shared paired
whole-chain bootstrap draws, seed 20261031. An endpoint qualifies only if, in
**both cohorts**, feature correction beats each of base, state correction and
permuted correction on the primary stratum, with positive point gains and lower
bounds above zero. Use lower quantile 0.00625 (=0.05/8) and upper quantile 0.99375:
Bonferroni over four endpoints times two cohorts. The three required comparisons
within a family are intersection-union requirements; these are not claimed to be
24 simultaneous confidence intervals. Empty populations, fewer than two
contributing chains, constant primary targets, and numerically constant paired
bootstrap differences fail closed for the affected endpoint/comparison. Define
numerically constant as a draw range no greater than 64 float64 epsilons times
`1 + abs(point_gain)`. Save primary target minima/maxima to check this directly.
All-row losses must be no worse than both base and state correction in both
cohorts. Record each condition, including negative and zero-shrinkage outcomes.

A pass only earns a separately frozen, cross-fitted competition-target correction
screen. It does not establish a deployable score gain. That screen must precede
matched-seed confirmation, true nested full-pipeline training, export/runtime
checks and any proposed upload. If no endpoint qualifies, those stages are NOT
RUN; no additional probe recipes are improvised on these outer results.

## Engineering and evidence

Test the public fit/predict, projection, partition and result-aggregation seams:
zero-shrinkage identity, baseline immutability, fit-only statistics, chain-isolated
nested offsets, separate endpoint losses, recoverable synthetic signal, strict
next-event targets/censoring, full-sequence placebo behavior, weighted projection
recovery, paired chain intervals, and fail-closed gates. Reuse the existing causal
prefix and state extraction tests. Freeze source hashes; reject existing output
directories; verify hashes again after evaluation; independently reaggregate the
saved chain-loss archive before reporting.

Use the RTX 5090, FP32 with TF32 disabled, two CPU threads and a 15% per-process
GPU memory cap. Run heavy jobs through `blade-testlock`. Keep fit/loss/report/log
receipts, remove only own unneeded rebuildable artifacts when safe. No public
code, data, predictions, submission or irreversible team action is authorized by
this protocol.
