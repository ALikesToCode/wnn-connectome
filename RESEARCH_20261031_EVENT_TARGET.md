# Signed-event innovation to competition targets — preregistration

## Entry condition and scope

The independently verified signed energy-size endpoint in
`runs/residual_event_20261031/result.json` passed. Its result SHA256 is
`b1ef55603f0d1827e3df307e318f44869b8cf831f80b7cbf90cace6db558b71a` and fit SHA256 is
`6b55dd62cb89cffb2fe49c196e6e9be6deef78688a9d1a36e91dc53562d4ee62`.
This protocol is frozen before fitting any competition-target calibration or
opening its outer scores. No direction or target-aligned event head is reused.
The previous surrogate successes/failures are not revised by this screen.

Question: can the passed signed-event correction improve actual target forecasts
beyond the frozen backbone and a matched state-only calibration? This is one
fixed downstream recipe, not a ridge, feature, shrinkage or seed search.

## Data and strictly out-of-fold event features

Reuse the exact saved B, nonreserved holdout, projection-only A and readout A
sequence IDs and known-chain boundaries from the passed run. Keep the energy
axis fitted solely on the 166 projection sequences. Fit target calibrators only
on the 656 readout sequences. Never access projection-pool competition labels
for this fit. These are reused research cohorts, not independent transfer data.

Collect the same 256 uniformly selected rows per readout sequence, with seed
20261030; the same observed-next-event filtering yields the event fitting pool.
Count omitted censored rows. Competition-target calibration also uses this
observed fitting pool, but evaluation includes **all** post-warmup rows, including
terminal rows without an observed next event. This training-population difference
is an explicit limitation, guarded by complete-population evaluation.

For each of the three fixed whole-chain readout folds, fit a signed-size event
pipeline on the other two folds only: one state-only 64-unit scalar MLP, its two
whole-chain nuisance fits, and one 32-unit zero-initialized state-plus-F correction
fitted against the nuisance offsets. Use the exact passed optimizer, 20 epochs,
batch 2048, seed 20261031, input clipping and native-unit conversions. Keep the
feature shrinkage at **0.25**, as frozen by the previous experiment. There is no
new shrinkage selection. This requires 9 scalar base and 3 scalar correction fits.

Generate held-fold event features for every sampled fitting row:

- m: the native-unit state-only signed event forecast;
- d: 0.25 times the native-unit feature-correction output;
- d_perm: the same trained feature-correction head with F jointly deranged over
  its complete sequence before sampling (seed 20261032), while S remains aligned.

Thus no calibration-fitting row's chain trained the event models that produced
its features or their normalization. The fixed independent energy axis is shared.
For outer predictions use the already saved final base/feature size heads from
the passed run; do not refit those final heads. Cross-fit-to-final-refit shift is
again a limitation, not assumed harmless. The placebo is noncausal and is only a
negative control, never a deployable candidate.

## Fixed target calibration and controls

Let P be the clipped two-target backbone output already contained in S. For each
target separately, fit its residual `clip(Y) - P` using weights
`true_is_scored * abs(clip(Y))` on sampled readout-A rows. The three designs are:

- `state`: [S, m, 0];
- `feature`: [S, m, d];
- `placebo`: [S, m, d_perm].

Use weighted fitting-only means/scales, replace near-zero scales by one, and clip
standardized inputs to [-8,8]. Fit an intercept plus ridge slopes with penalty
**0.1** on the normalized weighted normal equations; the intercept is unpenalized.
No tuning, early stopping, rescaling or validation-dependent refit. Predictions
are P plus this correction; the metric clips them to [-2,2]. The fourth arm,
`backbone`, is unchanged P. Save all models, normalization, OOF lineage, hashes
and fitting weights/counts before either outer cohort is evaluated.

This tests a fixed linear readout of the new event feature. Failure closes this
recipe, not every possible nonlinear use of signed-event predictions. A pass is
still relative to these frozen-backbone controls, not proof of superiority to
all existing production fine-tunes or independent full-pipeline validation.

## Exact metrics and advancement

Evaluate every post-warmup row from sequence reset. Primary B scoring uses the
true scored mask and the exact mean of two dataset-global weighted Pearson
correlations after float32 clipping. Train-holdout primary scoring uses the
existing P3 soft mask, because its true scored mask is unavailable; label it a
**proxy metric**, not organizer-mask performance. All-row guards use abs(clipped
Y) without a mask. Quiet class 3 is an evaluation-only primary-weighted diagnostic.
No class labels, masks, P3 values, future targets or sequence identifiers become
inference features.

Save six metric moments per target, arm, stratum and sequence; aggregate by whole
known chain, then pool moments before computing correlations. Never average
per-sequence or per-chain correlations. Use 10,000 shared whole-chain bootstrap
draws with seed 20261031. Compare feature against backbone, state and placebo.
For each cohort use the [0.025, 0.975] paired-gain interval: Bonferroni across the
two cohorts, with the three comparisons as an intersection-union requirement.
These intervals remain conditional on prior research/feature selection.

The recipe advances only if all conditions hold:

1. Feature improves mean primary B WP over state by at least **0.0005**.
2. Every primary comparison has positive point gain and positive lower bound
   in both B and the P3 holdout proxy.
3. On both cohorts, neither target's primary WP decreases against state or
   backbone; all-row mean WP and quiet-class-3 mean WP likewise do not decrease.
4. Weights/target/prediction variances and contributing-chain counts support
   every required score; missing/nonfinite evidence fails closed. Numerically
   constant bootstrap contrasts use the previous 64-epsilon degeneracy rule.
5. Independent reconstruction of archived sequence/chain moments, intervals and
   the decision agrees, and all relevant tests pass.

A pass earns matched-seed confirmation and a separately frozen, genuinely
fold-isolated full-pipeline test against the best eligible production analog.
No submission is authorized by this screen. A failure means no further fitting,
backbone/teacher training, outer-score tuning, export or upload for this recipe.

## Engineering and receipts

Test scalar feature recovery, weighted ridge residual fitting, out-of-fold event
lineage, unchanged-backbone behavior, causal prefix/reset invariance, future/mask
noninputs, scored versus all-row/P3 conventions, exact pooled metric moments,
paired-bootstrap decisions and corrupted-archive rejection. Reuse the tested
causal extractor and scalar-head APIs without changing the passed-run sources.
Freeze all new source and input-artifact hashes before fitting. Reject an existing
output directory. Keep checkpoints, row/chain moment archives, reports and logs.

Use the RTX 5090 under the same 15% memory cap and two effective BLAS/OpenMP
threads. Heavy commands run through `blade-testlock`. No external data/code
sharing, public upload, team action or history rewrite is part of this protocol.
