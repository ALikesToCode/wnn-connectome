# Why the local score is near 0.68

The audit found prediction error concentrated in the largest tick class, not
a scoring or streaming fault in the paths checked. It also found overstrong
claims about a causal ceiling and a reused validation partition. Those claims
are corrected. A new input-only specialist gate was tested and failed its
predeclared promotion rule. There is no verified model fix that closes the
remaining gap, and first place has not been achieved.

## What 0.68 and 1 mean

The supplied `pack/wnn_connectome_starterpack/METRIC.md` specifies two separate,
dataset-global weighted Pearson correlations, averaged after clipping targets
and predictions to [-2, 2]. Weights are the absolute clipped target on scored
rows. The score is not the fraction of correct predictions.

A target's correlation is 1 only when the clipped predictions are a positive
affine function of the clipped labels on its nonzero-weight rows. This is
perfect tracking, not necessarily numerically identical predictions. Both
targets must achieve that for the average to be 1.

For the freshly reproduced normal-weight control:

| Target | Weighted correlation | Residual fraction of weighted target variance after best affine fit |
|---|---:|---:|
| t0 | 0.680015560 | 53.7579% |
| t1 | 0.686426161 | 52.8819% |

The last column equals 1 minus the squared correlation, verified numerically
within 7e-16. It measures what these predictions leave unexplained. It is not
an estimate that 53% of the target is irreducible noise. Affine coefficients
in this diagnostic use evaluation labels only to describe the residual; they
were not used in the deployable gate or reported as an out-of-sample correction.

In general, the squared-loss optimum given an observed history is its
conditional target mean. The [Stanford conditional-expectation derivation](https://web.stanford.edu/~rjohari/teaching/notes/226_lecture5_prediction.pdf)
separates uncertainty remaining given the inputs from approximation error.
With this metric's outcome-dependent weights, apply that argument to the
weighted distribution: f*(H)=E[wY|H]/E[w|H]. Its maximum squared correlation is
Var_Q(E_Q[Y|H])/Var_Q(Y), where Q is the metric-weighted distribution. This
weighted extension follows from changing measure and the variance decomposition;
it is not a measured Connectome ceiling. We do not know that conditional mean
or conditional variance, so the present results cannot tell us the best
possible score or prove that 1 is unattainable. Nonzero conditional variance
would prevent perfect tracking even by the population-optimal predictor.

## Checks that passed

- Six complete sequences (first, middle and last of train and valid) match
  source parquet features and targets exactly after float32 conversion. IDs,
  step order and warmup flags agree; validation masks also agree. This is a
  sample audit, not an exhaustive check of every row.
- A trained `gru128_ens6e6` CPU export was replayed on validation sequences
  0, 1 and 0 again, with the actual per-row callback. Maximum disagreement
  against FP32 PyTorch is 5.364418e-6; maximum target-wise score disagreement
  is 2.264832e-7. Warmup behaviour and output shape/dtype pass. The repeat of
  sequence 0 is bitwise identical after resetting through sequence 1.
- Both metric implementations agree on all scored B rows within 1.12e-16.
  Feeding the clipped labels as predictions gives exactly 1 for both targets;
  negating them gives -1. These are scorer checks, not usable models.
- Only 0.00505% / 0.00233% of the control's scored predictions are clipped,
  versus 3.4407% / 3.4059% of targets. The checks provide no evidence that a
  missing scale factor or clipping bug explains the large correlation gap.

## Where this model misses

Mean over the two targets, using the same freshly reproduced control and
its global affine residuals:

| Tick class | Within-class correlation | Metric weight share | Affine residual squared-error share |
|---|---:|---:|---:|
| 0 | 0.806238 | 26.59% | 15.91% |
| 1 | 0.775373 | 16.60% | 10.70% |
| 2 | 0.734947 | 7.93% | 5.50% |
| 3 | 0.429772 | 48.88% | 67.90% |

Class 3 is therefore a measured concentration of this model's weakness. Class
labels here use the existing full-sequence tick estimate for analysis only;
they are not gate inputs. The earlier behaviour audit further localized error
to quiet stretches, and its future-informed regression rose from about 0.682
to 0.840 when given the actual next i0 price-block change. That is evidence of
an association with missing future-event information, not evidence that all of
that event is unpredictable or that its gain can be transferred to inference.

## Fixed causal correction: result

The protocol was committed at `c454a93`, its partition conflict was corrected
at `303a19e` before fitting, and the implementation was committed at `923e8be`.
The corrected protocol excludes the R17 reserved IDs from this evaluation.
No feature, ridge penalty, threshold or checkpoint was selected on the result.

The normal and hard-only GRUs were frozen. The gate fitted 26 causal features
plus an intercept on 1,572,866 scored rows from 822 valid-A sequences, after
purging 114 A sequences whose known chains touch B or the full train holdout.
It was evaluated once on 937 B sequences and 200 previously screened train
holdout sequences. Inference features use current/past inputs and predictions;
they contain no labels, full-sequence tick estimates or scoring masks.

| Predictor | Masked B | P3 train holdout, 200 sequences |
|---|---:|---:|
| Normal control | 0.683220861 | 0.679373902 |
| Constant blend fitted on A | 0.683220861 | 0.679373902 |
| Causal specialist gate | 0.683426823 | 0.678681168 |
| Hard-only specialist | 0.676053754 | 0.666377353 |
| Label-informed per-row convex mixture, diagnostic only | 0.723157334 | 0.719324754 |

The fitted constant coefficients are both zero: A selects the normal control.
The causal gate uses mean specialist weights of 6.55% / 7.91% on B and puts
more than half the mixture on the specialist on about 2.1% of rows. B target
gains are +0.000337426 and +0.000074499. The mean gain is **+0.000205963**;
its 10,000-draw paired whole-chain 95% interval is
**[-0.000086531, +0.000514966]**, with 902 known B chains. The 200-sequence
train-holdout mean change is **-0.000692734**. Class-3 B changes only from
0.429772 to 0.429790.

Both comparisons fail the required +0.001 gain, positive lower interval and
nondecreasing train-holdout score. The target-wise and class-3 guards pass.
The final decision is **FAIL**. Park this fixed gate; no sweep, replication,
production packing or upload follows. These holdout numbers use 200 sequences
and must not be compared directly with the earlier 400-sequence scores.

The label-informed mixture selects its weight using the true target on each
row. It demonstrates disagreement that an oracle can exploit, not a usable
router. Its correlation is not a universal upper bound on other gates or
models. The earlier +0.004 to +0.008 estimate concerned a particular hardest-
quartile switch; it was not the maximum value of any possible router.

## Corrections to the earlier diagnosis

1. The 98.6% shared-error statistic is an exact ensemble decomposition for the
   fitted members. Shared teacher/objective history makes these tests related.
   It does not prove 98.6% irreducible error or a ceiling at 0.68.
2. The earlier first-half/second-half member-selection probe used first-half
   labels. They are not revealed by the inference interface. That temporal
   diagnostic is not a deployable causal router and cannot rule out input-only
   routing; the new experiment tests one such input-only gate directly.
3. The standard 400-sequence holdout contains exactly the R17 screening 200
   and reserved 200. Later experiments evaluated all 400. Calling the latter
   historically untouched is incorrect. This run excludes them, but cannot
   undo prior selection exposure or turn the remaining screen into a fresh test.
4. The privileged-residual conditional-mean argument needed the target-dependent
   weights. Its corrected weighted expression is recorded in that report.

The existing behaviour, hard-example and residual reports now state these
limits. Their measured numbers and original pre-run predictions are retained.

## What a real improvement still requires

The next useful result must predict the control's residual from information
available before the target is realized, particularly on class-3 quiet rows,
and transfer to another period without sacrificing the other rows. A new
signal should first show incremental value beyond the current prediction or
state; the current gate did not meet that test. More agreement between models,
training fit, or a future-informed oracle score is insufficient evidence.

For an honest performance estimate, retrain the complete teacher/student/
calibration pipeline inside known-chain-separated outer folds, and keep model
selection inside the inner folds. Existing repeatedly examined data must still
be labelled reused research data. A genuinely new period or the organizer's
hidden evaluation is needed to resolve temporal transfer. Sequence IDs alone
do not establish chronological order. No such retraining or new-period result
is claimed here, and no verified route to a score of 1 has been found.

## Verification and receipts

Sixteen focused metric/gate tests pass, including causal-prefix invariance,
event-age/window/reset behaviour, unseen synthetic regime recovery, degenerate
experts, invalid inputs, exact grouped metrics and failed decision guards.
Ruff passes. An independent reconstruction of scores, class metrics, paired
chain intervals, partitions, 17 source hashes and the decision agrees within
1.194900e-15. The full repository suite was not run; production inference and
training code were unchanged.

Evidence is in `runs/score_gap_20261030/`: `integrity.json`, `fit.json`,
`partitions.json`, `result.json`, `moments.npz`, `independent_check.json`,
`independent_check.py`, `tests.xml`, both execution logs/receipts,
`research_receipt.json`, and `comparison.html`. The first gateway search
returned unrelated cached material and was excluded; the targeted primary
source supports the statistical argument, not a financial prediction claim.
The integrity and screen jobs completed in 7.3s and 54.4s; service memory
peaks were 1.8G and 2.8G. New Python files are 118, 222, 110 and 112 lines.
No large new cache or export was created, no submission was made, and nothing
was pushed. The public leaderboard was not rechecked during this audit.
