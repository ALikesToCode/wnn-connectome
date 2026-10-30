# Score-gap audit and causal hard-example gate

Question: why does held-out weighted Pearson remain near 0.68 rather than 1,
and is there a measurable correction? A score of 0.68 is not 68% accuracy.
Model agreement and failed experiments do not identify the irreducible error.
This audit will separate verified implementation behaviour from prediction error.

## Fixed audit

Check the supplied metric specification against both local metric functions,
including predictions equal to the clipped labels (must score 1) and their
negatives (must score -1). Reproduce complete-sequence inference on a trained
export against FP32 PyTorch and check sampled parquet-to-array alignment.
For the normal-weight control, measure target-wise correlations, clipping,
the residual variance after the best affine fit (exactly 1-rho squared), and
error concentration by tick class. The affine fit on the evaluation labels is
an explanatory decomposition, never a deployed fit or a noise estimate.

## Fixed correction screen

Use the existing final `hardctl_s0` and `hard25_s0` checkpoints. Do not retrain
either one. Both exclude valid A/B and the standard 400-sequence train holdout.
They still inherit the existing teacher and research-selection limitations.

Fit a gate on scored valid-A rows only. Exclude A sequences whose known recording
chain touches B or the 400-sequence train holdout. Evaluate all B and the 200
previously screened train-holdout sequences once after fitting. Exclude the
200 R17 reserved IDs from this run.
B is a reused research screen, not an unbiased final test.

Let p0 and p1 be the clipped normal and hard-only predictions. The deployable
candidate is p0 + clip(g(X through t), 0, 1) * (p1-p0), separately per target.
Features contain only current/past information: both normal predictions and
their absolute values, both prediction differences and their absolute values,
log1p age since the last i0/i1 price-block event (age t+1 before the first event),
current event flags, trailing-64-row event rates and mean absolute price-block
changes, log1p current mean absolute volume-block values, and eight current a
columns. Use an intercept; standardize other features on A only and clip them
to [-5, 5]. No full-sequence tick estimate, label, future row or scoring mask
enters the inference features.

Fit the linear gate by weighted least squares for y-p0 on (p1-p0) times the
features, with w=abs(clipped y). Ridge penalty is 0.01 times the mean diagonal
of the non-intercept Gram matrix; do not penalize the intercept. Use a fixed
1e-12 diagonal numerical stabilizer. Apply the clipped gate at inference.
No hyperparameter selection. Controls are p0 and a constant convex blend whose
single coefficient per target minimizes the same A weighted squared loss.

Pass requires B mean gain at least +0.001 against BOTH controls, nonnegative
target-wise gains, positive lower 95% paired known-chain bootstrap bounds
(10,000 draws, seed 2026103018), 200-sequence train-holdout P3 mean no worse than either
control, and class-3 B correlation no worse than the normal control. Failure
parks this gate with no feature/penalty/threshold sweep or upload. A pass only
permits a separately specified replication and trained runtime/parity checks.

Report the hard-only model as context, and a label-informed per-row convex
mixture as a noncausal diagnostic. The latter minimizes row squared error;
its correlation is not a universal upper bound on other routers or models.
Report gate usage and target-wise scores. No submission from an oracle.

Prediction before running: the causal gate will mostly retain the normal model,
with B gain between -0.001 and +0.001, and fail the +0.001/both-controls gate.
This is a test of rescuing the specific hard-example specialist, not a general
test of whether the next event is predictable.

## Interpretation discipline

For each target define the metric-weighted distribution Q by weights abs(Y)
over scored rows, where Y is clipped. The best unconstrained causal squared-loss
prediction is E_Q[Y|history], equivalently E[wY|history]/E[w|history] when the
mask is included in w. Its maximum possible squared correlation is
Var_Q(E_Q[Y|history])/Var_Q(Y). We do not know that conditional distribution.
The remaining error of a fitted model mixes misspecification, estimation,
distribution shift and any irreducible conditional variation. Do not call all
of 1-rho squared noise, or call 98.6% shared ensemble error irreducible.

Partition correction before fitting: the standard 400 holdout IDs contain all
200 R17 reserved IDs and all 200 R17 screening IDs. The original protocol's
400-sequence evaluation conflicted with protecting the reserved half. Resolve
that conflict by evaluating only the screening half, with unchanged accuracy
thresholds, and retaining all 400 chains in the A exclusion. Prior experiments
already evaluated the full 400, so R17's reserved half is not historically
untouched. No new gate fit or held-out measurement preceded this correction.
