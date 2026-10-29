# Fixed causal signed-area screen

## Question and evidence

The best verified public score remains 0.66442, rank 81/5565 at 2026-10-29 06:31 UTC.
The third-place gap is 0.00945. Two daily slots have been used; the remaining three
stay reserved until a candidate establishes a material improvement. This experiment
does not change the submission plan or the failed train-label advancement decision.

The proposed mechanism is an explicit summary of movement order across instruments.
Moving one coordinate and then another gives a different signed area from doing the
same movements in the opposite order, despite identical endpoints. A recurrent model
could already encode this information. The question is whether a fixed, inexpensive
basis makes a useful correction accessible to a frozen model.

The archive audit found no explicit cross-instrument signed-area accumulator among
274 run metadata files and the retained feature implementations. Earlier sol4 lead
features contain endpoint deltas since an event and counts/ages, not temporal
cross-products; their B gain was -0.000327. The rank-16 bilinear input branch uses
current raw/difference products without an explicit integrated path state, and lost
0.000412 B. Private instrument memories and their state product also failed their
gate. These negative results lower expectations without directly testing this basis.
See `storage/scratch/connectome-sol-r4/REPORT.md` under the user's home directory,
`RESEARCH_20261029.md`, and `DIAGNOSIS.md` for those measurements.

[Morrill et al.](https://arxiv.org/html/2006.00873v4) distinguish first-level
displacements, symmetric endpoint products and second-level signed areas. Their
26-dataset classification study finds windowing and augmentation choices consequential:
dyadic/expanding windows outperform sliding/global windows, and most additional
augmentations do not help. This is a mechanism reference, not evidence for our fixed
rolling window or financial regression task.

[Liao et al.](https://arxiv.org/html/1908.08286v4) combine log-signatures with recurrent
models. Their action-recognition ablation improves after adding log-signatures beyond
the path-transformation layer alone. Synthetic SDE and gesture/action tasks differ
from anonymized weighted regression; neither their accuracy nor training speed
transfers to single-row CPU scoring here.

[Glad and Woolf](https://arxiv.org/html/2110.12288v2) study signed areas as an exploratory
lead/lag statistic. They report failures with bidirectional relations, confounding and
window choices. We use signed areas as predictive features only, not evidence of
physical causation or recovered price semantics. The initial broad gateway retrieval
returned irrelevant cached material; the three primary papers were retrieved through
the gateway's Exa provider. An additional IEEE page returned HTTP 403 and was excluded.

## Protocol fixed before reading results

- Freeze `runs/gru128_ens6_e6/last.pt`, SHA256
  `a0c7ac35e914a8c1d49daba1a18ad60fe60d97df0faa64569d1b198709c109cb`.
  Require explicit train-only metadata, no initializer, and the fixed 400-sequence
  training holdout. No recurrent weights are fitted in this screen.
- Select four 256-sequence cohorts, two independent fit/evaluation pairs, from the
  fitting-train pool. Exclude every known chain touching the 400-sequence holdout or
  any cohort of the earlier prefix screen. All four new cohorts must have disjoint
  known chains. Fix selection seed 2026102902 and persist IDs before inference.
- Sample 128 distinct rows uniformly from 99:20000 per sequence. Forward all earlier
  inputs in order with FP32, TF32 disabled, carrying state across 1000-row chunks.
  Fit and score sampled residuals with `abs(clip(Y))*P3*inverse_inclusion`, no floor.
  No valid A/B labels or train-holdout scores may be read.
- Use exactly 64 transitions, raw rows t-64 through t, for each sampled row. Normalize
  raw coordinates using the frozen checkpoint's first 104 feature means/stds. For each
  52-coordinate instrument block, use the top four right singular vectors of the
  corresponding raw-input columns of `inp.weight`; fix each vector's largest-magnitude
  coordinate positive. Save the projection and singular values. This is a supervised
  basis already learned by the backbone, not new observations or a recovered physical
  representation. No projection/window search follows this screen.
- Let q contain the resulting eight coordinates, d[k] = q[k]-q[k-1], and
  z[k-1] = q[k-1]-q[0], for k=1,...,64. Every family shares
  `[1, h2, q[64], q[64]-q[0], time_area]`, where
  `time_area = .5*sum(((k-1)/64)*d[k] - z[k-1]/64)` (eight features).
- **Area treatment:** add the 16 values
  `.5*sum(z_i0[k-1] outer d_i1[k] - d_i0[k] outer z_i1[k-1])`.
- **Symmetric control:** add the 16 endpoint products
  `(q_i0[64]-q_i0[0]) outer (q_i1[64]-q_i1[0])`.
- **Order-shuffled control:** add 16 areas computed after a deterministic per-sample
  permutation of the 64 joint eight-dimensional increments. Preserve simultaneous
  increments and the endpoint; keep the actual common features unchanged. Seed with
  `[2026102902, 3, sequence_id, row]`. Global reversal/sign negation would be an invalid
  control because a fitted linear readout could undo it.
- **Hidden-products control:** add 16 fixed upper-triangle products from eight centered,
  unscaled hidden PCA coordinates. Select 16 of 36 lexicographic pairs without
  replacement using seed 2026102902; refit PCA only on the fitting partition of each
  inner fold, then on the complete fitting cohort for final evaluation.
- **Common-only control:** use the shared design with no extra features. All four
  augmented families have the same width. Every family fits a weighted residual ridge
  with four chain-disjoint inner folds, lambda in [.0001,.001,.01,.1,1] and per-target
  shrink in [0,.25,.5,1], selected by pooled inner-fold residual SSE. No evaluation
  labels affect preprocessing, fit, hyperparameters or model choice.
- Compute global clipped weighted Pearson from per-sequence moments, both targets,
  and paired 1000-resample chain-bootstrap intervals. Each of the two evaluation
  cohorts must show area gain >= .002 versus base, >= .001 versus each of common-only,
  symmetric, shuffled and hidden-products controls, a strictly positive 95% interval
  lower bound versus every control, and neither target worse than base by .0005.
  Pooled or subgroup results cannot rescue a failed cohort.

A pass only earns a separately specified controlled training experiment. It never
authorizes export or submission by itself. A failure parks this fixed basis without
a horizon, projection or ridge-grid search. The backbone already trained on these
evaluation sequences: this is a fitting-data screen, not fresh generalization proof.
Known chain links are incomplete, P3 is a mask proxy, and the intervals condition on
the sampled rows and omit the uncertainty from the broader research process.
