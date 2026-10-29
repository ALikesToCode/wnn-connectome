# Retention of a refreshed teacher's increment

The three paired ENS6R training runs failed their score gate. That recipe remains
closed. This diagnostic asks whether the added teacher direction is specifically
missing from the students, rather than inferring a universal capacity limit from
larger total imitation loss. It performs no optimization or validation selection.

## Research basis and limits

[Cho and Hariharan, ICCV 2019, sections 5.1-5.3](https://openaccess.thecvf.com/content_ICCV_2019/papers/Cho_On_the_Efficacy_of_Knowledge_Distillation_ICCV_2019_paper.pdf)
distinguish failure to imitate a teacher from successful imitation that does not
improve the task metric. Their evidence concerns image classification, not this
weighted sequence regression. [Nagarajan et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/12d286282e1be5431ea05262a21f415c-Paper-Conference.pdf)
find structured deviations even with equal-capacity students and teachers, and
analyze gradient-descent bias in linear regression. These results motivate
measuring the direction of the deviation; they do not prove that reducing it will
improve this GRU, AdamW trajectory or unseen-period correlation.

The knowledge gateway supplied relevant primary excerpts but reported partial
coverage because Mintlify failed. The two primary PDFs were then retrieved through
the gateway's Exa content tool. No external private data or current competitor
solutions were requested. Earlier feature-KD, OOF and teacher-portfolio failures
are not being repeated.

## Protocol fixed before extraction

Use the common 10,207 fitting sequences, excluding the standard 400-sequence
holdout. With `chain_ids_m2.npy[:10607]`, permute the unique fitting-chain IDs with
seed 20261029 and divide alternating IDs into two banks. Sample 128 sequences
without replacement from each bank with seeds 20261030 and 20261031, then sort.
The cohorts share neither sequence nor observed chain IDs. Their index SHA256s
are `ad4d37a835ecba89e5d2d426095fa2db823d4ec750805c923befe6d39c23c0df` and
`5f45ee40f3b11c8c11066162b8276303935117adbb57f933b017b4e36d2bfa9e`.
Agreement is fitting-cohort reproducibility, not generalization.

Use the two saved GRU256 teacher checkpoints and all three matched pairs of
ordinary ENS6/ENS6R GRU128 checkpoints. Verify paired configurations, normalization
buffers and training recipes. Reconstruct the missing teacher packet with the
original order:

`G = fp16(0.5 * G256_ENS + 0.5 * G256_LA16)`

`T0 = clip(ENS6, -2, 2)`

`T1 = clip(fp16(0.5 * T0 + 0.5 * clip(G, -2, 2)), -2, 2)`.

Run frozen FP32 causal inference from sequence start, retaining state between
1,000-row chunks, with TF32 disabled. Preserve raw student outputs for MSE
diagnostics. Form float32 weights `abs(clip(Y)) * (P3 + .05)`, exclude the first
99 rows, then accumulate per-sequence joint moments in float64. Pool mass over
rows, rather than averaging per-chunk ratios. Do not rebuild full prediction caches.

For each target, cohort and seed define `d=T1-T0`, `u=S1-S0`, `e0=S0-T0`, and
`e1=S1-T1`. Verify `u=d+e1-e0`. Remove the same weighted affine span `[1,T0]`
from every vector. For the residuals D, U, E0, E1, report:

- `beta = <U,D> / <D,D>`: retained increment coefficient;
- `ai = <Ei,D> / <D,D>` and the identity `beta = 1 + a1 - a0`;
- `a1^2 * <D,D> / <E1,E1>`: refreshed imitation error along the increment;
- raw and residualized imitation RMS, teacher-increment RMS, and orthogonal
  student-change RMS;
- all three within-teacher seed-pair projections onto D, for both teacher families.

Controls use the first two sampled sequences, full causal prefixes, replayed at
batch sizes two and one. Compare these with their extraction-batch predictions.
Raw model outputs must agree within max absolute error 2e-5. Record per-target RMS
errors before and after teacher-packet rounding; use the largest as the numerical
error for the materiality gate. Synthetic perfect transfer must give beta=1, no
change beta=0, and zero non-affine increment an undefined ratio. Bootstrap observed
chains 1,000 times with fixed seed 20261029; intervals are conditional on these
fitting cohorts and checkpoints, and do not determine the gate.

Advance only if BOTH targets in BOTH cohorts have increment RMS above
`max(.001, 10 * numerical_error)`, seed-mean beta below .5, seed-mean a1 below -.5,
and mean explained fraction at least .25. At least two of three seeds must meet
all three coefficient/fraction thresholds individually. The mean deficit
`1 - mean(beta)` must exceed twice the largest absolute within-teacher seed-pair
projection. Reject degenerate moments or failed numerical controls.

Passing only justifies considering one matched continuation from existing ENS6
students, against an ENS6 continuation control. A separate protocol and score
gate are required before training. Failing keeps compression training closed.
No result here authorizes a submission or establishes a recoverable score gain.

## Measured result

The extraction ran from committed source `e7480ec`, after protocol commit
`1777816`. Both cohort hashes match the declared values. All eight models remained
unchanged. Duplicate replay was bit-identical; the largest raw prediction difference
between extraction/replay batch sizes was 1.43e-6, below 2e-5. The larger effect of
fp16 rounding is retained in the numerical-error estimate: 3.73e-6 and 4.50e-6 RMS.
The run took 16.53 seconds and used 1.43 GB peak GPU allocation.

| Fitting cohort / target | Increment RMS after affine removal | Mean retention beta | Mean refreshed-error projection a1 | Mean error fraction along increment | Qualifying seeds |
|---|---:|---:|---:|---:|---:|
| 1 / t0 | 0.047140 | 0.339575 | -0.675181 | 26.370% | 1 of 3 |
| 1 / t1 | 0.047145 | 0.329398 | -0.668255 | 25.459% | 1 of 3 |
| 2 / t0 | 0.043016 | 0.337499 | -0.652574 | 24.650% | 1 of 3 |
| 2 / t1 | 0.042368 | 0.337424 | -0.660732 | 24.820% | 1 of 3 |

The teacher increment is material and the paired change retains approximately
one-third of its coefficient after shift/scale effects are removed. This is a
geometric coefficient on fitting rows, not a fraction of predictive alpha. The
retention deficit exceeds twice the measured within-teacher seed projection in
all four cells. The paired coefficient identity reconstructs to 5.56e-17 or better.

**The continuation gate fails.** Only seed 0 clears the 25% error-fraction criterion
in each cell; seeds 1 and 2 range from 22.43% to 24.43%. Cohort 2 also falls below
the required mean fraction for both targets. The thresholds are not relaxed after
measurement. No continuation, new seed, fine-tune, export or submission follows.
The result identifies a reproducible missing teacher direction but does not show
that correcting it improves generalization, or prove that model capacity caused it.

Whole-chain bootstrap intervals use 127 and 126 observed chains, respectively.
Their conditional mean-beta intervals lie roughly between 0.316 and 0.359. They
do not replace the fixed gate or account for selection among past experiments.

Artifacts: [full report](runs/r9_retention/retention_v1.json),
[per-sequence moments](runs/r9_retention/retention_v1.moments.npz),
[run output](runs/r9_retention/retention_v1.log), and
[decision receipt](runs/r9_retention/gate_result.json). Checkpoint hashes, recipes,
cohort IDs, bootstrap outputs and replay controls are retained in the report.

## Official standing remains below the goal

A fresh HTTP-200 retrieval of the official
[leaderboard](https://wundernn.io/connectome/leaderboard), with cached responses
disabled, at 2026-10-29 04:35 UTC shows `alikestocodes` at rank 92, score 0.66404.
Third place is 0.67387, a gap of 0.00983. The
[retrieval receipt](runs/r9_retention/leaderboard_snapshot.json) is retained.
No official submission was made during these diagnostics. The top-three goal
remains active and unachieved.

## Verification

At source commit `e7480ecc8d8101fd5ade98ac99212e1a534cdb20`, the complete suite passed
**683 tests in 186.34 seconds**, with the same two existing NumPy/PyTorch and
LightGBM warnings. No source changed during verification; only research-result
documentation followed. Ruff passes for the retention extractor, arithmetic core
and tests. All new files are below 300 lines, and no changed handwritten source
exceeds 1,000 lines.

The 40 focused checks cover literal weighted residualization, perfect/no/zero
increment controls, gate failures from seed variation and orthogonal error,
chain-bootstrap arithmetic, nonfinite and overflowing moments, packet rounding,
fitting-cohort separation, state continuity and preservation of existing outputs.
The existing correlation-row-weight and scheduler fixes also remain covered;
their old open-defect descriptions in DIAGNOSIS.md were corrected.

Evidence: [full-suite log](runs/r9_retention/full_suite.log) and
[verification receipt](runs/r9_retention/verification.json). Production model and
submission artifacts were not changed by these diagnostics.
