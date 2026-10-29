# Signed-area screen outcome

The fixed screen failed. Both evaluation cohorts lose correlation versus the frozen
baseline, and neither passes any of the gain or confidence-interval gates. Park this
64-transition, four-coordinate-per-instrument basis. No recurrent training, window or
projection search, export or public submission follows from this result. The three
remaining submission slots stay reserved; the top-three goal remains unachieved.

The [protocol](RESEARCH_20261029_AREA.md) was committed as `5a4ccc1` before results and
remains immutable. Implementation `f981b31` completed the GPU screen at
2026-10-29 07:09:58 UTC in 42.23 seconds, with peak allocated GPU memory 495,063,552
bytes. This is diagnostic runtime, not a submission-speed benchmark.

## Measurements

| Readout | Evaluation 0 | Evaluation 1 |
|---|---:|---:|
| Frozen baseline | 0.6579856541 | 0.6576376255 |
| Common features | 0.6565789468 | 0.6571689020 |
| Signed area | 0.6568422913 | 0.6571633097 |
| Symmetric endpoint products | 0.6574041378 | 0.6572153042 |
| Shuffled increment order | 0.6562237533 | 0.6572773359 |
| Hidden-state products | 0.6565852704 | 0.6576376255 |

| Signed-area contrast | Evaluation 0 gain [95% interval] | Evaluation 1 gain [95% interval] |
|---|---|---|
| Versus baseline | -0.0011434 [-0.0040735, +0.0017840] | -0.0004743 [-0.0009757, +0.0000018] |
| Versus common features | +0.0002633 [-0.0005126, +0.0010122] | -0.0000056 [-0.0001667, +0.0001596] |
| Versus symmetric products | -0.0005618 [-0.0023014, +0.0011600] | -0.0000520 [-0.0002400, +0.0001351] |
| Versus shuffled order | +0.0006185 [-0.0003780, +0.0016467] | -0.0001140 [-0.0003732, +0.0001199] |
| Versus hidden products | +0.0002570 [-0.0008739, +0.0013330] | -0.0004743 [-0.0009757, +0.0000018] |

Every interval crosses zero. The fixed +0.002 baseline gain and +0.001 control gains
fail in both cohorts. Target 0 loses 0.0006301 and 0.0009486 respectively; target 1
loses 0.0016567 in evaluation 0 and is unchanged in evaluation 1. Thus the per-target
loss gate also fails. The descriptive pooled gain is -0.0009284 and cannot rescue
either cohort under the pre-registered rule.

These are different sampled fitting-train cohorts from earlier diagnostics, so their
absolute scores are not directly comparable with B or previous sampled-cohort scores.
The result rejects this explicit representation and readout; it does not establish
that all path signatures, other projections, or end-to-end recurrent mechanisms fail.

## Provenance and checks

The 9,027 eligible fitting sequences exclude the 400-sequence holdout, 156 additional
fitting sequences linked to that holdout, and all 1,024 sequences from the prior prefix
cohorts and their known chains. Four new 256-sequence cohorts have 203, 204, 215 and
192 known chains. Their IDs, chain assignments and sampled-row hashes exactly match
the independent metadata check made before inference. No validation labels or
train-holdout scores were used.

Independent synthetic geometry checks compare the implementation with an explicit
sum over ordered pairs, a closed-form temporal-area formula, and reversal/endpoint/
quadratic-covariance invariants. The largest discrepancy is 2.7e-13. The implementation
also passed 37 focused CPU tests and Ruff before the GPU run. Independent static review
found no material defect in the three source modules. The four changed source and test
files are under 500 lines. The full suite at `f981b31` passed all 829 tests
in 218.38 seconds with two existing warnings (NumPy array writability and LightGBM
sliced-array memory use). All 30 recorded source hashes and the saved-array artifact
hash match the GPU receipt. The final verification receipt records these checks.

Evidence retained under `runs/r10_path_area/`:

- `plan.json`, `research_receipt.json`: fixed protocol hash, primary sources and retrieval gaps.
- `independent_geometry.json`, `independent_cohort_audit.json`: pre-run checks.
- `focused_checks.txt`, `full_suite.log`, `verification.json`: verification evidence.
- `screen.preflight.json`: IDs, rows and source/projection hashes before inference.
- `screen.json`, `screen.npz`, `screen.log`: outcomes, SVD matrices, fold-specific PCAs,
  permutations, sampled packets, coefficients, CV choices, moments and selected-input hashes.

The frozen backbone already trained on the evaluation sequences. This remains a
fitting-data screen, not independent generalization evidence. Known chain links are
incomplete, P3 approximates the unknown scoring mask, and intervals condition on the
fixed row sample while omitting wider research-selection uncertainty.
