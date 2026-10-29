# Chunk-normalization diagnostic

The top-three goal is open. A fresh provider-mediated retrieval of the official
[leaderboard](https://wundernn.io/connectome/leaderboard) at 2026-10-29 01:31 UTC
shows 0.66404, rank 92, versus 0.67387 for third place. The request disabled cached
responses; the HTTP-200 receipt is
[retained](runs/r7_gradient_horizon/leaderboard_snapshot.json). This is a public
standing, not a private-final result.

## Mechanism and existing coverage

The trainer divides each target's weighted squared-error numerator by its weight
sum within the current batch and chunk. The average of these ratios need not equal
the ratio of population sums. [Cardoso et al., BR-SNIS, section 1](https://arxiv.org/pdf/2207.06364)
establish the general ratio-bias issue for self-normalized importance sampling.
Their independent-sample and bounded-function assumptions do not quantify this
correlated sequence task or clipped AdamW. Their resampling algorithm is not being
proposed here.

The earlier moment-distillation experiment explicitly noted this caveat but changed
the source of magnitude weights, not normalization. Microbatch tests preserve the
existing whole-batch chunk denominator. Neither tests a fixed population denominator.
The initial gateway search returned irrelevant cached excerpts; those were excluded.
Targeted retrieval supplied the primary paper above.

A CPU scan of all 9,480 seed-0 update cohorts found denominator CVs 8.529% and 8.715%.
The target-multiplier correlation is 0.85317, and their ratio has CV 4.692%, so the
change is not exclusively a common per-update scale. Yet class-3 weight share falls
by only 0.1317 and 0.1290 percentage points under current normalization. That does
not establish major class underweighting. The first chunk receives 5% of update
mass but only about 4.682% and 4.667% of global target-weight mass.

## Frozen-gradient screen, fixed before measurement

Use the existing ordinary seed-0 checkpoints after 400 and 9,480 updates, with the
same eight actual 128-sequence batches: the first eight jobs in seed-0 epoch-zero
update order. Reproduce both the sequence permutation and job permutation. Use
all 20 chunks per batch, not selected suffix positions. Fitting indices exclude
the existing 400-sequence holdout. Read no validation data.

For target j, let D_j be the sum of `abs(clip(Y_j)) * (P3 + 0.05)` in the current
supervised chunk. Form elementwise weights in float32 like training. Accumulate
population statistics in float64 over every post-warmup row of all 10,207 fitting
sequences, including sequences omitted by an individual epoch's incomplete batch.
The fixed denominator is `128 * population_mass_j / 10207 / 20`, approximately
13,761.322916 and 13,828.404019. It stays the same for the shorter first suffix;
normalizing that suffix separately would retain a positional reweighting.

Hold model weights fixed and carry current-weight states across chunks, detaching
at the same boundaries. From one shared forward pass, differentiate the two target
numerators separately. Algebraically form local and fixed-denominator gradients;
independent direct-loss derivatives verify both constructions. Repeat the original
loss derivative as a numerical control. Preserve model parameters, buffers, modes,
RNG and existing gradients. Use FP32 with TF32 disabled, as in the preceding audit.

Average signed vectors over all chunks, then batches. Fit one nonnegative common
scale after aggregation: `s = max(0, dot(g_local, g_fixed) / ||g_fixed||^2)`.
Report `g_local - s*g_fixed` relative to `||g_fixed||`, globally and per parameter
block, using the SAME scalar for all blocks. Removing a scalar per chunk would
erase part of the tested mechanism. Also report unadjusted differences and cosines.
Repeat aggregation for the first four and last four batches. Resample whole batches
1,000 times with seed 20261029; these ranges describe this small selected cohort,
not independent validation or historical Adam-update uncertainty.

Controls must pass before interpretation: direct/algebraic loss error <=2e-6 and
each block's reconstruction or repeated-gradient error <=`1e-7 + 2e-5*reference_norm`.
Parameters and buffers must remain unchanged. Save reports, per-batch signed vectors,
source/checkpoint hashes, fitting IDs and exact batch IDs. Preserve failures.

Advance to one matched normalization training screen only if the early checkpoint
has at least one input/GRU block whose scale-adjusted aggregate difference is >=5%,
with the SAME block >=2.5% in both four-batch halves. Each qualifying absolute
difference must exceed 1e-6 and 100 times the largest corresponding repeated-gradient
error. The final checkpoint cannot rescue a failed early screen. These are
prioritization thresholds, not necessary conditions for an optimizer improvement.

This probe does not change training, measure validation gains, select a checkpoint,
or authorize a submission. A positive screen would need a separately declared
matched training comparison, ordinary-model control and transfer checks.

## Separate validation-reporting correction

After valid-A fine-tuning, the existing all-row validation score combines fitted A
with B. It cannot certify B's all-row performance. Expose B-only all-row and per-target
metrics without changing training, then compare existing candidate checkpoints.
This repairs observability; it is not a predictive improvement by itself.

## Results and decision

Both probes ran from committed source `020a8e3`, after the protocol above was fixed.
Each evaluated 160 chunks from eight 128-sequence fitting batches. All reconstruction
and repeat controls passed, parameters and buffers were unchanged, and every repeated
gradient was identical. The largest reconstruction error used 11.78% of its allowed
absolute-plus-relative tolerance. Both runs used about 3.34 GB peak GPU allocation
and took 41.7 seconds. The independently recomputed population denominators match
the earlier CPU scan.

Scale-adjusted signed-gradient differences, as a percentage of the fixed-denominator
gradient norm:

| Checkpoint / block | All eight batches | First four | Last four |
|---|---:|---:|---:|
| Early / input | 0.832% | 1.265% | 0.635% |
| Early / GRU 1 | 0.644% | 0.917% | 0.430% |
| Early / GRU 2 | 0.644% | 0.823% | 0.492% |
| Final / input | 6.974% | 8.575% | 6.701% |
| Final / GRU 1 | 6.387% | 9.050% | 5.886% |
| Final / GRU 2 | 5.215% | 8.210% | 4.830% |

**Reject advancement under the predeclared screen.** No early block meets either
the 5% aggregate or 2.5% half-cohort threshold. The final checkpoint's larger
relative effects cannot rescue that failure; its aggregate gradient norm is also
much smaller (0.00225 versus 0.19664). This bounds the priority of this specific
normalization treatment, not every possible optimizer or late-training change.
No normalization training, seed sweep, fine-tune, export or submission follows.

Raw evidence: [early report](runs/r8_normalizer/early_v1.json),
[final report](runs/r8_normalizer/final_v1.json), their companion checksummed
`.vectors.npz` files, and [decision receipt](runs/r8_normalizer/gate_result.json).
Whole-batch bootstrap ranges remain conditional on these eight batches.

### B-only robustness of existing candidates

Fresh FP32 predictions used the unchanged checkpoints, with TF32 disabled. B has
937 sequences; removing observed recording-chain links to A leaves 826. No new
model was fitted for this comparison.

| Existing checkpoint | Masked B | All-row B | Masked unlinked B | All-row unlinked B |
|---|---:|---:|---:|---:|
| ENS6 base | 0.682362 | 0.520694 | 0.687346 | 0.526669 |
| Matched A-fine-tuned control | 0.683760 | 0.525395 | 0.688821 | 0.531306 |
| Train-label stage, then A fine-tune | 0.684038 | 0.526780 | 0.689082 | 0.532686 |

Candidate minus matched control is +0.000278 masked B and +0.001385 all-row B;
after removing known A links the differences are +0.000260 and +0.001380. The
candidate's existing local gain survives these checks. B has been used repeatedly,
so these results are not a fresh holdout, proof of public transfer, or a replacement
for the previously fixed public submission gate. Exact checkpoint hashes, recipes,
per-target scores and chain provenance are in
[the evaluation receipt](runs/r8_normalizer/b_robustness.json).

## Verification

At source commit `020a8e3009fb9f14465c32fd296d50024a3d0704`, the full suite passed:
**643 tests in 186.22 seconds**, with the two existing NumPy/PyTorch and LightGBM
warnings. Source files were unchanged during the run; subsequent edits are this
result documentation. Focused core tests included actual CUDA, state restoration
on failure, direct-gradient reconstruction and invalid input rejection. CLI tests
covered the fitting/holdout boundary, exact job order, one shared scale, whole-batch
resampling, failure evidence and the default CUDA memory cap. Ruff passed for the
new diagnostic, metric and focused tests. The trainer retains four pre-existing
Ruff findings, unchanged by its logging-only edit.

The largest new source file is 287 lines; the existing trainer is 805 lines. No
changed handwritten source exceeds 1,000 lines. Logs and hashes are retained in
[full-suite output](runs/r8_normalizer/full_suite.log) and
[verification receipt](runs/r8_normalizer/verification.json).
