# Joint recurrent attention: runtime pass, screening failure

The fixed 128-row attention branch fails the accuracy screen. Its P3 score is
0.674985, a gain of 0.000484 over the ordinary GRU but a loss of 0.000379 against
the current-state branch. The second target falls against both controls. Park
this design; do not run confirmation, open the reserved cohort, evaluate B,
select the current-state control after seeing these results, or submit a zip.
The first-place objective remains unachieved.

The [protocol](RESEARCH_20261030_LOCAL_ATTENTION.md) was committed at `9389331`
before implementation and measurements. Fitting and evaluation used `e171769`.
No model dimensions, fitting budget, decision rule or source bytes changed after
the accuracy outcome. This tests joint retrieval of earlier recurrent states;
it does not establish that attention is generally ineffective.

## Matched fitting and screening

All three seed-0 arms completed six epochs and 9,360 updates on the fixed
10,051-sequence fitting pool. Each epoch sampled 9,984 sequences in 78 complete
batches, with 198,691,584 supervised rows after warmup. Batch-order hashes match
across all arms. Ordinary weights and fitting-only feature statistics started
identically. The final ordinary checkpoint is bitwise identical to the existing
R15 ordinary control, including all parameter and buffer tensors.

The three fits took 13m06s in total on the RTX 5090 Laptop GPU. Peak allocated
GPU memory was 3,963,308,032 bytes (3.69 GiB); the service's peak host memory was
10.8G. All real fits started freshly after the synthetic feasibility check.
Only saved final checkpoints were evaluated, in FP32 with TF32 disabled.

The screening set contains 200 sequences in 198 known chains. Scores below
are global clipped weighted Pearson on the reused research holdout, not public
leaderboard scores. P3 approximates the scoring mask.

| Arm | P3 mean | P3 target 0 | P3 target 1 | All-row mean |
|---|---:|---:|---:|---:|
| Ordinary GRU | 0.674501187 | 0.660200925 | 0.688801448 | 0.460001341 |
| Current-state branch | 0.675363659 | 0.660991253 | 0.689736065 | 0.460600389 |
| Local attention | 0.674984946 | 0.661286523 | 0.688683370 | 0.460810367 |

The required P3 gain was at least +0.000500 against each control. Both target
gains had to be nonnegative, all-row loss no worse than -0.000300, and the
teacher-unlinked P3 gain nonnegative.

| Attention minus control | P3 gain | Chain 95% interval | Target 0 gain | Target 1 gain | All-row gain |
|---|---:|---|---:|---:|---:|
| Ordinary GRU | +0.000483760 | [-0.000582991, +0.001630178] | +0.001085598 | -0.000118078 | +0.000809026 |
| Current-state branch | -0.000378712 | [-0.001551337, +0.000894445] | +0.000295270 | -0.001052695 | +0.000209977 |

The mean-gain and target-nonnegative gates fail against both controls. The
teacher-unlinked gate also fails against the current-state branch. Both
all-row guards pass. All statistics are finite and nondegenerate. The intervals
use 10,000 shared whole-chain draws, seed 2026103017; they are descriptive,
not additional screen gates.

LA16's original fitting chains touch 56 screening sequences. On the remaining
144 sequences in 143 chains, attention scores 0.689148976, current-state
0.689992470 and ordinary 0.688892702. Attention gains are +0.000256274 against
ordinary and -0.000843494 against current-state. Corresponding intervals are
[-0.000782279, +0.001384519] and [-0.001849976, +0.000172617]. Removing known
teacher overlap does not change the decision.

These cohorts and LA16 have prior research selection history. Chain exclusions
cover known links, and P3 is a proxy. Neither the confidence intervals nor the
current-state control's higher point score establish a hidden-period benefit.
The protocol forbids promoting that control by post-hoc selection. Confirmation
seeds 1/2, reserved-cohort metrics, B metrics, trained export parity and public
submission were not run because the screen failed.

## Streaming correctness and CPU budget

The CPU wrapper passes the fixed feasibility gate on one Intel performance
core, CUDA hidden, with all numerical threads set to one. Three fresh-process
paired repeats each use the same twenty complete training sequences; successive
repeats use successive fixed blocks of twenty fitting IDs. Inputs and source
bytes were hashed before timing. No labels were used for timing.

| Measurement | Result |
|---|---:|
| Ordinary microseconds/row, three repeats | 15.6384 / 15.6344 / 17.2851 |
| Attention microseconds/row, three repeats | 20.8988 / 20.8649 / 20.8987 |
| Largest paired latency ratio | 1.336381 |
| Calibrated whole-test estimate | 33m21.5s |
| Estimate with 10% stress | 36m41.7s |
| Maximum fresh-process RSS | 1.353 GiB |
| Empty-cache initialization | 5.661s |

The estimate uses the frozen formula: 2m52s harness overhead plus
(25m41s - 2m52s) times the largest paired ratio. It passes the 55-minute gate,
the stressed 60-minute limit and the 12-GiB RSS guard. This is an Intel-to-AMD
estimate, not an official scorer measurement. It demonstrates feasible CPU
capacity but does not override the accuracy failure.

Two full synthetic 20,000-row sequences match CPU FP32 PyTorch within
2.235174e-7 and 2.086163e-7, below 2e-5. Nonzero diagnostic output weights and
age biases exercised the branch. Outputs were finite and the warmup/reset
contract passed. These are implementation checks, not trained-export parity.
Synthetic exports, copied inputs and isolated compilation caches were removed
after the benchmark; their hashes and receipts remain.

The synthetic GPU feasibility check used twenty updates per arm over one full
synthetic batch, exceeding the protocol's one-update minimum. That difference
and the fixed timing blocks were recorded before accuracy was observed; real
fits used separate initializations.

## Verification and retained evidence

The focused model, CPU, experiment, chunk-order and cohort tests passed:
**171 passed in 7.26s**. They cover causal prefix invariance, streaming/chunk
agreement, cache eviction/reset, gradient flow, matched initialization,
checkpoint roles, source integrity and gate failure paths. Ruff passed on all
new sources and tests. The full repository suite was not run; the production
engine and ordinary trainer were unchanged.

An independent NumPy calculation reconstructs the point scores, both targets'
intervals and decision directly from saved moment sums with maximum error
1.076830e-15. It independently resamples chain-summed moments, checks fitting
exclusions, verifies 15 source hashes and 12 checkpoint-related file hashes,
and confirms the ordinary checkpoint equality noted above. No required
verification remains failed; the model's accuracy decision remains FAIL.

Evidence under `runs/r17_local_attention/`:

- `screen.json` and `screen.npz`: exact scores, gates, moments, cohort IDs,
  source/checkpoint hashes and bootstrap provenance.
- `screen_independent_check.json` and `independent_check.py`: reconstruction
  and integrity checks, with the checker written before the outcome.
- `attention_s0/`, `instant_s0/`, `base_s0/`: initial/final checkpoints,
  metadata and six-epoch logs.
- `screen-fit.log`, `screen-fit_execution.json`, `screen-eval.log` and
  `screen-eval_execution.json`: commands, UTC boundaries, exits and log hashes.
- `runtime/summary.json`, `runtime/repeat-*.json`, `runtime/empty-cache.json`:
  streaming parity, complete-wrapper timing, memory and input/source hashes.
- `gpu_feasibility.json`, `gpu-feasibility.log`, `preflight.json` and
  `focused_tests.xml`: synthetic feasibility and focused verification receipts.
- `research_receipt.json`: retrieved primary-source evidence and coverage
  limitations. Literature supports the mechanism, not the measured score.
- `comparison.html`: screening scores and paired difference intervals.

Protocol SHA256: `58f8907c4458afe4495df7a4ce773b3b15d040bc94c7cb11045d587a82e6c3b6`.
Screen JSON SHA256: `b970af843f8f4b6c027d0423eb180d86110514e42a69a70f18d93e99043d2a50`.
Moment archive SHA256: `68eba33b7c478a3d05ed2615af594aac34475d41115badb7333f6fc48fea6701`.

All ten new handwritten source/test files are under 500 lines. No new
submission artifact was produced. The upload queue stays empty; no public
score or current rank was checked during this experiment.
