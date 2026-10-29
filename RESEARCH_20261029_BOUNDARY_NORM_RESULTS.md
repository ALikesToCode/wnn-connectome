# Learned-boundary normalization result, October 29

The fixed screening gate fails. LayerNorm gives small positive local differences,
but neither reaches the required +0.0005 P3 gain. Both shared-chain intervals
include zero. This is insufficient evidence to advance the fixed recipe, not a
measurement proving that all normalization is ineffective.

The [protocol](RESEARCH_20261029_BOUNDARY_NORM.md) was committed before execution,
SHA256 22bda5cd8bfe565bb8464c2d4390b8acbabfd6e4f2840e3470651b27a66a10c2.
The three final seed-zero fits finished on October 29 at 16:09 UTC. No confirmation
seeds, reserved-cohort evaluation, B evaluation, production fine-tune or submission
follows. First place remains unachieved; solo research remains the current scope.

## Fixed screening measurements

Each model received six LA16-only epochs, 9,360 updates and the same 10,051 fitting
sequences. Shared ordinary weights and feature buffers match bitwise at initialization.
BASE has 227,202 parameters; AFFINE and LAYER each have 227,714. Final FP32 evaluation
disables TF32 and uses the frozen 200 screening sequences / 198 known chains.

| Arm | P3 target 0 | P3 target 1 | P3 mean | All-row mean |
|---|---:|---:|---:|---:|
| BASE | 0.66020093 | 0.68880145 | 0.67450119 | 0.46000134 |
| AFFINE | 0.65998533 | 0.68889723 | 0.67444128 | 0.45977767 |
| LAYER | 0.66046077 | 0.68931739 | 0.67488908 | 0.46070170 |

These are local training-reference scores, not public leaderboard scores.

| LAYER comparison | P3 gain | Shared-chain 95% interval | All-row gain | Primary +0.0005 gate |
|---|---:|---|---:|---|
| Minus BASE | +0.00038789 | [-0.00133718, +0.00192229] | +0.00070036 | Fail |
| Minus AFFINE | +0.00044780 | [-0.00091512, +0.00171784] | +0.00092404 | Fail |

The per-target, all-row, finite-statistic and teacher-unlinked guards pass. The
two primary magnitude conditions are the only failed checks. Screening intervals
are descriptive, as specified before execution; no new significance rule is used.

On the historical-teacher-unlinked subset, 144 sequences / 143 chains:

| LAYER comparison | P3 gain | Shared-chain 95% interval | All-row gain |
|---|---:|---|---:|
| Minus BASE | +0.00109737 | [-0.00031402, +0.00246317] | +0.00073276 |
| Minus AFFINE | +0.00083256 | [-0.00044035, +0.00209608] | +0.00087483 |

The stronger subset differences do not override the complete-partition gate.
Both reference partitions have prior research exposure, and LA16 was selected on
supplied validation. The new fitting set is chain-purged; the historical teacher's
fitting set is not. No private-period transfer or winning performance is established.

## CPU feasibility

Synthetic full-wrapper parity, sequence resets and causal prefixes pass. Maximum
absolute error is 6.71e-8 for BASE/AFFINE and 3.58e-7 for LAYER, below 2e-5.
Focused tests additionally cover nonidentity learned gamma/beta and preservation
of the carried recurrent hidden states.

Five paired timing repeats use core 4, 100,000 warmup rows and 200,000 measured
rows per wrapper, with resets every 20,000 rows and alternating pair order.

| Added operation | Paired baseline median, us/row | Median added us/row | Relative overhead |
|---|---:|---:|---:|
| AFFINE | 16.70242 | +0.04907 | +0.294% |
| LAYER | 16.46415 | +0.09995 | +0.607% |

Both satisfy the fixed 2-us and 10-percent limits. This is local synthetic cost,
not a trained-checkpoint parity certificate or an official scorer-time measurement.
Temporary synthetic exports were removed by the benchmark. No real submission
archive was produced.

## Verification and execution

The full suite at 4bef6a3 passed **1,355 tests**, with two existing warnings,
in 251.52 seconds. The 134 focused new checks passed before the full run.

The first full-suite attempt stopped before benchmarking or training: seven
CPU-isolation tests inherited a training-only CONNECTOME_MEM_FRAC setting, and
one numerical whitening test inherited TF32 enabled by the new intercepted-CLI
test. Removing the launcher setting and restoring precision flags after that
test resolved the failures without changing assertions or tolerances. The
affected composition reproduced one numerical failure with the environment
cleared, then passed all 135 tests after the precision-restoration fix. Both
failed and successful logs are retained.

The three fits took 424.34 / 452.94 / 247.01 seconds for BASE / AFFINE / LAYER,
respectively: 1,124.29 seconds total. They match updates, not elapsed compute;
these timings are not a controlled claim about training speed. The serial 5090
job used a 0.30 allocator cap, two numerical CPU threads, MemoryMax16G,
MemorySwapMax2G and CPUQuota400%. It exited successfully; the recorded service
peak was 12.1 GB memory and 1.5 GB swap.

A separate NumPy calculation reconstructed scores, intervals and every screening
decision from saved per-sequence moments. Maximum difference: 2.22e-16. It also
checked matching label/weight moments across arms and reconstructed the
teacher-unlinked IDs. No model or new row data was needed for that check.

Source changes are committed and all changed handwritten source files remain
below 1,000 lines. The largest are the existing trainer (849) and CPU engine
(625); normalization validation and research evaluation have separate modules.

## Retained evidence

Evidence directory: runs/r14_boundary_norm/verified/. The original failed suite
and its reproduction/fix logs remain in runs/r14_boundary_norm/.

| Artifact | SHA256 |
|---|---|
| bench.json | 8885a5d68bc8f6067cf97b53d06397c3d45a9a6721d0891c05de84399e6c1dae |
| screen.json | af97665f92a12dbb2300ca2de77184579e479184d9bebcc30efd90ad74fe38b2 |
| screen.npz | dbf2f12010013c4be54c5f0262748257725b0c645be2469d920d7b6fffc9f328 |
| independent_check.json | 2f8ea7a814b1f8cd56ce10326b07199a805379cbe95025e4e3e21d3c3e8a9a1c |

execution.json and execution.jsonl preserve commands, source hashes, initialization
and teacher provenance, timestamps and stage exit codes. The final checkpoints
remain in runs/r14_boundary_{base,affine,layer}_s0/. results_chart.html shows both
screening partitions. No saved result authorizes a threshold change or an
alternate-normalizer sweep. The three previously reserved public slots remain
unspent by this experiment; the last official account check is still 11:01 UTC.
