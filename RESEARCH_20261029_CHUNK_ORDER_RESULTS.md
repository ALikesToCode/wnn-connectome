# Chunk-order result, October 29

The fixed three-seed confirmation fails. INTERLEAVE changes the reserved-cohort
P3-weighted score by -0.00004376 against ordinary blocked training and -0.00007755
against blocked training with full-prefix refresh. Both shared-chain intervals
include zero. The seed-zero screening gains of +0.00116506 / +0.00104434 did not
hold on the second cohort, including when comparing seed zero alone.

Park this fixed recipe. No seed, learning-rate, pool or horizon sweep, B evaluation,
production fine-tune, export or submission follows. This is no demonstrated gain,
not evidence of universal harm from interleaving. First place remains unachieved.

The [protocol](RESEARCH_20261029_CHUNK_ORDER.md) was committed before execution,
SHA256 1c3ea0eceab4fa9a192a13ade891d425f751c1bcec32cbcf909deec6412be3b4.
The separate [memory amendment](RESEARCH_20261029_CHUNK_ORDER_MEMORY.md) was committed
before any real-data fit or reference score, SHA256
94178cc13e4ba3a3abee27c3304a188d910828fce4ecb6cdd4fdda760b339863.

## Fixed confirmation measurements

All nine prescribed fits completed. Final FP32 evaluation, with TF32 disabled,
opened the 200-sequence / 198-chain reserved cohort once all checkpoints existed.
The table averages paired score differences across seeds 0, 1 and 2; it is not an
ensemble score. The 10,000 bootstrap draws resample shared chains jointly across
seeds and arms, rather than treating model seeds as independent datasets.

| INTERLEAVE comparison | Mean P3 gain | Shared-chain 95% interval | Mean all-row gain |
|---|---:|---|---:|
| Minus BASE | -0.00004376 | [-0.00068009, +0.00060553] | -0.00014795 |
| Minus REFRESH | -0.00007755 | [-0.00073054, +0.00062560] | -0.00006924 |

| Seed | P3 gain vs BASE | P3 gain vs REFRESH | All-row gain vs BASE | All-row gain vs REFRESH |
|---|---:|---:|---:|---:|
| 0 | -0.00023470 | -0.00011885 | -0.00137081 | -0.00099199 |
| 1 | +0.00027209 | +0.00040947 | +0.00083408 | +0.00081885 |
| 2 | -0.00016868 | -0.00052325 | +0.00009287 | -0.00003459 |

Mean target-0/target-1 gains are +0.00005467 / -0.00014219 against BASE and
-0.00002803 / -0.00012706 against REFRESH. On the 152 teacher-unlinked sequences /
150 chains, mean P3 gains are -0.00012436 / -0.00009249 respectively, with intervals
[-0.00078956, +0.00055566] / [-0.00078148, +0.00067375].

All six advancement conditions fail against each control: the required +0.001
mean gain, nonnegative target means, every-seed positive gains, the per-seed
all-row floor of -0.0003, nonnegative teacher-unlinked mean and positive lower
confidence bound. Seed zero breaches the all-row floor against both controls.
Expected seeds, finite values and nondegenerate metrics pass. Process exit zero
means successful execution, not an accuracy pass.

The mean absolute P3 scores are BASE 0.66459033, REFRESH 0.66462411 and INTERLEAVE
0.66454657. REFRESH minus BASE is +0.00003378, interval
[-0.00040437, +0.00048754]; freshness alone also has no established benefit.
The order change alters which chunks meet each learning-rate step as well as
update correlation. This experiment does not identify a universal optimization
mechanism or establish a causal-model ceiling.

## Fixed screening measurements

All three ordinary GRU128x2 models have 227,202 parameters. Each receives six
LA16-only epochs, 9,360 updates and the same 10,051 chain-purged fitting sequences.
Weights and fitting-only feature buffers match at initialization; batch identities,
row counts and learning-rate schedules match. Only the prescribed refresh/order
operations differ. No production training loop or inference architecture changes.

Final FP32 evaluation disables TF32 and uses the fixed 200 screening sequences /
198 known chains. These are local training-reference scores, not public scores.

| Arm | P3 target 0 | P3 target 1 | P3 mean | All-row mean |
|---|---:|---:|---:|---:|
| BASE | 0.66020093 | 0.68880145 | 0.67450119 | 0.46000134 |
| REFRESH | 0.66008826 | 0.68915554 | 0.67462190 | 0.46050360 |
| INTERLEAVE | 0.66165171 | 0.68968078 | 0.67566625 | 0.46123212 |

| INTERLEAVE comparison | P3 gain | Shared-chain 95% interval | All-row gain |
|---|---:|---|---:|
| Minus BASE | +0.00116506 | [-0.00003218, +0.00242151] | +0.00123078 |
| Minus REFRESH | +0.00104434 | [+0.00003407, +0.00210487] | +0.00072852 |

Both exceed the fixed +0.0005 screening threshold. The BASE-relative interval
includes zero; intervals are descriptive at screening, as specified in advance.
This result is one model seed and does not establish repeatability.

On 144 teacher-unlinked sequences / 143 chains:

| INTERLEAVE comparison | P3 gain | Shared-chain 95% interval | All-row gain |
|---|---:|---|---:|
| Minus BASE | +0.00153277 | [+0.00039543, +0.00269313] | +0.00114200 |
| Minus REFRESH | +0.00124871 | [+0.00019760, +0.00234136] | +0.00063081 |

REFRESH minus BASE is +0.00012072 P3, with interval
[-0.00043131, +0.00065567], and +0.00050226 all-row. Freshness alone does not
account for the observed order-relative difference in this screen. This does not
establish a universal benefit from decorrelating gradient updates.

Both reference partitions have prior research exposure. LA16 was selected using
supplied validation, and its historical fitting set was not chain-purged. The
teacher-unlinked results address known training-chain links only. No private-period
transfer or winning performance has been established.

## Runtime and resource amendment

The original synthetic pilot failed its 0.30 allocator cap before INTERLEAVE's
first timed update. It remains a failed receipt in runs/r15_chunk_order/bench.json.
No real-data initializer, fit or score preceded that failure. The original partial
timings were not combined with the replacement pilot.

After a fresh shared-hardware check, the separately documented 0.40 allocation
passed two complete 80-update timing trials per arm, with the same model, batch,
pool, prefix, schedule, numerical settings and accuracy gates. Peak reserved
allocator memory was 8.46 GiB within a 9.40 GiB allowance. All prescribed update,
order and finite-value checks passed.

| Arm | Median 80-update time | Projected six-epoch optimizer time | Actual fit wall time |
|---|---:|---:|---:|
| BASE | 1.71821 s | 201.03 s | 215.97 s |
| REFRESH | 7.82947 s | 916.05 s | 929.83 s |
| INTERLEAVE | 7.79186 s | 911.65 s | 945.12 s |

The projected seed-zero total is 33m49s, excluding disk loading and evaluation.
The actual three fits total 34m51s, within both the 45-minute per-fit and 100-minute combined
limits. The complete amended service, including the full suite and pilot, ran
39m43s and reported a 12.6 GiB memory peak with 260 KiB swap. It used the 5090
serially, two numerical CPU threads, MemoryMax16G, MemorySwapMax2G, CPUQuota400%
and Nice5. Evaluation retained its 0.30 GPU allocation cap.

The six confirmation fits took 69m29s in total, within their 100-minute combined
limit; every fit stayed below 45 minutes. BASE / REFRESH / INTERLEAVE times were
210.62 / 928.96 / 944.43 seconds for seed 1 and 211.64 / 929.07 / 944.53 seconds
for seed 2. All nine fits total 104m20s. The confirmation service ran 69m40s,
reported a 6.7 GiB host-memory peak and 4 KiB swap, and retained the same resource
limits. Full-prefix training costs about 4.4 times ordinary training here without
a confirmed accuracy gain.

## Verification

The full suite at 20171bd passed **1,489 tests**, with two existing warnings,
in 219.98 seconds. The 134 focused checks passed first. The unamended source had
also passed all 1,486 tests before its operational memory failure; both logs remain.

The experimental BASE path reproduces the ordinary trainer on a synthetic CUDA
integration, including initialization, data order, partial chunks, learning rates
and final weights. The engine tests cover chronological interleaving, the two-batch
tail, complete current-weight prefixes, absence of future input and prefix gradients,
row/target/weight conservation, and nonfinite failures.

The completed seed-zero BASE also reproduces the prior six-epoch ordinary control:
every final state tensor and every saved screening moment matches bitwise against
runs/r14_boundary_base_s0/ and its screening artifact. This comparison reads saved
artifacts only; it does not open new row data. Receipt: memory40/base_reproduction.json.

A separate NumPy calculation reconstructed screening scores, shared-chain intervals
and every gate from saved per-sequence moments, agreeing within 2.22e-16. The
generalized three-seed checker also reconstructed the screen, including target-wise
intervals, within 3.28e-16. Synthetic three-seed pass, fail and mixed-sign cases
matched within 3.34e-16 before confirmation began. No reserved row data was needed
for these checks.

The independent confirmation reconstruction agrees within 2.22e-16 on scores,
target-wise and mean intervals, and every gate. Its verification passes while
the reconstructed experiment decision remains FAIL. It uses the saved moments,
not another pass over reserved row data.

All changed handwritten source files are below 1,000 lines; the largest new source
file is the 315-line runtime pilot. The production trainer is unchanged.

## Retained evidence

The amended screening evidence is in runs/r15_chunk_order/memory40/; the original
failed pilot remains in its parent directory. Confirmation evidence belongs to
memory40/confirmation/. Checkpoints are in runs/r15_order_{base,refresh,interleave}_s0/
and the separate seed-1/2 directories prescribed by the protocol.

| Artifact | SHA256 |
|---|---|
| Original failed bench.json | 0ae62e73a4a933b8cc7f9bc6b77b00e4a4ea1f0871c088bc887e3275b1254c3f |
| Amended bench.json | 1bb464cce6e7354eac35aee4828ea34d7a0e41ec91192f85158fc6e34155b86e |
| screen.json | caedb85f4688f23cbece22a00bd0c0685a071c31c440c663927732170059dfbb |
| screen.npz | bc7b809d9c9aba62a81c9a1265f51a2331af10770b5b13c291bfb9a195fdc9c0 |
| independent_check.json | 62373bb076f06697fb07044e5f6f42ead5f51260f76bf7d8df6645fe5858085d |
| confirmation/confirm.json | af388d5203824e9a47668b50c2126a0e84c6ff9b131cdfcca91463ebce96c80e |
| confirmation/confirm.npz | 9d7621dfe2ba7339cc450f8ffb54df787457153fa0be22baa4f9cf25e3bf94b7 |
| confirmation/independent_confirm.json | bc5c04862e80d95ba015cb46ca11596808f67d5fcee064df53e56673acd0791f |
| confirmation/execution.jsonl | ca7b4fee13efda61ce16e471caa8ca1294fd3f2d2a38fe04612348e4e09af67f |

Execution receipts preserve commands, source hashes, initialization and teacher
provenance, timestamps, limits and stage exit codes. No production fine-tune,
export or submission has occurred. The three slots last recorded as available
remain unused by this experiment; the last official account check is October 29
at 11:01 UTC. The comparison is also retained in
`runs/r15_chunk_order/memory40/confirmation/results_chart.html`.
