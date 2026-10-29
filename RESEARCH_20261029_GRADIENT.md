# Cross-boundary gradient diagnostic

The top-three objective remains open. The previous
[state-replay experiment](RESEARCH_20261029_STATE.md) failed its masked-validation
gates. This diagnostic tests a different mechanism before any further training.

## Question and controlled comparison

The earlier 2,000-row-chunk trial halved optimizer updates, so it did not isolate
backward reach. Ordinary 1,000-row truncated BPTT also gives the first losses
within a chunk very little backward history.
[Aicher et al., section 4.1](https://proceedings.mlr.press/v115/aicher20a/aicher20a.pdf)
distinguish the retained backward span from the newly supervised suffix. Their
gradient-decay assumptions and SGD theory do not establish a gain for this
clipped AdamW recipe.

Use the ordinary seed-0 weights after exactly 400 updates and the final 9,480
updates. The early capture retains the original six-epoch learning-rate schedule
and stops before batch 21. It uses no validation evaluation. Its checksum is
`da0576fb856b3c003eae5253ae2197ee84dbf73cf205a3e5bddd089c51414a8c`;
[capture receipt](runs/r7_gradient_horizon/snapshots/seed0_step400_v1/snapshot_validation.json).

For each checkpoint, sample the same 16 fitting sequences with seed 20261029,
in two batches of eight. Derive fitting indices from the trainer's 400-sequence
holdout definition. Inspect suffix starts 0, 1,000, 9,000 and 19,000, each with
1,000 input rows. Start zero is a no-history control and is excluded from the
signed aggregate. Compare retained prefix lengths 0, 64, 256, 1,000 and 4,000,
clipped at the sequence start. No validation inputs or labels are read.

Hold weights fixed. Cache entry states under those weights, use identical
forward segmentation across all arms, and change only where the graph detaches.
The suffix predictions, loss values and normalization denominators must match.
Loss uses ENS6 alpha 1 and original label magnitudes times `P3+0.05`; prefix rows
receive no loss. A label-only gradient is diagnostic alongside the production
objective and does not select a treatment.

Compute independent parameter VJPs for the full production loss, label proxy,
and production-loss partitions at suffix positions 0:64, 64:256, and 256:.
Partitions retain the whole suffix's target-wise denominators. Warmup rows are
excluded. Report signed mean vectors across the six noninitial windows, global
and input/GRU block norms, absolute differences, relative differences, cosine,
partition reconstruction, and repeat-identical-graph controls. Retain aggregate
vectors with a checksum. Precision is FP32 without TF32 for diagnosis; ordinary
training enables TF32.

## Screening rule fixed before reading real gradient results

First require prediction max-absolute differences at most `2e-6`, loss-value
differences at most `2e-6`, repeat-gradient error at most `1e-8 + 1e-5*norm`, and
partition reconstruction absolute error at most `1e-8` or relative error at most
`2e-5`. A failed control invalidates interpretation until resolved.

An overlapping-backward treatment is justified for screening only if:

- At the early checkpoint, at least four of six noninitial windows, covering both
  batches, show a production-gradient difference of at least 10% of the longest
  reference gradient in an input or GRU block. Each qualifying absolute difference
  must exceed `1e-6` and 100 times its repeat-control error.
- The signed aggregate retains at least a 5% difference in an input or GRU block,
  again exceeding `1e-6` and 100 times the largest corresponding repeat error.

For a qualifying diagnostic, consider the shortest retained prefix among
64/256/1,000 that leaves at most 20% of the zero-versus-4,000 gradient difference
in at least five of six early windows and in the signed aggregate. If none does,
extend the diagnostic reference before choosing a longer treatment. This is a
finite-reference screening rule, not an unbiasedness or performance guarantee.
No validation score enters horizon choice. Final-checkpoint measurements show
whether the effect persists; they cannot replace early-training evidence.

If justified, a later two-arm experiment must keep the same refreshed numerical
state, 1,000 newly supervised rows, batch size, update count, scheduler and loss.
Only the retained graph changes. Recompute overlap under current weights; never
reuse a graph across an optimizer update. A positive diagnostic alone is neither
a candidate model nor a reason to submit.

The small sample does not estimate population gradient bias or actual Adam
updates. Relative differences are unstable for tiny gradients. A 4,000-row
reference is not full BPTT for later windows, and a final model may already have
adapted to truncation. These limits remain even if the screening rule passes.

## Result: do not advance overlapping-backward training

Both real-data probes completed at `2559889`. Every prediction, loss, repeat-gradient
and partition-reconstruction control passed, and all parameters and buffers stayed
unchanged. Each probe took about 3.6 seconds of measured computation and allocated
at most 653,334,016 GPU bytes. These are diagnostic measurements, not scorer timings.

The early checkpoint qualifies in **three of six** noninitial windows, below the
required four. The largest input/GRU relative differences are 9.41%, 13.31%, 19.75%,
7.21%, 23.93% and 3.77%, ordered by batch then suffix start. Both batches contribute
qualifying windows, and the signed aggregate passes its separate threshold:

| Parameter block | Early signed aggregate difference | Final signed aggregate difference |
|---|---:|---:|
| Input projection | 8.97% | 11.28% |
| First GRU | 10.49% | 24.88% |
| Second GRU | 16.61% | 29.06% |

The final checkpoint qualifies in six of six windows, but the protocol explicitly
prevents it from rescuing the early screen. A 1,000-row prefix leaves at most 20%
of the early zero-versus-reference difference in all six windows and 14.58% in the
signed aggregate. That coverage also cannot rescue failed eligibility. No prefix
was selected for training; no overlap treatment, new seed, fine-tune or submission
was run. The result rejects advancement under this screen, not the existence of
truncation bias or every possible overlap recipe.

Evidence: [early report](runs/r7_gradient_horizon/early_v2.json),
[final report](runs/r7_gradient_horizon/final_v2.json),
[gate receipt](runs/r7_gradient_horizon/gate_result.json), and
[reproducible gate calculation](runs/r7_gradient_horizon/evaluate_gate.py).
The reports reference checksummed raw signed aggregate vectors. The
[interactive comparison](runs/r7_gradient_horizon/results.html) shows individual
windows and parameter blocks. No validation inputs or labels were read.

## CUDA entry-point correction and verification

Initial real-data launches exited before computation: the allocator API rejected
an unindexed `torch.device("cuda")`. The CLI now resolves the current device before
setting its memory cap. A failing CUDA regression test reproduced the issue;
default and explicit device cases pass after the fix. Failed launch and regression
logs remain in `runs/r7_gradient_horizon` alongside the successful reruns.

The gateway retrieved the official
[allocator documentation](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.set_per_process_memory_fraction.html)
and [source](https://github.com/pytorch/pytorch/blob/main/torch/cuda/memory.py), but
did not verify their version against installed PyTorch 2.14.1. The installed source
and real CUDA regression established this fix locally; no version match is inferred
from the partial retrieval.

Focused diagnostic tests: **43 passed**, including CUDA, in 5.08 seconds; Ruff
passes. The full suite at `2559889` passes **587 tests, 2 existing warnings, 197.91 s**
under `blade-testlock` with two compute threads. The warnings concern non-writable
NumPy input in metric scoring and LightGBM sliced-array copying. Evidence:
[full log](runs/r7_gradient_horizon/full_suite.log) and
[verification receipt](runs/r7_gradient_horizon/verification.json).
The changed source and test files are 117–393 lines each. The top-three goal
remains open; neither a passing suite nor a gradient measurement is a score gain.
