# Learned error-feedback memory: fixed feasibility and existence test

First place remains unachieved. The staged input-prediction screen failed; no
change to its targets, horizons, epochs or decisions follows from this experiment.
This test instead trains a sequence-local memory update through the actual target
objective. Its inference update uses observed inputs only.

## Fixed mechanism and controls

Freeze `runs/gru128_ens6_e6/last.pt`. Its predictions and training-fitted feature
normalization remain unchanged. The adapter receives the same 224 normalized
current/difference inputs, with no hidden-state bottleneck. A learned linear map
produces each of an eight-dimensional key and query. Another linear map maps the
112 normalized difference inputs to an eight-dimensional value followed by tanh.
Normalize keys and queries by sqrt(sum of squared coordinates + 1e-6).

Let W be an 8-by-8 matrix mapping keys to values. Inside each 16-row block, emit
base prediction plus a learned linear 8-to-2 head of W times the current query.
The head starts with zero weights and bias, so both treatments initially reproduce
the base exactly. Projection weights use the same seed-zero initialization.

Associate the previous row's key with the current row's value. At the end of a
completed block, form A = mean(previous_key times previous_key transpose) and
C = mean(current_value times previous_key transpose). Update:

- DELTA: W = 0.95 W + 0.5 (C - W A).
- MEMORY: W = 0.95 W + 0.5 C.

MEMORY has the same trainable projections, output head and matrix state. Only the
prediction-error correction term differs. Compare DELTA with both MEMORY and the
unchanged base. No labels, target predictions, P3 weights, future rows, or gradient
descent enter the inference update. The outer training gradient passes through
every update within a window and trains the projections using target error.

Reset W, block accumulators and previous key at sequence boundaries and every
512 rows. Preserve previous raw input across the periodic reset, so the ordinary
difference feature remains exact. At a new sequence, first-row raw difference is
zero. A block's current observations affect only later blocks. Training windows
are aligned with these inference resets; an incomplete final block has no effect
on another window. No reset, rank, block-length or decay sweep is allowed.

## Feasibility before fitting real data

Require synthetic torch/manual and single-row CPU agreement for both modes,
including rows 0, 16 and 512, within 1e-5 absolute error. Require causal-prefix
equivalence, correct resets, unchanged base at initialization, finite gradients,
nonzero key/query/value gradients after opening the head, and a decreasing loss
on a synthetic task requiring previous-key/current-value associations. Record the
synthetic task and optimization budget. Optimization failure is not a scientific
negative about the information pathway.

Benchmark warmed ordinary GRU128 single-row inference and the same wrapper plus
the adapter, including raw-input normalization and all block/reset work. Use one
allowed core, five alternating paired repeats of at least 20,000 synthetic rows.
Advance only if the median additional time is at most **2 microseconds per row**
and at most **10 percent** of the baseline. Save all timings, source/weight hashes,
thread/affinity settings and finite-output checks. This is a local feasibility
screen, not an official scoring-time guarantee. Equivalent kernel optimization
is allowed with unchanged arithmetic semantics and passing parity; no model sweep.

## Conditional fitting-only existence check

Only a feasibility pass permits real-data cache construction and adapter fitting.
Use only the R12 fitting population (10,051 training sequences). It excludes every
known chain touching the original 400 reference sequences or any validation row.
R12's screening and reserved cohorts remain unused. Do not open A or B.

Shuffle the remaining known chain IDs with NumPy seed 2026102913. Greedily assign
whole chains in that order into four disjoint 256-sequence cohorts: fit0, eval0,
fit1, eval1. Skip a chain if it exceeds the remaining capacity of that cohort and
retain it for the next cohort. Verify exact sequence/chain disjointness and save
the manifest before reading any selected feature or label row.

For each sequence choose aligned windows without replacement from starts
0,512,...,19968, with four windows for fitting and sixteen for evaluation. Use
NumPy SeedSequence([2026102914, cohort_index, train_row_index]). Pad the last 32-row
window to 512 only for batching; padded rows and original rows 0..98 have zero
loss/score weight. Each evaluation window has inclusion weight 40/16. Keep the
base GRU's state through the complete original sequence when caching predictions;
only the new adapter resets every 512 rows. Cache FP32 normalized features, base
predictions, labels, P3 and row-validity masks, with source/checkpoint hashes.

The frozen base was previously fitted on these sequences. The new adapter's fit
and evaluation cohorts are disjoint, but this is not a fully held-out model test.
A positive would justify a subsequent jointly trained model experiment, never a
submission. A negative rejects only this rank-eight, 512-row frozen-base adapter.

Fit separate DELTA and MEMORY models on each fit cohort for six epochs, batch 64
windows, AdamW lr 0.002, weight decay 0.0001, betas (0.9,0.99), gradient clip 1,
constant learning rate, seed zero and identical batch orders. Use every fitting
window once per epoch (16 batches / epoch, 96 updates). Fit all adapter parameters
and none of the base. Minimize weighted MSE against clipped labels, weights
abs(clipped label) times (P3 + 0.05), excluding padded/warmup rows. Use FP32 with
TF32 disabled. Final checkpoints only; no best-epoch selection.

Evaluate each fit/evaluation pair with clipped global weighted Pearson, retaining
per-sequence moments. Use P3 times absolute clipped-label weights for the primary
metric and absolute clipped-label weights separately for all rows, including
window inclusion weights. Use 10,000 shared chain draws, seed 2026102915, for every
arm/mode/target in a cohort. Bootstrap moments at chain level, not windows.

Require in **both** evaluation cohorts:

- DELTA mean-target P3 gain at least +0.002 against BASE and +0.001 against MEMORY.
- Positive 95 percent lower bounds for both paired P3 gains.
- No individual target loses more than 0.0005 against either comparator.
- Nonnegative all-row mean gain against both, with finite, nondegenerate statistics.

Any missed condition parks this fixed adapter; no rank/window/projection/epoch
sweep or B rescue. Passing permits a separately specified full-training trial,
not export, validation fitting or a public upload.

## Research basis and limits

[Learning to (Learn at Test Time)](https://arxiv.org/html/2407.04620v2), section 2.3,
distinguishes learned self-supervised update tasks from arbitrary reconstruction
tasks. Its large-language-model experiments do not establish a financial forecasting
benefit. [Self-Adaptive Forecasting](https://arxiv.org/pdf/2202.02403) supplies a
forecasting precedent and reports failures on stationary processes and smooth drift.
This blockwise linear adapter is an adaptation of the mechanism, not a replication.

Use two compute threads and the shared test lock for heavy work. Check live hardware
before sizing GPU work; any real-data stage uses GPU 0 serially with a 0.30 memory
fraction and a bounded host-memory service. Preserve production artifacts. No
external data, participant contact, sharing or submission follows from this protocol.
