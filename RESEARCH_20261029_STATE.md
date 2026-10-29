# Recurrent-state replay: diagnosis and controlled test

This follows the negative whitening and interaction screens in
[the previous research report](RESEARCH_20261029.md). The top-three public
leaderboard objective remains open. A fitting-data diagnostic or a local score
does not satisfy it.

## Mechanism and evidence limits

Ordinary truncated BPTT carries hidden state computed before the latest optimizer
update. Evaluation keeps weights fixed throughout a sequence. Replaying consumed
inputs with current weights can reduce this state mismatch without changing the
supervised rows or number of updates. It does not restore gradients through the
replayed prefix, so it is distinct from correcting gradient truncation bias.

[Aicher et al.](https://arxiv.org/html/1905.07473v2) estimate truncation bias under
an expected gradient-decay assumption and adapt the backward horizon. Their
synthetic and language-model results do not establish the needed horizon here.
[Tallec and Ollivier](https://arxiv.org/abs/1705.08209) instead randomize truncation
and reweight gradients to remove that estimator's bias. Neither method is the
state-refresh treatment below.

[Kapturowski et al.](https://willdabney.com/publication/r2d2/) study recurrent-state
staleness and parameter lag in distributed RL replay. Only the author-page
abstract was available in this research; its setting differs from supervised
sequence fitting. This is a mechanism lead, not evidence of a score gain here.
[Wiseman et al.](https://arxiv.org/abs/1702.04770) report that a different approach,
optimizing hidden states as free variables, generally underperforms BPTT in
language-model experiments. More flexible state optimization is not sufficient
evidence of improved generalization.

## Full ordinary-training audit

The passive observer at `19e20bf` ran all six ordinary epochs: 474 batches,
9,480 AdamW updates, 233.9 seconds. It inspected eight deterministic sequence
positions at 40 boundaries spread across eight batches. The observer uses fitting
sequences only. No replay prediction, gradient, or state enters training.

All 15 final checkpoint tensors and the configuration exactly match
`r5_control_s0`. All six training-loss scalars and final validation/holdout fields
match too. Source hashes stayed unchanged, and sampled same-state predictions
exactly match the actual training forward pass. Evidence:
[report](runs/r6_state_audit/full_seed0_v1/report.json),
[checkpoint comparison](runs/r6_state_audit/full_seed0_v1/control_comparison.json),
[log](runs/r6_state_audit/full_seed0_v1.log).

Before the audit, the selection rule was fixed: choose the shortest horizon among
1, 2, 4, 8 chunks whose median replay-versus-full RMSE is no more than 20% of the
median carried-versus-full RMSE in every material epoch. An epoch is material if
the latter exceeds `1e-5`; initial chunks are excluded. Validation scores do not
enter this decision.

| Epoch | Carried RMSE | 1-chunk residual | 2-chunk residual | 4-chunk residual | 8-chunk residual |
|---|---:|---:|---:|---:|---:|
| 0 | 0.0029823 | 14.85% | 5.24% | 1.01% | 0.007% |
| 1 | 0.0013970 | 41.66% | 31.70% | 17.23% | 1.07% |
| 2 | 0.0019906 | 37.06% | 24.74% | 10.71% | 1.05% |
| 3 | 0.00067474 | 55.34% | 44.35% | 22.84% | 5.52% |
| 4 | 0.00037771 | 51.36% | 36.49% | 16.14% | 1.87% |

Residual percentages are ratios of medians, not medians of per-boundary ratios.
Eight chunks is selected; four fails epoch 3. Epoch 5 has median carried RMSE
`3.38e-6` and is below the threshold. Eight-chunk per-boundary residual-ratio p90
is 1.15%–21.89% across material epochs; this diagnostic does not change the gate.
The sample is small and does not measure every fitting sequence or boundary.

## Predeclared training comparison

Use `--state-replay 8` with plain FP32 GRU128x2, input width 128, seed 0, six
epochs, batch 128, chunk 1,000, LR 0.002, weight decay 0.0001, warmup fraction
0.03, clipping 1, ENS6 alpha 1, label-magnitude weights multiplied by `P3+0.05`,
and the same 400-sequence training holdout. Keep the 10,207 fitting sequences,
9,480 optimizer updates, batch order, initialization, teacher and loss identical.
The full audited ordinary run is the control; its checkpoint equality permits
reuse of the previous ordinary result.

Evaluate only the final sixth-epoch checkpoint. Advance only if both masked
full-validation and B improve by at least `0.0007`, all-row validation does not
decrease, and all-row training holdout loses no more than `0.0005`. These are
screening thresholds, not statistical significance. B has been reused in prior
research. Do not pick an epoch, replay length, or seed after seeing its B score.
If this screen passes, require additional paired seeds and the established
validation-A fine-tuning/transfer checks before considering a public submission.

The replay buffer holds only consumed inputs and historical entry states and
resets for every new sequence batch. Replay runs without gradients after an
optimizer update, skipping the final boundary whose state is discarded. The
checkpoint remains an ordinary `SeqModel`; no replay state enters export or
inference. Unsupported auxiliary hooks, microbatching, stochastic branches and
mixed precision are rejected. Eighteen focused tests pass, including actual CUDA
trainer loss-row/LR/update parity, refreshed-state use, warmup-only chunks,
zero-learning-rate null behavior, strict checkpoint loading and ordinary export.

## Result: do not advance eight-chunk replay

The six-epoch treatment completed under `c434a37` with the specified 227,202
parameters, 10,207 fitting sequences and 9,480 updates. Arguments match the
audited control except run name, GPU allocation cap (0.35 versus 0.30), and
replay length. Source hashes stayed unchanged.

| Final checkpoint | Masked valid | Masked B | All-row valid | All-row train holdout |
|---|---:|---:|---:|---:|
| Ordinary control | 0.68938419 | 0.68236166 | 0.51916925 | 0.46066062 |
| Eight-chunk replay | 0.68932955 | 0.68218319 | 0.51917477 | 0.46090503 |
| Replay minus control | -0.00005464 | -0.00017846 | +0.00000553 | +0.00024442 |

Both masked-score gates fail. The small all-row improvements do not rescue this
screen. Do not expand seeds, fine-tune, benchmark or submit this candidate.
This rejects the specified recipe; it does not prove every state-refresh method
is ineffective. A reduced diagnostic mismatch is not a generalization gain.

The treatment recorded 650.66 seconds in its training epochs. The audited
control recorded 221.88 seconds including observer work; the test suite also
shared resources during part of the treatment. Their ratio is not a clean
overhead benchmark. Exact metadata differences, metrics, checkpoint hashes and
gate are in [the paired result](runs/r6_state_replay/paired_result.json).
Also retained: [protocol](runs/r6_state_replay/protocol.json),
[training log](runs/r6_state_replay/replay8_s0.log),
[interactive chart](runs/r6_state_replay/results.html).

## A separate unresolved question: backward reach

The earlier `gru128_ch2000` trial is not a matched-update test of gradient
truncation. Its metadata and historical trainer specify four label-only epochs,
batch 128 and 3,160 updates, versus 6,320 for `gru128_rw1P3` at chunk 1,000.
Both used LR 0.002; final B was 0.6751249 versus 0.6751108. Doubling the chunk
also doubled the supervised normalization window and changed the optimizer/LR
cadence and state-boundary frequency. It predates ENS6 distillation. Evidence:
[long-chunk metadata](runs/gru128_ch2000/meta.json),
[ordinary metadata](runs/gru128_rw1P3/meta.json).

Moreover, the first loss rows of each chunk receive very little backward history;
a chunk length of 1,000 does not give every supervised row 1,000 backward steps.
[Aicher et al., section 4.1](https://proceedings.mlr.press/v115/aicher20a/aicher20a.pdf)
distinguish the backward span from the number of newly supervised rows. The
existing `scripts/gradient_audit.py` detaches all preceding chunks, so it does not
measure the omitted cross-boundary derivatives.

A fitting-only diagnostic can isolate that issue before another training run:
hold weights fixed, recompute identical current-weight forward states, and vary
only the detached boundary. Compare 0/64/256/1,000/4,000 retained prefix rows with
loss on the same 1,000-row suffix and its unchanged target-wise denominator.
Use multiple fitting batches, early and final weights, absolute and relative
parameter-gradient differences, signed aggregates, and suffix-position
decomposition. Verify identical predictions/losses and repeat-graph controls.
The longest tested horizon is a reference, not full-BPTT truth; tiny gradients
can make relative errors misleading. Final weights alone cannot rule out early
learning effects, and no SGD theorem is being asserted for clipped AdamW.

Only a reproducible material gradient difference would justify an overlapping
backward-span treatment. That treatment must preserve 1,000 newly supervised
rows and the existing update cadence, recompute overlap under current weights,
and never retain a graph across an optimizer update. This remains a proposed
diagnostic, not a measured improvement.

## Verification

The complete suite at `c434a37` passes **540 tests, 2 existing warnings, 208.25 s**.
Source hashes match the experiment protocol. The warnings concern non-writable
NumPy input in metric scoring and LightGBM sliced-array memory use. Evidence:
[raw log](runs/r6_state_replay/full_suite.log),
[receipt](runs/r6_state_replay/verification.json). Completed test build artifacts
were removed; logs, reports and model checkpoints are retained. Changed source
files are all below 1,000 lines; `connectome/train.py` is the largest at 804.

No submission or source publication was made. The latest retrieved official
[leaderboard](https://wundernn.io/connectome/leaderboard) response was a cached
2026-10-29 00:06 UTC snapshot: rank 91, score 0.66404, versus third place 0.67387.
It is not a fresh live observation; the [receipt](runs/r6_state_replay/leaderboard_snapshot.json)
records that limitation. The top-three goal is still active. The next concrete
step is the fitting-data gradient-horizon diagnostic above, not another replay
horizon selected on validation scores.
