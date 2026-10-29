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

The training comparison and final full-suite verification are pending.
