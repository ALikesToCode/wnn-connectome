# Longer-lookahead label-half replacement

Pre-registered on 2026-10-29 before target generation, candidate training or candidate
evaluation. This document stays unchanged after execution; record outcomes separately.

## Hypothesis and evidence limits

The production valid-period fine-tune uses target `0.5*ENS6 + 0.5*clip(Y)`.
Replace the label half with the fixed LA64 teacher: `0.5*ENS6 + 0.5*LA64`.
Keep the original real-label magnitude and true-mask loss weights. The hypothesis is
that the privileged teacher reduces target noise while retaining enough valid-period
information to improve the deployed causal model.

A review of prior recipes found no longer-lookahead replacement of this label half.
On 96 sampled valid-A sequences, LA64-minus-ENS6 has roughly 48% of the weighted
variance of Y-minus-ENS6, correlation about 0.66, and calibration slopes 0.95/0.96.
These are exploratory, noncausal teacher diagnostics; they do not show that a student
can recover the increment. Evidence is in
`/home/mysterious/storage/scratch/connectome-objective-audit/REPORT.md`, `label_half.py`
and `calib.py`. No new result is inferred from a lower-variance target alone.

LA64 was fitted on train sequences, excluding the fixed 400-sequence holdout. However,
its historical checkpoint was selected using validation scores, and ENS6's membership
was selected on A. Neither A/B direction is a pristine holdout of the whole research
process. A reverse-fold check is a fixed robustness confirmation, not fresh-period proof.
The small ENS6 teacher/student score gap is an empirical observation, not a mathematical
upper bound on all causal architectures or finite-sample student generalization.

Main risks: LA64 may remove useful period-specific residuals; its remaining tail forecast
may pull the model toward the training period; its extra information may be unpredictable
causally. Earlier LA16-only fine-tuning lost to the mixed-label control. Historical local
fine-tune gains transferred to public, but that multiplier is not a reliable forecast.

## Fixed experiment

- Initializers: `gru128_ens6_e6`, `gru128_ens6_e6_s1`, `gru128_ens6_e6_s2`, each `last.pt`.
  Save their current checkpoint and metadata hashes before training.
- Make `MIX_ENS6_LA64_F32` with exactly equal weights of the existing ENS6 and LA64
  arrays, clipping each source to [-2,2] before averaging. Preserve the average in
  float32 to avoid an extra half-precision rounding step. The trainer opens both
  splits, so write both train and valid packets; only the chosen valid half trains.
  Save hashes of both sources, both mixtures and the producer code.
- Three contemporaneous control/treatment pairs, each fine-tuned on A only. All use
  the plain two-layer GRU128, four epochs, batch 64, chunk 1000, lr 0.0003, weight
  decay 0.0001, warmup fraction 0.10, AdamW betas (0.9,0.99), clip 1, seed 0,
  FP32 training with the existing TF32 settings, holdout 400 and no train batches.
- Control: ENS6, distillation alpha 0.5. Treatment: MIX_ENS6_LA64_F32, alpha 1.
  Both use `--row-weight 1 --row-floor 0.05 --p-name P3 --valid-true-mask` and
  real-label magnitude weights. No augmentation, auxiliary head, parameter freeze,
  early stopping, checkpoint averaging or hyperparameter search.
- Fresh run names `r11_ftA_control_b{0,1,2}` / `r11_ftA_la64_b{0,1,2}`.
  Run serially, control then treatment within each base. Refuse existing run outputs.
  Four epochs imply 1,120 optimizer updates. Evaluate only the final `last.pt` for
  decisions; any trainer intermediate scores are descriptive and cannot select a model.
- Common final evaluator: FP32 with TF32 off, clipped global weighted Pearson on
  masked B and all-row B, B excluding known A-linked chains, and P3-weighted train
  holdout. Save per-sequence six-moment arrays and exact IDs for reproducible contrasts.

## Advancement gates

All stage-one conditions must hold:

1. Mean of the three paired masked-B gains is at least **+0.0007**, and every pair is positive.
2. Each target's mean paired masked-B gain is nonnegative.
3. No pair loses more than **0.0005** on P3-weighted train holdout.
4. All-row B gain is nonnegative in every pair, and the mean unlinked-B masked gain is positive.
5. The 95% paired known-chain bootstrap interval for the **mean of the three pair gains**
   has lower endpoint above zero. Use 1,000 draws, seed 2026102903, resampling the same
   chains across all seeds; never treat repeated predictions as independent sequences.

Only after stage one passes, run the declared reverse-fold control and treatment from
base 0, fitting B and scoring A: `r11_ftB_control_b0`, `r11_ftB_la64_b0`. All settings
stay the same. Their masked-A gain must be positive and at least half the stage-one
mean gain, both target gains nonnegative, all-row A gain nonnegative, and P3-weighted
holdout loss no larger than 0.0005. Report the unlinked-A result and its paired interval.

Failure of either stage parks this exact replacement. Do not sweep LA32, weights,
learning rate, epochs or seeds using these outcomes. The central speculative effect
is 0 to +0.0005 B, with plausible losses; the advancement threshold exceeds that guess.

## Public decision, conditional on both stages passing

Fine-tune base 0 on all valid sequences with the same four-epoch recipe and treatment
target. This matches the seed-0 public control's settings apart from the target.
Require unchanged ordinary model configuration, deterministic streaming/chunk parity,
export parity PASS, and a CPU run compatible with the existing roughly 25-minute single.
Never export LA64, teacher features or future-dependent processing.

Only then may slot 3 contain this new single. Pre-registered public prediction interval:
**0.6635–0.6670**; advancement requires **at least 0.6650**. Below the gate, no replication
and no use of slots 4–5 for this route. A pass permits same-recipe base-seed replications
in the remaining slots after their own parity checks; use at most two concurrent scores.
An incremental pass is not first place and does not close the objective.

Training/evaluation uses one bounded GPU job at a time, two CPU compute threads and a
30% VRAM allocation cap. Exact commands, hashes and run receipts go under
`runs/r11_first_place/`. Keep code and models local; no push or participant sharing.
