# Privileged-residual predictability (pre-registered 2026-10-30)

Source: an external literature review of TECHNICAL_REPORT.md recommended, as its first and decisive
experiment, measuring how much of a lookahead teacher's advantage over the causal model a causal network
can predict on held-out sequences. A near-zero result would close the "better privileged teacher" branch; a
positive one would name the information the next student objective should target.

## Question

Let C = ENS6 (causal six-student ensemble, cached) and T a lookahead teacher (LA16 or LA64, cached). Train a
causal GRU128x2 R on the residual target r = clip(T) - clip(C), then score C + beta R. Under squared loss R
estimates E[T - C | X<=t] = E[T | X<=t] - C, so the question is whether ENS6 leaves teacher information that a
fresh causal network recovers (boosting on the teacher residual), not whether the future is predictable.

Tower-property expectation, written before any run: a perfect R makes C + R = E[T | X<=t], the ideal student
of T, and our LA16 students (B 0.6809) score below ENS6 (B 0.6830). Gains can therefore come only from R
correcting ENS6's own estimation error, the effect ENS6R already captured by blending (+0.0008 teacher B).

## Arms (both seed 0, same command except the target)

- `res_la16_e6`: `--distill RES_LA16_ENS6 --distill-alpha 1.0`, otherwise the gru128_ens6_e6 recipe
  (GRU128x2, P3 row weights, 6 epochs, batch 128, lr 2e-3, holdout 400).
- `res_la64_e6`: the same with RES_LA64_ENS6.

Targets are float32 files written by scripts/residual_target.py. R is trained on train only, so valid A, valid
B and the 400 holdout sequences are all out of sample for R and ENS6.

## Measurements (scripts/residual_probe.py)

1. B (true mask) of C + R at the fixed beta = 1, paired chain bootstrap against C.
2. B of C + beta R with beta chosen on valid A from 0, 0.125, ..., 1.5.
3. Train holdout (|y| x P3 soft mask) for C and C + R at beta = 1.
4. Metric-weighted correlation of R with the true residual T - C on B: all scored rows, quiet rows (no i0
   mid or trade-column change), tick class 3, quiet class 3.

## Gate (fixed before running)

Promote to a new teacher (ENS6 + R, then the standard student and valid-A fine-tune) only if, for either arm,
beta = 1 gives B >= C + 0.0010 with a chain interval excluding zero **and** holdout >= C + 0.0005.
Otherwise close the branch: a fresh causal network cannot recover a deployable part of the teacher
residual beyond what ENS6 already holds.

## Predictions (before running)

- Residual correlation on B: 0.10-0.25 overall, lower on quiet class-3 rows, LA64 below LA16.
- beta = 1, LA16: B -0.0010..+0.0008 vs ENS6, central -0.0002; LA64: -0.0020..+0.0005, central -0.0008.
- A-chosen beta 0.25-0.75 with B +0.0002..+0.0008 (an ensembling effect like ENS6R, not new information).
- Gate: fails for both arms.

## Results (2026-10-30, runs/residual_pipe/probe.json)

**Gate fails for both arms; the branch is closed.** ENS6 alone: B 0.68297, train holdout 0.67231.

| Arm | Residual corr on B (t0 / t1) | Quiet class 3 | C + R, beta 1: B gain [chain 95%] | A-chosen beta: B gain | Holdout gain |
|---|---|---|---|---|---|
| res_la16_e6 | 0.045 / 0.028 | 0.007 / 0.012 | -0.00022 [-0.00054, +0.00020] | beta 0: 0 | -0.00022 |
| res_la64_e6 | 0.017 / 0.013 | -0.002 / 0.004 | -0.00028 [-0.00063, +0.00008] | beta 0.5: -0.00002 | -0.00011 |

Outcome against the predictions: the residual correlation is far below the predicted 0.10-0.25 (LA64 below
LA16, as predicted); beta 1 is inside the predicted range; A picks beta 0 and 0.5 with no B gain, so not even
the expected ensembling effect appears. Both models trained normally (six epochs, finite losses). A fresh causal
GRU128 recovers almost none of the lookahead teachers' advantage over ENS6, and essentially none on quiet
class-3 rows where the gap lives. Within this model family, the teacher information that a causal prefix can
predict is already in ENS6; better privileged teachers or reachability-gated distillation have nothing left
to transfer. This does not test architectures other than GRU128.

Mathematical clarification from the later score-gap audit: the conditional-mean
argument above omits the outcome-dependent fitting weights. For the actual
weighted squared loss the population optimum is
R*(H) = E[w(T-C)|H] / E[w|H], where H is the available history and C is causal.
Thus C + R*(H) = E[wT|H] / E[w|H], not generally E[T|H]. The measured failures
remain unchanged. They bound these fitted GRU128 residual models, not all causal
functions or the irreducible error. The original pre-run predictions are retained.
