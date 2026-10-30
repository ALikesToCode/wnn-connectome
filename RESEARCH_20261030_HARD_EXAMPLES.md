# Hard-example training: retrain on the parts the model gets most wrong (pre-registered 2026-10-30)

The user's proposal: train on everything, find the parts of the training data where the model makes the most
mistakes, and train on those parts, so the worst part improves. This is hard-example mining, a cousin of
boosting. Closest earlier tests, both negative: a second GRU trained on what ENS6 misses relative to the
lookahead teachers recovers 1-5% of it (`RESEARCH_20261030_RESIDUAL.md`), and fine-tuning on the weakest tick
class alone leaves that class at 0.4286 -> 0.4293 (class specialists, 2026-10-28). Untested: choosing the
hard parts by the model's own errors rather than by class.

## Hardness (scripts/hard_weights.py, no labels from valid)

Each non-holdout train sequence is scored by the fold student that never trained on it
(`gru128_la16oof_f4_{0..3}`, folds of `connectome.data.train_folds`), so a row's error is out of sample, not a
memorized fit. Rows after warm-up are cut into 500-row blocks; a block's hardness is its |y| x P3-weighted mean
squared error over both targets, divided by the mean block hardness of its tick class (so hardness is not just
"class 3 has bigger targets"). Blocks with no weight are neutral (1).
- `P3HARD`: the user's literal version. Only the hardest 25% of blocks within each class train (weight x4),
  every other row gets zero weight.
- `P3HW`: soft version. Row weight x clip(hardness, 0.25, 4), renormalized to the original total weight.
Holdout sequences keep P3.

## Arms (seed 0, the `event_control_s0` recipe)

`--init runs/gru128_ens6_e6/last.pt --epochs 2 --lr 3e-4 --batch 64 --warmup-frac 0.03 --distill ENS6
--distill-alpha 0.5 --row-weight 1.0 --seed 0`, with `--p-name P3HARD` (`hard25_s0`), `--p-name P3HW`
(`hardw_s0`) and, as the paired control, `--p-name P3` rerun with today's code (`hardctl_s0`; the earlier
`event_control_s0` scored B 0.68322 / train holdout 0.67264). Scored with scripts/holdout_eval.py (B with the
true mask, 400-sequence train holdout) and scripts/score_anatomy.py (class-3 and per-row-type breakdown).

## Gate (fixed before running)

An arm passes if B >= control + 0.0010 **and** train holdout >= control, with class-3 within-class correlation
not lower than the control's. Pass: seed-1 replicate, then the valid-A fine-tune, before any export. Fail:
close hard-example weighting for this student.

## Prediction (before running)

The mistakes are mostly the unforeseeable next i0 book change, so extra weight on them buys memorization.
`hardw_s0`: B -0.0010..+0.0005 vs control, central -0.0003. `hard25_s0` (three quarters of the data dropped):
B -0.0030..0, central -0.0012, holdout lower. Both fail the gate.

## Result (2026-10-30): gate fails for both arms

`runs/hard_pipe/`, `runs/probes/hard_weights.json`, `runs/probes/score_anatomy_hard.json`,
`runs/probes/hard_eval.json`. The hardest quarter of blocks has a relative error of at least 1.19-1.40 times its
class mean; the soft weights raise 34% of blocks. The control reproduces `event_control_s0` exactly.

| Run | B | Train holdout | Class 0 | Class 1 | Class 2 | Class 3 | Class-3 tail sign error |
|---|---|---|---|---|---|---|---|
| `hardctl_s0` (P3, control) | 0.68322 | 0.67264 | 0.806 | 0.775 | 0.735 | 0.430 | 0.210 |
| `hardw_s0` (soft hardness weights) | 0.68076 (-0.0025) | 0.66694 (-0.0057) | 0.804 | 0.773 | 0.730 | 0.426 | 0.210 |
| `hard25_s0` (hardest 25% only) | 0.67605 (-0.0072) | 0.66103 (-0.0116) | 0.800 | 0.768 | 0.725 | 0.421 | 0.211 |

Both arms fail all three criteria, and both land below their predicted ranges: the prediction underestimated
the cost.

**Where it helps and where it hurts** (`scripts/hard_eval.py`). Blocks are ranked within class by the fold
students' error, the rule that chose the training weights (on B the mean of the four fold students is the
reference; quartiles use labels, so this is a diagnostic). Contributions add up to the score.

| Hardness quartile | B weight | Control corr | Soft corr | Hard-only corr | Hard-only change in B contribution |
|---|---|---|---|---|---|
| Easiest | 12.7% | 0.947 | 0.940 | 0.933 | -0.0036 |
| 2 | 19.4% | 0.895 | 0.889 | 0.879 | -0.0050 |
| 3 | 24.7% | 0.847 | 0.833 | 0.822 | -0.0070 |
| Hardest | 43.2% | 0.463 | 0.470 | 0.473 | +0.0084 |

On 800 train sequences the fine-tunes saw, the hardest quartile gains more (0.481 -> 0.495 soft, 0.500
hard-only), the other three lose more (hard-only -0.026 to -0.031 correlation), and the total falls even in
sample (0.6764 -> 0.6716 -> 0.6659).

- **The idea works where it aims, a little.** Training on the hard blocks raises the correlation on the
  hardest quarter of unseen B by +0.010 (hard-only) and +0.007 (soft), about half the in-sample gain (+0.019).
  About half of that is rescaling: recalibrated on A per tick class x row type (weighted least squares
  y ~ a p + b, every run), the hard-only gain is +0.006, and the hardest quarter's |y|-weighted sign error
  falls only from 28.28% to 28.20%. The model gets slightly better on the hard rows; it does not learn the
  next move. The pre-registered mechanism (pure memorization) was too strong, the predicted sign right.
- **These two fixed fine-tunes lose more elsewhere.** The three easier quarters (57% of the weight) lose
  0.016 of B contribution while the hardest
  gains 0.008 (calibrated: 0.010 against 0.004; net B -0.0060 hard-only, -0.0023 soft). Repeating the step
  (most wrong, then the next most wrong) was not tested and cannot be ruled out from these runs alone.
- **Rescaling alone is not a free gain.** The same A calibration applied to the control moves its B from
  0.68322 to 0.68340.
- **Decision:** close hard-example weighting for this student, as pre-registered. Open: the hard-only model is
  better on the hardest quarter, so a causal gate that could recognize those rows would recover part of
  +0.004 (calibrated) to +0.008 (raw), the gain of perfect routing by the labelled quartile, which no model
  has at inference.

Scope correction after the score-gap audit: the +0.004 to +0.008 above describes
switching on the labelled hardest quartile, not the maximum gain of any router.
A label-informed per-row convex mixture is a different, stronger diagnostic;
its result and a fixed input-only gate are in RESEARCH_20261030_SCORE_GAP_RESULTS.md.
The failed screen closes these tested weightings, not all possible specialist training.
