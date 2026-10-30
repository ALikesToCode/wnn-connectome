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
