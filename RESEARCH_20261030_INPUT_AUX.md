# Joint future-input auxiliary on the production student (pre-registered 2026-10-30)

All three October paper reviews (Looking Ahead / future-context prediction 2610.29989, JEPA-style predictive
closure 2610.27364, PathFM 2610.22358) converge on one untested training-only idea: predict future inputs
jointly with the main target, so the recurrent state is shaped by what comes next while inference is
unchanged. What was tested before is different: staged input pretraining followed by label training
(2026-10-29, -0.0011 / -0.0025), next-event heads (rejected), and future-target offset heads.

## Treatment (connectome/train.py `--input-aux W`)

A linear head on the top GRU state predicts, for all 112 raw channels and horizons 16, 64 and 256,
mean(X[t+1:t+h+1]) - X[t] (connectome/input_prediction.py), normalized by a per-task RMS fitted on the
same 48 training sequences as the feature statistics. Loss = the unchanged ENS6 distillation MSE + W x the
mean normalized MSE over the 336 tasks, on rows 99..19743 (rows without a complete 256-row future have no
auxiliary loss). The head is outside the model, never enters the checkpoint, and the production output
layer keeps training on the main loss. Inference and CPU cost are unchanged.

The main loss falls from ~0.05 to ~0.002 over training, while a useful input predictor sits near 0.4-0.5
normalized MSE. The two weights bracket the auxiliary from comparable-to-main to dominant late in training.

## Arms (seed 0, otherwise the gru128_ens6_e6 recipe, AdamW)

`--distill ENS6 --distill-alpha 1.0 --epochs 6 --row-weight 1.0 --p-name P3 --lr 2e-3 --seed 0` with
`--input-aux 0.003` (`inaux003_gru128_ens6_e6`) and `--input-aux 0.03` (`inaux03_gru128_ens6_e6`).
Control: `gru128_ens6_e6`, B 0.68236, train holdout 0.67076 (seed spread on B 0.68169-0.68236). Scored with
scripts/holdout_eval.py on `last.pt`.

## Gate (fixed before running)

The weight is chosen on the train holdout. The chosen arm passes if B >= 0.68336 and its holdout >= the
control's. Pass: seed-1 replicate and the all-valid fine-tune before any export. Fail: close the
future-input auxiliary family (Looking Ahead, JEPA, PathFM variants) for this student.

## Prediction (before running)

Both arms within -0.0015..+0.0007 B of the control, central -0.0003 (the stronger weight lower); the gate
fails.

## Results (2026-10-30, runs/inaux_pipe/holdout.jsonl)

**Gate fails; the future-input auxiliary family is closed for this student.**

| Run | B | B vs control | Train holdout | Holdout vs control |
|---|---|---|---|---|
| gru128_ens6_e6 (control) | 0.68236 | | 0.67076 | |
| inaux003_gru128_ens6_e6 (chosen on holdout) | 0.68187 | -0.00049 | 0.67058 | -0.00018 |
| inaux03_gru128_ens6_e6 | 0.68138 | -0.00098 | 0.67022 | -0.00054 |

Both arms are inside the predicted range and the stronger weight is lower, as predicted. The auxiliary is
learned (the logged loss includes it: final 0.0047 and 0.0221 against 0.0018 for the control), and it
costs B in proportion to its weight. Shaping the recurrent state to forecast future inputs competes with the
teacher target instead of adding usable information, the same result as staged input pretraining.
