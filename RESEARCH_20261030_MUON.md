# Muon on the production GRU (pre-registered 2026-10-30)

An external strategy review (30 October) ranked a controlled optimizer comparison first among the remaining
cheap experiments: it changes how the GRU learns while leaving the exported model and the CPU cost
unchanged. Muon orthogonalizes each matrix update; Kimi K2/K3 use it at scale, and there is no evidence yet
for small recurrent regressors. Our evidence against a large effect: seeds of the ENS6 student converge to the
same function (seed averaging gains nothing), which suggests optimization is not the bottleneck.

## Treatment (connectome/train.py `--optimizer muon`)

torch.optim.Muon (torch 2.14, momentum 0.95, Nesterov, 5 Newton-Schulz steps, `adjust_lr_fn=
"match_rms_adamw"` so its learning rate is on the AdamW scale) on the 2-D hidden weights: input projection
(128x224) and each GRU layer's packed weight_ih and weight_hh (384x128), one block per packed matrix. AdamW
(betas 0.9/0.99) keeps the output head, all biases and any auxiliary module at `--lr` 2e-3. Both share
weight decay 1e-4, the 3% warm-up and the cosine schedule.

## Arms (seed 0, otherwise the gru128_ens6_e6 recipe)

`--distill ENS6 --distill-alpha 1.0 --epochs 6 --row-weight 1.0 --p-name P3 --lr 2e-3 --seed 0`, GRU128x2,
batch 128, 1,000-row chunks, 400-sequence holdout, with `--optimizer muon --muon-lr` 1e-3, 2e-3 and 4e-3:
`muon1e3_gru128_ens6_e6`, `muon2e3_gru128_ens6_e6`, `muon4e3_gru128_ens6_e6`.

Control: `gru128_ens6_e6` (AdamW, same seed and data order): B 0.68236, train holdout 0.67076. Seed spread of
this recipe on B: 0.68236 / 0.68202 / 0.68169. All scored with scripts/holdout_eval.py on `last.pt`.

## Gate (fixed before running)

The learning rate is chosen on the train holdout, not on B. The chosen arm passes if B >= 0.68336 (control
+0.0010, above the seed spread) and its holdout >= the control's. Pass: a seed-1 replicate and the
all-valid fine-tune with AdamW, compared with gru128_ens6_ftall_s1, before any export. Fail: no further
optimizer work (SOAP or SoftServe) unless the chosen arm is within +0.0005..+0.0010 on both measures, which
earns one seed replicate only.

## Prediction (before running)

All three arms within -0.0010..+0.0007 B of the control, central -0.0002; the gate fails.

## Results (2026-10-30, runs/muon_pipe/holdout.jsonl)

**Gate fails; no further optimizer work.**

| Run | B | B vs control | Train holdout | Holdout vs control |
|---|---|---|---|---|
| gru128_ens6_e6 (AdamW control) | 0.68236 | | 0.67076 | |
| muon1e3_gru128_ens6_e6 | 0.68200 | -0.00036 | 0.67139 | +0.00063 |
| muon2e3_gru128_ens6_e6 | 0.68268 | +0.00032 | 0.67139 | +0.00063 |
| muon4e3_gru128_ens6_e6 (chosen on holdout) | 0.68220 | -0.00016 | 0.67177 | +0.00101 |

The holdout picks 4e-3, whose B is 0.00016 below the control, so the gate (B >= 0.68336) and the reduced
replicate condition (+0.0005 on both measures) both fail. All arms are inside the predicted B range. Muon
reaches a given score sooner (epoch-0 B 0.6802 for every learning rate vs 0.6784 for AdamW) and lifts the
old-period train holdout by +0.0006..+0.0010 in all three arms, but by the last epoch B is level with AdamW.
With the seed spread of 0.0007 on B, Muon converges to the same function as AdamW; optimization is not
what limits the causal student.
