# Are heavy-tailed inputs a mistake every model inherits? (pre-registered 2026-10-31)

Every model since the first GRU feeds the same input: the 112 raw columns and their 112 first differences,
standardized with one global mean and standard deviation per column, straight into the first layer. No model
bounds those values. A shared input flaw would cap every architecture and every teacher at once, which is one
candidate explanation for the common 0.682-0.684 B plateau.

## Evidence that motivates the test

`runs/input_tails_20261031/tails.py` standardizes 50 random train and 50 random valid sequences (rows >= 99) with
the `gru128_ens6_e6` statistics (receipt `tails.json`):

| | Train | Valid |
|---|---:|---:|
| Columns with excess kurtosis > 100 | 49 | 36 |
| Columns with more than 0.1% of rows beyond 8 standard deviations | 92 | 100 |
| Largest absolute standardized value | 86.5 (d65) | 240.2 (d70) |

The heaviest columns are price-like levels of both instruments (x1, x2, x4, x7, x12, x17, x54) and differences
of i1 columns (d54, d65 and d70 price-like, d77 volume-like). A value of 100-240 standard deviations drives the first layer far outside its usual range on
that row, so the input weights for such a column must stay small, which also shrinks the column's ordinary
values. No earlier run bounded the main model's inputs (`NOTES.md`, `DIAGNOSIS.md` and the research files mention
input clipping only for later readout probes).

## Fixed experiment

`--in-squash` (`connectome/model.py:squash_inputs`) applies, after standardization and before the input layer,
either `asinh(u)` (keeps sign and order, near-identity for |u| < 1, about 6.2 at u = 240) or a clip to [-8, 8].
The CPU export refuses either until the engine implements it.

Two GRU128 runs on the `gru128_la16ens_e6` recipe (2 layers, d_in 128, LA16ENS target with alpha 1, P3 row
weights, batch 128, 1,000-row chunks, lr 2e-3, 6 epochs, seed 0), started together on the same GPU:

1. `sq_ctl_s0`: no squash, a fresh control under the current code (its distance from the old run's B 0.68167
   measures run-to-run noise);
2. `sq_asinh_s0`: `--in-squash asinh`.

Same seed, so both start from the same weights and see the same batch order. Each epoch logs B and the trainer
hold_all. The final checkpoints are scored with `scripts/holdout_eval.py` (B true mask, holdout P3).

## Gate and decisions (fixed before any result)

- **Pass**: asinh minus control is at least +0.0010 B, and both holdout measures (trainer hold_all and
  holdout_eval) are higher for asinh. Then add asinh to the CPU engine with a parity test, add a clip8 arm to
  separate bounding from tail preservation, and retrain the deployable student with it.
- **Fail**: anything else. The input scaling is then not the shared limit, and it is closed.
- If the fresh control is more than 0.0010 away from 0.68167, run-to-run noise is as large as the gate, and a
  second seed pair is needed before either verdict.

Prediction: asinh minus control +0.0005 B (range -0.0010 to +0.0030); the fresh control within 0.0005 of 0.68167.
