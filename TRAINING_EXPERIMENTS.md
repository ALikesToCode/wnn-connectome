# Training-only event supervision

Run from this worktree with the shared read-only `data` symlink and only
`runs/gru128_ens6_e6` linked to the initialization run. New run directories are local.

```sh
export PYTHONPATH=.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PY=/home/mysterious/storage/github/wnn-connectome/.venv/bin/python

blade-testlock "$PY" -m connectome.train --name event_aux_s0 \
  --init runs/gru128_ens6_e6/last.pt --epochs 2 --lr 3e-4 \
  --batch 64 --chunk 1000 --seed 0 --hidden 128 --d-in 128 --layers 2 \
  --row-weight 1 --row-floor 0.05 --p-name P3 \
  --distill ENS6 --distill-alpha 0.5 --event-aux

blade-testlock "$PY" -m connectome.train --name event_control_s0 \
  --init runs/gru128_ens6_e6/last.pt --epochs 2 --lr 3e-4 \
  --batch 64 --chunk 1000 --seed 0 --hidden 128 --d-in 128 --layers 2 \
  --row-weight 1 --row-floor 0.05 --p-name P3 \
  --distill ENS6 --distill-alpha 0.5
```

`--event-aux` fits separate uncentered jump-energy axes on every eighth price
event in the first 128 sorted, eligible training sequences. This replaces the
report's temporary class-3 sample and external axis file: fitting is reproducible,
requires no external artifact, and excludes the model's holdout. The largest axis
coordinate fixes its sign. Fit indices, counts, energy shares and axes go to
`meta.json`; no cache is written under `data`.

Labels for both instruments and horizons 8/32/128 come from full sequences before
TBPTT slicing. A current-row event is excluded. Rows without the complete horizon
are ignored. The six cross-entropies use all uncensored rows after row 98,
independent of competition-label weights. The separate linear head is optimized
alongside the student, but neither its weights nor its flag enter the ordinary
SeqModel checkpoint/config or export.

Before the first update, one extra full-batch TBPTT pass accumulates each
objective's `inp.weight` gradient using full-batch denominators. The event multiplier
is `clip(0.2 * main_norm / event_norm, 1e-4, 0.05)`, with 0.01 for a zero norm,
then remains frozen. Norms and the multiplier are printed and saved in `meta.json`;
epoch logs include event CE and the frozen multiplier. No validation data is used
to fit axes or calibrate. Unsupported combinations fail before creating outputs.

These commands run complete experiments; the report's 25-minute budget per arm
still applies. Short smoke runs establish execution and checkpoint compatibility,
not predictive improvement or scorer performance.
