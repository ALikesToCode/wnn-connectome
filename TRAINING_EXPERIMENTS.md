# Training-only experiments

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

## Same-class sequence mixup

Use the same environment and Python executable as above. This reproduces the
saved `gru128_ens6_e6/meta.json` recipe from scratch, including its default
`--wd 1e-4 --warmup-frac 0.03 --clip 1 --holdout 400 --amp none`.

```sh
blade-testlock "$PY" -m connectome.train --name seq_mixup_s0 \
  --epochs 6 --lr 0.002 --batch 128 --chunk 1000 --seed 0 \
  --hidden 128 --d-in 128 --layers 2 \
  --row-weight 1 --row-floor 0.05 --p-name P3 \
  --distill ENS6 --distill-alpha 1.0 --seq-mixup

blade-testlock "$PY" -m connectome.train --name seq_mixup_control_s0 \
  --epochs 6 --lr 0.002 --batch 128 --chunk 1000 --seed 0 \
  --hidden 128 --d-in 128 --layers 2 \
  --row-weight 1 --row-floor 0.05 --p-name P3 \
  --distill ENS6 --distill-alpha 1.0
```

`--seq-mixup` computes each eligible train sequence's smallest positive absolute
label across both targets and all rows, before clipping, then snaps it to
`[0.125433, 0.241330, 0.468536, 0.656868]`. This runs once at startup; no class array
is read from an external report or written under shared `data`. Class counts and
the fixed augmentation settings are recorded in `meta.json`.

An independent seeded RNG selects 30% of original training batches. Within each
class, a random shuffle defines disjoint pairs; each pair gets one Beta(0.2,0.2)
lambda, held across the full sequence, all features and both targets. Both
orientations of the pair are retained, so batch size and total original weight
mass are preserved. An odd singleton remains unchanged. This specifies pairing
details the report left open.

Mixing happens on raw X before causal features and before initializing recurrent
state. For original configured targets v and weights w = row_weight * |clip(Y)|,
the mixed loss uses W = lambda*w_a + (1-lambda)*w_b and
V = (lambda*w_a*v_a + (1-lambda)*w_b*v_b)/W (V=0 where W=0). Each TBPTT optimizer
step normalizes each target over the entire effective batch, as the original
trainer does; pairs are never normalized independently. Microbatching is rejected.
Unselected batches use the original loss path. Online teachers and other input
augmentations are rejected, avoiding teacher recomputation on synthetic paths.

When `--train-on-valid` is also supplied, added validation sequences train through
the original path: they are never paired, mixed, or used to derive train classes.
The two prescribed first experiments remain train-only. Epoch logs include
`mixup_batches`. No mixup data, parameters or flags enter SeqModel checkpoints.

## Verification

- Event and feature-KD tests: 37 passed, 1 skipped.
- Mixup, teacher-mixing and event tests: 37 passed.
- Full suite, once through `blade-testlock`: 384 passed, 2 skipped in 235.99 s.
  The skips require the real LA16 teacher, which is not linked in this worktree.
- With both flags disabled, a two-epoch synthetic ENS6/label-blend run matches
  revision `30f683f`: identical losses and byte-identical `last.pt` files.
- Core correctness/import lint passes for all changed Python files. The new
  modules and tests also pass the configured lint rules. No inference/export
  source changed; saved experiment checkpoints load strictly into SeqModel.

Full-length CUDA smoke training-loop times (including batch reads, excluding
startup fitting and evaluation) on this shared machine:

- Event control: 2.304 s / 2 batches = 1.152 s/batch.
- Event arm: 3.459 s / 2 batches = 1.730 s/batch, including the one-time calibration
  pass. Main/event input-gradient norms were 0.042664 / 0.037450; weight clamped
  to 0.05.
- Mixup control: 12.660 s / 8 batches = 1.583 s/batch.
- Mixup arm: 13.844 s / 8 batches = 1.731 s/batch; 2 batches were selected.

Smokes used the commands above with `--epochs 1 --holdout 2 --eval-valid 2`, plus
`--max-train 128` for event arms or `--max-train 1024` for mixup arms, and distinct
`smoke_*` run names. Every smoke was capped at 300 seconds through `blade-testlock`;
no full training was run. Logs, checkpoints, failed-iteration test artifacts and
baseline-byte evidence remain under this worktree's own `runs/`. These short
timings and tiny evaluation subsets do not establish experiment quality or scorer
runtime. Changed handwritten source files are all below 1,000 lines; `train.py`
remains 712 lines, with labels/calibration and mixup in their own modules.
