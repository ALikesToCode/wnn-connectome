#!/usr/bin/env bash
# One reproducible research run. Refuse to overwrite any earlier checkpoint or log.
set -euo pipefail
cd "$(dirname "$0")/.."
clock=${1:-}
seed=${2:-0}
if [[ $# -gt 2 || ! "$clock" =~ ^(row|event)$ || ! "$seed" =~ ^[0-9]+$ ]]; then
  echo "usage: tools/run_instrument.sh row|event [seed]" >&2
  exit 2
fi
name="gru112_inst48_${clock}_la16_s${seed}"
out="runs/$name"
mkdir "$out"
trap 'status=$?; printf "%s\n" "$status" > "$out/exit_code"' EXIT
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CONNECTOME_MEM_FRAC=0.4
blade-testlock .venv/bin/python -u -m connectome.train \
  --name "$name" --hidden 112 --d-in 112 --layers 2 \
  --instrument-memory 48 --instrument-clock "$clock" \
  --epochs 6 --batch 128 --chunk 1000 --lr 0.002 --wd 0.0001 \
  --seed "$seed" --row-weight 1 --row-floor 0.05 --p-name P3 \
  --distill LA16 --distill-alpha 1 --loss mse \
  > "$out/stdout.log" 2>&1
blade-testlock .venv/bin/python -u -m scripts.holdout_eval "$name" \
  > "$out/holdout.json" 2>> "$out/stdout.log"
cat "$out/holdout.json"
