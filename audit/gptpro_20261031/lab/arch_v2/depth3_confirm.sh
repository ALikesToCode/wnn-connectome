#!/usr/bin/env bash
# Seeds 1 and 2 of gru128x3_ens6_e6 (only if seed 0 passes its gate), in parallel.
set -uo pipefail
cd /home/mysterious/storage/github/wnn-connectome
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=runs/arch_v2_20261031
one() {
  local S=$1 N=gru128x3_ens6_e6_s$1; mkdir -p runs/$N
  blade-testlock .venv/bin/python -u -m connectome.train --name $N --rnn gru --hidden 128 --d-in 128 --layers 3 \
    --epochs 6 --batch 128 --chunk 1000 --lr 2e-3 --seed $S --row-weight 1.0 --p-name P3 --distill ENS6 --distill-alpha 1.0 \
    --mem-frac 0.2 > runs/$N/stdout.log 2>&1
  echo "$N train exit $?" >> $D/status.log
  blade-testlock .venv/bin/python -u scripts/holdout_eval.py $N --batch 64 >> $D/holdout.jsonl 2>> $D/holdout.log
  echo "$N eval exit $?" >> $D/status.log
}
one 1 & sleep 30; one 2 & wait
date -u > $D/DEPTH3_CONFIRM_DONE
