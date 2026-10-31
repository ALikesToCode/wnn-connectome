#!/usr/bin/env bash
# 64-update cost/learning profiles for the three architecture-pilot arms (never candidates).
set -uo pipefail
cd /home/mysterious/storage/github/wnn-connectome
export PYTHONPATH="$PWD:/home/mysterious/storage/scratch/connectome-gptpro-20261031/ext_pkg/alpha-connectome-audit/probes"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
D=runs/arch_v2_20261031; mkdir -p $D
for ARM in base unsigned signed; do
  blade-testlock .venv/bin/python -u -m architecture.train_pilot --init runs/gru128_ens6_e6/last.pt \
    --out runs/arch_v2_profile_${ARM}_s0 --arm $ARM --objective mixed --seed 0 --chains runs/probes/chain_ids_m2.npy \
    --epochs 6 --batch 128 --chunk 1000 --lr .0003 --warmup-frac .03 --max-updates 64 --no-final-eval \
    --cuda-memory-fraction .58 --device cuda:0 > $D/profile_${ARM}.log 2>&1
  echo "profile $ARM exit $?" >> $D/status.log
done
date -u > $D/PROFILE_DONE
