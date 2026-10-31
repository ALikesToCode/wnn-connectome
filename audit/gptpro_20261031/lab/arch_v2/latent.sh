#!/usr/bin/env bash
set -uo pipefail
cd /home/mysterious/storage/github/wnn-connectome
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
L=/home/mysterious/storage/scratch/connectome-gptpro-20261031/ext_arch/architecture_lab/latent_filter
M=/home/mysterious/storage/scratch/connectome-gptpro-20261031/mine; D=runs/arch_v2_20261031
arm() {
  local C=$1
  blade-testlock .venv/bin/python $L/integration.py --repo $PWD --checkpoint runs/gru128_ens6_e6/last.pt \
    --data-root $PWD/data --fit-ids $M/FIT_IDS.npy --teacher ENS6 --p-name P3 --clock $C --alpha .5 \
    --device cuda:0 --batch 32 --chunk 1000 --epochs 6 --max-updates 0 --out runs/latent_${C}_a05_s0 > $D/latent_${C}.log 2>&1
  echo "latent $C fit exit $?" >> $D/status.log
  blade-testlock .venv/bin/python $M/latent_eval.py $PWD $L runs/latent_${C}_a05_s0/adapter.pt $D/latent_${C}_eval.json > $D/latent_${C}_eval.log 2>&1
  echo "latent $C eval exit $?" >> $D/status.log
}
blade-testlock .venv/bin/python $M/latent_eval.py $PWD $L none $D/latent_base_eval.json > $D/latent_base_eval.log 2>&1
echo "latent base eval exit $?" >> $D/status.log
arm price & sleep 20; arm row & wait
date -u > $D/LATENT_DONE
