#!/usr/bin/env bash
# Rerun of the seed-2 incumbent A fine-tune, which hit a GPU OOM while another agent's job shared the card.
set -uo pipefail
cd /home/mysterious/storage/github/wnn-connectome
export PYTHONPATH="$PWD:$PWD/audit/gptpro_20261031/probes"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv/bin/python; CH=runs/probes/chain_ids_m2.npy; D=runs/arch_v2_20261031
until [[ -e $D/CONT_DONE ]]; do sleep 30; done
for attempt in 1 2 3 4; do
  rm -rf runs/arch_v2_incumbent_ftA_s2
  blade-testlock $PY -u -m architecture.train_pilot --init runs/gru128_ens6_e6_s2/last.pt --out runs/arch_v2_incumbent_ftA_s2 \
    --arm base --objective mixed --training-split valid-a --epochs 4 --batch 64 --chunk 1000 --lr .0003 --warmup-frac .1 \
    --seed 2 --chains $CH --device cuda:0 --cuda-memory-fraction .15 > $D/incumbent_ftA_s2_retry$attempt.log 2>&1
  rc=$?; echo "incumbent s2 ftA retry$attempt exit $rc" >> $D/status.log
  [[ $rc -eq 0 ]] && break
  sleep 300
done
date -u > $D/INC2_DONE
