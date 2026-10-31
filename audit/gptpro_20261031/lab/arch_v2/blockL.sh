#!/usr/bin/env bash
# Block L: memory branch on the LA16ENS target (RESEARCH_20261031_ARCH_MEMORY.md addendum 18:40 UTC).
set -uo pipefail
cd /home/mysterious/storage/github/wnn-connectome
until [ -f runs/arch_v2_20261031/SCREEN_DONE ]; do sleep 30; done
export PYTHONPATH="$PWD:$PWD/audit/gptpro_20261031/probes"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv/bin/python; CH=runs/probes/chain_ids_m2.npy; D=runs/arch_v2_20261031
arm() {
  local A=$1
  blade-testlock $PY -u -m architecture.train_pilot --init runs/gru128_la16ens_e6/last.pt --out runs/arch_v2_la16ens_${A}_s0 \
    --arm $A --objective teacher --teacher LA16ENS --epochs 6 --batch 128 --chunk 1000 --lr .0003 --warmup-frac .03 \
    --seed 0 --chains $CH --device cuda:0 --cuda-memory-fraction .22 > $D/la16ens_${A}.log 2>&1
  echo "la16ens $A exit $?" >> $D/status.log
}
arm base & sleep 20; arm unsigned & sleep 20; arm signed & wait
date -u > $D/BLOCKL_DONE
