#!/usr/bin/env bash
# Architecture pilot v2 confirmation, seeds 1 and 2 (PROTOCOL.md section 4). Usage: arch_confirm.sh ARM [ARM...]
set -uo pipefail
cd /home/mysterious/storage/github/wnn-connectome
export PYTHONPATH="$PWD:$PWD/audit/gptpro_20261031/probes"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv/bin/python; CH=runs/probes/chain_ids_m2.npy; D=runs/arch_v2_20261031
run() {
  local A=$1 S=$2 BASE=runs/gru128_ens6_e6_s$2/last.pt
  blade-testlock $PY -u -m architecture.train_pilot --init $BASE --out runs/arch_v2_mixed_${A}_s$S \
    --arm $A --objective mixed --epochs 6 --batch 128 --chunk 1000 --lr .0003 --warmup-frac .03 --seed $S \
    --chains $CH --device cuda:0 --cuda-memory-fraction .15 > $D/train_${A}_s$S.log 2>&1
  echo "$A s$S train exit $?" >> $D/status.log
  blade-testlock $PY -u -m architecture.train_pilot --init runs/arch_v2_mixed_${A}_s$S/last.pt \
    --out runs/arch_v2_mixed_${A}_ftA_s$S --arm $A --objective mixed --training-split valid-a \
    --epochs 4 --batch 64 --chunk 1000 --lr .0003 --warmup-frac .1 --seed $S \
    --chains $CH --device cuda:0 --cuda-memory-fraction .15 > $D/ftA_${A}_s$S.log 2>&1
  echo "$A s$S ftA exit $?" >> $D/status.log
}
for S in 1 2; do for A in base "$@"; do run $A $S & sleep 20; done; done
wait
date -u > $D/ARCH_CONFIRM_DONE
