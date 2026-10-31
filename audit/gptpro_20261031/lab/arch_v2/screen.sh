#!/usr/bin/env bash
# Architecture pilot v2, seed-0 screen (outside audit PROTOCOL.md section 4), run on cuda:0.
set -uo pipefail
cd /home/mysterious/storage/github/wnn-connectome
export PYTHONPATH="$PWD:/home/mysterious/storage/scratch/connectome-gptpro-20261031/ext_pkg/alpha-connectome-audit/probes"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv/bin/python; BASE=runs/gru128_ens6_e6/last.pt; CH=runs/probes/chain_ids_m2.npy
D=runs/arch_v2_20261031
arm() {
  local A=$1
  blade-testlock $PY -u -m architecture.train_pilot --init $BASE --out runs/arch_v2_mixed_${A}_s0 \
    --arm $A --objective mixed --epochs 6 --batch 128 --chunk 1000 --lr .0003 --warmup-frac .03 --seed 0 \
    --chains $CH --device cuda:0 --cuda-memory-fraction .26 > $D/train_${A}.log 2>&1
  echo "$A train exit $?" >> $D/status.log
  blade-testlock $PY -u -m architecture.train_pilot --init runs/arch_v2_mixed_${A}_s0/last.pt \
    --out runs/arch_v2_mixed_${A}_ftA_s0 --arm $A --objective mixed --training-split valid-a \
    --epochs 4 --batch 64 --chunk 1000 --lr .0003 --warmup-frac .1 --seed 0 \
    --chains $CH --device cuda:0 --cuda-memory-fraction .26 > $D/ftA_${A}.log 2>&1
  echo "$A ftA exit $?" >> $D/status.log
}
incumbent() {
  blade-testlock $PY -u -m architecture.evaluation --ckpt $BASE --out runs/arch_v2_incumbent_eval_s0 \
    --chains $CH --device cuda:0 > $D/incumbent_eval.log 2>&1
  echo "incumbent eval exit $?" >> $D/status.log
  blade-testlock $PY -u -m architecture.train_pilot --init $BASE --out runs/arch_v2_incumbent_ftA_s0 \
    --arm base --objective mixed --training-split valid-a --epochs 4 --batch 64 --chunk 1000 \
    --lr .0003 --warmup-frac .1 --seed 0 --chains $CH --device cuda:0 --cuda-memory-fraction .18 > $D/incumbent_ftA.log 2>&1
  echo "incumbent ftA exit $?" >> $D/status.log
}
arm base & sleep 20
arm unsigned & sleep 20
arm signed & sleep 20
incumbent &
wait
blade-testlock $PY -u -m architecture.compare --base runs/arch_v2_mixed_base_ftA_s0/evaluation \
  --unsigned runs/arch_v2_mixed_unsigned_ftA_s0/evaluation --signed runs/arch_v2_mixed_signed_ftA_s0/evaluation \
  --out runs/arch_v2_mixed_screen_s0.json > $D/compare.log 2>&1
echo "compare exit $?" >> $D/status.log
date -u > $D/SCREEN_DONE
