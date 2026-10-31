#!/usr/bin/env bash
# Seeds 1-2: plain mixed-objective continuation + A fine-tune vs incumbent + A fine-tune (addendum 19:26 UTC).
set -uo pipefail
cd /home/mysterious/storage/github/wnn-connectome
export PYTHONPATH="$PWD:$PWD/audit/gptpro_20261031/probes"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv/bin/python; CH=runs/probes/chain_ids_m2.npy; D=runs/arch_v2_20261031
cont() {
  local S=$1
  blade-testlock $PY -u -m architecture.train_pilot --init runs/gru128_ens6_e6_s$S/last.pt --out runs/arch_v2_mixed_base_s$S \
    --arm base --objective mixed --epochs 6 --batch 128 --chunk 1000 --lr .0003 --warmup-frac .03 --seed $S \
    --chains $CH --device cuda:0 --cuda-memory-fraction .22 > $D/train_base_s$S.log 2>&1
  echo "base s$S train exit $?" >> $D/status.log
  blade-testlock $PY -u -m architecture.train_pilot --init runs/arch_v2_mixed_base_s$S/last.pt --out runs/arch_v2_mixed_base_ftA_s$S \
    --arm base --objective mixed --training-split valid-a --epochs 4 --batch 64 --chunk 1000 --lr .0003 --warmup-frac .1 \
    --seed $S --chains $CH --device cuda:0 --cuda-memory-fraction .22 > $D/ftA_base_s$S.log 2>&1
  echo "base s$S ftA exit $?" >> $D/status.log
}
inc() {
  local S=$1
  blade-testlock $PY -u -m architecture.train_pilot --init runs/gru128_ens6_e6_s$S/last.pt --out runs/arch_v2_incumbent_ftA_s$S \
    --arm base --objective mixed --training-split valid-a --epochs 4 --batch 64 --chunk 1000 --lr .0003 --warmup-frac .1 \
    --seed $S --chains $CH --device cuda:0 --cuda-memory-fraction .15 > $D/incumbent_ftA_s$S.log 2>&1
  echo "incumbent s$S ftA exit $?" >> $D/status.log
}
cont 1 & sleep 15; cont 2 & sleep 15; inc 1 & sleep 15; inc 2 & wait
date -u > $D/CONT_DONE
