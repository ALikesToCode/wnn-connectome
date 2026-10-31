#!/usr/bin/env bash
# RESEARCH_20261031_ARCH_MEMORY.md Addendum E: 12-epoch mixed and 6-epoch teacher-only continuations, seeds 0-2.
set -uo pipefail
cd /home/mysterious/storage/github/wnn-connectome
export PYTHONPATH="$PWD:$PWD/audit/gptpro_20261031/probes"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv/bin/python; CH=runs/probes/chain_ids_m2.npy; D=runs/arch_v2_20261031
fit() {  # out init log args...
  local out=$1 init=$2 log=$3; shift 3
  for attempt in 1 2 3; do
    rm -rf $out
    blade-testlock $PY -u -m architecture.train_pilot --init $init --out $out --arm base --chunk 1000 --lr .0003 \
      --chains $CH --device cuda:0 --cuda-memory-fraction .22 "$@" > $D/$log.attempt$attempt.log 2>&1
    rc=$?; echo "$log attempt$attempt exit $rc" >> $D/status.log
    [[ $rc -eq 0 ]] && return 0
    sleep 240
  done
  return 1
}
chain() {
  local S=$1 INIT=runs/gru128_ens6_e6_s$1/last.pt
  [[ $S -eq 0 ]] && INIT=runs/gru128_ens6_e6/last.pt
  fit runs/arch_v2_mixed12_base_s$S $INIT mixed12_s$S --objective mixed --epochs 12 --batch 128 --warmup-frac .03 --seed $S \
    && fit runs/arch_v2_mixed12_base_ftA_s$S runs/arch_v2_mixed12_base_s$S/last.pt mixed12_ftA_s$S --objective mixed \
       --training-split valid-a --epochs 4 --batch 64 --warmup-frac .1 --seed $S
  fit runs/arch_v2_teacher_base_s$S $INIT teacher6_s$S --objective teacher --epochs 6 --batch 128 --warmup-frac .03 --seed $S \
    && fit runs/arch_v2_teacher_base_ftA_s$S runs/arch_v2_teacher_base_s$S/last.pt teacher6_ftA_s$S --objective mixed \
       --training-split valid-a --epochs 4 --batch 64 --warmup-frac .1 --seed $S
}
chain 0 & sleep 20; chain 1 & sleep 20; chain 2 & wait
date -u > $D/LENGTH_DONE
