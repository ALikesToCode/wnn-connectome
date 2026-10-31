#!/usr/bin/env bash
# Result D at the shipped schedule: A fine-tunes at warm-up 0.03 (the s1/s2 production schedule), continuation vs incumbent.
set -uo pipefail
cd /home/mysterious/storage/github/wnn-connectome
export PYTHONPATH="$PWD:$PWD/audit/gptpro_20261031/probes"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv/bin/python; CH=runs/probes/chain_ids_m2.npy; D=runs/arch_v2_20261031
ft() {  # out init seed
  blade-testlock $PY -u -m architecture.train_pilot --init $2 --out $1 --arm base --objective mixed --training-split valid-a \
    --epochs 4 --batch 64 --chunk 1000 --lr .0003 --warmup-frac .03 --seed $3 --chains $CH --device cuda:0 \
    --cuda-memory-fraction .15 > $D/$(basename $1).log 2>&1
  echo "$(basename $1) exit $?" >> $D/status.log
}
for S in 1 2; do
  ft runs/arch_v2_mixed_base_ftAw003_s$S runs/arch_v2_mixed_base_s$S/last.pt $S & sleep 10
  ft runs/arch_v2_incumbent_ftAw003_s$S runs/gru128_ens6_e6_s$S/last.pt $S & sleep 10
done
wait
date -u > $D/W003_DONE
