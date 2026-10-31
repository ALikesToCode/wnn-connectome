#!/usr/bin/env bash
# After the continuation check: the tfS member diagnostic (SCALE_LLM Addendum 2), then a clean rerun of the
# seed-1 incumbent A fine-tune, whose original run logged a cuDNN workspace OOM fallback.
set -uo pipefail
cd /home/mysterious/storage/github/wnn-connectome
export PYTHONPATH="$PWD:$PWD/audit/gptpro_20261031/probes"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv/bin/python; CH=runs/probes/chain_ids_m2.npy; D=runs/arch_v2_20261031; T=runs/tfS_member_20261031
until [[ -e $D/INC2_DONE ]]; do sleep 30; done
blade-testlock $PY -I -u $T/member_blend.py > $T/member_blend.log 2>&1
echo "tfS member blend exit $?" >> $D/status.log
rm -rf runs/arch_v2_incumbent_ftA_s1_rerun
blade-testlock $PY -u -m architecture.train_pilot --init runs/gru128_ens6_e6_s1/last.pt --out runs/arch_v2_incumbent_ftA_s1_rerun \
  --arm base --objective mixed --training-split valid-a --epochs 4 --batch 64 --chunk 1000 --lr .0003 --warmup-frac .1 \
  --seed 1 --chains $CH --device cuda:0 --cuda-memory-fraction .15 > $D/incumbent_ftA_s1_rerun.log 2>&1
echo "incumbent s1 ftA rerun exit $?" >> $D/status.log
date -u > $D/AFTER_DONE
