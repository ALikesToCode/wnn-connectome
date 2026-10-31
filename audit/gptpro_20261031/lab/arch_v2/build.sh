#!/usr/bin/env bash
# Build (never submit) continuation + all-valid fine-tune candidates for seeds 0-2, matching each production seed's
# fine-tune exactly (warm-up 0.10 for seed 0, 0.03 for seeds 1-2), then export, float32 parity and pack.
set -uo pipefail
cd /home/mysterious/storage/github/wnn-connectome
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
B=runs/cont6_build_20261031
# attempt 1 ran beside three 5.4 GB pilot fits and two fine-tunes died of CUDA OOM; wait for the card this time
until [[ -e runs/arch_v2_20261031/LENGTH_DONE ]]; do sleep 30; done
build() {
  local S=$1 W=$2 INC=$3
  local base=gru128_ens6_cont6_s$S name=gru128_ens6_cont6_ftall_s$S
  [[ -e runs/$base/last.pt ]] || .venv/bin/python -I $B/convert.py arch_v2_mixed_base_s$S $INC $base >> $B/build_s$S.log 2>&1 \
    || { echo "s$S convert fail" >> $B/status.log; return; }
  mkdir runs/$name
  blade-testlock .venv/bin/python -u -m connectome.train --name $name --rnn gru --hidden 128 --d-in 128 --layers 2 \
    --in-act silu --head-hidden 0 --init runs/$base/last.pt \
    --no-train-data --train-on-valid all --valid-true-mask --valid-repeat 1 --row-weight 1.0 --row-floor 0.05 \
    --p-name P3 --distill ENS6 --distill-alpha 0.5 --epochs 4 --batch 64 --chunk 1000 --lr 0.0003 \
    --warmup-frac $W --seed $S > runs/$name/stdout.log 2>&1
  echo "s$S ftall exit $?" >> $B/status.log
  .venv/bin/python -m connectome.export --ckpt runs/$name/last.pt --out submissions/$name >> $B/build_s$S.log 2>&1
  echo "s$S export exit $?" >> $B/status.log
  .venv/bin/python tools/parity32.py submissions/$name runs/$name/last.pt >> $B/build_s$S.log 2>&1
  echo "s$S parity exit $?" >> $B/status.log
  .venv/bin/python tools/pack.py submissions/$name --out submissions/$name.zip >> $B/build_s$S.log 2>&1
  echo "s$S pack exit $?" >> $B/status.log
  sha256sum submissions/$name.zip >> $B/build_s$S.log 2>&1
}
build 0 0.1 gru128_ens6_e6 & sleep 10
build 1 0.03 gru128_ens6_e6_s1 & sleep 10
build 2 0.03 gru128_ens6_e6_s2 & wait
date -u > $B/DONE
