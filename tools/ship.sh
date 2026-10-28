#!/usr/bin/env bash
# Production recipe for one candidate: train-only BASE -> all-valid fine-tune (true mask, teacher alpha 0.5,
# 4 epochs, lr 3e-4) -> export -> float32 parity on two full valid sequences -> pack + smoke test.
# Prints the zip's SHA256. Never overwrites a run, export or archive. Does not submit anything.
# usage: tools/ship.sh BASE_RUN NAME [SEED]   (TEACHER=ENS6 by default)
set -euo pipefail
cd "$(dirname "$0")/.."
base=${1:-}
name=${2:-}
seed=${3:-0}
teacher=${TEACHER:-ENS6}
if [[ -z "$base" || -z "$name" || ! "$seed" =~ ^[0-9]+$ || ! -f runs/$base/last.pt ]]; then
  echo "usage: tools/ship.sh BASE_RUN NAME [SEED]; runs/BASE_RUN/last.pt must exist" >&2
  exit 2
fi
for path in runs/$name submissions/$name submissions/$name.zip; do
  [[ -e $path ]] && { echo "refusing to overwrite $path" >&2; exit 2; }
done
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
# the fine-tune must rebuild the base's exact architecture before loading its weights
read -r -a arch < <(.venv/bin/python - "runs/$base/meta.json" <<'EOF'
import json
import sys

a = json.load(open(sys.argv[1]))["args"]
flags = ["--rnn", a["rnn"], "--hidden", str(a["hidden"]), "--d-in", str(a["d_in"]),
         "--layers", str(a["layers"]), "--in-act", a["in_act"], "--head-hidden", str(a["head_hidden"])]
flags += ["--residual"] * bool(a["residual"]) + ["--no-diff"] * bool(a["no_diff"])
flags += ["--ema", a["ema"]] if a["ema"] else []
print(" ".join(flags))
EOF
)
mkdir runs/"$name"
blade-testlock .venv/bin/python -u -m connectome.train --name "$name" "${arch[@]}" --init runs/"$base"/last.pt \
  --no-train-data --train-on-valid all --valid-true-mask --valid-repeat 1 --row-weight 1.0 --row-floor 0.05 \
  --p-name P3 --distill "$teacher" --distill-alpha 0.5 --epochs 4 --batch 64 --chunk 1000 --lr 0.0003 \
  --warmup-frac 0.1 --seed "$seed" > runs/"$name"/stdout.log 2>&1
.venv/bin/python -m connectome.export --ckpt runs/"$name"/last.pt --out submissions/"$name"
.venv/bin/python tools/parity32.py submissions/"$name" runs/"$name"/last.pt
.venv/bin/python tools/pack.py submissions/"$name" --out submissions/"$name".zip
sha256sum submissions/"$name".zip
