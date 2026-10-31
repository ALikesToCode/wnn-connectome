#!/usr/bin/env bash
# Resume the matched Gemini evaluation on one remote CPU using the worker's service identity.
set -euo pipefail
G=${GCS_ROOT:-/gcs}/${BUCKET:?}
cd /work
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pip install -q --no-cache-dir numpy==2.2.6
pip install -q --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
data=runs/gemini_sft_20261031
mkdir -p "$data"
cp "$G/$data/"* "$data/"
sync_results() {
  for file in "$data/"*_responses.jsonl "$data/"*_result.json "$data/"*_preds.npz; do
    [ -f "$file" ] && cp "$file" "$G/$data/" || true
  done
}
trap sync_results EXIT
(while sleep 60; do sync_results; done) &
syncer=$!
trap 'kill "$syncer" 2>/dev/null || true; sync_results' EXIT
base="projects/${GCP_PROJECT:?}/locations/us/publishers/google/models/gemini-3.5-flash-lite"
python -u scripts/gemini_sft_eval.py "$data" --tag tuned --preflight --auth metadata --model "${TUNED_ENDPOINT:?}"
python -u scripts/gemini_sft_eval.py "$data" --tag base --preflight --auth metadata --model "$base"
python -u scripts/gemini_sft_eval.py "$data" --tag tuned --auth metadata --workers 4 --model "${TUNED_ENDPOINT:?}"
python -u scripts/gemini_sft_eval.py "$data" --tag base --auth metadata --workers 4 --n 1000 \
  --model "$base"
touch "$G/$data/DONE"
