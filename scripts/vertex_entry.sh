#!/usr/bin/env bash
# Vertex AI custom-job entrypoint (python:3.11 image, one GPU; started by scripts/vertex_submit.sh in the
# unpacked code tarball). Unpacks the zstd training arrays from the bucket, then runs the first stage
# of $PLAN without a DONE marker until none is left. The plan is re-read before every stage, so stages can be
# appended while the job runs. Each stage syncs runs/NAME to the bucket every $SYNC_SECS; an interrupted
# stage restores from there and resumes from resume.pt, so a preempted spot job can simply restart.
#
# Plan lines (bucket path plans/$PLAN; '#' starts a comment):
#   NAME train ARGS...   python -m connectome.train --name NAME ARGS --resume-every N, then holdout_eval
#   NAME gemma ARGS...   scripts/gemma_backbone.py --name NAME ARGS (weights from the bucket's models/gemma-4-E2B)
set -euo pipefail
G=/gcs/${BUCKET:?}
[ -d /gcs ] || { echo "run this entrypoint on Vertex AI only" >&2; exit 2; }
cd "$(dirname "$0")/.."
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export GEMMA_DIR=${GEMMA_DIR:-unsloth/gemma-4-E2B}
cat /proc/driver/nvidia/version || true
apt-get update -qq && apt-get install -y -qq zstd > /dev/null
pids=()
for f in $(cd "$G/data" && find . -name '*.npy.zst'); do
  mkdir -p "data/$(dirname "$f")"
  zstd -d -q "$G/data/$f" -o "data/${f%.zst}" &
  pids+=($!)
done
# CUDA 13 wheels need driver 580+; 12.8 needs 570+
drv=$(grep -o ' [0-9]\{3,\}\.[0-9][0-9.]*' /proc/driver/nvidia/version 2> /dev/null | head -1 | cut -d. -f1 | tr -d ' ')
cu=cu126; [ "${drv:-0}" -ge 570 ] && cu=cu128; [ "${drv:-0}" -ge 580 ] && cu=cu130
echo "driver ${drv:-unknown}: torch wheels $cu"
pip install -q --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/$cu
pip install -q --no-cache-dir numpy==2.2.6 numba==0.67.0 pyarrow==19.0.1 onnx onnxruntime==1.23.2 polars tqdm \
  transformers==5.22.1 peft==0.21.2
for p in "${pids[@]}"; do wait "$p"; done
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
du -sh data

python -u -m connectome.remote_plan "$G/plans/${PLAN:?}" --destination "$G/runs" \
  --max-seconds "${RUN_SECONDS:-36000}" --sync-seconds "${SYNC_SECS:-120}"
