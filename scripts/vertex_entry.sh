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
G=${GCS_ROOT:-/gcs}/${BUCKET:?}  # Vertex mounts every readable bucket under /gcs
cd "$(dirname "$0")/.."
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
cat /proc/driver/nvidia/version || true
apt-get update -qq && apt-get install -y -qq zstd > /dev/null
pids=()
for f in $(cd $G/data && find . -name '*.npy.zst'); do
  mkdir -p "data/$(dirname "$f")"
  zstd -d -q -f $G/data/$f -o data/${f%.zst} &
  pids+=($!)
done
# CUDA 13 wheels need driver 580+; 12.8 needs 570+
drv=$(grep -o ' [0-9]\{3,\}\.[0-9][0-9.]*' /proc/driver/nvidia/version 2> /dev/null | head -1 | cut -d. -f1 | tr -d ' ')
cu=cu126; [ "${drv:-0}" -ge 570 ] && cu=cu128; [ "${drv:-0}" -ge 580 ] && cu=cu130
echo "driver ${drv:-unknown}: torch wheels $cu"
pip install -q --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/$cu
pip install -q --no-cache-dir numpy==2.2.6 numba==0.67.0 pyarrow==19.0.1 onnx onnxruntime==1.23.2 polars tqdm \
  transformers==5.22.1 peft==0.21.2
for p in "${pids[@]}"; do wait $p; done
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
du -sh data

stamp() { touch -d @$(($(date +%s) - 1)) "$1"; }  # a second early: file times are coarser than the clock
sync_run() {  # copy files changed since the last sync; partial *.tmp checkpoints stay local
  local d=runs/$1
  mkdir -p $G/$d
  stamp $d/.synced.next
  find $d -maxdepth 1 -type f -newer $d/.synced ! -name '.synced*' ! -name '*.tmp' -exec cp {} $G/$d/ \;
  mv $d/.synced.next $d/.synced
}

current=""
trap '[ -n "$current" ] && sync_run $current' EXIT
run_stage() {
  local name=$1 kind=$2
  shift 2
  current=$name
  mkdir -p runs/$name
  # restored files keep their bucket times, so they are not uploaded again
  if [ -d $G/runs/$name ]; then cp -p $G/runs/$name/* runs/$name/ 2> /dev/null || true; fi
  stamp runs/$name/.synced
  echo "$CODE" > runs/$name/code.txt
  (while sleep ${SYNC_SECS:-600}; do sync_run $name || echo "sync of $name failed; retrying"; done) &
  local syncer=$!
  case $kind in
    train)
      python -u -m connectome.train --name $name "$@" --resume-every ${RESUME_EVERY:-20} >> runs/$name/stdout.log 2>&1
      python -u scripts/holdout_eval.py $name --batch 16 > runs/$name/holdout.json 2>> runs/$name/stdout.log ;;
    gemma)
      [ -d .gemma ] || cp -r $G/models/gemma-4-E2B .gemma
      GEMMA_DIR=$PWD/.gemma python -u scripts/gemma_backbone.py --name $name "$@" >> runs/$name/stdout.log 2>&1 ;;
    *) echo "unknown stage kind $kind" >&2; exit 2 ;;
  esac
  kill $syncer || true
  rm -f runs/$name/resume.pt
  sync_run $name
  rm -f $G/runs/$name/resume.pt
  touch $G/runs/$name/DONE
  echo "stage $name done"
}

while true; do
  next=""
  while read -r line; do
    line=${line%%#*}
    read -r name _ <<< "$line" || true
    [ -n "${name:-}" ] && [ ! -f $G/runs/$name/DONE ] && { next=$line; break; }
  done < $G/plans/${PLAN:?}
  [ -z "$next" ] && break
  run_stage $next
done
echo "plan $PLAN complete"
