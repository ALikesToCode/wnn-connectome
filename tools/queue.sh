#!/usr/bin/env bash
# GPU job worker: pops one shell command at a time from runs/queue.txt (flock-protected),
# so several workers can share the queue. Finished jobs are logged in runs/queue.done.
cd "$(dirname "$0")/.."
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CONNECTOME_MEM_FRAC=${CONNECTOME_MEM_FRAC:-0.47}
worker=${1:-w0}
while true; do
  line=$(flock runs/queue.lock bash -c 'l=$(head -n 1 runs/queue.txt); [ -n "$l" ] && sed -i "1d" runs/queue.txt; printf "%s" "$l"')
  if [ -z "$line" ]; then sleep 20; continue; fi
  echo "$(date -u +%FT%T) $worker START $line" >> runs/queue.done
  bash -c "$line"
  echo "$(date -u +%FT%T) $worker END($?) $line" >> runs/queue.done
done
