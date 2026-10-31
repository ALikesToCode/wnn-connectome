#!/usr/bin/env bash
# Submit a Vertex AI spot-GPU custom job that runs scripts/vertex_entry.sh on a plan of stages. Packs the
# committed HEAD (refuses uncommitted changes to connectome/ or scripts/), uploads it and the plan to the
# training bucket, which also holds the zstd arrays under data/ and receives runs/.
#   scripts/vertex_submit.sh PLAN_FILE [MACHINE_TYPE ACCELERATOR] [TIMEOUT_HOURS]
set -euo pipefail
cd "$(dirname "$0")/.."
plan=$1 machine=${2:-a2-highgpu-1g} accel=${3:-NVIDIA_TESLA_A100} hours=${4:-12}
P=${GCP_PROJECT:-project-5ec54b60-f28d-446d-8df} R=${GCP_REGION:-us-central1} B=${BUCKET:-wnn-train-5ec54b60}
[[ "$hours" =~ ^[1-9][0-9]?$ ]] && [ "$hours" -le 24 ] || { echo "timeout must be 1-24 hours" >&2; exit 2; }
python3 -c 'from pathlib import Path; from connectome.remote_plan import read_plan; import sys; read_plan(Path(sys.argv[1]))' "$plan"
git diff --quiet HEAD -- connectome scripts plans pyproject.toml uv.lock || { echo "commit code, dependencies and plans first" >&2; exit 1; }
sha=$(git rev-parse --short HEAD)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive --format=tar.gz HEAD -o "$tmp/wnn-$sha.tar.gz"
gcloud storage cp -q --no-clobber "$tmp/wnn-$sha.tar.gz" "gs://$B/code/"
plan_name=$sha-$(basename "$plan")
gcloud storage cp -q --no-clobber "$plan" "gs://$B/plans/$plan_name"
cat > "$tmp/job.json" <<EOF
{
  "displayName": "wnn-$(basename "$plan" .plan)-$sha",
  "jobSpec": {
    "workerPoolSpecs": [{
      "machineSpec": {"machineType": "$machine", "acceleratorType": "$accel", "acceleratorCount": 1},
      "replicaCount": 1,
      "diskSpec": {"bootDiskType": "pd-ssd", "bootDiskSizeGb": 500},
      "containerSpec": {
        "imageUri": "docker.io/library/python:3.11-slim",
        "command": ["bash", "-c", "mkdir -p /work && tar xzf /gcs/$B/code/wnn-$sha.tar.gz -C /work && exec bash /work/scripts/vertex_entry.sh"],
        "env": [{"name": "BUCKET", "value": "$B"}, {"name": "CODE", "value": "wnn-$sha.tar.gz"},
                {"name": "PLAN", "value": "$plan_name"}]
      }
    }],
    "scheduling": {"strategy": "SPOT", "timeout": "$((hours * 3600))s"}
  }
}
EOF
curl -4 -sS --fail-with-body -X POST -H "Authorization: Bearer $(gcloud auth print-access-token)" -H "Content-Type: application/json" \
  -d @"$tmp/job.json" "https://$R-aiplatform.googleapis.com/v1/projects/$P/locations/$R/customJobs"
