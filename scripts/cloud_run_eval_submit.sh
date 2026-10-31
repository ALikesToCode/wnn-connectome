#!/usr/bin/env bash
# Run the saved Gemini evaluation remotely, with no automatic retries or local model loading.
set -euo pipefail
cd "$(dirname "$0")/.."
P=${GCP_PROJECT:-project-5ec54b60-f28d-446d-8df}
R=${GCP_REGION:-us-central1} B=${BUCKET:-wnn-train-5ec54b60}
SA=${SERVICE_ACCOUNT:?set SERVICE_ACCOUNT to the evaluation worker identity}
ENDPOINT=${TUNED_ENDPOINT:?set TUNED_ENDPOINT to the completed tuning endpoint}
git diff --quiet HEAD -- connectome scripts pyproject.toml uv.lock || { echo "commit code and dependencies first" >&2; exit 1; }
sha=$(git rev-parse --short HEAD)
job=connectome-gemini-eval-$sha
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git archive --format=tar.gz HEAD -o "$tmp/eval-source-$sha.tar.gz"
gcloud storage cp -q --no-clobber "$tmp/eval-source-$sha.tar.gz" "gs://$B/code/"
python3 - "$tmp/job.json" "$B" "$P" "$SA" "$ENDPOINT" "$sha" <<'PY'
import json
import re
import sys

path, bucket, project, account, endpoint, sha = sys.argv[1:]
if not re.fullmatch(r"[a-z0-9][a-z0-9.-]+[a-z0-9]", bucket):
    raise SystemExit("invalid bucket name")
command = (f"mkdir -p /work && tar xzf /gcs/{bucket}/code/eval-source-{sha}.tar.gz -C /work "
           "&& exec bash /work/scripts/vertex_eval_entry.sh")
task = {
    "maxRetries": 0, "timeout": "7200s", "serviceAccount": account,
    "containers": [{
        "image": "docker.io/library/python:3.11-slim", "command": ["bash", "-c"], "args": [command],
        "resources": {"limits": {"cpu": "1", "memory": "4Gi"}},
        "env": [{"name": "BUCKET", "value": bucket}, {"name": "GCP_PROJECT", "value": project},
                {"name": "TUNED_ENDPOINT", "value": endpoint}],
        "volumeMounts": [{"name": "evaluation", "mountPath": f"/gcs/{bucket}"}],
    }],
    "volumes": [{"name": "evaluation", "gcs": {"bucket": bucket, "readOnly": False,
                                               "mountOptions": ["implicit-dirs"]}}],
}
with open(path, "w") as output:
    json.dump({"template": {"taskCount": 1, "parallelism": 1, "template": task},
               "startExecutionToken": "first"}, output)
PY
# A stable job ID makes repeating this submission fail instead of starting a duplicate execution.
token=$(gcloud auth print-access-token)
printf 'Authorization: Bearer %s\nContent-Type: application/json\n' "$token" | \
  curl -4 -sS --fail-with-body --connect-timeout 10 --max-time 60 -X POST -H @- \
    --data-binary @"$tmp/job.json" "https://run.googleapis.com/v2/projects/$P/locations/$R/jobs?jobId=$job"
