#!/usr/bin/env bash
# RESEARCH_20261031_SCALE_LLM.md arm B: upload the Gemini tuning data to a private bucket and start one
# supervised tuning job (Gemini 3.5 Flash-Lite, one epoch, adapter 16) on the `us` multi-region endpoint.
#   scripts/gemini_sft_job.sh runs/gemini_sft_20261031
# This machine's IPv6 routes to Google hang: gcloud runs through an IPv4-only interpreter wrapper
# (CLOUDSDK_PYTHON) and curl uses -4.
set -euo pipefail
out=${1:?data folder}
project=${GCP_PROJECT:-project-5ec54b60-f28d-446d-8df}
bucket=gs://wnn-sft-${project#project-}
bucket=${bucket:0:63}
model=${GEMINI_BASE:-gemini-3.5-flash-lite}
name=$(basename "$out")
export CLOUDSDK_PYTHON=${CLOUDSDK_PYTHON:-/tmp/gcl/py4}

if ! gcloud storage buckets describe "$bucket" >/dev/null 2>&1; then
  gcloud storage buckets create "$bucket" --project "$project" --location US \
    --uniform-bucket-level-access --public-access-prevention
fi
gcloud storage cp "$out/train.jsonl" "$out/val.jsonl" "$bucket/$name/"

cat > "$out/job_request.json" <<EOF
{
  "baseModel": "$model",
  "tunedModelDisplayName": "connectome-$name",
  "supervisedTuningSpec": {
    "trainingDatasetUri": "$bucket/$name/train.jsonl",
    "validationDatasetUri": "$bucket/$name/val.jsonl",
    "hyperParameters": {"epochCount": 1, "adapterSize": "ADAPTER_SIZE_SIXTEEN"}
  }
}
EOF
token=$(gcloud auth print-access-token)
curl -4 -sS -X POST -H "Authorization: Bearer $token" -H "Content-Type: application/json" \
  "https://aiplatform.us.rep.googleapis.com/v1/projects/$project/locations/us/tuningJobs" \
  -d @"$out/job_request.json" | tee "$out/job.json"
