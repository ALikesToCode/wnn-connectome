# Cloud execution, 2026-10-31

Training and full-data evaluation now belong on remote workers. The laptop is used for editing, small CPU
tests and a single low-priority upload worker. No local training, model loading or full-data expansion was run
for this migration. Existing local runs and datasets were retained.

## Execution state

Source revision for the Cloud Run evaluation: `6c9f535`.

| Work | Destination | Verified state |
|---|---|---|
| Completed Gemini tuning | Vertex AI, `us` | `JOB_STATE_SUCCEEDED`, tuning job `3765042273830567936` |
| Matched Gemini evaluation | Cloud Run, `us-central1` | Running; both model access checks passed remotely |
| Numeric control training | Private Kaggle CPU worker | `COMPLETE`; scores reproduce the saved baseline at reported precision; privacy confirmed by API |
| tfS, tfM | Private Kaggle GPU worker | Fixed plan prepared; actual T4/disk allocation cannot run this bf16/full-data package |
| tfL, Gemma | Vertex AI spot A100 | Runner and fixed plan prepared; training CPU quota blocks submission |
| Compressed training arrays | Private GCS bucket | All twelve arrays present, 29,521,555,550 bytes total; transfer exit zero |

The evaluation job is `connectome-gemini-eval-6c9f535`; its initial execution is
`connectome-gemini-eval-6c9f535-first`. Container import, resource provisioning and GCS mounting succeeded.
The execution was created at 08:10 UTC; tuned and base model preflights passed at 08:12 UTC. Saved response
data grew to 892,738 bytes by 08:25 UTC, confirming evaluation progress. Results have not yet been verified.

[Cloud Run execution](https://console.cloud.google.com/run/jobs/executions/details/us-central1/connectome-gemini-eval-6c9f535-first?project=project-5ec54b60-f28d-446d-8df)

## GCloud

The existing project is `project-5ec54b60-f28d-446d-8df`. Data, source archives and results use
`gs://wnn-train-5ec54b60`. The bucket has uniform access and enforced public-access prevention.
Evaluation inputs and saved responses are under `runs/gemini_sft_20261031/` in that bucket.

`scripts/cloud_run_eval_submit.sh` creates one CPU task with 4 GiB memory, a 7,200-second limit and zero task
retries. A stable job name prevents duplicate submissions at the same revision. The worker checks both
generation modes against both models before recording evaluation rows, resumes saved responses, and copies
responses and results to GCS every 60 seconds and at normal exit. Abrupt termination can lose the last sync
interval; reconcile saved responses before resuming. Cloud infrastructure can retry provisioning independently
of task retries.

The new `connectome-eval` service account has one prediction permission, `aiplatform.endpoints.predict`,
through the project's `connectomeEvaluationPredict` role. Its bucket access is read-only except for object
writes under `runs/gemini_sft_20261031/`. No service-account key was created or copied to a worker. Existing
IAM bindings were preserved with etag checks.

To submit a new revision after inspecting any existing execution:

```bash
SERVICE_ACCOUNT="connectome-eval@${GCP_PROJECT}.iam.gserviceaccount.com" \
TUNED_ENDPOINT="projects/697345158496/locations/us/endpoints/3858494165121761280" \
bash scripts/cloud_run_eval_submit.sh
```

Set `GCP_PROJECT` to the project above. The script uploads committed source; it does not upload evaluation
inputs or change IAM. Reusing an existing job requires an explicit Cloud Run execution after checking its
state and saved responses. Do not create another tuning job to resume evaluation.

Live quota inspection found **one regular and one spot training CPU** in `us-central1`. The spot A100 quota
is one GPU, but `a2-highgpu-1g` needs 12 CPUs. Both CPU quotas report increase ineligibility with reason
`NOT_ENOUGH_USAGE_HISTORY`. The attempted `n1-standard-1` Vertex evaluation worker was rejected as unsupported;
it created no CustomJob. Cloud Run is the accepted alternative for this small API evaluation.

A separate five-minute L4 readiness request on Cloud Run was rejected before resource creation because the
project has no GPU quota without zonal redundancy. Cloud Quotas reports `NOT_ENOUGH_USAGE_HISTORY` for both
Cloud Run L4 quota types too. No GPU job was started, and no quota or billing increase was submitted. The
simplest route for the fixed large-model study is a grant of 12 spot Vertex training CPUs. The prepared
A100 worker configuration requests a 500-GB data disk, and the project already has a one-GPU allowance.

No billing upgrade was performed. The remaining trial credit has not been verified. The runtime limit bounds
worker execution, not total API spending; the evaluation still uses the existing fixed 5,000-row tuned and
1,000-row base protocol. New GPU training remains blocked pending a quota change or another authorized account.

### Paid-account upgrade and GPU requests (2026-10-31, 14:20 UTC)

On the user's instruction the billing account `0109A2-54DC80-8E4257` was upgraded from the free trial to a full
account in the console (signed in as the trial account). At the upgrade the trial had ₹7,132.67 of credit and
90 days left; the console states that billing starts only once the trial ends, and remaining credit stays
usable. October's cost so far is ₹0.44, fully covered by credit.

The upgrade did not unlock GPUs. Every request was refused automatically within seconds, with the same reason
as before, `NOT_ENOUGH_USAGE_HISTORY`:

| Quota | Requested | Granted |
|---|---:|---:|
| Compute Engine `GPUS-ALL-REGIONS-per-project` | 1 | 0 |
| Vertex `CustomModelTrainingPreemptibleCPUsPerProjectPerRegion`, us-central1 | 12 | 1 |
| Vertex `CustomModelTrainingL4GPUsPerProjectPerRegion`, us-central1 | 1 | 0 |

Three one-minute probe jobs (`nvidia-smi` only) were each rejected at submission with HTTP 429, so no job was
created and nothing was charged: spot `a2-highgpu-1g` with an A100 hits
`custom_model_training_preemptible_cpus`; the same machine on demand hits `custom_model_training_nvidia_a100_gpus`;
an on-demand `g2-standard-4` with an L4 hits `custom_model_training_nvidia_l4_gpus`. The A2 and G2 training CPU
quotas are unlimited, and the spot A100, T4, V100, P100 and P4 quotas are one GPU in us-central1, so a grant
of 12 spot training CPUs remains the single change that would start the prepared spot A100 worker. The
requests stay on file as quota preferences; repeat them once the paid account has some billing history.

A spending alert now guards the paid account. The Cloud Billing Budget API (`billingbudgets.googleapis.com`) was
enabled, and the monthly budget "Charges beyond credits" was created on the billing account: ₹1,000, credits
included (so it measures only what credit does not cover), alerts at 1%, 50% and 100% of current spend (₹10,
₹500 and ₹1,000). It keeps the default recipients, the billing account's administrators and users. Creation
failed twice, first with `SERVICE_DISABLED` and then while the newly enabled API propagated; a later retry
succeeded.

Receipts in `runs/cloud_migration_20261031/` (private): `quota_request_compute_gpus_paid.json`,
`quota_request_vertex_spot_cpus_paid.json`, `quota_request_vertex_l4.json`, `gpu_probe_job*.json`,
`gpu_probe_submit*.json`, `budget_create.json`.

`plans/vertex_scale.plan` keeps the frozen tfL and Gemma recipes. `scripts/vertex_submit.sh` packages committed
source and accepts a 1–24-hour timeout. `connectome.remote_plan` synchronizes complete checkpoints and skips
completed stages. Gemma checkpoints now include trainable weights, optimizer, normalization and RNG state.

## Kaggle

The API credential was received privately and authenticated with Kaggle API 2.2.5. Before uploading large
inputs, a private ten-minute readiness script was submitted and completed. The request specified `NvidiaL4`,
but the actual worker reported **two Tesla T4 GPUs**, 15,360 MiB VRAM each, four CPUs and **20,940,562,432 free
bytes** in `/kaggle/working` (19.5 GiB). The account quota initially reported six GPU hours and 20 TPU hours
for the week, with pay-to-scale disabled. The reason for the accelerator substitution is unverified.

That allocation cannot run the frozen bf16 study or expand its 107.63-GiB input arrays. The runner requires
132.63 GiB free including its safety margin. No full training dataset was uploaded to Kaggle, and no precision,
data-budget or model changes were made to force the study onto T4.

The existing 35,000-row numeric controls fit a CPU worker. `scripts/kaggle_controls_prepare.py` packages their
saved train/validation/evaluation inputs and source without fitting locally. The private dataset is ready:

[Numeric control inputs](https://www.kaggle.com/datasets/alovestocode/connectome-gemini-controls-private-20261031)

Kaggle confirmed `is_private=true` and 94,205,859 stored bytes. Its source archive is revision `e36b18d` and uses
an opaque `.bin` suffix so dataset processing does not expand it. The notebook disables GPU and internet access,
uses two CPU threads, has a one-hour timeout, and repeats the original ridge/MLP protocol. It records differences
against the saved local result; this is a reproducibility check, not a new model or a new fitting budget.

[Numeric control notebook](https://www.kaggle.com/code/alovestocode/connectome-gemini-controls-cpu-20261031)

The first notebook title conflicted with the dataset title (HTTP 409). A read-only listing confirmed that no
control notebook had been created. The notebook now uses a distinct title and slug; the dataset is unchanged.
Version 1 was accepted as kernel `141911422`, and the final status read returned `COMPLETE` with no failure message.
The returned notebook metadata confirms GPU and internet are disabled and `is_private=true`.
The downloaded `controls-receipt.json` confirms all 5,000 evaluation rows and identical reported ensemble,
ridge and MLP scores. Its three recorded score differences are zero; this verifies the saved rounded results,
not bitwise equality of model weights. The notebook finished its control computation in about 164 seconds.

`plans/kaggle_scale.plan` keeps tfS at four epochs and tfM at three, with fresh cloud run names. The interrupted
local tfS run did not contain the optimizer checkpoint required for an exact continuation; it remains intact.

`scripts/kaggle_prepare.py` assembles the source archive, array-size manifest, private dataset metadata and
private kernel metadata. It hard-links existing compressed arrays, without recompression. Its compressed
input directory must contain all twelve `train/` and `valid/` arrays; the earlier GCloud staging process did
not retain all compressed files locally. The full package is reserved for a worker with compatible GPU and
storage; uploading it to the measured T4 allocation would not make that worker compatible.

```bash
python scripts/kaggle_prepare.py --owner KAGGLE_ACCOUNT \
  --compressed /path/to/compressed-arrays --output runs/kaggle_cloud_20261031
```

The full-study Kaggle uploads have **not run**. Datasets must stay private and retain the original competition
restrictions. The entrypoint refuses a machine without native bf16 or sufficient disk. Expansion, environment
installation and training occur remotely.
Attach the previous kernel output with `--resume-source owner/kernel-slug` when preparing a continuation.

## Evidence and verification

Local receipts are retained under `runs/cloud_migration_20261031/`:

- `inspection.json`, `quota_info.json`: initial GCS, tuning, bucket and quota snapshots.
- `run_quota_info.json`, `run_gpu_probe_creation.json`: Cloud Run GPU quota inspection and rejected request.
- `cpu_job.json`, `cpu_job_v2.json`: rejected Vertex requests; neither is a successful run.
- `run_job_creation.json`, `run_job_status_initial.json`, `run_executions.json`: accepted Cloud Run operation
  and initial execution state. `run_execution_final.json` records the handoff execution state. `run_logs.json`
  confirms mounting and both model preflights. `eval_objects_latest.json` records saved response progress.
  `run_submit.exit` is zero.
- `eval_sa.json`, `eval_role.json`, `eval_project_iam.json`, `eval_bucket_iam.json`: worker identity and
  additive permission receipts. These private files include cloud configuration and are not committed.
- `upload.log`, `upload.exit`, `data_objects_final.json`, `data_transfer_receipt.json`: successful no-clobber
  transfer and all twelve remote object sizes and CRC32C fields. The final train-X object is 23,711,005,432 bytes.
- `kaggle_inspection.json`, `kaggle_probe_submission.json`, `kaggle_probe_status.json`,
  `kaggle-probe-output/cloud-readiness.json`: authenticated quota inspection and completed hardware probe.
- `kaggle_controls_dataset.json`, `kaggle_controls_dataset_status.json`, `kaggle_controls_privacy.json`:
  accepted, ready, private input dataset. `kaggle_error_controls-push.json` preserves the title conflict.
- `kaggle_controls_submission.json`, `kaggle_controls_status.json`,
  `kaggle-controls-remote-metadata/kernel-metadata.json`: accepted, completed, private CPU notebook.
- `kaggle-controls-output/controls-receipt.json`, `kaggle-controls-output/local_controls.json`,
  `kaggle-controls-output/connectome-gemini-controls-cpu-20261031.log`: reproduced controls and remote log.
- `tests_final.log`: 25 focused CPU tests passed. The changed title check passed separately afterward.

Ruff, ShellCheck, Bash syntax and whitespace checks passed on the changed code. The full suite and GPU
execution were not run locally. No changed hand-written source file exceeds 1,000 lines.

Temporary upload links, archives, the downloaded source copy and the task-only Kaggle SDK installation were
removed after submission. The receipts, submitted metadata and entrypoints, and remote output locations remain
the recovery record. The original datasets, compressed arrays and existing environment are retained. No local
model worker is running. `cleanup_receipt.json` lists the removed task artifacts.

The primary references below cover job creation, storage mounts, permissions and metadata. They do not
explain Kaggle's accelerator substitution. Live API receipts and the remote hardware probe establish the
reported resource and job state.

- [Cloud Run job creation](https://docs.cloud.google.com/run/docs/reference/rest/v2/projects.locations.jobs/create)
  and [immediate execution](https://docs.cloud.google.com/run/docs/execute/jobs).
- [GCS volume mounts for jobs](https://docs.cloud.google.com/run/docs/configuring/jobs/cloud-storage-volume-mounts).
- [Vertex prediction permissions](https://cloud.google.com/vertex-ai/generative-ai/docs/access-control).
- [Vertex spot workers](https://docs.cloud.google.com/vertex-ai/docs/training/use-spot-vms).
- [Cloud Run GPU requirements](https://docs.cloud.google.com/run/docs/configuring/jobs/gpu).
- [Kaggle kernel metadata](https://github.com/Kaggle/kaggle-api/blob/main/docs/kernels_metadata.md) and
  [dataset metadata](https://github.com/Kaggle/kaggle-api/blob/main/docs/datasets_metadata.md).
