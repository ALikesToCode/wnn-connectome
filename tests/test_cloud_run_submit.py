import json
import os
import subprocess
from pathlib import Path


def run_submit(tmp_path, auth_failure=False):
    stub = tmp_path / "stub"
    stub.write_text('''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
name, args = Path(sys.argv[0]).name, sys.argv[1:]
if name == "git":
    if args[0] == "rev-parse": print("123abcd")
    if args[0] == "archive": Path(args[args.index("-o") + 1]).write_bytes(b"archive")
elif name == "gcloud":
    if args[0] == "auth":
        if os.environ.get("AUTH_FAILURE"): sys.exit(3)
        print("synthetic-token")
elif name == "curl":
    body = json.loads(Path(args[args.index("--data-binary") + 1][1:]).read_text())
    Path(os.environ["RECEIPT"]).write_text(json.dumps({"args": args, "body": body}))
    assert "synthetic-token" in sys.stdin.read()
''')
    stub.chmod(0o755)
    for name in ("git", "gcloud", "curl"):
        (tmp_path / name).symlink_to(stub)
    receipt = tmp_path / "receipt.json"
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "RECEIPT": str(receipt),
           "GCP_PROJECT": "synthetic-project", "BUCKET": "synthetic-bucket", "GCP_REGION": "us-central1",
           "SERVICE_ACCOUNT": "worker@synthetic-project.iam.gserviceaccount.com", "TUNED_ENDPOINT": "synthetic-endpoint"}
    if auth_failure:
        env["AUTH_FAILURE"] = "1"
    script = Path(__file__).resolve().parents[1] / "scripts/cloud_run_eval_submit.sh"
    return subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, check=False), receipt


def test_submission_bounds_resources_and_uses_stable_job_id(tmp_path):
    result, receipt = run_submit(tmp_path)
    assert result.returncode == 0, result.stderr
    request = json.loads(receipt.read_text())
    task = request["body"]["template"]["template"]
    assert task["maxRetries"] == 0 and task["timeout"] == "7200s"
    assert task["containers"][0]["resources"]["limits"] == {"cpu": "1", "memory": "4Gi"}
    assert task["volumes"][0]["gcs"]["bucket"] == "synthetic-bucket"
    assert request["args"][-1].endswith("?jobId=connectome-gemini-eval-123abcd")
    assert not any("synthetic-token" in arg for arg in request["args"])


def test_auth_failure_never_submits_job(tmp_path):
    result, receipt = run_submit(tmp_path, auth_failure=True)
    assert result.returncode == 3
    assert not receipt.exists()
