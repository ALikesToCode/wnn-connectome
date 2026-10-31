"""Bootstrap a private Kaggle worker; all data expansion and training happen remotely."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path


def main():
    if not Path("/kaggle/input").is_dir():
        raise RuntimeError("this entrypoint runs on Kaggle only")
    bundles = list(Path("/kaggle/input").rglob("cloud-inputs.json"))
    if len(bundles) != 1:
        raise RuntimeError("attach exactly one private training dataset")
    source = bundles[0].parent
    manifest = json.loads(bundles[0].read_text())
    root = Path("/kaggle/working/connectome")
    root.mkdir(exist_ok=True)
    with tarfile.open(source / "wnn-code.tar.gz") as archive:
        archive.extractall(root, filter="data")
    # Refuse before installing or expanding data if the selected Kaggle machine cannot fit this study.
    required = sum(item["uncompressed_bytes"] for item in manifest["arrays"]) + 25 * 1024**3
    if shutil.disk_usage(root).free < required:
        raise RuntimeError(f"this machine needs {required / 1024**3:.1f} GiB free disk for the full dataset")
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "uv"], check=True)
    env_dir = Path("/kaggle/working/cloud-env")
    subprocess.run(["uv", "venv", "--python", "3.11", str(env_dir)], check=True)
    python = str(env_dir / "bin/python")
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                     text=True).splitlines()[0]
    major = int(driver.split(".")[0])
    cuda = "cu130" if major >= 580 else "cu128" if major >= 570 else "cu126"
    subprocess.run(["uv", "pip", "install", "--python", python, "torch==2.14.1",
                    "--index-url", f"https://download.pytorch.org/whl/{cuda}"], check=True)
    subprocess.run(["uv", "pip", "install", "--python", python, "numpy==2.2.6", "numba==0.67.0",
                    "pyarrow==19.0.1", "onnx", "onnxruntime==1.23.2", "polars", "tqdm", "zstandard"], check=True)
    subprocess.run([python, "-c", ("import torch; assert torch.cuda.is_available(); "
                    "assert torch.cuda.is_bf16_supported(including_emulation=False), 'native bf16 GPU required'")],
                   check=True)
    for item in manifest["arrays"]:
        target = root / "data" / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.stat().st_size != item["uncompressed_bytes"]:
                raise RuntimeError(f"unexpected existing array: {target}")
            continue
        tmp = target.with_suffix(".tmp")
        command = ("import sys,zstandard; "
                   "src=open(sys.argv[1],'rb'); dst=open(sys.argv[2],'wb'); "
                   "zstandard.ZstdDecompressor().copy_stream(src,dst)")
        subprocess.run([python, "-c", command, str(source / item["file"]), str(tmp)], check=True)
        if tmp.stat().st_size != item["uncompressed_bytes"]:
            raise RuntimeError(f"decompressed size mismatch: {target}")
        os.replace(tmp, target)
    resume_sources = list(Path("/kaggle/input").rglob("plan_status.json"))
    if len(resume_sources) > 1:
        raise RuntimeError("attach at most one previous run's checkpoint outputs")
    if resume_sources:
        shutil.copytree(resume_sources[0].parent, root / "runs", dirs_exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(root), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    subprocess.run([python, "-u", "-m", "connectome.remote_plan", str(root / "plans/kaggle_scale.plan"),
                    "--destination", str(root / "runs"), "--max-seconds", "36000"], cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
