"""Reproduce the fixed Gemini numeric controls on a private Kaggle CPU worker."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path


def main():
    if not Path("/kaggle/input").is_dir():
        raise RuntimeError("this entrypoint runs on Kaggle only")
    sources = list(Path("/kaggle/input").rglob("controls-inputs.json"))
    if len(sources) != 1:
        raise RuntimeError("attach exactly one private controls dataset")
    source = sources[0].parent
    manifest = json.loads(sources[0].read_text())
    root = Path("/kaggle/working/connectome")
    root.mkdir(exist_ok=True)
    with tarfile.open(source / "controls-code.tar.gz.bin") as archive:
        archive.extractall(root, filter="data")
    data = root / "runs/gemini_controls_kaggle"
    data.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "eval"):
        (data / f"{split}.npz").symlink_to(source / f"{split}.npz")
    env = dict(os.environ, PYTHONPATH=str(root), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    subprocess.run([sys.executable, "-u", "scripts/gemini_sft_local.py", str(data)], cwd=root, env=env, check=True)
    result = json.loads((data / "local_controls.json").read_text())
    baseline = json.loads((source / "reference_controls.json").read_text())
    receipt = {"git": manifest["git"], "result": result, "reference": baseline,
               "difference": {key: result[key] - baseline[key] for key in ("ens6", "ridge", "mlp")}}
    (Path("/kaggle/working") / "controls-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
