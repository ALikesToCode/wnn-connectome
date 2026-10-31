"""Package the saved Gemini numeric-control inputs without fitting or expanding data locally."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path


def prepare(root: Path, data: Path, output: Path, owner: str) -> dict:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", owner):
        raise ValueError("invalid Kaggle account slug")
    if output.exists():
        raise FileExistsError(output)
    files = {f"{split}.npz": data / f"{split}.npz" for split in ("train", "val", "eval")}
    files["reference_controls.json"] = data / "local_controls.json"
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    dataset, kernel = output / "dataset", output / "kernel"
    dataset.mkdir(parents=True)
    kernel.mkdir()
    for name, path in files.items():
        os.link(path, dataset / name)
    # Keep the source archive opaque to Kaggle's automatic archive extraction.
    subprocess.run(["git", "archive", "--format=tar.gz", "HEAD", "-o", str(dataset / "controls-code.tar.gz.bin")],
                   cwd=root, check=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    (dataset / "controls-inputs.json").write_text(json.dumps({"git": sha}, indent=2) + "\n")
    slug = "connectome-gemini-controls-private-20261031"
    metadata = {"id": f"{owner}/{slug}", "title": "Connectome Gemini Controls Private 20261031",
                "licenses": [{"name": "other"}], "description": "Private numeric control inputs. Original "
                "competition terms apply; no permission to redistribute is granted."}
    (dataset / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (kernel / "kernel.py").write_text((root / "scripts/kaggle_controls_entry.py").read_text())
    metadata = {"id": f"{owner}/connectome-gemini-controls-cpu-20261031", "title": "Connectome Gemini Controls CPU 20261031",
                "code_file": "kernel.py", "language": "python", "kernel_type": "script", "is_private": True,
                "enable_gpu": False, "enable_internet": False, "dataset_sources": [f"{owner}/{slug}"],
                "competition_sources": [], "kernel_sources": []}
    (kernel / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return {"dataset": f"{owner}/{slug}", "kernel": metadata["id"], "git": sha}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--owner", required=True)
    args = ap.parse_args()
    print(json.dumps(prepare(Path(__file__).resolve().parents[1], args.data.resolve(),
                             args.output.resolve(), args.owner)))


if __name__ == "__main__":
    main()
