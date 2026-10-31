"""Assemble private Kaggle inputs with hard links; never copy or recompress large arrays locally."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

ARRAYS = tuple(f"{split}/{name}.npy" for split in ("train", "valid")
               for name in ("seq_ix", "M", "Y", "P3", "LA16ENS", "X"))


def prepare(root: Path, compressed: Path, output: Path, owner: str, resume_source: str = "") -> dict:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", owner):
        raise ValueError("invalid Kaggle account slug")
    if resume_source and not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", resume_source):
        raise ValueError("resume source must be owner/kernel-slug")
    if output.exists():
        raise FileExistsError(output)
    sources = [(path, compressed / (path + ".zst"), root / "data" / path) for path in ARRAYS]
    missing = [str(p) for _, encoded, raw in sources for p in (encoded, raw) if not p.is_file()]
    if missing:
        raise FileNotFoundError("missing arrays: " + ", ".join(missing))
    dataset, kernel = output / "dataset", output / "kernel"
    dataset.mkdir(parents=True)
    kernel.mkdir()
    subprocess.run(["git", "archive", "--format=tar.gz", "HEAD", "-o", str(dataset / "wnn-code.tar.gz")],
                   cwd=root, check=True)
    arrays = []
    for path, encoded, raw in sources:
        name = path.replace("/", "_") + ".zst"
        os.link(encoded, dataset / name)
        arrays.append({"path": path, "file": name, "uncompressed_bytes": raw.stat().st_size})
    manifest = {"arrays": arrays, "git": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                                 cwd=root, text=True).strip()}
    (dataset / "cloud-inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    dataset_id = f"{owner}/connectome-scale-private-20261031"
    metadata = {"id": dataset_id, "title": "Connectome Scale Private 20261031", "licenses": [{"name": "other"}],
                "description": "Private competition training inputs. Original competition data terms apply. "
                               "No permission to redistribute is granted."}
    (dataset / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (kernel / "kernel.py").write_text((root / "scripts/kaggle_entry.py").read_text())
    metadata = {"id": f"{owner}/connectome-scale-private-worker-20261031",
                "title": "Connectome Scale Private Worker 20261031", "code_file": "kernel.py",
                "language": "python", "kernel_type": "script", "is_private": True,
                "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaL4",
                "dataset_sources": [dataset_id], "competition_sources": [],
                "kernel_sources": [resume_source] if resume_source else []}
    (kernel / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return {"dataset": dataset_id, "kernel": metadata["id"], "path": str(output)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compressed", type=Path, required=True, help="train/ and valid/ .npy.zst arrays")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--owner", required=True)
    ap.add_argument("--resume-source", default="")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(prepare(root, args.compressed.resolve(), args.output.resolve(), args.owner, args.resume_source)))


if __name__ == "__main__":
    main()
