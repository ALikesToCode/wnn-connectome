"""Write a privileged-residual distillation target clip(T) - clip(C) for both splits (float32).

A causal network trained on it estimates E[T - C | X<=t], the part of a lookahead teacher's advantage over a
causal model that the causal prefix can predict (RESEARCH_20261030_RESIDUAL.md).
PYTHONPATH=. python -m scripts.residual_target --teacher LA16 --causal ENS6 --name RES_LA16_ENS6
"""
import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from connectome.data import ROOT


def residual(teacher, causal):
    return np.clip(np.asarray(teacher, np.float32), -2, 2) - np.clip(np.asarray(causal, np.float32), -2, 2)


def write(teacher_path, causal_path, output, block=64):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    teacher, causal = np.load(teacher_path, mmap_mode="r"), np.load(causal_path, mmap_mode="r")
    if teacher.shape != causal.shape or len(teacher.shape) != 3 or teacher.shape[-1] != 2:
        raise ValueError("teacher and causal predictions need matching (sequence, row, 2) shapes")
    fd, tmp = tempfile.mkstemp(prefix=".residual-", dir=output.parent)
    os.close(fd)
    try:
        out = np.lib.format.open_memmap(tmp, "w+", np.float32, teacher.shape)
        for start in range(0, teacher.shape[0], block):
            r = residual(teacher[start:start + block], causal[start:start + block])
            if not np.isfinite(r).all():
                raise ValueError("nonfinite teacher or causal prediction")
            out[start:start + block] = r
        out.flush()
        del out
        os.link(tmp, output)  # exclusive publication: never overwrite an existing target
    finally:
        Path(tmp).unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--causal", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    if not all(s.isidentifier() for s in (args.teacher, args.causal, args.name)):
        ap.error("names must be simple identifiers")
    for split in ("valid", "train"):
        write(ROOT / split / f"{args.teacher}.npy", ROOT / split / f"{args.causal}.npy",
              ROOT / split / f"{args.name}.npy")
        print(split, args.name, "written", flush=True)
    (ROOT / f"{args.name}.json").write_text(json.dumps(
        {"residual": {"teacher": args.teacher, "causal": args.causal}, "dtype": "float32"}, indent=1))


if __name__ == "__main__":
    main()
