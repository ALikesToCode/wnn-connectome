"""Average training-only teacher targets without loading whole files or overwriting artifacts."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from connectome.data import ROOT


def mix(paths, output, weights, block=64, dtype="float16"):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    weights = np.asarray(weights, np.float64)
    if len(paths) != len(weights) or not len(paths) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("one finite nonnegative weight per teacher, with a positive total")
    if block < 1:
        raise ValueError("block must be positive")
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype("float16"), np.dtype("float32")):
        raise ValueError("teacher output dtype must be float16 or float32")
    weights /= weights.sum()
    sources = [np.load(p, mmap_mode="r") for p in paths]
    shape = sources[0].shape
    if len(shape) != 3 or shape[-1] != 2 or any(s.shape != shape for s in sources):
        raise ValueError("teachers must have matching (sequence, row, 2) shapes")
    fd, tmp = tempfile.mkstemp(prefix=".teacher-mix-", dir=output.parent)
    os.close(fd)
    try:
        out = np.lib.format.open_memmap(tmp, "w+", dtype, shape)
        for start in range(0, shape[0], block):
            end = min(start + block, shape[0])
            value = np.zeros((end - start, *shape[1:]), np.float32)
            for w, source in zip(weights, sources):
                v = np.asarray(source[start:end], np.float32)
                if not np.isfinite(v).all():
                    raise ValueError("nonfinite teacher prediction")
                value += float(w) * v.clip(-2, 2)
            out[start:end] = value
        out.flush()
        del out
        os.link(tmp, output)  # exclusive publication: another process cannot be overwritten
    finally:
        Path(tmp).unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float)
    ap.add_argument("--dtype", choices=("float16", "float32"), default="float16",
                    help="float32 avoids an extra rounding step in controlled target comparisons")
    args = ap.parse_args()
    if not all(s.isidentifier() for s in [args.name, *args.sources]):
        ap.error("teacher names must be simple identifiers")
    weights = args.weights or [1.0] * len(args.sources)
    targets = [ROOT / split / f"{args.name}.npy" for split in ("valid", "train")] + [ROOT / f"{args.name}.json"]
    for target in targets:
        if target.exists():
            raise FileExistsError(target)
    for split in ("valid", "train"):
        mix([ROOT / split / f"{name}.npy" for name in args.sources], ROOT / split / f"{args.name}.npy",
            weights, dtype=args.dtype)
        print(split, args.name, "written", flush=True)
    (ROOT / f"{args.name}.json").write_text(json.dumps(
        {"sources": args.sources, "weights": weights, "dtype": args.dtype}, indent=1))


if __name__ == "__main__":
    main()
