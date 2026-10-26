"""Weighted average of teacher prediction files, e.g. an RNN teacher and a TCN teacher.

uv run python scripts/blend_teachers.py T12:0.7 C1:0.3 --out T12C1
Reads and writes data/{train,valid}/<name>.npy (float16, (n_seq, 20000, 2)).
"""
import argparse

import numpy as np

from connectome.data import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", help="NAME:weight")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    parts = [(n, float(w)) for n, w in (p.split(":") for p in a.parts)]
    for split in ("valid", "train"):
        srcs = [(np.load(ROOT / split / f"{n}.npy", mmap_mode="r"), w) for n, w in parts]
        tmp = ROOT / split / f"{a.out}.npy.tmp"
        out = np.lib.format.open_memmap(tmp, "w+", np.float16, srcs[0][0].shape)
        for s in range(0, out.shape[0], 128):
            acc = sum(w * np.asarray(m[s:s + 128], np.float32) for m, w in srcs)
            out[s:s + 128] = acc.astype(np.float16)
        out.flush()
        del out
        tmp.rename(ROOT / split / f"{a.out}.npy")
        print(split, "written", flush=True)


if __name__ == "__main__":
    main()
