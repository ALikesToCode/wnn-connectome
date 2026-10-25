"""Convert the competition parquet files to float32 memmaps, one row group per sequence.

data/<split>/X.npy  (n_seq, 20000, 112) float32
data/<split>/Y.npy  (n_seq, 20000, 2)   float32
data/<split>/M.npy  (n_seq, 20000)      bool, is_scored (valid only; all False for train)
data/<split>/seq_ix.npy (n_seq,) int64
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from connectome.utils_kit import FEATURE_COLUMNS, SEQUENCE_LENGTH

T = SEQUENCE_LENGTH


def _work(args):
    src, out, groups, n_seq = args
    pf = pq.ParquetFile(src)
    X = np.load(out / "X.npy", mmap_mode="r+")
    Y = np.load(out / "Y.npy", mmap_mode="r+")
    M = np.load(out / "M.npy", mmap_mode="r+")
    seq = np.load(out / "seq_ix.npy", mmap_mode="r+")
    has_mask = "is_scored" in pf.schema_arrow.names
    for g in groups:
        t = pf.read_row_group(g, use_threads=False)
        assert t.num_rows == T
        X[g] = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS])
        Y[g] = np.column_stack([t["t0"].to_numpy(), t["t1"].to_numpy()])
        if has_mask:
            M[g] = t["is_scored"].to_numpy()
        seq[g] = t["seq_ix"][0].as_py()
    X.flush(); Y.flush(); M.flush(); seq.flush()
    return len(groups)


def convert(src, out, workers):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = pq.ParquetFile(src).num_row_groups
    np.lib.format.open_memmap(out / "X.npy", "w+", np.float32, (n, T, 112))
    np.lib.format.open_memmap(out / "Y.npy", "w+", np.float32, (n, T, 2))
    np.lib.format.open_memmap(out / "M.npy", "w+", np.bool_, (n, T))
    np.lib.format.open_memmap(out / "seq_ix.npy", "w+", np.int64, (n,))
    chunks = [list(range(i, min(i + 64, n))) for i in range(0, n, 64)]
    done = 0
    with ProcessPoolExecutor(workers) as ex:
        for k in ex.map(_work, [(src, out, c, n) for c in chunks]):
            done += k
            print(f"{out.name}: {done}/{n}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    convert("datasets/valid.parquet", "data/valid", a.workers)
    convert("datasets/train.parquet", "data/train", a.workers)
