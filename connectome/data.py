"""Sequence batches from the float32 .npy files written by connectome.convert.

Whole sequences are read with large parallel pread calls straight into pinned host buffers;
numpy memmap fancy indexing faults in 4 KB pages and is ~20x slower on a busy machine.
"""
from __future__ import annotations

import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1] / "data"
T = 20_000
WARMUP = 99
_POOL = ThreadPoolExecutor(8)
_TORCH_DTYPE = {np.dtype(np.float32).str: torch.float32, np.dtype(np.bool_).str: torch.bool,
                np.dtype(np.float16).str: torch.float16}


class _Array:
    """One .npy file of shape (n_seq, T, ...) read sequence by sequence with pread."""

    def __init__(self, path: Path):
        self.mm = np.load(path, mmap_mode="r")
        self.shape, self.dtype = self.mm.shape, self.mm.dtype
        self.offset = self.mm.offset
        self.row_bytes = int(np.prod(self.shape[1:])) * self.dtype.itemsize
        self.fd = os.open(path, os.O_RDONLY)

    def read_into(self, out: np.ndarray, idx: np.ndarray):
        """out: (len(idx), *shape[1:]) C-contiguous."""
        def one(j):
            mv = memoryview(out[j]).cast("B")
            pos, start = 0, self.offset + int(idx[j]) * self.row_bytes
            while pos < self.row_bytes:
                n = os.preadv(self.fd, [mv[pos:]], start + pos)
                if n <= 0:
                    raise IOError("short read")
                pos += n
        list(_POOL.map(one, range(len(idx))))

    def __getitem__(self, item):
        return self.mm[item]


class Split:
    def __init__(self, name: str, p_name: str = "P", t_name: str | None = None):
        d = ROOT / name
        self.Xa, self.Ya, self.Ma = _Array(d / "X.npy"), _Array(d / "Y.npy"), _Array(d / "M.npy")
        self.X, self.Y, self.M = self.Xa.mm, self.Ya.mm, self.Ma.mm
        self.seq_ix = np.load(d / "seq_ix.npy")
        self.n = self.X.shape[0]
        # optional per-row weights, e.g. P(is_scored) from scripts/mask_model.py
        self.Pa = _Array(d / f"{p_name}.npy") if (d / f"{p_name}.npy").exists() else None
        # optional teacher predictions (n_seq, T, 2) for distillation, from scripts/teacher_preds.py
        self.Ta = _Array(d / f"{t_name}.npy") if t_name else None

    def batch(self, idx: np.ndarray, pin: bool = False, with_p: bool = False, with_t: bool = False):
        idx = np.sort(np.asarray(idx))
        outs = []
        for arr in (self.Xa, self.Ya, self.Ma) + ((self.Pa,) if with_p else ()) + ((self.Ta,) if with_t else ()):
            shape = (len(idx), *arr.shape[1:])
            if pin:
                t = torch.empty(shape, dtype=_TORCH_DTYPE[arr.dtype.str], pin_memory=True)
                buf = t.numpy()
            else:
                t, buf = None, np.empty(shape, arr.dtype)
            arr.read_into(buf, idx)
            outs.append(t if pin else buf)
        return tuple(outs)


def holdout_split(n: int, n_hold: int, seed: int = 0):
    """Fixed random holdout of train sequences (seq_ix order carries no time information)."""
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[n_hold:]), np.sort(perm[:n_hold])


class Prefetcher:
    """Reads the next batches of whole sequences on a background thread into pinned tensors."""

    def __init__(self, split: Split, batches: list[np.ndarray], depth: int = 2, with_p: bool = False,
                 with_t: bool = False):
        self.split, self.batches, self.with_p, self.with_t = split, batches, with_p, with_t
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        for idx in self.batches:
            self.q.put(self.split.batch(idx, pin=True, with_p=self.with_p, with_t=self.with_t))
        self.q.put(None)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            yield item
