"""Sequence batches from the float32 memmaps written by connectome.convert."""
from __future__ import annotations

import queue
import threading
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1] / "data"
T = 20_000
WARMUP = 99


class Split:
    def __init__(self, name: str):
        d = ROOT / name
        self.X = np.load(d / "X.npy", mmap_mode="r")
        self.Y = np.load(d / "Y.npy", mmap_mode="r")
        self.M = np.load(d / "M.npy", mmap_mode="r")
        self.seq_ix = np.load(d / "seq_ix.npy")
        self.n = self.X.shape[0]

    def batch(self, idx: np.ndarray):
        idx = np.sort(idx)
        return (np.ascontiguousarray(self.X[idx]), np.ascontiguousarray(self.Y[idx]),
                np.ascontiguousarray(self.M[idx]))


def holdout_split(n: int, n_hold: int, seed: int = 0):
    """Fixed random holdout of train sequences (seq_ix order carries no time information)."""
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[n_hold:]), np.sort(perm[:n_hold])


class Prefetcher:
    """Reads the next batches of whole sequences on a background thread into pinned tensors."""

    def __init__(self, split: Split, batches: list[np.ndarray], depth: int = 2):
        self.split, self.batches = split, batches
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        for idx in self.batches:
            x, y, m = self.split.batch(idx)
            self.q.put((torch.from_numpy(x).pin_memory(), torch.from_numpy(y).pin_memory(),
                        torch.from_numpy(m).pin_memory()))
        self.q.put(None)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            yield item
