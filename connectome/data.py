"""Sequence batches from the float32 .npy files written by connectome.convert.

Whole sequences are read with large parallel pread calls straight into pinned host buffers;
numpy memmap fancy indexing faults in 4 KB pages and is ~20x slower on a busy machine.
X rows are dropped from the page cache after reading: the 90 GB train file never fits, and streaming it
through the cache pushes everything else on the machine into swap.
"""
from __future__ import annotations

import mmap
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
# free lists of page-locked tensors by (shape, dtype). torch's own pinned allocator rounds each block up to a
# power of two and caches it for good, so a 1.15 GB batch held 2 GB of locked RAM and a worker grew to 14 GB.
_PINNED: dict[tuple, list[torch.Tensor]] = {}
_PINNED_LOCK = threading.Lock()
# every registered buffer stays alive: unmapping one that is still registered lets a later mmap reuse its
# address, and registering that fails. Buffers of an abandoned Prefetcher are stranded here, not freed.
_PINNED_ALL: list[torch.Tensor] = []


def _pinned_empty(shape: tuple, dtype: np.dtype) -> torch.Tensor:
    key = (tuple(shape), dtype.str)
    with _PINNED_LOCK:
        free = _PINNED.setdefault(key, [])
        if free:
            return free.pop()
    n = int(np.prod(shape))
    # page-aligned anonymous memory, so registrations never share a page
    buf = mmap.mmap(-1, max(mmap.PAGESIZE, -(-n * dtype.itemsize // mmap.PAGESIZE) * mmap.PAGESIZE))
    t = torch.from_numpy(np.frombuffer(buf, dtype, count=n).reshape(shape))
    err = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), max(1, n * dtype.itemsize), 0)
    if err != torch.cuda.cudart().cudaError.success:
        raise RuntimeError(f"cudaHostRegister failed: {err}")
    with _PINNED_LOCK:
        _PINNED_ALL.append(t)
    return t


def _pinned_release(tensors):
    with _PINNED_LOCK:
        for t in tensors:
            _PINNED[(tuple(t.shape), t.numpy().dtype.str)].append(t)


class _Array:
    """One .npy file of shape (n_seq, T, ...) read sequence by sequence with pread."""

    def __init__(self, path: Path, drop_cache: bool = False):
        self.mm = np.load(path, mmap_mode="r")
        self.drop_cache = drop_cache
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
            if self.drop_cache:
                os.posix_fadvise(self.fd, start, self.row_bytes, os.POSIX_FADV_DONTNEED)
        list(_POOL.map(one, range(len(idx))))

    def __getitem__(self, item):
        return self.mm[item]


class Split:
    def __init__(self, name: str, p_name: str = "P", t_name: str | None = None):
        d = self.dir = ROOT / name
        self.Xa, self.Ya, self.Ma = _Array(d / "X.npy", drop_cache=True), _Array(d / "Y.npy"), _Array(d / "M.npy")
        self.X, self.Y, self.M = self.Xa.mm, self.Ya.mm, self.Ma.mm
        self.seq_ix = np.load(d / "seq_ix.npy")
        self.n = self.X.shape[0]
        # optional per-row weights, e.g. P(is_scored) from scripts/mask_model.py
        self.Pa = _Array(d / f"{p_name}.npy") if (d / f"{p_name}.npy").exists() else None
        # optional teacher predictions (n_seq, T, 2) for distillation, from scripts/teacher_preds.py
        self.Ta = _Array(d / f"{t_name}.npy") if t_name else None
        self._teachers = {t_name: self.Ta} if t_name else {}

    def set_teacher(self, t_name: str):
        """Read later batches' teacher predictions from <t_name>.npy (a curriculum); each file opens once."""
        if t_name not in self._teachers:
            self._teachers[t_name] = _Array(self.dir / f"{t_name}.npy")
        self.Ta = self._teachers[t_name]

    def batch(self, idx: np.ndarray, pin: bool = False, with_p: bool = False, with_t: bool = False,
              reuse: bool = False):
        """reuse: pinned buffers come from the free list; the caller hands them back with _pinned_release."""
        idx = np.sort(np.asarray(idx))
        outs = []
        for arr in (self.Xa, self.Ya, self.Ma) + ((self.Pa,) if with_p else ()) + ((self.Ta,) if with_t else ()):
            shape = (len(idx), *arr.shape[1:])
            if pin and reuse:
                t = _pinned_empty(shape, arr.dtype)
                buf = t.numpy()
            elif pin:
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


def train_folds(n_train: int, k: int, n_hold: int = 400):
    """Disjoint folds of the non-holdout train sequences for cross-fitted teachers, fixed across families."""
    tr_idx, _ = holdout_split(n_train, n_hold, seed=0)
    perm = np.random.default_rng(12345).permutation(tr_idx)
    return [np.sort(perm[f::k]) for f in range(k)]


class Prefetcher:
    """Reads the next batches of whole sequences on a background thread into pinned tensors."""

    def __init__(self, split: Split, batches: list[np.ndarray], depth: int = 2, with_p: bool = False,
                 with_t: bool = False, reuse: bool = False):
        """reuse: recycle a fixed set of pinned buffers. A batch's tensors are overwritten once the next one
        is requested, so the consumer must not keep references to them past that point."""
        self.split, self.batches, self.with_p, self.with_t = split, batches, with_p, with_t
        self.reuse = reuse
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        try:
            for idx in self.batches:
                self.q.put(self.split.batch(idx, pin=True, with_p=self.with_p, with_t=self.with_t, reuse=self.reuse))
        except BaseException as e:  # hand read errors to the consumer instead of leaving it waiting
            self.q.put(e)
            return
        self.q.put(None)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
            if self.reuse:
                # the consumer wants the next batch; wait out its async copies from this one, then recycle it
                torch.cuda.synchronize()
                _pinned_release(item)
