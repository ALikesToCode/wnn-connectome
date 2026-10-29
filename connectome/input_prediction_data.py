"""Input-only sequence access for representation pretraining.

The reader never opens target, mask, probability or teacher files. It shares the
existing pread and pinned-buffer machinery with ordinary sequence training.
"""
from pathlib import Path

import numpy as np
import torch

from connectome.data import _Array, _pinned_empty


class InputOnlySplit:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.Xa = _Array(self.directory / "X.npy", drop_cache=True)
        self.X = self.Xa.mm
        self.seq_ix = np.load(self.directory / "seq_ix.npy", allow_pickle=False)
        if self.X.ndim != 3 or self.X.dtype != np.float32 or self.X.shape[2] != 112:
            raise ValueError("expected float32 X with 112 channels")
        self.n = self.X.shape[0]
        if self.seq_ix.shape != (self.n,):
            raise ValueError("sequence identifiers do not match X")

    def batch(self, idx, pin=False, with_p=False, with_t=False, reuse=False):
        if with_p or with_t:
            raise ValueError("input pretraining cannot read weights or teacher targets")
        idx = np.asarray(idx)
        if (idx.ndim != 1 or not len(idx) or idx.dtype.kind not in "iu"
                or (idx < 0).any() or (idx >= self.n).any()):
            raise ValueError("invalid input sequence indices")
        idx = np.sort(idx)
        shape = (len(idx), *self.X.shape[1:])
        if pin and reuse:
            tensor = _pinned_empty(shape, self.X.dtype)
            output = tensor.numpy()
        elif pin:
            tensor = torch.empty(shape, dtype=torch.float32, pin_memory=True)
            output = tensor.numpy()
        else:
            tensor, output = None, np.empty(shape, dtype=np.float32)
        self.Xa.read_into(output, idx)
        return (tensor if pin else output,)
