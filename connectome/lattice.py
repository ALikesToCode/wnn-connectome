"""Exact per-sequence target lattices: k = Y / q, with one terminal cell per side beyond the metric clip."""
from __future__ import annotations

import math

import numpy as np
import torch

from connectome.mixup import LATTICE_Q

METRIC_CLIP = 2.0


def half_width(q):
    """Largest |k| whose value k * q is not changed by the metric's clip to [-2, 2]."""
    return math.floor(METRIC_CLIP / q + 1e-9)


SUPPORT = tuple(2 * half_width(q) + 3 for q in LATTICE_Q)  # -C-1 .. C+1 per class


def lattice_index(y, q):
    """Cell index in 0 .. 2C+2 for labels on lattice q; |k| > C collapses into the terminal clip cells."""
    c = half_width(q)
    if isinstance(y, torch.Tensor):
        k = torch.round(y / q).clamp(-c - 1, c + 1)
        return (k + c + 1).long()
    k = np.clip(np.rint(np.asarray(y) / q), -c - 1, c + 1)
    return (k + c + 1).astype(np.int64)


def cell_values(q, device=None):
    """Clipped target value represented by each cell of lattice q."""
    c = half_width(q)
    k = torch.arange(-c - 1, c + 2, dtype=torch.float32, device=device)
    return (k * q).clamp(-METRIC_CLIP, METRIC_CLIP)
