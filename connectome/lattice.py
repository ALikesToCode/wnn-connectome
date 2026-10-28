"""Exact per-sequence target lattices: k = Y / q, with one terminal cell per side beyond the metric clip."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F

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


def lattice_loss(heads, mode, u, y, classes, row_w=None):
    """Training-only cross entropy of exact lattice cells, weighted like the metric.

    heads: one linear head per class, (S*S) logits for "joint", (2*S) for "independent".
    u (B, T, W) final features, y (B, T, 2) true labels, classes (B,) known lattice classes,
    row_w (B, T, 1) row weights. Zero labels carry zero weight, as in the metric.
    Both modes score the same pair log-likelihood with the same row weight, mean(|clip y0|, |clip y1|)
    x row weight; they differ only in factorization. Joint: one softmax over all (k0, k1) cells.
    Independent: the sum of two per-target softmax cross entropies (a product model of the pair).
    """
    if mode not in ("joint", "independent"):
        raise ValueError("lattice mode must be joint or independent")
    classes = torch.as_tensor(classes, device=y.device)
    if classes.shape != y.shape[:1] or bool(((classes < 0) | (classes >= len(SUPPORT))).any()):
        raise ValueError("every sequence needs a known lattice class")
    w = y.clamp(-METRIC_CLIP, METRIC_CLIP).abs()
    if row_w is not None:
        w = w * row_w
    w = w.mean(-1)
    num = den = 0
    for cls in torch.unique(classes).tolist():
        sel = classes == cls
        s, q = SUPPORT[cls], float(LATTICE_Q[cls])
        idx = lattice_index(y[sel], q)
        logits = heads[cls](u[sel]).float()
        if mode == "joint":
            cell = idx[..., 0] * s + idx[..., 1]
            ce = F.cross_entropy(logits.reshape(-1, s * s), cell.reshape(-1), reduction="none").view(cell.shape)
        else:
            ce = F.cross_entropy(logits.reshape(-1, s), idx.reshape(-1), reduction="none").view(idx.shape).sum(-1)
        num = num + (w[sel] * ce).sum()
        den = den + w[sel].sum()
    return num / den.clamp_min(1e-6)
