"""Training-only, same-lattice sequence mixup with original target-wise weight mass."""
from __future__ import annotations

import numpy as np
import torch

LATTICE_Q = np.array([0.125433, 0.241330, 0.468536, 0.656868])


def lattice_classes(y, idx):
    """Snap each eligible train sequence's smallest positive |Y| to a known q.

    Scan one sequence at a time; no temporary report or shared-data cache is used.
    Ineligible sequences remain -1, including the model's holdout.
    """
    classes = np.full(len(y), -1, dtype=np.int8)
    for sid in np.unique(idx):
        values = np.abs(np.asarray(y[sid]))
        if not np.isfinite(values).all() or not (values > 0).any():
            raise ValueError(f"sequence {sid} needs finite, nonzero labels to identify its lattice")
        q = values[values > 0].min()
        classes[sid] = np.argmin(np.abs(LATTICE_Q - q))
    return classes


class SequenceMixup:
    """Independent RNG: a 30% batch gate, disjoint same-class pairs, Beta(.2,.2).

    Each pair shares one lambda. Keep both orientations to retain the batch size
    and total target-wise weight mass. An odd class singleton stays unchanged.
    Call only for original train batches, never added validation sequences.
    """

    def __init__(self, seed):
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 20261028]))

    def plan(self, classes):
        classes = np.asarray(classes)
        if not np.isin(classes, np.arange(4)).all():
            raise ValueError("mixup requires a known train lattice class for every sequence")
        if self.rng.random() >= 0.3:
            return None
        partner, lam = np.arange(len(classes)), np.ones(len(classes))
        for cls in np.unique(classes):
            ids = self.rng.permutation(np.flatnonzero(classes == cls))
            a, b = ids[:len(ids) // 2 * 2].reshape(-1, 2).T
            partner[a], partner[b] = b, a
            lam[a] = lam[b] = self.rng.beta(0.2, 0.2, len(a))
        return partner, lam


@torch.no_grad()
def mix_sequences(x, y, target, row_w, partner, lam):
    """Mix raw X before features; return Xmix, V, W for the full effective batch.

    target is the configured teacher/label blend, or None for clipped labels.
    row_w has shape (B,T,1), or None. Every lambda is fixed across rows/features/
    targets, including warm-up. Original labels supply |clip(Y)|, never mixed Y.
    """
    partner = torch.as_tensor(partner, device=x.device, dtype=torch.long)
    lam = torch.as_tensor(lam, device=x.device, dtype=y.dtype).view(-1, 1, 1)
    v = y.clamp(-2, 2) if target is None else target
    w = y.clamp(-2, 2).abs()
    if row_w is not None:
        w = w * row_w
    weight = lam * w + (1 - lam) * w[partner]
    numerator = lam * w * v + (1 - lam) * w[partner] * v[partner]
    target = numerator / torch.where(weight > 0, weight, torch.ones_like(weight))
    return lam * x + (1 - lam) * x[partner], target, weight


def mixup_mse(pred, target, weight, normalizer=None):
    """One target-wise denominator over ALL effective-batch rows in this loss step.

    A shared normalizer also permits an exact sum over smaller pieces; independently
    normalized pairs or microbatches would change the objective.
    """
    denom = weight.sum((0, 1)) if normalizer is None else normalizer
    return ((weight * (pred - target).square()).sum((0, 1)) / denom.clamp_min(1e-6)).mean()
