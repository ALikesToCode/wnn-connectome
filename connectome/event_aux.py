"""Training-only next-price-event labels and a head outside SeqModel.

Axes are uncentered leading jump-energy directions, fitted on every eighth event of
the first 128 sorted training indices (never the model holdout). Their largest
coordinate is positive to fix the otherwise arbitrary PCA sign. A/B are statistical
marks, not physical price directions. No fitted artifact is read from outside the run.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from connectome.data import WARMUP

HORIZONS = (8, 32, 128)
IGNORE = -100


def fit_event_axes(split, idx, max_sequences=128):
    """Bounded-memory float64 jump Gram matrices, reproducible without random draws."""
    ids = np.unique(idx)[:max_sequences]
    if not len(ids):
        raise ValueError("event axes need nonempty training indices")
    grams, counts = np.zeros((2, 22, 22)), np.zeros(2, dtype=np.int64)
    for sid in ids:
        for instrument in range(2):
            a = 52 * instrument
            delta = np.diff(np.asarray(split.X[sid, :, a:a + 22]), axis=0)
            jumps = delta[np.any(delta != 0, axis=1)][::8].astype(np.float64)
            grams[instrument] += jumps.T @ jumps
            counts[instrument] += len(jumps)
    axes, shares = [], []
    for gram in grams:
        values, vectors = np.linalg.eigh(gram)
        if not values[-1] > 0 or not np.isfinite(values).all():
            raise ValueError("event axes need finite, nonzero price jumps for both instruments")
        axis = vectors[:, -1]
        axis *= 1 if axis[np.argmax(np.abs(axis))] >= 0 else -1
        axes.append(axis)
        shares.append(float(values[-1] / values.sum()))
    return np.stack(axes), {"sequence_indices": ids.tolist(), "event_stride": 8,
                            "event_counts": counts.tolist(), "energy_shares": shares}


@torch.no_grad()
def event_labels(x, axes):
    """Full (B,T,112) sequences -> (B,T,2,3) labels; -100 means right censored.

    Find the first STRICTLY subsequent changed price group independently per sequence.
    Generate before TBPTT slicing: chunk ends are not sequence ends. Only loss targets
    see the future; these tensors are never inputs to SeqModel.
    """
    b, length, _ = x.shape
    axes = torch.as_tensor(axes, device=x.device, dtype=torch.float64)
    rows = torch.arange(length, device=x.device).expand(b, -1)
    labels = torch.empty(b, length, 2, len(HORIZONS), device=x.device, dtype=torch.long)
    for instrument in range(2):
        a = 52 * instrument
        delta = x[:, 1:, a:a + 22] - x[:, :-1, a:a + 22]
        changes = torch.cat([torch.zeros(b, 1, device=x.device, dtype=torch.bool),
                             (delta != 0).any(-1)], dim=1)
        next_inclusive = torch.where(changes, rows, length).flip(1).cummin(1).values.flip(1)
        subsequent = torch.cat([next_inclusive[:, 1:], rows.new_full((b, 1), length)], dim=1)
        marks = torch.cat([rows.new_zeros(b, 1),
                           torch.where(delta.double() @ axes[instrument] > 0, 1, 2)], dim=1)
        mark = marks.gather(1, subsequent.clamp_max(length - 1))
        for j, horizon in enumerate(HORIZONS):
            label = torch.where(subsequent - rows <= horizon, mark, 0)
            labels[:, :, instrument, j] = label.masked_fill(rows + horizon >= length, IGNORE)
    return labels


class EventAux(nn.Module):
    """Six equally averaged 3-class tasks on the top GRU output, without model keys."""

    def __init__(self, hidden, max_weight=0.05):
        super().__init__()
        self.head = nn.Linear(hidden, 18)
        self.max_weight = max_weight
        self.top = None
        self.weight = None
        self.calibration = None

    def attach(self, model):
        def hook(module, args, output):
            self.top = output[0] if module.training else None
        return model.rnns[-1].register_forward_hook(hook)

    def loss(self, labels, lo=0, normalizer=None):
        logits = self.head(self.top[:, lo:].float()).reshape(*labels.shape, 3)
        ce = F.cross_entropy(logits.flatten(0, -2), labels.flatten(), reduction="none",
                             ignore_index=IGNORE).reshape_as(labels)
        denom = (labels != IGNORE).sum((0, 1)) if normalizer is None else normalizer
        return (ce.sum((0, 1)) / denom.clamp_min(1)).mean()

    def set_weight(self, main_gradient, event_gradient):
        """Calibrate once on inp.weight, with the specified zero-norm fallback."""
        if self.weight is None:
            main = float(main_gradient.norm())
            event = float(event_gradient.norm())
            if not np.isfinite([main, event]).all():
                raise ValueError("nonfinite event calibration gradients")
            self.weight = float(np.clip(0.2 * main / event, 1e-4, self.max_weight)) if main and event else 0.01
            self.calibration = {"main_grad_norm": main, "event_grad_norm": event, "weight": self.weight}
        return self.weight

    def calibrate(self, model, x, labels, chunk, mse, y, row_w=None, target=None, weight_y=None, amp_dtype=None):
        """One extra first-batch pass BEFORE updates; accumulate full-batch TBPTT gradients.

        mse is the trainer's regression objective. Use its configured targets/weights
        and a full-batch target-wise denominator. Both objectives share row states.
        autograd.grad leaves optimizer .grad buffers untouched.
        """
        if self.weight is not None:
            return self.weight
        normalizer = (labels[:, WARMUP:] != IGNORE).sum((0, 1))
        w = (y if weight_y is None else weight_y)[:, WARMUP:].clamp(-2, 2).abs()
        if row_w is not None:
            w = w * row_w[:, WARMUP:]
        main_normalizer = w.sum((0, 1))
        gradients = [torch.zeros_like(model.inp.weight) for _ in range(2)]
        state = None
        for s in range(0, x.shape[1], chunk):
            stop = min(s + chunk, x.shape[1])
            lo = max(0, WARMUP - s)
            with torch.autocast(x.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                pred, state = model(x[:, s:stop], state)
            if lo < stop - s:
                rows = slice(s + lo, stop)
                main = mse(pred[:, lo:].float(), y[:, rows],
                           None if row_w is None else row_w[:, rows],
                           None if target is None else target[:, rows],
                           None if weight_y is None else weight_y[:, rows], main_normalizer)
                event = self.loss(labels[:, s + lo:stop], lo, normalizer)
                for i, loss in enumerate((main, event)):
                    gradients[i] += torch.autograd.grad(loss, model.inp.weight, retain_graph=i == 0)[0]
            fstate, hs = state
            state = (tuple(t.detach() for t in fstate), [h.detach() for h in hs])
        self.top = None
        return self.set_weight(*gradients)
