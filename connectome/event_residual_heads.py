"""Independent scalar event readouts and frozen-offset residual corrections."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED = 20261031


@dataclass
class ScalarHead:
    model: nn.Module
    mean: np.ndarray
    scale: np.ndarray
    target_mean: float
    target_scale: float
    binary: bool
    correction: bool
    training_rows: int
    losses: list[float]
    initial_loss: float


def matrix(x):
    x = np.asarray(x)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("need a nonempty finite input matrix")
    return x


def scalar_losses(prediction, truth, *, binary, scale=1.0):
    """Native regression units or logits; stable proper per-row losses."""
    prediction, truth = np.asarray(prediction, np.float64), np.asarray(truth, np.float64)
    if (truth.ndim != 1 or prediction.shape != truth.shape or not len(truth)
            or not np.isfinite(prediction).all() or not np.isfinite(truth).all()
            or not np.isfinite(scale) or scale <= 0):
        raise ValueError("need aligned finite scalar values and positive scale")
    if binary:
        if not np.isin(truth, (0, 1)).all():
            raise ValueError("binary targets must be zero or one")
        return np.logaddexp(0, np.where(truth == 1, -prediction, prediction))
    return np.square((prediction - truth) / scale)


def _normalized(x, mean, scale):
    return np.asarray(np.clip((np.asarray(x, np.float64) - mean) / scale, -8, 8), np.float32)


def _fit(x, y, *, binary, offset=None, reference=None, device="cpu", seed=SEED,
         epochs=20, batch_size=2048):
    x, y = matrix(x), np.asarray(y, np.float64)
    if (y.shape != (len(x),) or not np.isfinite(y).all()
            or type(epochs) is not int or epochs < 1
            or type(batch_size) is not int or batch_size < 1):
        raise ValueError("invalid targets or scalar fitting budget")
    if binary and not np.isin(y, (0, 1)).all():
        raise ValueError("binary targets must be zero or one")
    correction = reference is not None
    if correction and (reference.binary != binary or reference.correction):
        raise ValueError("correction needs a matching base reference")
    mean, scale = x.mean(0, dtype=np.float64), x.std(0, dtype=np.float64)
    scale = np.where(scale > 1e-8, scale, 1.0)
    ym, ys = (0., 1.) if binary else (float(y.mean()), float(y.std()))
    ys = ys if ys > 1e-8 else 1.
    if correction:
        ym, ys = reference.target_mean, reference.target_scale
        offset = np.asarray(offset, np.float64)
        if offset.shape != y.shape or not np.isfinite(offset).all():
            raise ValueError("need aligned finite native offsets")
        offset = offset if binary else (offset - ym) / ys
    else:
        offset = np.zeros(len(y), np.float64)
    truth = y if binary else (y - ym) / ys
    dev = torch.device(device)
    tensor = torch.from_numpy(_normalized(x, mean, scale)).to(dev)
    target = torch.as_tensor(truth, dtype=torch.float32, device=dev)
    offsets = torch.as_tensor(offset, dtype=torch.float32, device=dev)
    devices = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == "cuda" else []
    losses = []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        width = 32 if correction else 64
        model = nn.Sequential(nn.Linear(x.shape[1], width), nn.SiLU(), nn.Linear(width, 1)).to(dev)
        if correction:
            nn.init.zeros_(model[-1].weight)
            nn.init.zeros_(model[-1].bias)
        loss_fn = F.binary_cross_entropy_with_logits if binary else F.mse_loss
        with torch.no_grad():
            initial_loss = float(loss_fn(model(tensor).squeeze(1) + offsets, target))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        rng = np.random.default_rng(seed)
        model.train()
        for _ in range(epochs):
            order, total = rng.permutation(len(x)), 0.
            for start in range(0, len(x), batch_size):
                indices = torch.as_tensor(order[start:start + batch_size], device=dev)
                optimizer.zero_grad(set_to_none=True)
                output = model(tensor[indices]).squeeze(1) + offsets[indices]
                loss = loss_fn(output, target[indices])
                if not bool(torch.isfinite(loss)):
                    raise ValueError("nonfinite scalar training loss")
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(indices)
            losses.append(total / len(x))
    return ScalarHead(model.eval().cpu(), mean, scale, ym, ys, binary, correction,
                      len(x), losses, initial_loss)


def fit_base(x, y, *, binary=False, **kwargs):
    return _fit(x, y, binary=binary, **kwargs)


def fit_correction(x, y, offset, reference, **kwargs):
    """Offsets are OOF base logits or native-unit regression predictions."""
    return _fit(x, y, binary=reference.binary, offset=offset, reference=reference, **kwargs)


@torch.no_grad()
def predict_head(head, x, *, device="cpu", batch_size=8192):
    """Return logits or native values; a correction returns a native-unit delta."""
    x = matrix(x)
    if x.shape[1] != len(head.mean) or type(batch_size) is not int or batch_size < 1:
        raise ValueError("input width differs or invalid prediction batch size")
    model, parts = head.model.to(device).eval(), []
    try:
        for start in range(0, len(x), batch_size):
            z = torch.from_numpy(_normalized(x[start:start + batch_size], head.mean, head.scale)).to(device)
            parts.append(model(z).squeeze(1).cpu().numpy())
    finally:
        model.cpu()
    values = np.concatenate(parts).astype(np.float64)
    if not head.binary:
        values = values * head.target_scale + (0 if head.correction else head.target_mean)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite scalar prediction")
    return values


def predict_corrected(base, correction, state, design, alpha, **kwargs):
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("shrinkage must be in [0,1]")
    values = predict_head(base, state, **kwargs)
    if alpha == 0:
        return values
    if (not correction.correction or correction.binary != base.binary
            or len(design) != len(state)):
        raise ValueError("invalid correction or row alignment")
    return values + alpha * predict_head(correction, design, **kwargs)
