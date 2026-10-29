"""Fixed input whitening in optimizer coordinates, with ordinary predictor weights.

For canonical projection W = V C.T, AdamW updates V using grad(W) C. The
predictor always holds W, so checkpoints and row-wise inference need no new keys
or operations. C is fitted once on training inputs, never on validation inputs.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
from torch import nn

BOOK_BLOCKS = ((0, 11), (11, 22), (22, 33), (33, 44),
               (52, 63), (63, 74), (74, 85), (85, 96))


def fit_input_whitening(model, split, indices, eigen_floor=0.01, max_sequences=64, rows_per_sequence=256):
    """Fit bounded 11-column ZCA blocks on standardized current/difference inputs.

    The fixed seed and sorted eligible indices make the fit independent of the
    training RNG. Differences use the immediately preceding row of the same
    sequence, including when the sampled rows are not contiguous.
    """
    if not math.isfinite(eigen_floor) or not 0 < eigen_floor <= 1:
        raise ValueError("eigen_floor must be finite and in (0, 1]")
    if (model.cfg.n_feat != 224 or not model.cfg.feat_diff or model.cfg.extra
            or model.cfg.ema_alphas or not isinstance(getattr(model, "inp", None), nn.Linear)):
        raise ValueError("input whitening requires the plain current/difference input projection")
    ids = np.unique(np.asarray(indices, dtype=np.int64))
    length = split.X.shape[1]
    if not len(ids) or ids.min() < 0 or ids.max() >= len(split.X) or length < 2:
        raise ValueError("input whitening needs nonempty eligible training sequences")
    if max_sequences < 1 or rows_per_sequence < 2:
        raise ValueError("whitening sample sizes must be positive with at least two rows")
    rng = np.random.default_rng(20261029)
    ids = np.sort(rng.choice(ids, min(len(ids), max_sequences), replace=False))
    steps = np.unique(np.linspace(1, length - 1, min(rows_per_sequence, length - 1), dtype=np.int64))
    features = []
    for sid in ids:
        current = np.asarray(split.X[sid, steps], dtype=np.float64)
        previous = np.asarray(split.X[sid, steps - 1], dtype=np.float64)
        features.append(np.concatenate((current, current - previous), axis=1))
    values = np.concatenate(features)
    mean = model.feat_mean.detach().cpu().double().numpy()
    std = model.feat_std.detach().cpu().double().numpy()
    values = (values - mean) / std
    if not np.isfinite(values).all():
        raise ValueError("input whitening needs finite standardized training inputs")
    transform = np.eye(224, dtype=np.float64)
    diagnostics = []
    for offset in (0, 112):
        for start, end in BOOK_BLOCKS:
            a, b = start + offset, end + offset
            centered = values[:, a:b] - values[:, a:b].mean(0)
            covariance = centered.T @ centered / len(centered)
            eigenvalues, vectors = np.linalg.eigh(covariance)
            largest = float(eigenvalues[-1])
            # A constant block contains no conditioning information; leave it alone.
            if largest > 1e-12:
                floored = np.maximum(eigenvalues, max(largest * eigen_floor, 1e-8))
                transform[a:b, a:b] = (vectors / np.sqrt(floored)) @ vectors.T
            diagnostics.append({"start": a, "end": b, "eigenvalues": eigenvalues.tolist()})
    transform = transform.astype(np.float32)
    return transform, {"sequence_indices": ids.tolist(), "sample_steps": steps.tolist(),
                       "sample_rows": len(values), "eigen_floor": eigen_floor, "blocks": diagnostics,
                       "sha256": hashlib.sha256(transform.tobytes()).hexdigest()}


class InputConditioner:
    """Own the optimizer's latent projection without changing the model interface.

    Clip gradients in the original model coordinates first, then prepare_gradient,
    optimizer.step, and synchronize. This preserves the original clipping rule.
    The optimizer must own `parameter` instead of the model's input weight.
    """

    def __init__(self, layer: nn.Linear, transform):
        self.weight = layer.weight
        matrix = torch.as_tensor(transform, device=self.weight.device, dtype=self.weight.dtype)
        width = layer.in_features
        if matrix.shape != (width, width) or not torch.isfinite(matrix).all():
            raise ValueError("conditioning transform must be a finite square input matrix")
        if not self.weight.requires_grad:
            raise ValueError("input conditioning requires an unfrozen projection")
        self.transform = matrix.detach().double().clone()
        # Solve in FP64, but retain the model's exact initial canonical weights.
        latent = torch.linalg.solve(matrix.double(), self.weight.detach().double().T).T
        self.parameter = nn.Parameter(latent.to(self.weight.dtype))

    def optimizer_parameters(self, parameters):
        return [self.parameter if p is self.weight else p for p in parameters]

    @torch.no_grad()
    def prepare_gradient(self):
        self.parameter.grad = (None if self.weight.grad is None else
                               (self.weight.grad.double() @ self.transform).to(self.weight.dtype))
        self.weight.grad = None

    @torch.no_grad()
    def synchronize(self):
        self.weight.copy_(self.parameter.double() @ self.transform.T)
