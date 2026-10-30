"""Training-only jump projections fitted on chains excluded from every readout."""
from __future__ import annotations

import numpy as np

from connectome.event_residual_heads import SEED, matrix
from connectome.next_event_learning import fold_assignments


def projection_pool(chains):
    """Assign chains before observing any targets; true selects the projection pool."""
    return fold_assignments(chains, seed=SEED, n_folds=5) == 0


def fit_aligned_projection(jumps, labels, prediction, scored, *, ridge=.01):
    """Weighted residual projection, not residualization against the entire S."""
    jumps, labels, prediction = map(matrix, (jumps, labels, prediction))
    scored = np.asarray(scored)
    if (jumps.shape[1] != 22 or labels.shape != (len(jumps), 2)
            or prediction.shape != labels.shape or scored.shape != (len(jumps),)
            or scored.dtype != np.bool_ or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError("invalid aligned-projection inputs")
    labels = np.clip(np.asarray(labels, np.float64), -2, 2)
    axes, receipts = [], []
    for k in range(2):
        w = np.abs(labels[:, k]) * scored
        total = w.sum()
        if total <= 0 or np.count_nonzero(w) < 2:
            raise ValueError("projection needs positive fitting weight")
        w = w / total
        affine = np.column_stack((np.ones(len(jumps)), prediction[:, k]))
        calibration = np.linalg.lstsq(affine * np.sqrt(w[:, None]),
                                      labels[:, k] * np.sqrt(w), rcond=None)[0]
        residual = labels[:, k] - affine @ calibration
        mean = w @ jumps
        scale = np.sqrt(w @ np.square(jumps - mean))
        scale = np.where(scale > 1e-8, scale, 1.)
        design = np.column_stack((np.ones(len(jumps)), (jumps - mean) / scale))
        penalty = np.diag(np.r_[0., np.full(22, ridge)])
        coefficients = np.linalg.solve(design.T @ (w[:, None] * design) + penalty,
                                       design.T @ (w * residual))
        axis = coefficients[1:] / scale
        projected = jumps @ axis
        deviation = float(np.sqrt(w @ np.square(projected - w @ projected)))
        if not np.isfinite(axis).all() or not np.isfinite(deviation) or deviation <= 1e-8:
            raise ValueError("effectively zero target-aligned projection")
        axes.append(axis)
        receipts.append({"target": k, "weight_sum": float(total),
                         "weighted_rows": int(np.count_nonzero(w)), "ridge": ridge,
                         "calibration": calibration.tolist(), "jump_mean": mean.tolist(),
                         "jump_scale": scale.tolist(), "intercept": float(coefficients[0]),
                         "native_axis": axis.tolist(), "projected_weighted_sd": deviation})
    return {"axes": np.column_stack(axes), "receipts": receipts}


def project_targets(jumps, energy_axis, aligned_axes):
    """Four frozen endpoints; entirely missing jump rows remain censored."""
    jumps, energy_axis, aligned_axes = map(np.asarray, (jumps, energy_axis, aligned_axes))
    if (jumps.ndim != 2 or jumps.shape[1] != 22 or energy_axis.shape != (22,)
            or aligned_axes.shape != (22, 2) or not np.isfinite(energy_axis).all()
            or not np.isfinite(aligned_axes).all() or np.isinf(jumps).any()
            or np.any(np.isnan(jumps).any(1) != np.isnan(jumps).all(1))):
        raise ValueError("invalid frozen projection shapes or values")
    energy = jumps @ energy_axis
    return np.column_stack((energy > 0, energy, jumps @ aligned_axes)).astype(np.float64)
