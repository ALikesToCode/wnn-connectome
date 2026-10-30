"""Causal features and a fixed convex gate for a hard-example specialist."""
from __future__ import annotations

import numpy as np

FEATURE_NAMES = (
    "p0_t0", "p0_t1", "abs_p0_t0", "abs_p0_t1",
    "delta_t0", "delta_t1", "abs_delta_t0", "abs_delta_t1",
    "i0_log_age", "i1_log_age", "i0_event", "i1_event",
    "i0_rate64", "i1_rate64", "i0_change64", "i1_change64",
    "i0_volume", "i1_volume", *(f"a{i}" for i in range(8)),
)


def causal_features(x, base, expert):
    """Consume one complete prefix from reset; no labels or future-derived class."""
    x, base, expert = map(np.asarray, (x, base, expert))
    if (x.ndim != 2 or x.shape[1] != 112 or not len(x)
            or base.shape != (len(x), 2) or expert.shape != base.shape
            or any(not np.isfinite(a).all() for a in (x, base, expert))):
        raise ValueError("finite matching input/prediction prefixes required")
    base, expert = np.clip(base, -2, 2), np.clip(expert, -2, 2)
    delta = expert - base
    age, events, rates, changes, volumes = [], [], [], [], []
    t = np.arange(len(x))
    lo = np.maximum(t + 1 - 64, 0)
    for offset in (0, 52):
        prices = x[:, offset:offset + 22].astype(np.float64)
        change = np.abs(np.diff(prices, axis=0, prepend=prices[:1])).mean(1)
        event = change > 0
        last = np.maximum.accumulate(np.where(event, t, -1))
        age.append(np.log1p(t - last))
        events.append(event)
        for value, destination in ((event, rates), (change, changes)):
            sums = np.r_[0., np.cumsum(value, dtype=np.float64)]
            destination.append((sums[t + 1] - sums[lo]) / (t + 1 - lo))
        volumes.append(np.log1p(np.abs(x[:, offset + 22:offset + 44]).mean(1)))
    return np.column_stack((base, np.abs(base), delta, np.abs(delta),
                            *age, *events, *rates, *changes, *volumes, x[:, 104:112])).astype(np.float32)


def design(features, mean, scale):
    z = np.clip((np.asarray(features, np.float64) - mean) / scale, -5, 5)
    return np.column_stack((np.ones(len(z)), z))


def fit_gate(features, y, base, expert, row_weight, chunk=65536):
    """Fit once on the supplied fit partition; no validation selection."""
    n = len(features)
    if (features.shape != (n, len(FEATURE_NAMES)) or y.shape != (n, 2)
            or base.shape != y.shape or expert.shape != y.shape or row_weight.shape != (n,)
            or n == 0 or any(not np.isfinite(a).all() for a in (features, y, base, expert, row_weight))
            or (row_weight < 0).any()):
        raise ValueError("finite compatible fitting arrays and nonnegative row weights required")
    mean = features.mean(0, dtype=np.float64)
    scale = features.std(0, dtype=np.float64)
    scale = np.where(scale > 1e-8, scale, 1.)
    width = len(mean) + 1
    gram, rhs = np.zeros((2, width, width)), np.zeros((2, width))
    total = np.zeros(2)
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        z = design(features[sl], mean, scale)
        target = np.clip(y[sl], -2, 2).astype(np.float64)
        p0, p1 = np.clip(base[sl], -2, 2), np.clip(expert[sl], -2, 2)
        weight = np.abs(target) * row_weight[sl, None]
        for k in range(2):
            a = z * (p1[:, k] - p0[:, k])[:, None]
            aw = a * weight[:, k, None]
            gram[k] += aw.T @ a
            rhs[k] += aw.T @ (target[:, k] - p0[:, k])
            total[k] += weight[:, k].sum()
    if (total <= 0).any():
        raise ValueError("both targets need positive fitting weight")
    gram, rhs = gram / total[:, None, None], rhs / total[:, None]
    beta = np.zeros((width, 2))
    blend = np.clip(np.divide(rhs[:, 0], gram[:, 0, 0], out=np.zeros(2),
                              where=gram[:, 0, 0] > 0), 0, 1)
    for k in range(2):
        penalty = .01 * np.diag(gram[k])[1:].mean()
        diagonal = np.r_[0., np.full(width - 1, penalty)] + 1e-12
        beta[:, k] = np.linalg.solve(gram[k] + np.diag(diagonal), rhs[k])
    return {"mean": mean, "scale": scale, "beta": beta, "blend": blend,
            "features": list(FEATURE_NAMES), "gram": gram, "rhs": rhs, "weight": total}


def apply_gate(fitted, features, base, expert, chunk=65536):
    if (features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES)
            or base.shape != (len(features), 2) or expert.shape != base.shape
            or any(not np.isfinite(a).all() for a in (features, base, expert))):
        raise ValueError("finite compatible inference arrays required")
    base, expert = np.clip(base, -2, 2), np.clip(expert, -2, 2)
    gates = np.empty(base.shape, np.float32)
    for start in range(0, len(features), chunk):
        sl = slice(start, start + chunk)
        gates[sl] = np.clip(design(features[sl], fitted["mean"], fitted["scale"]) @ fitted["beta"], 0, 1)
    return base + gates * (expert - base), gates


def affine_error(y, prediction, row_weight):
    """Evaluation-label affine decomposition, not a deployable correction or noise floor."""
    y, p = np.clip(y, -2, 2).astype(np.float64), np.clip(prediction, -2, 2).astype(np.float64)
    w = np.abs(y) * row_weight
    total = w.sum()
    if total <= 0:
        raise ValueError("positive metric weight required")
    my, mp = (w * y).sum() / total, (w * p).sum() / total
    yc, pc = y - my, p - mp
    vy, vp, cov = (w * yc**2).sum() / total, (w * pc**2).sum() / total, (w * yc * pc).sum() / total
    if min(vy, vp) <= 1e-16:
        raise ValueError("nondegenerate target and prediction required")
    slope = cov / vp
    residual = yc - slope * pc
    fraction = (w * residual**2).sum() / total / vy
    correlation = cov / np.sqrt(vy * vp)
    return {"correlation": float(correlation), "affine_residual_fraction": float(fraction),
            "identity_error": float(abs(fraction - (1 - correlation**2))),
            "target_variance": float(vy), "slope": float(slope), "intercept": float(my - slope * mp)}, residual, w
