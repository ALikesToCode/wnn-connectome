"""Four-endpoint paired chain losses and the frozen residual-screen decision."""
from __future__ import annotations

import hashlib

import numpy as np

from connectome.event_residual_heads import SEED, scalar_losses
from connectome.event_residual_learning import ARMS, ENDPOINTS

QUANTILES = (.00625, .99375)
COMPARISONS = ("base_minus_feature", "state_minus_feature", "placebo_minus_feature")


def loss_sums(targets, predictions, masks, scales):
    targets, scales = np.asarray(targets, np.float64), np.asarray(scales, np.float64)
    if (targets.ndim != 2 or targets.shape[1] != 4 or set(predictions) != set(ARMS)
            or scales.shape != (4,) or not np.isfinite(scales).all() or (scales <= 0).any()):
        raise ValueError("need four targets, arms and positive fitting scales")
    selected = [np.asarray(mask) for mask in masks.values()]
    if not selected or any(m.shape != (len(targets),) or m.dtype != np.bool_ for m in selected):
        raise ValueError("need aligned boolean strata")
    used = np.logical_or.reduce(selected)
    counts = np.array([mask.sum() for mask in selected], np.int64)
    sums = np.zeros((len(selected), 4, 4), np.float64)
    for a, name in enumerate(ARMS):
        predicted = np.asarray(predictions[name], np.float64)
        if predicted.shape != targets.shape or not np.isfinite(predicted[used]).all():
            raise ValueError("need aligned finite predictions")
        if not used.any():
            continue
        losses = np.column_stack([scalar_losses(predicted[used, k], targets[used, k],
                                                binary=k == 0, scale=scales[k]) for k in range(4)])
        if not np.isfinite(losses).all():
            raise ValueError("nonfinite event losses")
        for q, mask in enumerate(selected):
            sums[q, a] = losses[mask[used]].sum(0)
    return counts, sums


def target_bounds(targets, masks):
    targets = np.asarray(targets, np.float64)
    if targets.ndim != 2 or targets.shape[1] != 4:
        raise ValueError('need four target columns')
    result = np.zeros((len(masks), 4, 2))
    for q, mask in enumerate(masks.values()):
        mask = np.asarray(mask)
        if mask.shape != (len(targets),) or mask.dtype != np.bool_:
            raise ValueError('invalid target-bound mask')
        if mask.any():
            values = targets[mask]
            if not np.isfinite(values).all():
                raise ValueError('nonfinite observed target')
            result[q] = np.column_stack((values.min(0), values.max(0)))
    return result


def summarize(counts, sums, strata, *, bounds=None, seed=SEED, repeats=10000):
    counts, sums = np.asarray(counts), np.asarray(sums, np.float64)
    strata = tuple(strata)
    if (counts.ndim != 2 or not len(counts) or counts.dtype.kind not in 'iu'
            or (counts < 0).any() or counts.shape[1] != len(strata)
            or len(set(strata)) != len(strata) or not all(isinstance(s, str) for s in strata)
            or sums.shape != (*counts.shape, 4, 4) or not np.isfinite(sums).all()
            or (sums < 0).any() or np.any(sums[counts == 0] != 0)
            or type(repeats) is not int or repeats < 2):
        raise ValueError("invalid chain counts, losses, strata or bootstrap budget")
    if bounds is not None:
        bounds = np.asarray(bounds, np.float64)
        if (bounds.shape != (*counts.shape, 4, 2) or not np.isfinite(bounds).all()
                or np.any(bounds[..., 0] > bounds[..., 1]) or np.any(bounds[counts == 0] != 0)):
            raise ValueError('invalid target-bound archive')
    report = {"arms": list(ARMS), "endpoints": list(ENDPOINTS), "strata": {}, "primary": {}}
    for q, name in enumerate(strata):
        total = int(counts[:, q].sum())
        loss = sums[:, q].sum(0) / total if total else None
        report['strata'][name] = {"count": total, "chains": int(np.count_nonzero(counts[:, q])),
                                  "losses": {arm: loss[a].tolist() if total else [None] * 4
                                             for a, arm in enumerate(ARMS)}}
        ranges = None
        if total and bounds is not None:
            selected = bounds[counts[:, q] > 0, q]
            ranges = (selected[:, :, 1].max(0) - selected[:, :, 0].min(0)).tolist()
        report['strata'][name]['target_range'] = ranges
    if 'quiet_class3' not in strata:
        report['bootstrap'] = {"valid": False, "reason": "missing quiet_class3"}
        return report
    q = strata.index('quiet_class3')
    count, n = counts[:, q], len(counts)
    delta = np.stack([sums[:, q, a] - sums[:, q, 2] for a in (0, 1, 3)], axis=1)
    total = count.sum()
    gains = delta.sum(0) / total if total else np.full((3, 4), np.nan)
    sampled = np.full((repeats, 3, 4), np.nan)
    rng, digest, zero_draws = np.random.default_rng(seed), hashlib.sha256(), 0
    for lo in range(0, repeats, 256):
        hi = min(lo + 256, repeats)
        draw = rng.integers(0, n, size=(hi - lo, n), dtype=np.int64)
        digest.update(draw.astype('<i8').tobytes())
        denominator = count[draw].sum(1)
        good = denominator > 0
        zero_draws += int((~good).sum())
        sampled[lo:hi][good] = delta[draw].sum(1)[good] / denominator[good, None, None]
    valid = bool(total > 0 and np.count_nonzero(count) >= 2 and zero_draws == 0)
    intervals = np.quantile(sampled, QUANTILES, axis=0).transpose(1, 2, 0) if valid else None
    ranges = report['strata']['quiet_class3']['target_range']
    target_valid = np.asarray(ranges) > 0 if ranges is not None else np.zeros(4, bool)
    spread = np.ptp(sampled, axis=0) if valid else np.zeros((3, 4))
    contrast_valid = valid & target_valid[None, :] & (spread > 64 * np.finfo(float).eps * (1 + np.abs(gains)))
    for i, name in enumerate(COMPARISONS):
        report['primary'][name] = {
            "gain": [float(v) if np.isfinite(v) else None for v in gains[i]],
            "valid": contrast_valid[i].tolist(),
            "interval": intervals[i].tolist() if valid else [[None, None] for _ in range(4)]}
    report['bootstrap'] = {"valid": valid, "seed": seed, "repeats": repeats,
                           "chains": n, "primary_contributing_chains": int(np.count_nonzero(count)),
                           "zero_population_draws": zero_draws, "quantiles": list(QUANTILES),
                           "draws_sha256": digest.hexdigest(),
                           "method": "paired whole-chain resampling; summed losses / summed counts"}
    return report


def _finite(value):
    return isinstance(value, (int, float, np.number)) and bool(np.isfinite(value))


def decision(reports):
    """Intersection-union contrasts within eight endpoint/cohort families."""
    endpoints = {}
    for k, name in enumerate(ENDPOINTS):
        checks = {}
        for cohort in ('B', 'holdout'):
            report = reports.get(cohort, {})
            checks[f'{cohort}_bootstrap_valid'] = report.get('bootstrap', {}).get('valid') is True
            for comparison in COMPARISONS:
                result = report.get('primary', {}).get(comparison, {})
                gain = result.get('gain', [None] * 4)[k]
                lower = result.get('interval', [[None, None]] * 4)[k][0]
                checks[f'{cohort}_{comparison}_nondegenerate'] = result.get('valid', [False] * 4)[k] is True
                checks[f'{cohort}_{comparison}_positive'] = _finite(gain) and gain > 0
                checks[f'{cohort}_{comparison}_lower_positive'] = _finite(lower) and lower > 0
            overall = report.get('strata', {}).get('all', {}).get('losses', {})
            candidate = overall.get('feature_correction', [None] * 4)[k]
            for arm in ('base', 'state_correction'):
                control = overall.get(arm, [None] * 4)[k]
                checks[f'{cohort}_{arm}_all_row_guard'] = (_finite(control) and _finite(candidate)
                                                          and control >= candidate)
        endpoints[name] = {"passed": bool(all(checks.values())), "checks": checks}
    return {"passed": any(value['passed'] for value in endpoints.values()), "endpoints": endpoints}
