"""Global target correlations, paired chain uncertainty and fixed advancement."""
from __future__ import annotations

import hashlib

import numpy as np

from connectome.event_residual_heads import SEED
from connectome.event_target_learning import ARMS
from connectome.input_prediction_metrics import scores_from_moments

MODES = ('primary', 'all', 'quiet_class3')


def moments(labels, prediction, row_weight):
    y, p, weight = np.asarray(labels), np.asarray(prediction), np.asarray(row_weight, np.float64)
    if (y.ndim != 2 or y.shape[1] != 2 or not len(y) or p.shape != y.shape
            or weight.shape != (len(y),) or not np.isfinite(y).all()
            or not np.isfinite(p).all() or not np.isfinite(weight).all() or (weight < 0).any()):
        raise ValueError('invalid two-target metric population')
    y = np.clip(y.astype(np.float32), -2, 2).astype(np.float64)
    p = np.clip(p.astype(np.float32), -2, 2).astype(np.float64)
    w = np.abs(y) * weight[:, None]
    wy, wp = w * y, w * p
    return np.stack([w.sum(0), wy.sum(0), wp.sum(0), (wy * y).sum(0),
                     (wp * p).sum(0), (wy * p).sum(0)])


def _number(value):
    return float(value) if np.isfinite(value) else None


def _record(value):
    return {'targets': [_number(v) for v in value], 'mean': _number(np.mean(value))}


def summarize(chain_moments, *, repeats=10000, seed=SEED):
    values = np.asarray(chain_moments, np.float64)
    if (values.ndim != 5 or values.shape[1:] != (3, 4, 6, 2) or not len(values)
            or not np.isfinite(values).all() or type(repeats) is not int or repeats < 2):
        raise ValueError('need finite (chain, mode, arm, six moments, target) values')
    point = scores_from_moments(values.sum(0))
    n = len(values)
    draws = np.random.default_rng(seed).integers(0, n, (repeats, n), dtype=np.int64)
    frequency = np.zeros((repeats, n), np.float64)
    np.add.at(frequency, (np.arange(repeats)[:, None], draws), 1)
    pooled = (frequency @ values[:, 0].reshape(n, 48)).reshape(repeats, 4, 6, 2)
    sampled = scores_from_moments(pooled)
    contributing = np.count_nonzero(values[:, 0, 0, 0] > 0, axis=0)
    valid = bool(np.all(contributing >= 2) and np.isfinite(sampled).all() and np.isfinite(point).all())
    report = {'scores': {mode: {arm: _record(point[q, a]) for a, arm in enumerate(ARMS)}
                         for q, mode in enumerate(MODES)}, 'comparisons': {},
              'bootstrap': {'seed': seed, 'repeats': repeats, 'chains': n, 'valid': valid,
                            'contributing_chains': contributing.tolist(),
                            'invalid_target_scores': int((~np.isfinite(sampled)).sum()),
                            'draws_sha256': hashlib.sha256(draws.astype('<i8').tobytes()).hexdigest(),
                            'quantiles': [.025, .975]}}
    for a, arm in ((0, 'backbone'), (1, 'state'), (3, 'placebo')):
        gain = float(np.mean(point[0, 2] - point[0, a]))
        deltas = np.mean(sampled[:, 2] - sampled[:, a], axis=-1)
        nondegenerate = bool(valid and np.ptp(deltas) > 64 * np.finfo(float).eps * (1 + abs(gain)))
        report['comparisons'][arm] = {'gain': _number(gain), 'valid': nondegenerate,
                                      'targets': [_number(v) for v in point[0, 2] - point[0, a]],
                                      'interval': np.quantile(deltas, [.025, .975]).tolist() if valid else [None, None]}
    return report


def decision(reports):
    checks = {}
    for cohort in ('B', 'holdout'):
        report = reports.get(cohort, {})
        checks[f'{cohort}_bootstrap_valid'] = report.get('bootstrap', {}).get('valid') is True
        for arm in ('backbone', 'state', 'placebo'):
            comparison = report.get('comparisons', {}).get(arm, {})
            gain, interval = comparison.get('gain'), comparison.get('interval', [None, None])
            checks[f'{cohort}_{arm}_nondegenerate'] = comparison.get('valid') is True
            checks[f'{cohort}_{arm}_positive'] = isinstance(gain, (int, float)) and np.isfinite(gain) and gain > 0
            lower = interval[0]
            checks[f'{cohort}_{arm}_lower_positive'] = isinstance(lower, (int, float)) and np.isfinite(lower) and lower > 0
            if cohort == 'B' and arm == 'state':
                checks['B_practical_gain'] = isinstance(gain, (int, float)) and np.isfinite(gain) and gain >= .0005
        for arm in ('backbone', 'state'):
            for mode in MODES:
                scores = report.get('scores', {}).get(mode, {})
                candidate = np.asarray(scores.get('feature', {}).get('targets', [None, None]), np.float64)
                control = np.asarray(scores.get(arm, {}).get('targets', [None, None]), np.float64)
                difference = candidate - control
                checks[f'{cohort}_{arm}_{mode}_guard'] = bool(np.isfinite(difference).all() and (
                    np.all(difference >= 0) if mode == 'primary' else difference.mean() >= 0))
    return {'passed': bool(all(checks.values())), 'checks': {k: bool(v) for k, v in checks.items()}}
