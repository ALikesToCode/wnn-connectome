import copy

import numpy as np
import pytest

from connectome.event_target_statistics import decision, moments, summarize
from connectome.input_prediction_metrics import scores_from_moments
from connectome.metric import weighted_pearson


def test_target_moments_match_organizer_clipping_and_soft_weight_reference():
    rng = np.random.default_rng(16)
    y, p = rng.normal(size=(80, 2)) * 2, rng.normal(size=(80, 2)) * 3
    mask = np.arange(80) % 3 == 0
    actual = scores_from_moments(moments(y, p, mask.astype(float)))
    np.testing.assert_allclose(actual, [weighted_pearson(y[mask, k], p[mask, k]) for k in range(2)], atol=1e-14)
    soft = np.linspace(0, 1, 80)
    expected = []
    for k in range(2):
        a = np.clip(y[:, k].astype(np.float32), -2, 2).astype(float)
        b = np.clip(p[:, k].astype(np.float32), -2, 2).astype(float)
        w = abs(a) * soft
        a -= np.average(a, weights=w)
        b -= np.average(b, weights=w)
        expected.append(np.sum(w * a * b) / np.sqrt(np.sum(w * a*a) * np.sum(w * b*b)))
    np.testing.assert_allclose(scores_from_moments(moments(y, p, soft)), expected, atol=1e-14)


def population():
    rng = np.random.default_rng(103)
    chains, raw = [], []
    for i in range(6):
        y = rng.normal(size=(30 + 15 * i, 2))
        control = y + rng.normal(size=y.shape) * (1 + i / 4)
        candidate = y + rng.normal(size=y.shape) * .05
        weight = rng.uniform(.2, 1, len(y))
        weights = [weight, np.ones(len(y)), weight * (np.arange(len(y)) % 2 == 0)]
        predictions = [control, control, candidate, control]
        chains.append(np.stack([[moments(y, p, w) for p in predictions] for w in weights]))
        raw.append((y, control, candidate, weight))
    return np.stack(chains), raw


def test_paired_intervals_pool_global_moments_not_chain_correlations():
    values, _ = population()
    report = summarize(values, repeats=100, seed=8)
    draw = np.random.default_rng(8).integers(0, 6, (100, 6))
    independent = []
    for ids in draw:
        pooled = values[ids, 0].sum(0)
        scores = np.array([[weighted_from_six(pooled[a, :, k]) for k in range(2)] for a in range(4)])
        independent.append((scores[2] - scores[1]).mean())
    np.testing.assert_allclose(report['comparisons']['state']['interval'],
                               np.quantile(independent, [.025, .975]), atol=1e-14)
    assert decision({'B': report, 'holdout': report})['passed']
    assert report['scores']['primary']['feature']['mean'] > .99


def weighted_from_six(s):
    w, sy, sp, syy, spp, syp = s
    return (syp - sy * sp / w) / np.sqrt((syy - sy**2 / w) * (spp - sp**2 / w))


@pytest.mark.parametrize('bad', ['missing', 'small', 'interval', 'target', 'all', 'quiet', 'degenerate'])
def test_actual_target_advancement_requires_every_frozen_guard(bad):
    values, _ = population()
    good = summarize(values, repeats=30)
    changed = copy.deepcopy(good)
    if bad == 'missing':
        assert not decision({'B': good})['passed']
        return
    if bad == 'small':
        changed['comparisons']['state']['gain'] = .0004
    elif bad == 'interval':
        changed['comparisons']['placebo']['interval'][0] = -.1
    elif bad == 'degenerate':
        changed['bootstrap']['valid'] = False
    else:
        mode = {'target': 'primary', 'all': 'all', 'quiet': 'quiet_class3'}[bad]
        changed['scores'][mode]['feature']['targets'] = [-1, -1]
    assert not decision({'B': changed, 'holdout': good})['passed']


def test_undefined_metric_cannot_pass_and_report_is_json_safe():
    import json
    values = np.zeros((3, 3, 4, 6, 2))
    report = summarize(values, repeats=20)
    assert not decision({'B': report, 'holdout': report})['passed']
    json.dumps(report, allow_nan=False)
