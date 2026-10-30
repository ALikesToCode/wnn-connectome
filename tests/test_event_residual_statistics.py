import numpy as np
import pytest

from connectome.event_residual_learning import ARMS
from connectome.event_residual_statistics import (
    QUANTILES,
    decision,
    loss_sums,
    summarize,
)


def test_outer_losses_use_one_fit_scale_and_ignore_censored_labels():
    target = np.array([[1, 12, 15, 30], [0, 8, 5, 10], [0, np.nan, np.nan, np.nan]])
    prediction = {arm: np.array([[0, 10, 10, 20], [0, 10, 10, 20], [0, 0, 0, 0]]) for arm in ARMS}
    masks = {'all': np.array([True, True, False])}
    count, sums = loss_sums(target, prediction, masks, [1, 2, 5, 10])
    np.testing.assert_array_equal(count, [2])
    for arm in range(4):
        assert sums[0, arm, 0] == pytest.approx(2 * np.log(2))
        np.testing.assert_array_equal(sums[0, arm, 1:], [2, 2, 2])


def nonconstant_bounds(counts):
    bounds = np.zeros((*counts.shape, 4, 2))
    bounds[..., 1] = 1
    bounds[counts == 0] = 0
    return bounds


def test_constant_primary_targets_cannot_promote_variable_chain_effects():
    counts, sums = chain_example()
    bounds = np.zeros((*counts.shape, 4, 2))
    report = summarize(counts, sums, ('all', 'quiet_class3'), bounds=bounds, repeats=50)
    assert not decision({'B': report, 'holdout': report})['passed']


def test_degenerate_bootstrap_cannot_promote_identical_chain_effects():
    counts = np.ones((3, 2), np.int64)
    sums = np.full((3, 2, 4, 4), 2.)
    sums[:, :, 2] = 1
    report = summarize(counts, sums, ('all', 'quiet_class3'), bounds=nonconstant_bounds(counts), repeats=50)
    assert not decision({'B': report, 'holdout': report})['passed']


def chain_example():
    n = np.array([1, 2, 4, 8])
    counts = np.column_stack((n, n))
    sums = np.zeros((4, 2, 4, 4))
    gain = np.array([.1, .2, .8, .6])
    for i in range(4):
        sums[i, :, 2] = n[i]
        sums[i, :, 0] = n[i] * (1 + gain[i])
        sums[i, :, 1] = n[i] * (2 + gain[i])
        sums[i, :, 3] = n[i] * (3 + gain[i])
    return counts, sums


def test_chain_bootstrap_matches_independently_expanded_row_population():
    counts, sums = chain_example()
    report = summarize(counts, sums, ('all', 'quiet_class3'), bounds=nonconstant_bounds(counts), seed=9, repeats=300)
    assert report['primary']['base_minus_feature']['gain'][0] == pytest.approx(8.5 / 15)
    rng = np.random.default_rng(9)
    samples = []
    for _ in range(300):
        drawn = rng.integers(0, 4, 4)
        rows = np.concatenate([np.full(counts[i, 0], [.1, .2, .8, .6][i]) for i in drawn])
        samples.append(rows.mean())
    np.testing.assert_allclose(report['primary']['base_minus_feature']['interval'][0],
                               np.quantile(samples, QUANTILES), atol=1e-15)
    assert decision({'B': report, 'holdout': report})['passed']


@pytest.mark.parametrize('failure', ['missing', 'state', 'placebo', 'base', 'overall', 'degenerate'])
def test_promotion_requires_every_control_and_both_cohorts(failure):
    import copy
    counts, sums = chain_example()
    report = summarize(counts, sums, ('all', 'quiet_class3'), bounds=nonconstant_bounds(counts), repeats=50)
    bad = copy.deepcopy(report)
    if failure == 'missing':
        assert not decision({'B': report})['passed']
        return
    if failure in ('state', 'placebo', 'base'):
        bad['primary'][f'{failure}_minus_feature']['interval'] = [[-.1, 1]] * 4
    elif failure == 'overall':
        bad['strata']['all']['losses']['feature_correction'] = [100] * 4
    else:
        bad['bootstrap']['valid'] = False
    assert not decision({'B': report, 'holdout': bad})['passed']


def test_empty_primary_and_single_chain_fail_closed_without_nan_reports():
    import json
    for n in (0, 1):
        counts = np.array([[1, n]])
        sums = np.broadcast_to(counts[:, :, None, None], (1, 2, 4, 4)).copy()
        report = summarize(counts, sums, ('all', 'quiet_class3'), bounds=nonconstant_bounds(counts), repeats=20)
        assert not report['bootstrap']['valid']
        assert not decision({'B': report, 'holdout': report})['passed']
        json.dumps(report, allow_nan=False)


@pytest.mark.parametrize('bad', ['scales', 'mask', 'prediction', 'binary'])
def test_invalid_outer_losses_fail(bad):
    target = np.zeros((3, 4))
    pred = {arm: target.copy() for arm in ARMS}
    scales, masks = np.ones(4), {'all': np.ones(3, bool)}
    if bad == 'scales':
        scales[1] = 0
    elif bad == 'mask':
        masks['all'] = np.ones(3)
    elif bad == 'prediction':
        pred['base'][0, 2] = np.nan
    else:
        target[0, 0] = .3
    with pytest.raises(ValueError):
        loss_sums(target, pred, masks, scales)
