import numpy as np

from connectome.event_target_learning import (
    fit_calibration,
    oof_event_features,
    predict_calibration,
)
from connectome.next_event_learning import fold_assignments, permute_features


def test_fixed_weighted_ridge_uses_event_innovation_and_preserves_backbone():
    sign = np.tile([-1., 1.], 20)
    state = np.zeros((40, 4))
    event = np.column_stack((np.zeros(40), sign, np.zeros(40)))
    y = np.column_stack((.5 * sign, -.25 * sign))
    fit = fit_calibration(state, event, y, np.ones(40, bool))
    prediction = predict_calibration(fit, state, event)
    np.testing.assert_array_equal(prediction['backbone'], np.zeros_like(y))
    np.testing.assert_allclose(prediction['state'], 0, atol=1e-14)
    np.testing.assert_allclose(prediction['feature'], y / 1.1, rtol=1e-12, atol=1e-14)


def test_event_feature_for_a_chain_is_invariant_to_its_future_labels():
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng(82)
    state = rng.normal(size=(72, 6))
    features = rng.normal(size=(72, 4))
    target = features[:, 0] + state[:, 0]
    sequence = np.repeat(np.arange(12), 6)
    chains = sequence // 2
    permuted, _ = permute_features(features, sequence, seed=20261032)
    first, receipts = oof_event_features(state, features, target, chains, permuted, epochs=1)
    held = fold_assignments(chains, seed=20261031) == 0
    changed = target.copy()
    changed[held] += 1000
    second, other = oof_event_features(state, features, changed, chains, permuted, epochs=1)
    np.testing.assert_array_equal(first[held], second[held])
    assert receipts[0] == other[0]
    for receipt in receipts:
        assert not set(receipt['fit_chains']) & set(receipt['held_chains'])
        for nuisance in receipt['nuisance']:
            assert not set(nuisance['fit_chains']) & set(nuisance['held_chains'])
            assert set(nuisance['fit_chains']) | set(nuisance['held_chains']) == set(receipt['fit_chains'])


def test_calibration_ignores_unscored_labels_and_placebo_is_not_a_candidate_input():
    rng = np.random.default_rng(43)
    state, event = rng.normal(size=(100, 8)), rng.normal(size=(100, 3))
    y = rng.normal(size=(100, 2))
    scored = np.arange(100) < 60
    first = fit_calibration(state, event, y, scored)
    y[60:] = 1000
    second = fit_calibration(state, event, y, scored)
    for arm in ('state', 'feature', 'placebo'):
        for k in range(2):
            np.testing.assert_array_equal(first[arm][k]['beta'], second[arm][k]['beta'])
    p = predict_calibration(first, state, event)
    event[:, 2] *= 100
    np.testing.assert_array_equal(p['feature'], predict_calibration(first, state, event)['feature'])
    np.testing.assert_allclose(p['feature'][:20], predict_calibration(first, state[:20], event[:20])['feature'], atol=1e-12)
