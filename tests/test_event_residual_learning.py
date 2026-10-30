import numpy as np
import torch

from connectome.event_residual_heads import scalar_losses
from connectome.event_residual_learning import ARMS, fit_bundle, predict_bundle
from connectome.next_event_learning import fold_assignments, permute_features


def sample():
    rng = np.random.default_rng(11)
    state = rng.normal(size=(72, 3)).astype(np.float32)
    features = rng.normal(size=(72, 2)).astype(np.float32)
    y = np.column_stack((features[:, 0] > 0, 20 + features[:, 0],
                         -3 * features[:, 1], state[:, 0] + features[:, 0]))
    sequence = np.repeat(np.arange(12), 6)
    return state, features, y, sequence // 2, sequence


def test_complete_nested_fit_preserves_chain_roles_and_zero_option():
    torch.set_num_threads(1)
    state, features, y, chains, sequence = sample()
    fit_placebo, _ = permute_features(features, sequence, seed=20261031)
    eval_placebo, _ = permute_features(features, sequence, seed=20261032)
    bundle = fit_bundle(state, features, y, chains, sequence, epochs=1, batch_size=72,
                        permuted_fit=fit_placebo, permuted_eval=eval_placebo)
    assert set(bundle['selection']) == set(ARMS[1:])
    for inner in bundle['inner_receipts']:
        assert not set(inner['held_chains']) & set(inner['fit_chains'])
        for nuisance in inner['nuisance']:
            assert not set(nuisance['fit_chains']) & set(nuisance['held_chains'])
            assert set(nuisance['fit_chains']) | set(nuisance['held_chains']) == set(inner['fit_chains'])
    predicted = predict_bundle(bundle, state, features, sequence + 100)
    assert set(predicted) == set(ARMS)
    for arm in ARMS[1:]:
        assert all(alpha in (0, .25, .5, 1) for alpha in bundle['selection'][arm]['alpha'])
        bundle['selection'][arm]['alpha'] = [0.] * 4
    zero = predict_bundle(bundle, state, features, sequence + 100)
    for arm in ARMS:
        assert zero[arm].shape == (72, 4)
        np.testing.assert_array_equal(zero[arm], zero['base'])
    for k in range(4):
        counts = [bundle['stage']['receipt']['corrections'][arm][k]['parameters'] for arm in ARMS[1:]]
        assert len(set(counts)) == 1


def test_selection_held_labels_cannot_change_that_folds_fitted_models():
    state, features, y, chains, sequence = sample()
    first = fit_bundle(state, features, y, chains, sequence, epochs=1, batch_size=72)
    held = fold_assignments(chains, seed=20261031) == 0
    changed = y.copy()
    changed[held, 0] = 1 - changed[held, 0]
    changed[held, 1:] += 1000
    second = fit_bundle(state, features, changed, chains, sequence, epochs=1, batch_size=72)
    assert first['inner_receipts'][0] == second['inner_receipts'][0]
    assert first['stage']['receipt'] != second['stage']['receipt']


def test_feature_correction_recovers_synthetic_information_absent_from_state():
    torch.set_num_threads(1)
    rng = np.random.default_rng(55)
    n = 384
    state = np.zeros((n, 2), np.float32)
    features = rng.choice([-1., 1.], size=(n, 2)).astype(np.float32)
    target = np.column_stack((features[:, 0] > 0, 50 + 3 * features[:, 0],
                              -5 * features[:, 1], features.sum(1)))
    sequence = np.repeat(np.arange(24), 16)
    bundle = fit_bundle(state, features, target, sequence // 2, sequence, epochs=30, batch_size=96)
    test_f = rng.choice([-1., 1.], size=(128, 2)).astype(np.float32)
    test_y = np.column_stack((test_f[:, 0] > 0, 50 + 3 * test_f[:, 0],
                              -5 * test_f[:, 1], test_f.sum(1)))
    predicted = predict_bundle(bundle, np.zeros((128, 2)), test_f, np.repeat([100, 101], 64))
    for k in range(4):
        candidate = scalar_losses(predicted['feature_correction'][:, k], test_y[:, k], binary=k == 0,
                                   scale=bundle['target_scale'][k]).mean()
        control = scalar_losses(predicted['state_correction'][:, k], test_y[:, k], binary=k == 0,
                                 scale=bundle['target_scale'][k]).mean()
        assert candidate < .6 * control
