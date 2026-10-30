import numpy as np
import pytest
import torch

from connectome.next_event_learning import (
    ARMS,
    fit_one,
    fit_probe,
    fold_assignments,
    joint_loss,
    permute_features,
    predict_one,
    predict_probe,
)


@pytest.fixture(autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def sample():
    rng = np.random.default_rng(61)
    state = rng.normal(size=(96, 4)).astype(np.float32)
    features = rng.normal(size=(96, 3)).astype(np.float32)
    targets = np.column_stack((features[:, 0] > 0, 2 * features[:, 0] - state[:, 0]))
    sequence = np.repeat(np.arange(12), 8)
    chains = sequence // 2
    return state, features, targets, chains, sequence


def test_whole_chain_folds_are_stable_and_complete():
    _, _, _, chains, _ = sample()
    fold = fold_assignments(chains)
    assert set(fold) == {0, 1, 2}
    np.testing.assert_array_equal(fold, fold_assignments(chains))
    for chain in np.unique(chains):
        assert len(np.unique(fold[chains == chain])) == 1
    with pytest.raises(ValueError, match="enough whole chains"):
        fold_assignments(np.zeros(20, dtype=int))


def test_placebo_is_joint_derangement_and_complete_sequence_batch_invariant():
    sequence = np.repeat([3, 9, 12], [5, 7, 1])
    f = np.column_stack((np.arange(len(sequence)), 2 * np.arange(len(sequence))))
    actual, receipt = permute_features(f, sequence)
    assert receipt['singleton_rows'] == receipt['unchanged_indices'] == 1
    assert np.all(actual[:-1, 0] != f[:-1, 0])
    np.testing.assert_array_equal(actual[:, 1], 2 * actual[:, 0])
    for sid in np.unique(sequence):
        selected = sequence == sid
        one, one_receipt = permute_features(f[selected], sequence[selected])
        assert one_receipt['sequence_digests'][str(sid)] == receipt['sequence_digests'][str(sid)]
        np.testing.assert_array_equal(actual[selected], one)
        np.testing.assert_array_equal(np.sort(one[:, 0]), f[selected, 0])
    changed, _ = permute_features(f, sequence, seed=1)
    assert not np.array_equal(actual, changed)


def test_evaluation_placebo_uses_independent_seed(monkeypatch):
    import connectome.next_event_learning as learning

    seeds, original = [], learning.permute_features

    def record(features, sequence, *, seed):
        seeds.append(seed)
        return original(features, sequence, seed=seed)

    state, features, targets, chains, sequence = sample()
    monkeypatch.setattr(learning, 'permute_features', record)
    fitted = fit_probe(state, features, targets, chains, sequence, epochs=1, batch_size=96)
    predict_probe(fitted, state, features, sequence + 100)
    assert seeds == [fitted['seed'], fitted['seed'] + 1]


def test_fit_only_normalization_and_deterministic_fit():
    state, _, targets, _, _ = sample()
    a = fit_one(state, targets, epochs=3, batch_size=32)
    b = fit_one(state, targets, epochs=3, batch_size=32)
    np.testing.assert_allclose(a.mean, state.mean(0, dtype=np.float64))
    np.testing.assert_allclose(a.scale, state.std(0, dtype=np.float64))
    assert a.size_mean == pytest.approx(targets[:, 1].mean(dtype=np.float64))
    assert a.size_scale == pytest.approx(targets[:, 1].std(dtype=np.float64))
    prediction = predict_one(a, state)
    np.testing.assert_array_equal(prediction, predict_one(b, state))
    before = a.mean.copy()
    assert np.isfinite(predict_one(a, state * 1e9)).all()
    np.testing.assert_array_equal(a.mean, before)


def test_joint_loss_equals_two_predeclared_terms():
    prediction = torch.tensor([[0.0, 2.0], [0.0, 1.0]])
    targets = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    assert float(joint_loss(prediction, targets)) == pytest.approx(np.log(2) + 2.5)


def test_learner_recovers_predictable_event_direction_and_size():
    rng = np.random.default_rng(52)
    features = rng.normal(size=(512, 4)).astype(np.float32)
    targets = np.column_stack((features[:, 0] > 0, features[:, 0] * 3))
    fitted = fit_one(features[:384], targets[:384], epochs=80, batch_size=128)
    prediction = predict_one(fitted, features[384:])
    truth = targets[384:]
    log_loss = np.mean(np.logaddexp(0, prediction[:, 0]) - truth[:, 0] * prediction[:, 0])
    size = (truth[:, 1] - fitted.size_mean) / fitted.size_scale
    assert log_loss < .3
    assert np.mean((size - prediction[:, 1]) ** 2) < .1


def test_inner_statistics_exclude_held_chains(monkeypatch):
    import connectome.next_event_learning as learning

    state, features, targets, chains, sequence = sample()
    calls, original = [], learning.fit_one

    def record(x, truth, **kwargs):
        result = original(x, truth, **kwargs)
        calls.append((x.copy(), truth.copy(), result))
        return result

    monkeypatch.setattr(learning, 'fit_one', record)
    fold_targets = {k: targets * np.array([1, k + 1]) for k in range(3)}
    fit_probe(state, features, targets, chains, sequence, epochs=1,
              batch_size=64, fold_targets=fold_targets)
    folds = fold_assignments(chains)
    for k in range(3):
        x, truth, fitted = calls[k]
        np.testing.assert_array_equal(x, state[folds != k])
        np.testing.assert_array_equal(truth, fold_targets[k][folds != k])
        np.testing.assert_allclose(fitted.mean, state[folds != k].mean(0, dtype=np.float64))
        assert fitted.size_scale == pytest.approx(truth[:, 1].std())


def test_complete_probe_inner_axes_and_equal_selection_budget():
    state, features, targets, chains, sequence = sample()
    fold_targets = {k: targets * np.array([1, k + 1]) for k in range(3)}
    fit = fit_probe(state, features, targets, chains, sequence, epochs=1,
                    batch_size=64, fold_targets=fold_targets)
    assert set(fit['models']) == set(ARMS)
    assert fit['axis_mode'] == 'inner_fit_only'
    assert all(value['trials'] == 2 and value['inner_folds'] == 3 for value in fit['selection'].values())
    assert fit['size_mean'] == pytest.approx(targets[:, 1].mean(dtype=np.float64))
    assert fit['size_scale'] == pytest.approx(targets[:, 1].std(dtype=np.float64))
    prediction = predict_probe(fit, state, features, sequence + 100)
    for arm in ARMS:
        assert prediction[arm].shape == (96, 2)
        assert np.isfinite(prediction[arm]).all()
        assert fit['models'][arm].training_rows == 96


@pytest.mark.parametrize('corrupt', ['binary', 'nonfinite', 'width', 'negative_chain', 'sequence_chain'])
def test_malformed_probe_inputs_fail(corrupt):
    state, features, targets, chains, sequence = sample()
    if corrupt == 'binary':
        targets[0, 0] = .5
    elif corrupt == 'nonfinite':
        features[0, 0] = np.nan
    elif corrupt == 'width':
        targets = targets[:, :1]
    elif corrupt == 'negative_chain':
        chains[0] = -1
    else:
        chains[0] = 99
    with pytest.raises(ValueError):
        fit_probe(state, features, targets, chains, sequence, epochs=1)


def test_missing_inner_target_axis_rejected():
    state, features, targets, chains, sequence = sample()
    with pytest.raises(ValueError, match='all three'):
        fit_probe(state, features, targets, chains, sequence, epochs=1, fold_targets={0: targets})
