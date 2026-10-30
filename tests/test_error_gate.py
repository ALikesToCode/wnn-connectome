import numpy as np
import pytest

from connectome.error_gate import (
    FEATURE_NAMES,
    affine_error,
    apply_gate,
    causal_features,
    fit_gate,
)


@pytest.mark.parametrize("cut", [1, 63, 64, 99, 127, 255])
def test_features_are_prefix_invariant(cut):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(300, 112)).astype(np.float32)
    x[20:90, :22] = x[19, :22]
    p0, p1 = rng.normal(size=(2, 300, 2)).astype(np.float32)
    whole = causal_features(x, p0, p1)
    assert whole.shape == (300, len(FEATURE_NAMES))
    np.testing.assert_array_equal(whole[:cut], causal_features(x[:cut], p0[:cut], p1[:cut]))


def test_age_window_and_reset():
    x = np.zeros((130, 112), np.float32)
    x[5:, 0] = 22.
    p = np.zeros((130, 2), np.float32)
    f = causal_features(x, p, p)
    col = dict(zip(FEATURE_NAMES, f.T))
    np.testing.assert_allclose(col['i0_log_age'][:7], np.log1p([1, 2, 3, 4, 5, 0, 1]))
    assert col['i0_event'].sum() == 1
    assert col['i0_rate64'][68] == 1 / 64
    assert col['i0_rate64'][69] == 0
    assert col['i0_change64'][68] == 1 / 64
    reset = causal_features(x[100:], p[100:], p[100:])
    assert reset[0, FEATURE_NAMES.index('i0_event')] == 0
    assert reset[0, FEATURE_NAMES.index('i0_log_age')] == pytest.approx(np.log(2))


def test_gate_learns_known_regime_on_unseen_examples():
    rng = np.random.default_rng(3)
    f = np.zeros((2000, len(FEATURE_NAMES)), np.float32)
    f[:, 0] = rng.integers(0, 2, len(f))
    p0 = rng.uniform(-.5, .5, (len(f), 2)).astype(np.float32)
    p1 = p0 + .5
    y = p0 + f[:, :1] * .5
    fit = fit_gate(f[:1000], y[:1000], p0[:1000], p1[:1000], np.ones(1000))
    pred, gates = apply_gate(fit, f[1000:], p0[1000:], p1[1000:])
    assert np.mean((pred - y[1000:])**2) < .001
    assert ((gates >= 0) & (gates <= 1)).all()
    np.testing.assert_array_equal(pred, apply_gate(fit, f[1000:], p0[1000:], p1[1000:], chunk=13)[0])
    assert np.mean((pred - y[1000:])**2) < np.mean((p0[1000:] - y[1000:])**2) / 100


def test_identical_experts_retain_base():
    f = np.zeros((100, len(FEATURE_NAMES)), np.float32)
    p = np.linspace(-1, 1, 200).reshape(-1, 2)
    fit = fit_gate(f, p, p, p, np.ones(100))
    actual, gates = apply_gate(fit, f, p, p)
    np.testing.assert_array_equal(actual, p)
    assert not gates.any() and not fit['blend'].any()


def test_affine_fraction_is_exact_but_not_noise_estimate():
    rng = np.random.default_rng(9)
    y, p = rng.uniform(-2, 2, (2, 1000))
    result, _, _ = affine_error(y, p, np.ones(len(y)))
    assert result['identity_error'] < 1e-14
    perfect, _, _ = affine_error(y, .5 * y + .1, np.ones(len(y)))
    assert perfect['correlation'] == pytest.approx(1)
    assert perfect['affine_residual_fraction'] < 1e-28


def test_invalid_inputs_rejected():
    f = np.zeros((20, len(FEATURE_NAMES)), np.float32)
    p = np.ones((20, 2), np.float32)
    with pytest.raises(ValueError, match='positive fitting weight'):
        fit_gate(f, p, p, p, np.zeros(20))
    with pytest.raises(ValueError, match='finite compatible'):
        fit_gate(f, p, p, p, -np.ones(20))
    with pytest.raises(ValueError, match='finite matching'):
        causal_features(np.zeros((20, 111)), p, p)
    f[0, 0] = np.nan
    with pytest.raises(ValueError, match='finite compatible'):
        apply_gate({}, f, p, p)


def test_grouped_moments_match_direct_metric():
    from connectome.input_prediction_metrics import scores_from_moments
    from connectome.metric import weighted_pearson
    from scripts.score_gap_audit import moments

    rng = np.random.default_rng(4)
    y, p = rng.normal(size=(2, 600, 2)) * 2
    grouped = moments(y, p, np.ones(600), np.repeat(np.arange(3), 200), 3)
    np.testing.assert_allclose(scores_from_moments(grouped.sum(0)),
                               [weighted_pearson(y[:, k], p[:, k]) for k in range(2)], atol=1e-12)


def test_gate_requires_every_comparison_and_holdout():
    from scripts.score_gap_audit import gate_decision

    v = {'scores': {'base': [.68, .68], 'constant': [.6805, .6805], 'gate': [.682, .682]},
         'class_scores': {'base': [[.4, .4]] * 4, 'gate': [[.401, .401]] * 4}}
    h = {'scores': {'base': [.67, .67], 'constant': [.67, .67], 'gate': [.671, .671]}}
    ci = {'base': [.0001, .003], 'constant': [.0001, .003]}
    assert gate_decision(v, h, ci)['passed']
    h['scores']['gate'] = [.669, .669]
    assert not gate_decision(v, h, ci)['passed']
    h['scores']['gate'] = [.671, .671]
    ci['constant'][0] = -.0001
    assert not gate_decision(v, h, ci)['passed']
