import numpy as np
import pytest
import torch

from connectome.event_residual_heads import (
    fit_base,
    fit_correction,
    predict_corrected,
    predict_head,
    scalar_losses,
)


def test_zero_shrinkage_preserves_frozen_base_exactly():
    torch.set_num_threads(1)
    rng = np.random.default_rng(12)
    state = rng.normal(size=(48, 3)).astype(np.float32)
    features = rng.normal(size=(48, 2)).astype(np.float32)
    target = 7 + 2 * state[:, 0] + features[:, 0]
    base = fit_base(state, target, epochs=2, batch_size=24)
    before = predict_head(base, state)
    design = np.column_stack((state, features))
    correction = fit_correction(design, target, before, base, epochs=2, batch_size=24)
    np.testing.assert_array_equal(predict_corrected(base, correction, state, design, 0), before)
    np.testing.assert_array_equal(predict_head(base, state), before)


@pytest.mark.parametrize('binary', [False, True])
def test_correction_offsets_use_reference_units_and_logits(binary):
    x = np.arange(30, dtype=np.float32).reshape(10, 3) / 10
    y = (x[:, 0] > 1).astype(float) if binary else 50 + 10 * x[:, 0]
    base = fit_base(x, y, binary=binary, epochs=1)
    offset = np.linspace(-3, 3, len(y)) if binary else y + 10
    correction = fit_correction(x, y, offset, base, epochs=1)
    expected = (np.mean(np.logaddexp(0, np.where(y == 1, -offset, offset))) if binary
                else 100 / base.target_scale**2)
    assert correction.initial_loss == pytest.approx(expected, rel=1e-6)
    assert correction.target_mean == base.target_mean
    assert correction.target_scale == base.target_scale


def test_scalar_losses_stay_separate_and_stable():
    np.testing.assert_array_equal(scalar_losses([1000, -1000], [1, 0], binary=True), [0, 0])
    np.testing.assert_allclose(scalar_losses([0, 0], [0, 1], binary=True), np.log(2))
    np.testing.assert_array_equal(scalar_losses([12, 16], [10, 10], binary=False, scale=2), [1, 9])


@pytest.mark.parametrize('binary', [False, True])
def test_scalar_readout_recovers_signal_on_unseen_rows(binary):
    rng = np.random.default_rng(72)
    x = rng.normal(size=(512, 3)).astype(np.float32)
    y = (x[:, 0] > 0).astype(float) if binary else 40 + 3 * x[:, 0]
    fitted = fit_base(x[:384], y[:384], binary=binary, epochs=70, batch_size=128)
    predicted = predict_head(fitted, x[384:])
    assert scalar_losses(predicted, y[384:], binary=binary, scale=fitted.target_scale).mean() < .3
    np.testing.assert_allclose(fitted.mean, x[:384].mean(0, dtype=np.float64))
    np.testing.assert_allclose(predicted, predict_head(fitted, x[384:], batch_size=17), rtol=0, atol=1e-6)


@pytest.mark.parametrize('bad', ['binary', 'nonfinite', 'rows', 'budget'])
def test_invalid_scalar_fit_fails_closed(bad):
    x, y = np.ones((12, 3)), np.zeros(12)
    kwargs = {'epochs': 1}
    if bad == 'binary':
        y[0] = .5
        kwargs['binary'] = True
    elif bad == 'nonfinite':
        x[0, 0] = np.inf
    elif bad == 'rows':
        y = y[:-1]
    else:
        kwargs['epochs'] = 0
    with pytest.raises(ValueError):
        fit_base(x, y, **kwargs)
