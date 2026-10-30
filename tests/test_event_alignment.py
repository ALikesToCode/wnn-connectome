import numpy as np
import pytest

from connectome.event_alignment import (
    fit_aligned_projection,
    project_targets,
    projection_pool,
)


def test_weighted_projection_recovers_target_relevant_jump_not_energy():
    a = np.tile([-1., 1.], 20)
    jumps = np.zeros((len(a), 22))
    jumps[:, 0] = a
    labels = np.column_stack((.5 * a, -.25 * a))
    fit = fit_aligned_projection(jumps, labels, np.zeros_like(labels), np.ones(len(a), bool))
    np.testing.assert_allclose(fit['axes'][0], [.5 / 1.01, -.25 / 1.01])
    np.testing.assert_allclose(fit['axes'][1:], 0, atol=1e-14)
    assert fit['receipts'][0]['weight_sum'] == 20
    assert fit['receipts'][1]['weight_sum'] == 10


def test_unscored_rows_do_not_change_projection_or_its_normalization():
    rng = np.random.default_rng(7)
    jumps = rng.normal(size=(120, 22))
    labels = np.column_stack((jumps[:, 0], jumps[:, 1]))
    prediction = rng.normal(size=(120, 2))
    scored = np.arange(120) < 80
    a = fit_aligned_projection(jumps, labels, prediction, scored)
    jumps[80:] *= 10000
    labels[80:] = 100
    prediction[80:] *= -100
    b = fit_aligned_projection(jumps, labels, prediction, scored)
    np.testing.assert_array_equal(a['axes'], b['axes'])
    assert a['receipts'] == b['receipts']


def test_projection_pool_is_target_independent_and_chain_complete():
    chains = np.repeat(np.arange(20), [1, 2, 3, 4] * 5)
    selected = projection_pool(chains)
    assert len(np.unique(chains[selected])) == 4
    assert not np.intersect1d(chains[selected], chains[~selected]).size
    np.testing.assert_array_equal(selected, projection_pool(chains))


def test_frozen_targets_preserve_strict_missing_rows_and_signed_axes():
    jumps = np.zeros((3, 22))
    jumps[:2, 0] = [2, -1]
    jumps[:2, 1] = [3, 4]
    jumps[2] = np.nan
    actual = project_targets(jumps, np.eye(22)[0], np.eye(22)[:, :2])
    np.testing.assert_array_equal(actual[:2], [[1, 2, 2, 3], [0, -1, -1, 4]])
    assert np.isnan(actual[2, 1:]).all()


@pytest.mark.parametrize('bad', ['weight', 'zero', 'shape', 'nonfinite', 'ridge'])
def test_invalid_or_degenerate_projection_fails(bad):
    rng = np.random.default_rng(1)
    jumps = rng.normal(size=(40, 22))
    y, p, mask = rng.normal(size=(40, 2)), np.zeros((40, 2)), np.ones(40, bool)
    kwargs = {}
    if bad == 'weight':
        mask[:] = False
    elif bad == 'zero':
        jumps[:] = 0
    elif bad == 'shape':
        jumps = jumps[:, :21]
    elif bad == 'nonfinite':
        y[0, 0] = np.nan
    else:
        kwargs['ridge'] = 0
    with pytest.raises(ValueError):
        fit_aligned_projection(jumps, y, p, mask, **kwargs)
