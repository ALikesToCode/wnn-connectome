import numpy as np

from scripts.residual_probe import BETAS, best_beta, combine, gate


def test_combine_clips_after_adding_the_scaled_residual():
    c = np.array([1.5, -1.0, 0.2], np.float32)
    r = np.array([1.0, -2.0, 0.4], np.float32)
    np.testing.assert_allclose(combine(c, r, 1.0), [2.0, -2.0, 0.6])
    np.testing.assert_allclose(combine(c, r, 0.5), [2.0, -2.0, 0.4])
    np.testing.assert_allclose(combine(c, r, 0.0), c)


def test_beta_grid_and_tie_break():
    assert BETAS[0] == 0.0 and BETAS[-1] == 1.5 and len(BETAS) == 13
    assert best_beta({0.0: 0.68, 0.5: 0.681, 1.0: 0.681}) == 0.5


def test_gate_needs_b_gain_interval_and_holdout():
    assert gate(0.0012, [0.0001, 0.002], 0.0006)
    assert not gate(0.0009, [0.0001, 0.002], 0.0006)
    assert not gate(0.0012, [-0.0001, 0.002], 0.0006)
    assert not gate(0.0012, [0.0001, 0.002], 0.0004)
