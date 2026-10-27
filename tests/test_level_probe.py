import numpy as np

from scripts.level_probe import replace_level, ridge_fit
from scripts.student_anatomy import level_shift, score


def test_replace_level_with_realized_level_matches_oracle_shift():
    rng = np.random.default_rng(3)
    W = rng.uniform(1, 5, (20, 2))
    WY, WP = rng.normal(size=(20, 2)) * W, rng.normal(size=(20, 2)) * W
    six = np.stack([W, WY, WP, W * 2 + WY ** 2 / W, W * 3 + WP ** 2 / W, rng.normal(size=(20, 2))], 1)
    np.testing.assert_allclose(replace_level(six, WY / W), level_shift(six, "true_level"))
    np.testing.assert_allclose(score(replace_level(six, WP / W)), score(six))


def test_weighted_ridge_recovers_linear_relation():
    rng = np.random.default_rng(4)
    F = rng.normal(size=(500, 3))
    y = 0.5 + F @ np.array([1.0, -2.0, 0.0])
    w = rng.uniform(0.1, 2, 500)
    np.testing.assert_allclose(ridge_fit(F, y, w, 1e-9)(F), y, atol=1e-6)
