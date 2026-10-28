import numpy as np

from connectome.data import WARMUP
from scripts.memorization_probe import level_within


def test_level_within_separates_levels_from_within_sequence_moves():
    rng = np.random.default_rng(0)
    n, t = 12, WARMUP + 400
    level = rng.normal(0, 0.5, (n, 1, 2))
    y = (level + rng.normal(0, 0.5, (n, t, 2))).astype(np.float32)
    p3 = np.ones((n, t), np.float32)
    assert level_within(y, y, p3) == [1.0, 1.0]
    lev, within = level_within(np.broadcast_to(level, y.shape).astype(np.float32), y, p3)
    assert lev > 0.9
    assert np.isnan(within) or abs(within) < 1e-6
