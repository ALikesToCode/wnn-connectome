import numpy as np
import pytest

from scripts.pair_eval import blend, weighted_corr


def test_blend_normalizes_weights_and_clips_members_first():
    a = np.array([[[3.0, -1.0]]], np.float32)
    b = np.array([[[1.0, 1.0]]], np.float32)
    np.testing.assert_allclose(blend([a, b], [1, 1]), [[[1.5, 0.0]]])
    np.testing.assert_allclose(blend([a, b], [3, 1]), [[[1.75, -0.5]]])
    with pytest.raises(ValueError):
        blend([a, b], [1])
    with pytest.raises(ValueError):
        blend([a, b], [1, -1])


def test_weighted_corr_ignores_unscored_and_zero_label_rows():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(2, 50, 2)).astype(np.float32)
    a = rng.normal(size=(2, 50, 2)).astype(np.float32)
    m = np.ones((2, 50), bool)
    assert weighted_corr(a, a, y, m) == pytest.approx([1.0, 1.0])
    assert weighted_corr(a, -a, y, m) == pytest.approx([-1.0, -1.0])
    b = a.copy()
    b[:, 25:] = rng.normal(size=(2, 25, 2))
    m[:, 25:] = False
    assert weighted_corr(a, b, y, m) == pytest.approx([1.0, 1.0])
    y2 = y.copy()
    y2[:, 25:] = 0
    assert weighted_corr(a, b, y2, np.ones((2, 50), bool)) == pytest.approx([1.0, 1.0])
