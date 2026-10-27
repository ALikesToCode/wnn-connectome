import numpy as np
import pytest

from connectome.metric import weighted_pearson
from scripts.student_anatomy import blend, greedy, level_shift, score


def synthetic(n=9, t=60, k=3, seed=91):
    rng = np.random.default_rng(seed)
    y = np.clip(rng.normal(size=(n, t, 2)) + rng.normal(size=(n, 1, 2)), -2, 2)
    p = np.clip(0.5 * y[None] + rng.normal(size=(k, n, t, 2)), -2, 2)
    mask = rng.random((n, t)) < 0.7
    w = np.abs(y) * mask[..., None]
    mom = {"base": np.stack([w.sum(1), (w * y).sum(1), (w * y * y).sum(1)], 1),
           "lin": (w * p).sum(2).transpose(1, 0, 2), "cross": (w * p * y).sum(2).transpose(1, 0, 2),
           "pair": np.einsum("kntd,lntd->nkld", w * p, p)}
    return y, p, mask, mom


def direct(y, pred, mask):
    return np.array([weighted_pearson(y[..., d][mask], pred[..., d][mask]) for d in range(2)])


def unclipped(y, pred, mask):
    """Oracle per-sequence shifts are diagnostics and are deliberately not re-clipped."""
    out = []
    for d in range(2):
        yy, pp = y[..., d][mask], pred[..., d][mask]
        w = np.abs(yy) / np.abs(yy).sum()
        yc, pc = yy - (w * yy).sum(), pp - (w * pp).sum()
        out.append((w * yc * pc).sum() / np.sqrt((w * yc * yc).sum() * (w * pc * pc).sum()))
    return np.array(out)


@pytest.mark.parametrize("wts", [[1, 0, 0], [0, 0, 1], [0.2, 0.3, 0.5]])
def test_convex_blend_moments_match_direct_metric(wts):
    y, p, mask, mom = synthetic()
    pred = np.einsum("k,kntd->ntd", np.asarray(wts, float), p)
    np.testing.assert_allclose(score(blend(mom, wts)), direct(y, pred, mask), atol=2e-6)


@pytest.mark.parametrize("mode", ["true_level", "level_only", "within_only"])
def test_oracle_sequence_transforms_match_direct_metric(mode):
    y, p, mask, mom = synthetic()
    pred = p[1]
    w = np.abs(y) * mask[..., None]
    ybar = (w * y).sum(1, keepdims=True) / w.sum(1, keepdims=True)
    pbar = (w * pred).sum(1, keepdims=True) / w.sum(1, keepdims=True)
    new = {"true_level": pred - pbar + ybar, "level_only": np.broadcast_to(pbar, pred.shape),
           "within_only": pred - pbar}[mode]
    np.testing.assert_allclose(score(level_shift(blend(mom, [0, 1, 0]), mode)), unclipped(y, new, mask), atol=1e-9)


def test_greedy_uses_only_selected_sequences_and_returns_convex_weights():
    y, p, mask, mom = synthetic(n=12)
    A = np.arange(6)
    w = greedy(mom, A)
    assert np.isclose(w.sum(), 1) and (w >= 0).all()
    poisoned = {k: v.copy() for k, v in mom.items()}
    for v in poisoned.values():
        v[6:] = -v[6:] * 7
    np.testing.assert_array_equal(greedy(poisoned, A), w)
