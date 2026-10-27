import numpy as np
import pytest
import torch

from connectome.metric import weighted_pearson
from connectome.model import ModelConfig, SeqModel
from connectome.objectives import histogram_mean
from scripts.hist_readout_probe import choose_alpha, extract, mixture_moments, pair_score


def moments(y, p, q, mask):
    y, p, q = [np.clip(a.astype(np.float32), -2, 2).astype(np.float64) for a in (y, p, q)]
    w = np.abs(y) * mask[..., None]
    return np.stack([a.sum(1) for a in (w, w*y, w*p, w*q, w*y*y, w*p*p, w*q*q,
                                      w*y*p, w*y*q, w*p*q)], 1)


def test_histogram_mean_uses_midpoints_and_is_row_local():
    logits = torch.zeros(2, 30, 2, 64)
    torch.testing.assert_close(histogram_mean(logits), torch.zeros(2, 30, 2), atol=1e-6, rtol=0)
    logits[..., 5] = 100
    want = -2 + 5.5 * (4 / 64)
    torch.testing.assert_close(histogram_mean(logits), torch.full((2, 30, 2), want))
    changed = logits.clone()
    changed[:, 20:] = torch.randn_like(changed[:, 20:])
    torch.testing.assert_close(histogram_mean(changed)[:, :20], histogram_mean(logits)[:, :20])
    torch.testing.assert_close(histogram_mean(logits + 100), histogram_mean(logits))
    with pytest.raises(ValueError):
        histogram_mean(torch.zeros(2, 1))


@pytest.mark.parametrize("alpha", [0.0, 1.0, [0.25, 0.75]])
def test_blend_moments_match_direct_clipped_metric(alpha):
    rng = np.random.default_rng(44)
    y, p, q = [rng.normal(size=(7, 80, 2)) for _ in range(3)]
    mask = rng.random(y.shape[:2]) < 0.6
    mom = moments(y, p, q, mask)
    pred = (1 - np.asarray(alpha)) * np.clip(p.astype(np.float32), -2, 2) + np.asarray(alpha) * np.clip(q.astype(np.float32), -2, 2)
    want = [weighted_pearson(y[..., k][mask], pred[..., k][mask]) for k in range(2)]
    np.testing.assert_allclose(pair_score(mixture_moments(mom, alpha).sum(0)), want, atol=1e-7, rtol=0)


def test_A_only_selection_and_unchanged_head_tie():
    rng = np.random.default_rng(45)
    y = rng.normal(size=(6, 80, 2))
    p = 0.2 * y + rng.normal(size=y.shape)
    q = y + 0.05 * rng.normal(size=y.shape)
    mask = np.ones(y.shape[:2], bool)
    mom = moments(y, p, q, mask)
    A, B = np.array([0, 2, 4]), np.array([1, 3, 5])
    selected, _ = choose_alpha(mom[A])
    assert selected == [1.0, 1.0]
    mom[B] *= -10  # untrusted B moments cannot affect the A-only selection
    assert choose_alpha(mom[A])[0] == selected
    assert choose_alpha(moments(y, p, p, mask))[0] == [0.0, 0.0]


@pytest.mark.parametrize("alpha", [-0.1, 1.1, float('nan')])
def test_nonconvex_blend_is_rejected(alpha):
    with pytest.raises(ValueError, match="convex"):
        mixture_moments(np.zeros((3, 10, 2)), alpha)


def test_auxiliary_probe_rejects_an_already_direct_histogram_model(tmp_path):
    model = SeqModel(ModelConfig(hidden=8, d_in=8, extra={"hist_bins": 16, "hist_readout": True}))
    ckpt = tmp_path / "direct.pt"
    torch.save({"config": model.cfg.to_json(), "state_dict": model.state_dict()}, ckpt)
    with pytest.raises(ValueError, match="ordinary linear point"):
        extract(ckpt, device="cpu")
