"""Distributional supervision is training-only; magnitude weighting is independently controlled."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from connectome.engine import PredictionModel
from connectome.export import export_submission
from connectome.model import ModelConfig, SeqModel
from connectome.objectives import gaussian_histogram, weighted_histogram_loss
from connectome.train import densify, weighted_mse


@pytest.mark.parametrize("bins", [2, 32, 64])
def test_histogram_has_unit_mass_including_tails(bins):
    target = torch.tensor([-3., -2., -0.5, 0., 0.5, 2., 3.])
    p = gaussian_histogram(target, bins, 0.1)
    assert p.shape == (7, bins) and (p >= 0).all()
    torch.testing.assert_close(p.sum(-1), torch.ones(7))
    torch.testing.assert_close(p[0], p[1])
    torch.testing.assert_close(p[-1], p[-2])
    assert p[0, 0] >= 0.5 and p[-1, -1] >= 0.5
    torch.testing.assert_close(p[2], p[4].flip(-1), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("bins,sigma", [(1, 0.1), (32, 0), (32, -1), (32, float('nan'))])
def test_histogram_rejects_invalid_setup(bins, sigma):
    with pytest.raises(ValueError):
        gaussian_histogram(torch.zeros(2), bins, sigma)


def test_histogram_loss_uses_true_label_and_row_weights():
    torch.manual_seed(13)
    logits = torch.randn(2, 7, 2, 32, requires_grad=True)
    y = torch.randn(2, 7, 2)
    rw = torch.ones(2, 7, 1)
    rw[:, 3] = 0
    y[:, 5] = 0
    probs = gaussian_histogram(y, 32, 0.1)
    ce = -(probs * logits.log_softmax(-1)).sum(-1)
    w = y.clamp(-2, 2).abs() * rw
    want = ((ce * w).sum((0, 1)) / w.sum((0, 1))).mean()
    loss = weighted_histogram_loss(logits, y, rw)
    torch.testing.assert_close(loss, want)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    for row in (3, 5):
        torch.testing.assert_close(logits.grad[:, row], torch.zeros_like(logits.grad[:, row]))
    zero = weighted_histogram_loss(logits, torch.zeros_like(y))
    assert zero.item() == 0


def test_distillation_magnitude_weights_can_differ_from_labels():
    p = torch.tensor([[[0.1, 0.4], [0.7, -0.2], [-0.3, 0.8]]])
    y = torch.tensor([[[0.8, -0.6], [2.5, 1.2], [0.2, 0.4]]])
    teacher = torch.tensor([[[0.2, -0.4], [0.3, 0.7], [-0.8, 0.1]]])
    rw = torch.tensor([[[1.0], [0.2], [0.8]]])
    for weight_y in (y, teacher, torch.ones_like(y)):
        w = weight_y.clamp(-2, 2).abs() * rw
        want = ((w * (p - teacher).square()).sum((0, 1)) / w.sum((0, 1))).mean()
        torch.testing.assert_close(weighted_mse(p, y, rw, teacher, weight_y), want)
    torch.testing.assert_close(weighted_mse(p, y, rw, teacher), weighted_mse(p, y, rw, teacher, y))


def test_density_padding_zeroes_custom_weights():
    torch.manual_seed(14)
    x = torch.zeros(2, 170, 112)
    y = torch.ones(2, 170, 2)
    _, padded_y, (wy,) = densify(x, y, [torch.ones_like(y)], 1.0)
    keep = padded_y.abs().sum(-1) > 0
    assert (~keep).any()
    torch.testing.assert_close(wy[keep], torch.ones_like(wy[keep]))
    torch.testing.assert_close(wy[~keep], torch.zeros_like(wy[~keep]))


def test_auxiliary_histogram_head_has_gradients_and_no_inference_effect(tmp_path):
    torch.manual_seed(15)
    model = SeqModel(ModelConfig(hidden=8, d_in=8, extra={"hist_bins": 32}))
    rows = torch.randn(1, 160, 112)
    p, _ = model(rows)
    assert model.hist_out.shape == (1, 160, 2, 32)
    loss = weighted_mse(p, torch.ones_like(p)) + weighted_histogram_loss(model.hist_out, torch.ones_like(p))
    loss.backward()
    assert model.hist_head.weight.grad.abs().sum() > 0
    assert model.rnns[0].weight_ih_l0.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        expected = model(rows)[0][0].numpy()
    assert model.hist_out is None
    torch.testing.assert_close(torch.from_numpy(expected), p[0])
    directory = export_submission([model], [1.0], tmp_path / "hist")
    runtime = PredictionModel(directory)
    actual = []
    for step, row in enumerate(rows[0].numpy()):
        value = runtime.predict(SimpleNamespace(seq_ix=1, step_in_seq=step, need_prediction=step >= 99, state=row))
        if step >= 99:
            actual.append(value)
    np.testing.assert_allclose(np.stack(actual), expected[99:], atol=2e-4, rtol=0)
