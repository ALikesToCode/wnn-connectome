"""Privileged teachers may see bounded future input; recurrent students must stay causal."""
import numpy as np
import pytest
import torch

from connectome.metric import weighted_pearson
from connectome.model import ModelConfig, SeqModel
from connectome.train import weighted_corr_loss, weighted_mse
from scripts.tcn_teacher import TCN


@pytest.mark.parametrize("lookahead,center", [(0, False), (4, False), (0, True)])
@torch.no_grad()
def test_teacher_future_dependency_is_bounded(lookahead, center):
    torch.manual_seed(7)
    dilations = (1, 2, 4)
    model = TCN(channels=8, dilations=dilations, center=center, lookahead=lookahead).eval()
    x = torch.randn(2, 64, 112)
    cut = 25
    future = lookahead + (sum(dilations) if center else 0)  # kernel 3
    expected = model(x)
    changed = x.clone()
    changed[:, cut + future:] += 3 * torch.randn_like(changed[:, cut + future:])
    torch.testing.assert_close(model(changed)[:, :cut], expected[:, :cut], rtol=0, atol=1e-7)
    if future:
        changed = x.clone()
        changed[:, cut:cut + future] += 3 * torch.randn_like(changed[:, cut:cut + future])
        assert (model(changed)[:, :cut] - expected[:, :cut]).abs().max() > 1e-6
    else:
        torch.testing.assert_close(model(x[:, :cut]), expected[:, :cut], rtol=0, atol=1e-7)


@torch.no_grad()
def test_lookahead_teacher_matches_shifted_causal_teacher():
    torch.manual_seed(8)
    causal = TCN(channels=8, dilations=(1, 2, 4)).eval()
    teacher = TCN(channels=8, dilations=(1, 2, 4), lookahead=4).eval()
    teacher.load_state_dict(causal.state_dict())
    x = torch.randn(2, 64, 112)
    shifted = torch.cat([x[:, 4:], x[:, -1:].expand(-1, 4, -1)], 1)
    torch.testing.assert_close(teacher(x), causal(shifted), rtol=0, atol=0)
    assert teacher(x).shape == (2, 64, 2)


@pytest.mark.parametrize("rnn", ["gru", "lstm"])
@torch.no_grad()
def test_student_never_uses_future_inputs(rnn):
    torch.manual_seed(9)
    model = SeqModel(ModelConfig(rnn=rnn, hidden=16, d_in=16, layers=2)).eval()
    x = torch.randn(2, 64, 112)
    cut = 25
    expected, _ = model(x)
    changed = x.clone()
    changed[:, cut:] += 3 * torch.randn_like(changed[:, cut:])
    torch.testing.assert_close(model(changed)[0][:, :cut], expected[:, :cut], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(model(x[:, :cut])[0], expected[:, :cut], rtol=1e-5, atol=1e-6)
    state, parts = None, []
    for row in x.split(1, dim=1):
        p, state = model(row, state)
        parts.append(p)
    torch.testing.assert_close(torch.cat(parts, 1), expected, rtol=1e-5, atol=1e-6)


def test_distillation_uses_true_label_and_row_weights():
    p = torch.tensor([[[0.2, -0.4], [0.8, 0.1], [0.5, 0.6]]], requires_grad=True)
    y = torch.tensor([[[0.5, -3.0], [1.2, 0.2], [-0.5, 0.8]]])
    target = torch.tensor([[[0.1, -0.2], [0.3, 0.4], [0.8, 0.9]]])
    row_w = torch.tensor([[[1.0], [0.0], [0.4]]])
    w = y.clamp(-2, 2).abs() * row_w
    expected = ((w * (p - target).square()).sum((0, 1)) / w.sum((0, 1))).mean()
    loss = weighted_mse(p, y, row_w, target)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(p.grad).all()
    torch.testing.assert_close(p.grad[:, 1], torch.zeros_like(p.grad[:, 1]))
    assert not torch.isclose(loss, weighted_mse(p, y, row_w))


def test_weighted_correlation_matches_metric_on_selected_rows():
    rng = np.random.default_rng(10)
    y = torch.from_numpy(rng.normal(size=(3, 50, 2))).double()
    p = (0.4 * y + torch.from_numpy(rng.normal(size=y.shape))).requires_grad_()
    mask = torch.from_numpy(rng.random((3, 50)) > 0.6)
    expected = -np.mean([weighted_pearson(y[..., k][mask].numpy(), p[..., k][mask].detach().numpy())
                         for k in range(2)])
    loss = weighted_corr_loss(p, y, mask.unsqueeze(-1))
    assert abs(loss.item() - expected) < 1e-7
    loss.backward()
    assert torch.isfinite(p.grad).all()
    torch.testing.assert_close(p.grad[~mask], torch.zeros_like(p.grad[~mask]))
