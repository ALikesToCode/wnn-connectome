"""Input conditioning changes optimization, never the saved predictor contract."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from connectome.conditioning import InputConditioner, fit_input_whitening
from connectome.export import export_submission
from connectome.model import ModelConfig, SeqModel
from tests import train_harness as harness


@pytest.mark.parametrize("optimizer", [torch.optim.SGD, torch.optim.AdamW])
def test_updates_match_explicit_whitened_input_and_bias(optimizer):
    torch.manual_seed(17)
    layer = nn.Linear(3, 2).double()
    basis = torch.tensor([[2., .4, 0.], [.4, 1., 0.], [0., 0., .8]], dtype=torch.float64)
    initial = copy.deepcopy(layer)
    conditioner = InputConditioner(layer, basis)
    reference = copy.deepcopy(layer)
    with torch.no_grad():
        reference.weight.copy_(conditioner.parameter)
    opt = optimizer(conditioner.optimizer_parameters(layer.parameters()), lr=.03, weight_decay=.02)
    refopt = optimizer(reference.parameters(), lr=.03, weight_decay=.02)
    torch.testing.assert_close(layer.weight, initial.weight, rtol=0, atol=0)
    for _ in range(4):
        x, y = torch.randn(7, 3, dtype=torch.float64), torch.randn(7, 2, dtype=torch.float64)
        opt.zero_grad()
        refopt.zero_grad()
        loss = (layer(x) - y).square().mean()
        refloss = (reference(x @ basis) - y).square().mean()
        torch.testing.assert_close(loss, refloss, atol=1e-12, rtol=1e-12)
        loss.backward()
        refloss.backward()
        conditioner.prepare_gradient()
        assert layer.weight.grad is None
        torch.testing.assert_close(conditioner.parameter.grad, reference.weight.grad, atol=1e-12, rtol=1e-12)
        opt.step()
        refopt.step()
        conditioner.synchronize()
        torch.testing.assert_close(layer(x), reference(x @ basis), atol=1e-12, rtol=1e-12)


def test_identity_preserves_clipped_adam_path_and_rng():
    torch.manual_seed(18)
    plain = nn.Linear(5, 3)
    layer = copy.deepcopy(plain)
    rng_before = torch.get_rng_state().clone()
    conditioning = InputConditioner(layer, torch.eye(5))
    assert torch.equal(rng_before, torch.get_rng_state())
    opt = torch.optim.AdamW(conditioning.optimizer_parameters(layer.parameters()), lr=.01)
    refopt = torch.optim.AdamW(plain.parameters(), lr=.01)
    for _ in range(3):
        x, y = torch.randn(8, 5), 5 * torch.randn(8, 3)
        opt.zero_grad()
        refopt.zero_grad()
        (layer(x) - y).square().mean().backward()
        (plain(x) - y).square().mean().backward()
        torch.nn.utils.clip_grad_norm_(layer.parameters(), .1)
        torch.nn.utils.clip_grad_norm_(plain.parameters(), .1)
        conditioning.prepare_gradient()
        opt.step()
        refopt.step()
        conditioning.synchronize()
        torch.testing.assert_close(layer.weight, plain.weight, rtol=0, atol=0)
        torch.testing.assert_close(layer.bias, plain.bias, rtol=0, atol=0)


def test_fit_uses_only_eligible_inputs_and_adjacent_differences():
    rng = np.random.default_rng(8)
    raw = rng.normal(size=(5, 120, 112)).astype(np.float32)
    raw[:, :, 1] = raw[:, :, 0] + .05 * raw[:, :, 1]
    model = SeqModel(ModelConfig(hidden=8, d_in=8))
    split = SimpleNamespace(X=raw)
    first, meta = fit_input_whitening(model, split, [0, 1], rows_per_sequence=35)
    raw[2:] = 1e8  # excluded sequences must not affect statistics
    second, again = fit_input_whitening(model, split, [1, 0, 1], rows_per_sequence=35)
    np.testing.assert_array_equal(first, second)
    assert meta == again and meta["sequence_indices"] == [0, 1]
    steps = meta["sample_steps"]
    delta = np.concatenate([raw[s, steps, :11] - raw[s, np.array(steps) - 1, :11] for s in (0, 1)])
    expected = np.linalg.eigvalsh(np.cov(delta.astype(np.float64), rowvar=False, bias=True))
    np.testing.assert_allclose(meta["blocks"][8]["eigenvalues"], expected, rtol=1e-5, atol=1e-7)
    before = np.cov(raw[:2, steps, :11].reshape(-1, 11), rowvar=False)
    after = first[:11, :11].T @ before @ first[:11, :11]
    assert np.linalg.cond(after) < np.linalg.cond(before) / 10
    np.testing.assert_array_equal(first[44:52, 44:52], np.eye(8))
    with pytest.raises(ValueError, match="nonempty"):
        fit_input_whitening(model, split, [])
    with pytest.raises(ValueError, match="eigen_floor"):
        fit_input_whitening(model, split, [0], eigen_floor=float("nan"))


def test_canonical_checkpoint_causality_export_and_invalid_input(tmp_path):
    torch.manual_seed(19)
    model = SeqModel(ModelConfig(hidden=8, d_in=8, layers=1)).eval()
    basis = torch.eye(224)
    basis[0, 1] = .3  # non-symmetric case detects an erroneous inverse transpose
    conditioner = InputConditioner(model.inp, basis)
    x = torch.randn(2, 150, 112)
    before = model(x)[0].detach()
    conditioner.parameter.data.mul_(1.02)
    conditioner.synchronize()
    after = model(x)[0]
    assert not torch.equal(before, after)
    fresh = SeqModel(model.cfg).eval()
    fresh.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(fresh(x)[0], after, rtol=0, atol=0)
    changed = x.clone()
    changed[:, 100:] += 30
    torch.testing.assert_close(model(changed)[0][:, :100], after[:, :100], rtol=0, atol=0)
    export_submission([model], [1.], tmp_path / "conditioned")
    export_submission([fresh], [1.], tmp_path / "ordinary")
    for path in (tmp_path / "conditioned").iterdir():
        if path.is_file():
            assert path.read_bytes() == (tmp_path / "ordinary" / path.name).read_bytes()
    with pytest.raises(ValueError, match="finite square"):
        InputConditioner(model.inp, torch.zeros(2, 2))
    model.inp.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="unfrozen"):
        InputConditioner(model.inp, torch.eye(224))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_training_saves_plain_checkpoint_and_fine_tunes_without_whitening(tmp_path, monkeypatch):
    root = harness.synthetic_root(tmp_path)
    runs = tmp_path / "runs"
    records, ckpt = harness.run(monkeypatch, root, runs, "whitened", "--input-whiten")
    assert len(records) == 2
    assert (runs / "whitened" / "input_whitening.npy").exists()
    model = SeqModel(ModelConfig.from_json(ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    assert not any("condition" in key or "whiten" in key for key in ckpt["state_dict"])
    records, later = harness.run(monkeypatch, root, runs, "ordinary",
                                 "--init", str(runs / "whitened" / "last.pt"))
    assert len(records) == 2
    model.load_state_dict(later["state_dict"], strict=True)
