"""Direct histogram regression must be causal and cannot silently export as the old point head."""
import sys

import pytest
import torch

from connectome.export import export_submission
from connectome.model import ModelConfig, SeqModel
from connectome.objectives import histogram_mean, weighted_histogram_loss
from connectome.train import main as train_main


@pytest.mark.parametrize("rnn", ["gru", "lstm"])
def test_direct_histogram_regression_gradients_and_causality(rnn):
    torch.manual_seed(46)
    cfg = ModelConfig(rnn=rnn, hidden=12, d_in=16, extra={"hist_bins": 16, "hist_readout": True})
    model = SeqModel(cfg)
    x = torch.randn(2, 61, 112)
    pred, _ = model(x)
    torch.testing.assert_close(pred, histogram_mean(model.hist_out))
    loss = weighted_histogram_loss(model.hist_out, torch.randn_like(pred), sigma=0.05)
    loss.backward()
    assert model.hist_head.weight.grad.abs().sum() > 0
    assert model.rnns[0].weight_ih_l0.grad.abs().sum() > 0
    assert model.head.weight.grad is None
    model.eval()
    with torch.no_grad():
        full = model(x)[0]
        assert model.hist_out is None
        torch.testing.assert_close(full, pred)
        changed = x.clone()
        changed[:, 23:] += 5
        torch.testing.assert_close(model(changed)[0][:, :23], full[:, :23], atol=1e-6, rtol=1e-5)
        state, parts = None, []
        for s in range(0, 61, 17):
            p, state = model(x[:, s:s + 17], state)
            parts.append(p)
        torch.testing.assert_close(torch.cat(parts, 1), full, atol=1e-6, rtol=1e-5)
        restored = SeqModel(ModelConfig.from_json(cfg.to_json())).eval()
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(restored(x)[0], full)


def test_direct_readout_requires_histogram_head():
    with pytest.raises(ValueError, match="hist_readout"):
        SeqModel(ModelConfig(extra={"hist_readout": True}))


def test_direct_histogram_export_is_blocked_until_runtime_matches(tmp_path):
    model = SeqModel(ModelConfig(hidden=8, d_in=8, extra={"hist_bins": 16, "hist_readout": True}))
    with pytest.raises(ValueError, match="hist_readout"):
        export_submission([model], [1.0], tmp_path / "hist")
    assert not (tmp_path / "hist").exists()


@pytest.mark.parametrize("options", [
    ["--loss", "histogram"],
    ["--hist-readout"],
    ["--hist-readout", "--hist-bins", "16", "--loss", "histogram", "--distill", "LA16", "--distill-weight", "uniform"],
    ["--hist-readout", "--hist-bins", "16", "--loss", "histogram", "--hist-target", "teacher"],
])
def test_invalid_training_modes_fail_before_work_starts(options, monkeypatch, tmp_path):
    output = tmp_path / "not-created"
    monkeypatch.setattr(sys, "argv", ["train", "--name", str(output), *options])
    with pytest.raises(SystemExit) as e:
        train_main()
    assert e.value.code == 2
    assert not output.exists()
