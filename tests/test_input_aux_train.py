"""--input-aux trains a future-input head jointly with the main loss and never enters the checkpoint."""
import pytest
import torch

from connectome.input_prediction import InputPredictionHead
from connectome.model import ModelConfig, SeqModel
from tests import train_harness as harness


def test_joint_attachment_keeps_the_output_layer_trainable():
    model = SeqModel(ModelConfig(d_in=8, hidden=8, layers=2))
    head = InputPredictionHead(8, horizons=(1, 4)).attach(model, freeze_output=False)
    assert all(p.requires_grad for p in model.head.parameters())
    model(torch.randn(2, 30, 112))
    assert head.predict(5, 20).shape == (2, 15, 224)
    head.detach()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_input_aux_changes_training_but_not_the_checkpoint(tmp_path, monkeypatch):
    root = harness.synthetic_root(tmp_path)
    runs = tmp_path / "runs"
    base_log, base = harness.run(monkeypatch, root, runs, "base")
    aux_log, aux = harness.run(monkeypatch, root, runs, "aux", "--input-aux", "0.5", "--input-aux-horizons", "4,8")
    assert base["state_dict"].keys() == aux["state_dict"].keys()
    assert all(torch.isfinite(v).all() for v in aux["state_dict"].values())
    assert aux_log[-1]["train_loss"] > base_log[-1]["train_loss"]
    assert not torch.equal(base["state_dict"]["head.weight"], aux["state_dict"]["head.weight"])
