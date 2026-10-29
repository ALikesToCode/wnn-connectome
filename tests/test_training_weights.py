"""The trainer must pass its configured row weights into each supervised loss."""
import pytest
import torch

from connectome import train
from tests import train_harness as harness


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_pure_correlation_receives_configured_row_weights(tmp_path, monkeypatch):
    original = train.weighted_corr_loss
    calls = []

    def checked(prediction, target, row_w=None):
        assert row_w is not None, "pure correlation ignored configured row weights"
        assert row_w.shape == (*target.shape[:2], 1)
        assert torch.isfinite(row_w).all() and (row_w >= .05).all()
        calls.append(row_w.detach().cpu())
        return original(prediction, target, row_w)

    monkeypatch.setattr(train, "weighted_corr_loss", checked)
    root = harness.synthetic_root(tmp_path)
    harness.run(monkeypatch, root, tmp_path / "runs", "correlation", "--loss", "corr")
    assert calls
