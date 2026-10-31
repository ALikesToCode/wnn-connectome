"""Epoch logs retain held-out all-row metrics separately from the fitted validation aggregate."""
import pytest
import torch

from connectome import train
from tests import train_harness as harness


@pytest.mark.parametrize("ema", [False, True])
def test_epoch_log_keeps_b_all_row_score_without_optimizer_updates(tmp_path, monkeypatch, ema):
    # Exercise the real logging path on CPU with no batches, forwards or optimizer updates.
    monkeypatch.setattr(train.SeqModel, "to", lambda self, *args, **kwargs: self)
    monkeypatch.setattr(train, "fit_feature_stats", lambda *args: None)
    monkeypatch.setattr(train, "VALID_B", [2])

    def no_batches(sizes, batch, *args):
        assert sizes == [2] and batch == 8
        return 1  # A scheduler can be constructed although this logging-only fixture has no updates.

    def forbid_update(*args, **kwargs):
        raise AssertionError("logging fixture must not update the model")

    def evaluate(model, split, idx, device, subsets=None, batch=128):
        if subsets is None:
            return {"wp_all": .1}
        assert subsets == {"B": [2]}
        return {"wp_mask": .9, "wp_mask_B": .7, "wp_all": .8, "wp_all_B": .2,
                "t0_mask": .85, "t1_mask": .95}

    monkeypatch.setattr(train, "optimizer_step_count", no_batches)
    monkeypatch.setattr(torch.optim.AdamW, "step", forbid_update)
    monkeypatch.setattr(train, "evaluate", evaluate)
    root = harness.synthetic_root(tmp_path, n_train=4, n_valid=3)
    options = ["--batch", "8", "--epochs", "1", "--train-on-valid", "A", "--no-train-data"]
    if ema:
        options += ["--weight-ema", ".5"]
    records, _ = harness.run(monkeypatch, root, tmp_path / "runs", "logging", *options)
    assert len(records) == 1
    for prefix in ("", "ema_") if ema else ("",):
        assert records[0][f"{prefix}valid_all"] == .8
        assert records[0][f"{prefix}valid_B"] == .7
        assert records[0][f"{prefix}valid_B_all"] == .2
