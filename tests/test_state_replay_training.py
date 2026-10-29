"""Replay enters the real trainer without changing loss rows or update counts."""
import json
import sys

import pytest
import torch

from connectome import train
from connectome.export import export_submission
from connectome.model import ModelConfig, SeqModel
from connectome.state_replay import ChunkReplay
from tests import train_harness as harness


@pytest.mark.parametrize("options", [("--state-replay", "-1"),
                                    ("--state-replay", "1", "--amp", "bf16"),
                                    ("--state-replay", "1", "--event-aux"),
                                    ("--state-replay", "1", "--dropout", ".1"),
                                    ("--state-replay", "1", "--rnn", "lstm")])
def test_invalid_cli_fails_before_creating_a_run(tmp_path, monkeypatch, options):
    monkeypatch.setattr(train, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(sys, "argv", ["train", "--name", "invalid", *options])
    with pytest.raises(SystemExit) as error:
        train.main()
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_actual_training_uses_refreshed_state_with_identical_rows_and_schedule(tmp_path, monkeypatch):
    root = harness.synthetic_root(tmp_path)
    traces, updates, refreshes = {}, {}, []
    pending = []
    loss_fn, step_fn = train.weighted_mse, torch.optim.AdamW.step
    refresh_fn, forward_fn = ChunkReplay.refresh, SeqModel.forward
    arm = "ordinary"

    def loss(pred, y, row_w=None, *args, **kwargs):
        traces.setdefault(arm, []).append((y.detach().cpu().clone(), row_w.detach().cpu().clone()))
        return loss_fn(pred, y, row_w, *args, **kwargs)

    def step(opt, *args, **kwargs):
        updates.setdefault(arm, []).append([group["lr"] for group in opt.param_groups])
        return step_fn(opt, *args, **kwargs)

    def refresh(replay):
        assert not pending
        # The warm-up-only first chunk is retained, followed by exactly one supervised chunk.
        assert len(replay.history) == 2 and replay.history[0][1] is None
        assert replay.model.training and len(updates[arm]) % 2 == 1
        state = refresh_fn(replay)
        pending.append(state)
        refreshes.append(len(updates[arm]))
        return state

    def forward(model, x, state=None):
        if model.training and pending:
            assert state is pending.pop()
        return forward_fn(model, x, state)

    monkeypatch.setattr(train, "weighted_mse", loss)
    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    monkeypatch.setattr(ChunkReplay, "refresh", refresh)
    monkeypatch.setattr(SeqModel, "forward", forward)
    runs = tmp_path / "runs"
    harness.run(monkeypatch, root, runs, arm)
    arm = "replayed"
    _, checkpoint = harness.run(monkeypatch, root, runs, arm, "--state-replay", "8")
    assert not pending and len(refreshes) == 6
    assert updates["ordinary"] == updates["replayed"] and len(updates[arm]) == 12
    assert len(traces["ordinary"]) == len(traces[arm]) == 12
    for original, replayed in zip(traces["ordinary"], traces[arm]):
        for a, b in zip(original, replayed):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    meta = json.loads((runs / arm / "meta.json").read_text())
    assert meta["args"]["state_replay"] == 8 and meta["optimizer_steps"] == 12
    model = SeqModel(ModelConfig.from_json(checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    assert not any("replay" in key for key in checkpoint["state_dict"])
    export_submission([model], [1.], tmp_path / "export")
    assert (tmp_path / "export" / "solution.py").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_zero_learning_rate_is_a_null_treatment_and_checkpoint_can_fine_tune(tmp_path, monkeypatch):
    root = harness.synthetic_root(tmp_path)
    runs = tmp_path / "runs"
    original, ck = harness.run(monkeypatch, root, runs, "ordinary", "--lr", "0")
    replayed, rk = harness.run(monkeypatch, root, runs, "replayed", "--lr", "0", "--state-replay", "8")
    assert ck["config"] == rk["config"]
    for key in ck["state_dict"]:
        torch.testing.assert_close(ck["state_dict"][key], rk["state_dict"][key], atol=0, rtol=0)
    for a, b in zip(original, replayed):
        assert a["train_loss"] == pytest.approx(b["train_loss"], abs=1e-7)
    _, fine = harness.run(monkeypatch, root, runs, "fine", "--init", str(runs / "replayed" / "last.pt"))
    model = SeqModel(ModelConfig.from_json(fine["config"]))
    model.load_state_dict(fine["state_dict"], strict=True)
