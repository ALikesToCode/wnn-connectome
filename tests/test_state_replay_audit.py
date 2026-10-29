import copy
import json
import sys

import pytest
import torch

from connectome import train
from connectome.model import ModelConfig, SeqModel
from scripts.state_replay_audit import (
    AuditLimit,
    ReplayAudit,
    main,
    passive_replay,
    recipe,
    replay_predictions,
    subset_state,
)


def fixture():
    torch.manual_seed(19)
    model = SeqModel(ModelConfig(hidden=4, d_in=5, layers=2)).double()
    x = torch.randn(4, 24, 112, dtype=torch.float64)
    return model, x


def prefix(model, x):
    history = [x[:, i:i + 6] for i in (0, 6, 12)]
    state, previous = None, None
    with torch.no_grad():
        for part in history:
            previous = state
            _, state = model(part, state)
    return history, state, previous


def test_frozen_parameters_give_null_for_both_replays():
    model, x = fixture()
    history, state, previous = prefix(model, x)
    result = replay_predictions(model, SeqModel.forward, history, x[:, 18:], state, previous)
    for name in ("full_prefix", "previous_chunk"):
        torch.testing.assert_close(result[name], result["carried"], rtol=0, atol=1e-12)
        assert not result[name].requires_grad


def test_updated_weights_full_prefix_matches_direct_current_weight_forward():
    model, x = fixture()
    history, state, previous = prefix(model, x)
    with torch.no_grad():
        model.rnns[0].bias_ih_l0.add_(0.3)
        expected = model(x)[0][:, 18:]
    result = replay_predictions(model, SeqModel.forward, history, x[:, 18:], state, previous)
    torch.testing.assert_close(result["full_prefix"], expected, rtol=0, atol=1e-12)
    assert (result["full_prefix"] - result["carried"]).abs().max() > 1e-5


def test_replays_preserve_parameters_buffers_gradients_rng_modes_and_transients():
    model, x = fixture()
    history, state, previous = prefix(model, x)
    model.rnns[0].eval()  # preserve mixed module modes, not just the outer flag
    model.aux_out = torch.ones(2, requires_grad=True)
    original_aux = model.aux_out
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    before = copy.deepcopy(model.state_dict())
    saved_state = copy.deepcopy(state)
    modes = [module.training for module in model.modules()]
    rng = torch.get_rng_state().clone()
    replay_predictions(model, SeqModel.forward, history, x[:, 18:], state, previous)
    assert model.aux_out is original_aux
    assert [module.training for module in model.modules()] == modes
    assert torch.equal(rng, torch.get_rng_state())
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    for parameter in model.parameters():
        torch.testing.assert_close(parameter.grad, torch.ones_like(parameter), rtol=0, atol=0)
    for actual, expected in zip(state[0] + tuple(state[1]), saved_state[0] + tuple(saved_state[1])):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_replay_context_restores_state_on_failure_and_rng_use():
    model, x = fixture()
    rng = torch.get_rng_state().clone()
    del model.aux_out
    assert not hasattr(model, "aux_out")
    with pytest.raises(RuntimeError, match="diagnostic"), passive_replay(model, x.device):
        model.aux_out = torch.rand(4)
        raise RuntimeError("diagnostic")
    assert model.training and not hasattr(model, "aux_out")
    assert torch.equal(rng, torch.get_rng_state())


def test_subset_state_uses_sequence_axis_for_features_and_recurrences():
    model, x = fixture()
    _, state, _ = prefix(model, x)
    positions = torch.tensor([1, 3])
    actual = subset_state(state, positions)
    torch.testing.assert_close(actual[0][0], state[0][0][positions], rtol=0, atol=0)
    torch.testing.assert_close(actual[1][0], state[1][0][:, positions], rtol=0, atol=0)
    assert actual[0][0].data_ptr() != state[0][0].data_ptr()
    assert not actual[1][0].requires_grad


def tiny_training(observer=None, batches=3):
    model, x = fixture()
    y = torch.randn(4, 24, 2, dtype=torch.float64)
    target = torch.randn_like(y).clamp(-2, 2)
    row = torch.rand(4, 24, 1, dtype=torch.float64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: 1 - n / 100)
    losses = []
    for _ in range(batches):
        state = None
        for start in range(0, 24, 6):
            optimizer.zero_grad(set_to_none=True)
            p, state = model(x[:, start:start + 6], state)
            loss = train.weighted_mse(p, y[:, start:start + 6], row[:, start:start + 6],
                                      target[:, start:start + 6])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            scheduler.step()
            state = train.detach(state)
            losses.append(float(loss.detach()))
    return copy.deepcopy(model.state_dict()), losses, copy.deepcopy(optimizer.state_dict()), torch.get_rng_state()


def test_instrumentation_does_not_change_actual_updates_losses_or_rng():
    expected, losses, opt, rng = tiny_training()
    observer = ReplayAudit([0, 2], [0, 1, 3], sequences=3, max_batches=3)
    with observer.installed():
        actual, observed_losses, observed_opt, observed_rng = tiny_training()
    assert losses == observed_losses
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    for key, value in opt["state"].items():
        for field in value:
            torch.testing.assert_close(observed_opt["state"][key][field], value[field], rtol=0, atol=0)
    assert torch.equal(rng, observed_rng)
    assert observer.steps == 12 and len(observer.records) == 6
    assert [r["prefix_rows"] for r in observer.records] == [0, 6, 18] * 2
    assert observer.records[0]["full_vs_carried"]["mae"] < 1e-12
    assert observer.records[-1]["full_vs_carried"]["mae"] > 1e-8
    assert all("sample_label_mse" in record for record in observer.records)
    json.dumps(observer.records, allow_nan=False)


def test_bound_stops_before_next_batch_after_complete_optimizer_steps():
    observer = ReplayAudit([0, 2], [1], sequences=2, max_batches=3)
    original_forward, original_loss = SeqModel.forward, train.weighted_mse
    with pytest.raises(AuditLimit), observer.installed():
        tiny_training(batches=4)
    assert observer.steps == 12
    assert SeqModel.forward is original_forward and train.weighted_mse is original_loss


def test_recipe_keeps_original_training_schedule_and_gpu_cap():
    args = recipe("new-run")
    opts = dict(zip(args[1::2], args[2::2]))
    assert opts["--epochs"] == "6" and opts["--batch"] == "128"
    assert opts["--chunk"] == "1000" and opts["--mem-frac"] == "0.3"
    assert train.optimizer_step_count([10207], 128, 1000, 6, 20000, 99) == 9480
    assert opts["--seed"] == "0" and opts["--distill"] == "ENS6"


def test_cli_reports_bounded_run_and_refuses_overwrite(tmp_path, monkeypatch):
    out = tmp_path / "audit"
    monkeypatch.setattr(sys, "argv", ["audit", "--out", str(out), "--max-batches", "3",
                                      "--batches", "0", "2", "--chunks", "0", "3"])
    monkeypatch.setattr(train, "main", lambda: tiny_training(batches=4))
    main()
    report = json.loads((out / "report.json").read_text())
    assert report["status"] == "batch_limit_reached" and report["completed_optimizer_steps"] == 12
    assert report["failure"] is None and report["source_unchanged"]
    assert len(report["records"]) == 4
    with pytest.raises(SystemExit):
        main()


def test_cli_records_failures_without_calling_them_success(tmp_path, monkeypatch):
    out = tmp_path / "audit"
    monkeypatch.setattr(sys, "argv", ["audit", "--out", str(out)])

    def fail():
        raise RuntimeError("synthetic training failure")

    monkeypatch.setattr(train, "main", fail)
    with pytest.raises(RuntimeError, match="synthetic training"):
        main()
    report = json.loads((out / "report.json").read_text())
    assert report["status"] == "training_failed"
    assert report["failure"] == "RuntimeError: synthetic training failure"
