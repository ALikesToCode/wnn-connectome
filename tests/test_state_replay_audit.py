import copy
import hashlib
import json
import random
import sys

import numpy as np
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
    select_horizon,
    subset_state,
    training_summary,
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


def test_multi_chunk_replay_uses_the_state_entering_its_earliest_chunk():
    model, x = fixture()
    history = [x[:, i:i + 6] for i in (0, 6, 12)]
    entries, state = [], None
    with torch.no_grad():
        for part in history:
            entries.append(copy.deepcopy(state))
            _, state = model(part, state)
            model.rnns[0].bias_ih_l0.add_(.3)
        result = replay_predictions(model, SeqModel.forward, history, x[:, 18:], state, entries[-1],
                                    entering_states=entries, horizons=(1, 2, 4, 8))
        for horizon in (1, 2, 4, 8):
            start = max(0, len(history) - horizon)
            _, replayed = model(torch.cat(history[start:], dim=1), entries[start])
            expected, _ = model(x[:, 18:], replayed)
            torch.testing.assert_close(result[f"replay_{horizon}"], expected, rtol=0, atol=1e-12)
        for horizon in (4, 8):
            torch.testing.assert_close(result[f"replay_{horizon}"], result["full_prefix"], rtol=0, atol=1e-12)


@pytest.mark.parametrize("options,match", [
    ({"horizons": (2,)}, "historical entering"),
    ({"entering_states": [None]}, "every retained"),
    ({"horizons": (0,)}, "positive integers"),
])
def test_multi_chunk_replay_rejects_missing_or_invalid_state_history(options, match):
    model, x = fixture()
    history, state, previous = prefix(model, x)
    with pytest.raises(ValueError, match=match):
        replay_predictions(model, SeqModel.forward, history, x[:, 18:], state, previous, **options)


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


def tiny_training(batches=3, future_delta=0, feature_stats=False, captured=None):
    model, x = fixture()
    if feature_stats:
        model.feat_mean.fill_(.3)
        model.feat_std.fill_(1.7)
    if captured is not None:
        captured[0] = copy.deepcopy(model.state_dict())
    x[:, 18:] += future_delta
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
            if captured is not None:
                captured[len(losses) + 1] = copy.deepcopy(model.state_dict())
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
    assert observer.snapshots == []
    assert [r["prefix_rows"] for r in observer.records] == [0, 6, 18] * 2
    assert observer.records[0]["full_vs_carried"]["mae"] < 1e-12
    assert observer.records[-1]["full_vs_carried"]["mae"] > 1e-8
    assert all("sample_label_mse" in record for record in observer.records)
    for record in observer.records:
        step = record["optimizer_steps"]
        assert record["learning_rates"] == pytest.approx([.003 * (1 - step / 100)])
        if step:
            assert record["last_update_learning_rates"] == pytest.approx([.003 * (1 - (step - 1) / 100)])
        else:
            assert record["last_update_learning_rates"] is None
        assert set(record["horizon_vs_full"]) == {"1", "2", "4", "8"}
    json.dumps(observer.records, allow_nan=False)


def test_future_chunks_cannot_change_earlier_audit_observations():
    reports = []
    for delta in (0, 10000):
        observer = ReplayAudit([0], [0, 1, 2], sequences=3, max_batches=1)
        with observer.installed():
            tiny_training(batches=1, future_delta=delta)
        reports.append(observer.records)
    assert reports[0] == reports[1]


def test_snapshots_capture_only_exact_requested_updates_without_changing_training(tmp_path):
    expected_states = {}
    expected, losses, opt, rng = tiny_training(feature_stats=True, captured=expected_states)
    observer = ReplayAudit([0], [0], max_batches=3, snapshot_updates=(0, 1, 7, 12), snapshot_dir=tmp_path)
    with observer.installed():
        actual, observed_losses, observed_opt, observed_rng = tiny_training(feature_stats=True)
    assert [r["completed_updates"] for r in observer.snapshots] == [0, 1, 7, 12]
    assert len(list(tmp_path.glob("*.pt"))) == 4
    assert losses == observed_losses and torch.equal(rng, observed_rng)
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    for key, value in opt["state"].items():
        for field in value:
            torch.testing.assert_close(observed_opt["state"][key][field], value[field], rtol=0, atol=0)
    for receipt in observer.snapshots:
        step = receipt["completed_updates"]
        path = tmp_path / f"step_{step:06d}.pt"
        assert receipt["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        snapshot = torch.load(path, weights_only=True)
        assert snapshot["snapshot_provenance"]["completed_updates"] == step
        assert snapshot["config"] == ModelConfig(hidden=4, d_in=5, layers=2).to_json()
        for key, tensor in snapshot["state_dict"].items():
            torch.testing.assert_close(tensor, expected_states[step][key], rtol=0, atol=0)
    assert observer.snapshots[0]["phase"] == "initialized_after_feature_stats"
    assert observer.snapshots[-1]["phase"] == "after_optimizer_update"
    assert observer.snapshots[-1]["batch"] == 2
    assert observer.snapshots[-1]["completed_chunks_in_batch"] == 4


def test_snapshot_preserves_gradients_rng_modes_and_transient_attributes(tmp_path):
    model, _ = fixture()
    model.rnns[0].eval()
    model.aux_out = torch.ones(2, requires_grad=True)
    transient = model.aux_out
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    before = copy.deepcopy(model.state_dict())
    modes = [module.training for module in model.modules()]
    torch_rng, numpy_rng, python_rng = torch.get_rng_state(), np.random.get_state(), random.getstate()
    observer = ReplayAudit([0], [0], snapshot_updates=(0,), snapshot_dir=tmp_path)
    observer.model = model
    observer.capture_snapshot()
    assert model.aux_out is transient and [module.training for module in model.modules()] == modes
    assert torch.equal(torch_rng, torch.get_rng_state()) and python_rng == random.getstate()
    after_rng = np.random.get_state()
    assert numpy_rng[0] == after_rng[0] and numpy_rng[2:] == after_rng[2:]
    np.testing.assert_array_equal(numpy_rng[1], after_rng[1])
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    for parameter in model.parameters():
        torch.testing.assert_close(parameter.grad, torch.ones_like(parameter), rtol=0, atol=0)


def test_disabled_snapshot_does_not_create_destination(tmp_path):
    destination = tmp_path / "unused"
    observer = ReplayAudit([0], [0], max_batches=1, snapshot_dir=destination)
    with observer.installed():
        tiny_training(batches=1)
    assert not destination.exists() and observer.snapshots == []


def test_snapshot_refuses_existing_file_at_setup_and_creation(tmp_path):
    path = tmp_path / "step_000000.pt"
    observer = ReplayAudit([0], [0], snapshot_updates=(0,), snapshot_dir=tmp_path)
    path.write_bytes(b"existing checkpoint")
    observer.model, _ = fixture()
    with pytest.raises(FileExistsError):
        observer.capture_snapshot()
    with pytest.raises(FileExistsError, match="snapshot exists"):
        ReplayAudit([0], [0], snapshot_updates=(0,), snapshot_dir=tmp_path)
    assert path.read_bytes() == b"existing checkpoint" and observer.snapshots == []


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
    assert opts["--eval-every"] == "6"
    assert train.optimizer_step_count([10207], 128, 1000, 6, 20000, 99) == 9480
    assert opts["--seed"] == "0" and opts["--distill"] == "ENS6"


def selection_record(batch, baseline, residuals, prefix_rows=1000):
    return {"batch": batch, "prefix_rows": prefix_rows, "full_vs_carried": {"rmse": baseline},
            "horizon_vs_full": {str(h): {"rmse": value} for h, value in residuals.items()}}


def test_horizon_selection_requires_reduction_in_every_material_epoch():
    records = [selection_record(0, 1., {1: .01, 2: .1, 4: .05, 8: 0}),
               selection_record(1, 3., {1: .3, 2: .5, 4: .2, 8: 0}),
               selection_record(2, 1., {1: .4, 2: .1, 4: .05, 8: 0}),
               selection_record(3, 3., {1: .8, 2: .5, 4: .2, 8: 0}),
               selection_record(3, 100., {1: 99, 2: 99, 4: 99, 8: 99}, prefix_rows=0)]
    result = select_horizon(records, batches_per_epoch=2)
    assert result["selected_horizon"] == 2  # horizon 1 fails the second epoch
    assert [epoch["observations"] for epoch in result["epochs"]] == [2, 2]
    comparison = result["epochs"][1]["horizons"]["2"]
    assert comparison["ratio_of_median_rmses"] == pytest.approx(.15)
    assert comparison["p90_residual_ratio"] == pytest.approx(.16)
    assert comparison["median_residual_ratio"] == pytest.approx((.1 + .5 / 3) / 2)


def test_horizon_selection_does_not_promote_empty_or_subthreshold_evidence():
    records = [selection_record(0, 1e-6, {1: 0., 2: 0.})]
    assert select_horizon(records, 1)["selected_horizon"] is None
    assert select_horizon([], 1)["selected_horizon"] is None
    records = [selection_record(0, 1., {1: .3, 2: .25, 4: .21, 8: .23})]
    assert select_horizon(records, 1)["selected_horizon"] is None


def test_training_summary_separates_trajectory_and_final_control_score(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"optimizer_steps": 9480, "n_train": 10207,
                                                  "args": {"batch": 128}}))
    records = [{"epoch": epoch, "train_loss": .01} for epoch in range(6)]
    records[-1]["valid_wp"] = .68
    (tmp_path / "log.jsonl").write_text("\n".join(json.dumps(record) for record in records))
    result = training_summary(tmp_path)
    assert result["planned_optimizer_steps"] == 9480 and result["batches_per_epoch"] == 79
    assert result["epochs_completed"] == 6
    assert result["final_checkpoint_control"] == records[-1]


def test_cli_reports_bounded_run_and_refuses_overwrite(tmp_path, monkeypatch):
    out = tmp_path / "audit"
    monkeypatch.setattr(sys, "argv", ["audit", "--out", str(out), "--max-batches", "3",
                                      "--batches", "0", "2", "--chunks", "0", "3", "--snapshot-updates", "0", "4"])
    monkeypatch.setattr(train, "main", lambda: tiny_training(batches=4))
    main()
    report = json.loads((out / "report.json").read_text())
    assert report["status"] == "batch_limit_reached" and report["completed_optimizer_steps"] == 12
    assert report["failure"] is None and report["source_unchanged"]
    assert len(report["records"]) == 4
    assert [r["completed_updates"] for r in report["snapshots"]] == [0, 4]
    assert report["snapshot_updates_missing"] == []
    assert report["snapshots"][1]["source_sha256"] == report["source_sha256"]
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
