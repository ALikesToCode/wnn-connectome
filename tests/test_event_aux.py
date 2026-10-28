"""Future X is a training target only; ordinary SeqModel checkpoints stay unchanged."""
import copy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from connectome import train
from connectome.event_aux import (
    HORIZONS,
    IGNORE,
    EventAux,
    event_labels,
    fit_event_axes,
)
from connectome.export import export_submission
from connectome.model import ModelConfig, SeqModel
from tests import train_harness as harness

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def axes():
    out = torch.zeros(2, 22)
    out[:, 0] = 1
    return out


def test_strict_next_event_marks_horizons_censoring_and_sequence_boundaries():
    x = torch.zeros(2, 180, 112)
    x[0, 20:, 0] = 1
    x[0, 28:, 0] = -1
    x[0, 100:, 52] = -2
    x[1, :, 0] = 10  # the boundary between sequences is not an event
    labels = event_labels(x, axes())
    assert labels.shape == (2, 180, 2, 3)
    assert labels[0, 12, 0].tolist() == [1, 1, 1]  # arrival exactly H=8
    assert labels[0, 11, 0].tolist() == [0, 1, 1]
    assert labels[0, 20, 0].tolist() == [2, 2, 2]  # exclude the current event
    assert labels[0, 28, 0, 0] == 0
    assert labels[0, 0, 1].tolist() == [0, 0, 2]
    for j, h in enumerate(HORIZONS):
        assert (labels[:, -h:, :, j] == IGNORE).all()
        assert labels[1, -h - 1, :, j].tolist() == [0, 0]
        assert (labels[1, :-h, :, j] == 0).all()
    # A chunk ending just before the event must use labels made on the full sequence.
    assert labels[0, :20, 0, 1].eq(1).all()
    assert event_labels(x[:, :20], axes())[0, :, 0, 1].eq(IGNORE).all()


def test_axes_are_deterministic_signed_train_only_energy_directions():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(5, 160, 112)).cumsum(1).astype(np.float32)
    x[:3, :, 0] *= 50
    x[:3, :, 53] *= 30
    split = SimpleNamespace(X=x)
    first, meta = fit_event_axes(split, [2, 0, 1], max_sequences=2)
    x[2:] *= -1000  # excluded sequences cannot change the fit
    second, again = fit_event_axes(split, [1, 0, 1], max_sequences=2)
    np.testing.assert_array_equal(first, second)
    assert meta == again and meta["sequence_indices"] == [0, 1]
    assert first[0, 0] > 0.99 and first[1, 1] > 0.99
    np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1)
    with pytest.raises(ValueError, match="nonempty"):
        fit_event_axes(split, [])
    with pytest.raises(ValueError, match="nonzero"):
        fit_event_axes(SimpleNamespace(X=np.zeros_like(x)), [0])


def attached():
    torch.manual_seed(5)
    model = SeqModel(ModelConfig(hidden=8, d_in=8, layers=2))
    with torch.random.fork_rng(devices=[]):
        event = EventAux(8)
    event.attach(model)
    return model, event


def test_future_labels_change_without_future_model_inputs_or_checkpoint_leakage(tmp_path):
    model, event = attached()
    x = torch.ones(2, 180, 112)
    future = x.clone()
    future[:, 120:, 0] = 2
    assert not torch.equal(event_labels(x, axes()), event_labels(future, axes()))
    pred = model(x)[0]
    torch.testing.assert_close(model(future)[0][:, :120], pred[:, :120], rtol=0, atol=0)
    # Loss has no access to raw X, and never alters the retained states or forward outputs.
    model(x)
    labels = event_labels(future, axes())[:, 99:]
    event.loss(labels, lo=99).backward()
    assert model.inp.weight.grad.abs().sum() > 0
    assert event.head.weight.grad.abs().sum() > 0
    assert not any("event" in k for k in model.state_dict())
    assert not {id(p) for p in event.parameters()} & {id(p) for p in model.parameters()}
    fresh = SeqModel(model.cfg)
    fresh.load_state_dict(model.state_dict(), strict=True)
    model.eval()
    fresh.eval()
    torch.testing.assert_close(fresh(x)[0], model(x)[0], rtol=0, atol=0)
    assert event.top is None
    export_submission([model], [1.0], tmp_path / "export")
    assert "event" not in (tmp_path / "export" / "config.json").read_text()


def test_ce_averages_six_tasks_over_uncensored_post_warmup_rows():
    model, event = attached()
    x = torch.randn(2, 180, 112)
    model(x)
    labels = event_labels(x, axes())[:, 99:]
    logits = event.head(event.top[:, 99:]).reshape(2, 81, 2, 3, 3)
    losses = []
    for i in range(2):
        for j in range(3):
            valid = labels[:, :, i, j] != IGNORE
            losses.append(F.cross_entropy(logits[:, :, i, j][valid], labels[:, :, i, j][valid])
                          if valid.any() else logits.sum() * 0)
    torch.testing.assert_close(event.loss(labels, 99), torch.stack(losses).mean())


@pytest.mark.parametrize("main,event,expected", [(1, 10, .02), (10, 1, .05), (.00001, 10, .0001),
                                                 (0, 1, .01), (1, 0, .01)])
def test_multiplier_clamps_falls_back_and_freezes(main, event, expected):
    aux = EventAux(8)
    assert aux.set_weight(torch.tensor(float(main)), torch.tensor(float(event))) == pytest.approx(expected)
    assert aux.set_weight(torch.tensor(900.), torch.tensor(1.)) == pytest.approx(expected)


def test_raised_clamp_reaches_the_twenty_percent_ratio():
    aux = EventAux(8, max_weight=1.0)
    assert aux.set_weight(torch.tensor(1.), torch.tensor(1.)) == pytest.approx(0.2)


def test_first_full_batch_calibration_matches_full_objectives_without_parameter_updates():
    model, event = attached()
    x = torch.randn(2, 180, 112)
    y = torch.randn(2, 180, 2)
    labels = event_labels(x, axes())
    before = copy.deepcopy(model.state_dict())
    pred = model(x)[0][:, 99:]
    main = train.weighted_mse(pred, y[:, 99:])
    aux = event.loss(labels[:, 99:], 99)
    gm = torch.autograd.grad(main, model.inp.weight, retain_graph=True)[0]
    ga = torch.autograd.grad(aux, model.inp.weight)[0]
    event.calibrate(model, x, labels, 180, train.weighted_mse, y)
    assert event.calibration["main_grad_norm"] == pytest.approx(gm.norm().item())
    assert event.calibration["event_grad_norm"] == pytest.approx(ga.norm().item())
    assert all(p.grad is None for p in model.parameters())
    for k, value in before.items():
        torch.testing.assert_close(model.state_dict()[k], value, rtol=0, atol=0)
    # An initial warm-up-only chunk still carries state into the calibration loss.
    event.weight = None
    event.calibrate(model, x, labels, 80, train.weighted_mse, y)
    assert 1e-4 <= event.weight <= .05


@cuda
def test_training_integration_and_disabled_flag_preserves_seeded_baseline(tmp_path, monkeypatch):
    root = harness.synthetic_root(tmp_path)
    runs = tmp_path / "runs"
    plain_log, plain = harness.run(monkeypatch, root, runs, "plain")
    # Off must not fit axes, make labels, initialize a head, or consume any RNG draws.
    with monkeypatch.context() as off:
        def forbidden(*args, **kwargs):
            pytest.fail("disabled event supervision performed work")
        for name in ("EventAux", "fit_event_axes", "event_labels"):
            off.setattr(train, name, forbidden)
        off_log, off_ck = harness.run(off, root, runs, "off")
    assert [r["train_loss"] for r in plain_log] == [r["train_loss"] for r in off_log]
    for key, value in plain["state_dict"].items():
        assert value.numpy().tobytes() == off_ck["state_dict"][key].numpy().tobytes()
    logs, ck = harness.run(monkeypatch, root, runs, "event", "--event-aux")
    assert all(r["event_aux_loss"] > 0 for r in logs)
    assert logs[0]["event_aux_weight"] == logs[1]["event_aux_weight"]
    assert "event_aux_loss" not in plain_log[0]
    assert set(ck) == set(plain)
    loaded = SeqModel(ModelConfig.from_json(ck["config"]))
    loaded.load_state_dict(ck["state_dict"], strict=True)
    meta = json.loads((runs / "event" / "meta.json").read_text())
    assert not set(meta["event_aux"]["fit"]["sequence_indices"]) & set(train.holdout_split(8, 2)[1])
    assert meta["event_aux"]["calibration"]["weight"] == logs[0]["event_aux_weight"]


@pytest.mark.parametrize("options", [["--rnn", "lstm"], ["--micro-batch", "2"], ["--dens-drop", ".2"],
                                      ["--train-on-valid", "A"], ["--freeze", "inp"], ["--loss", "corr"]])
def test_unsupported_event_modes_fail_before_work(options, monkeypatch, tmp_path):
    out = tmp_path / "not-created"
    monkeypatch.setattr(sys, "argv", ["train", "--name", str(out), "--event-aux", *options])
    with pytest.raises(SystemExit) as e:
        train.main()
    assert e.value.code == 2 and not out.exists()
