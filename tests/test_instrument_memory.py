import copy
import sys

import pytest
import torch
from connectome.export import export_submission
from connectome.model import ModelConfig, SeqModel
from connectome.train import main

from tests import train_harness as harness


def inputs():
    torch.manual_seed(63)
    x = torch.randn(3, 100, 112, dtype=torch.float64)
    for t in range(1, 100):
        for lo, hi in ((0, 52), (52, 104), (104, 112)):
            if t % (3 if lo == 0 else 7):
                x[:, t, lo:hi] = x[:, t - 1, lo:hi]
    return x


def model(clock="event"):
    return SeqModel(ModelConfig(hidden=8, d_in=8,
                                extra={"instrument_memory": 4, "instrument_clock": clock})).double()


@pytest.mark.parametrize("clock", ["event", "row"])
def test_full_chunk_and_single_row_predictions_states_and_future_causality(clock):
    m = model(clock).eval()
    x = inputs()
    full, final = m(x)
    for chunk in (1, 13, 50):
        state, out = None, []
        for s in range(0, len(x[0]), chunk):
            pred, state = m(x[:, s:s + chunk], state)
            out.append(pred)
        torch.testing.assert_close(torch.cat(out, 1), full, atol=2e-12, rtol=2e-11)
        for got, want in zip(state[1], final[1]):
            torch.testing.assert_close(got, want, atol=2e-12, rtol=2e-11)
    changed = x.clone()
    changed[:, 70:] += 9
    torch.testing.assert_close(m(changed)[0][:, :70], full[:, :70], atol=0, rtol=0)
    assert len(final[1]) == m.cfg.layers + 2


def test_each_instrument_memory_has_only_its_own_inputs_and_updates_at_its_events():
    m = model().eval()
    x = inputs()
    changed = x.clone()
    changed[..., 52:104] += torch.linspace(0, 1, 100)[None, :, None]
    _, state = m(x)
    _, other = m(changed)
    torch.testing.assert_close(state[1][-2], other[1][-2], atol=0, rtol=0)
    assert not torch.allclose(state[1][-1], other[1][-1])
    constant = torch.zeros(2, 6, 112, dtype=torch.float64)
    constant[..., 52] = torch.arange(6)
    state, history, predictions = None, [], []
    for t in range(6):
        pred, state = m(constant[:, t:t + 1], state)
        history.append(state[1][-2].clone())
        predictions.append(pred)
    for h in history[1:]:
        torch.testing.assert_close(h, history[0], atol=0, rtol=0)
    # Forecasts are not held while i0 is unchanged: the row core and i1 still operate.
    assert not torch.allclose(predictions[0], predictions[-1])
    assert history[0].abs().sum() > 0  # the first row initializes each event memory


def test_event_and_row_control_have_identical_initial_parameters_but_distinct_clocks():
    torch.manual_seed(6)
    event = model("event")
    torch.manual_seed(6)
    row = model("row")
    for key, value in event.state_dict().items():
        torch.testing.assert_close(row.state_dict()[key], value, atol=0, rtol=0)
    x = inputs()
    assert not torch.allclose(event(x)[0], row(x)[0])
    loss = event(x)[0].square().mean()
    loss.backward()
    for module in (event.inp, event.rnns, event.instrument_in, event.instrument_rnns, event.head):
        assert sum(p.grad.abs().sum() for p in module.parameters()) > 0


def test_disabled_branch_preserves_rng_parameters_outputs_and_checkpoint_roundtrip():
    torch.manual_seed(11)
    plain = SeqModel(ModelConfig(hidden=8, d_in=8)).double()
    torch.manual_seed(11)
    disabled = SeqModel(ModelConfig(hidden=8, d_in=8, extra={"instrument_memory": 0})).double()
    assert set(plain.state_dict()) == set(disabled.state_dict())
    for key, value in plain.state_dict().items():
        torch.testing.assert_close(disabled.state_dict()[key], value, atol=0, rtol=0)
    torch.testing.assert_close(plain(inputs())[0], disabled(inputs())[0], atol=0, rtol=0)
    original = model()
    restored = SeqModel(ModelConfig.from_json(original.cfg.to_json())).double()
    restored.load_state_dict(copy.deepcopy(original.state_dict()), strict=True)
    torch.testing.assert_close(original(inputs())[0], restored(inputs())[0], atol=0, rtol=0)


@pytest.mark.parametrize("options", [
    {"feat_diff": False}, {"rnn": "lstm"},
    {"extra": {"instrument_memory": -1}},
    {"extra": {"instrument_memory": 4, "instrument_clock": "future"}},
    {"extra": {"instrument_memory": 4, "event_rnn": 4}},
    {"extra": {"instrument_memory": 4, "drop_cols": [0]}},
])
def test_incompatible_model_modes_are_rejected(options):
    cfg = {"hidden": 8, "d_in": 8, "extra": {"instrument_memory": 4}}
    cfg.update(options)
    with pytest.raises(ValueError, match="instrument"):
        SeqModel(ModelConfig(**cfg))


def test_export_cannot_silently_drop_unimplemented_instrument_memory(tmp_path):
    with pytest.raises(ValueError, match="instrument_memory"):
        export_submission([model().float()], [1.0], tmp_path / "export")


@pytest.mark.parametrize("options", [["--instrument-memory", "-1"],
                                      ["--instrument-memory", "4", "--no-diff"],
                                      ["--instrument-memory", "4", "--rnn", "lstm"],
                                      ["--instrument-memory", "4", "--event-rnn", "4"],
                                      ["--instrument-memory", "4", "--drop-cols", "0"],
                                      ["--instrument-clock", "row"]])
def test_unsupported_cli_modes_fail_before_writing(tmp_path, monkeypatch, options):
    out = tmp_path / "not-created"
    monkeypatch.setattr(sys, "argv", ["train", "--name", str(out), *options])
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2 and not out.exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("clock", ["event", "row"])
def test_training_and_checkpoint_integration(clock, tmp_path, monkeypatch):
    root = harness.synthetic_root(tmp_path)
    logs, ck = harness.run(monkeypatch, root, tmp_path / "runs", clock,
                           "--instrument-memory", "4", "--instrument-clock", clock)
    assert len(logs) == 2 and all(r["train_loss"] > 0 for r in logs)
    cfg = ModelConfig.from_json(ck["config"])
    assert cfg.extra["instrument_memory"] == 4 and cfg.extra["instrument_clock"] == clock
    fresh = SeqModel(cfg)
    fresh.load_state_dict(ck["state_dict"], strict=True)
    assert "instrument_rnns.0.weight_hh_l0" in ck["state_dict"]
