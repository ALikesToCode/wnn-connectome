"""State refresh uses consumed inputs and current weights without an extra update."""
import copy

import pytest
import torch

from connectome.model import ModelConfig, SeqModel
from connectome.state_replay import ChunkReplay, validate_state_replay
from connectome.train import detach


def fixture():
    torch.manual_seed(915)
    model = SeqModel(ModelConfig(hidden=5, d_in=6)).double()
    inputs = torch.randn(2, 37, 112, dtype=torch.float64)
    return model, inputs


def assert_state(got, expected):
    for a, b in zip(got[0], expected[0]):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-11)
    for a, b in zip(got[1], expected[1]):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-11)
        assert not a.requires_grad and a.grad_fn is None


def test_full_prefix_uses_updated_weights_and_does_not_mutate_history_or_gradients():
    model, x = fixture()
    replay = ChunkReplay(model, 4)
    state = None
    opt = torch.optim.AdamW(model.parameters(), lr=.02)
    for a, b in ((0, 11), (11, 25)):
        replay.remember(x[:, a:b], state)
        opt.zero_grad()
        pred, state = model(x[:, a:b], state)
        pred.square().mean().backward()
        opt.step()
        state = detach(state)
    params = copy.deepcopy(model.state_dict())
    grads = [p.grad.clone() for p in model.parameters()]
    optimizer = copy.deepcopy(opt.state_dict())
    rng = torch.get_rng_state().clone()
    refreshed = replay.refresh()
    with torch.no_grad():
        _, expected = model(x[:, :25])
    assert_state(refreshed, expected)
    assert sum((a - b).abs().sum() for a, b in zip(refreshed[1], state[1])) > 0
    for name, value in params.items():
        torch.testing.assert_close(model.state_dict()[name], value, atol=0, rtol=0)
    for p, grad in zip(model.parameters(), grads):
        torch.testing.assert_close(p.grad, grad, atol=0, rtol=0)
    for key, state_values in optimizer["state"].items():
        for field, value in state_values.items():
            torch.testing.assert_close(opt.state_dict()["state"][key][field], value, atol=0, rtol=0)
    assert torch.equal(torch.get_rng_state(), rng)


def test_bounded_replay_uses_historical_entry_of_first_retained_chunk():
    model, x = fixture()
    replay = ChunkReplay(model, 2)
    state, entries = None, []
    for a, b in ((0, 7), (7, 19), (19, 26)):
        entries.append(None if state is None else detach(state, clone=True))
        replay.remember(x[:, a:b], state)
        with torch.no_grad():
            _, state = model(x[:, a:b], state)
            model.rnns[0].weight_hh_l0.add_(.01)
        state = detach(state)
    assert len(replay.history) == 2
    with torch.no_grad():
        _, reference = model(x[:, 7:26], entries[1])
    assert_state(replay.refresh(), reference)


def test_frozen_weights_are_a_null_treatment_and_future_inputs_are_not_retained():
    model, x = fixture()
    replay = ChunkReplay(model, 2)
    ordinary, refreshed = None, None
    with torch.no_grad():
        for a, b in ((0, 7), (7, 19), (19, 26)):
            replay.remember(x[:, a:b], refreshed)
            pred, ordinary = model(x[:, a:b], ordinary)
            got, refreshed = model(x[:, a:b], refreshed)
            torch.testing.assert_close(got, pred, atol=1e-12, rtol=1e-11)
            refreshed = replay.refresh()
            assert_state(refreshed, ordinary)
    expected = replay.refresh()
    x[:, 26:] = 1000
    assert_state(replay.refresh(), expected)


def test_copied_inputs_and_states_survive_caller_mutation_and_reset_drops_old_sequence():
    model, x = fixture()
    with torch.no_grad():
        _, entry = model(x[:, :7])
    replay = ChunkReplay(model, 3)
    part = x[:, 7:19].clone()
    replay.remember(part, entry)
    expected = replay.refresh()
    part.fill_(200)
    for tensor in (*entry[0], *entry[1]):
        tensor.zero_()
    assert_state(replay.refresh(), expected)
    replay.reset()
    replay.remember(x[:1, 19:], None)
    with torch.no_grad():
        _, new = model(x[:1, 19:])
    assert_state(replay.refresh(), new)


def test_refresh_restores_module_modes_even_when_forward_fails(monkeypatch):
    model, x = fixture()
    model.rnns[0].eval()
    modes = [m.training for m in model.modules()]
    replay = ChunkReplay(model, 1)
    replay.remember(x[:, :5], None)

    def fail(*args, **kwargs):
        raise RuntimeError("replay failed")

    monkeypatch.setattr(model, "forward", fail)
    with pytest.raises(RuntimeError, match="replay failed"):
        replay.refresh()
    assert [m.training for m in model.modules()] == modes


@pytest.mark.parametrize("rnn,extra,chunks", [("gru", {}, -1), ("gru", {}, True),
                                              ("lstm", {}, 1), ("gru", {"dropout": .1}, 1),
                                              ("gru", {"aux": 2}, 1)])
def test_unsupported_replay_is_rejected(rnn, extra, chunks):
    cfg = ModelConfig(hidden=5, d_in=6, rnn=rnn, extra=extra)
    with pytest.raises(ValueError, match="state replay"):
        validate_state_replay(cfg, chunks)


def test_empty_history_invalid_input_and_batch_changes_are_rejected():
    model, x = fixture()
    replay = ChunkReplay(model, 1)
    with pytest.raises(ValueError, match="no consumed"):
        replay.refresh()
    with pytest.raises(ValueError, match="nonempty"):
        replay.remember(x[:, :0], None)
    replay.remember(x[:, :10], None)
    with pytest.raises(ValueError, match="reset"):
        replay.remember(x[:1, 10:], None)
