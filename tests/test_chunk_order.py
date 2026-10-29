"""Ordering changes preserve examples, objective, schedule and causal prefix state."""
import copy
import math
from collections import Counter

import numpy as np
import pytest
import torch

from connectome import chunk_order as order
from connectome.model import ModelConfig, SeqModel
from connectome.train import detach, optimizer_step_count, weighted_mse


def model():
    torch.manual_seed(3015)
    result = SeqModel(ModelConfig(d_in=5, hidden=5, layers=2))
    with torch.no_grad():
        result.feat_mean.copy_(torch.linspace(-.3, .3, 224))
        result.feat_std.copy_(torch.linspace(.8, 1.2, 224))
    return result


def host_batches(count=6, length=11, batch=2):
    rng = torch.Generator().manual_seed(1500)
    result = []
    for _ in range(count):
        result.append((torch.randn(batch, length, 112, generator=rng),
                       3 * torch.randn(batch, length, 2, generator=rng),
                       torch.rand(batch, length, generator=rng).half(),
                       3 * torch.randn(batch, length, 2, generator=rng).half()))
    return result


def batches(host):
    return [order.make_batch(*entry, "cpu") for entry in host]


def legacy_epoch(candidate, host, optimizer, scheduler, chunk, warmup):
    """Literal ordinary path from connectome.train, with unrelated branches omitted."""
    losses, rates = [], []
    candidate.train()
    for x, y, p3, packet in host:
        state = None
        target = 1. * packet.float().clamp(-2, 2) + 0. * y.clamp(-2, 2)
        row_w = (p3.float() + .05) ** 1.
        for start in range(0, x.shape[1], chunk):
            xc, yc = x[:, start:start + chunk], y[:, start:start + chunk]
            lo = max(0, warmup - start)
            optimizer.zero_grad(set_to_none=True)
            prediction, state = candidate(xc, state)
            prediction = prediction.float()
            if lo >= xc.shape[1]:
                state = detach(state)
                continue
            loss = weighted_mse(prediction[:, lo:], yc[:, lo:],
                                row_w[:, start + lo:start + chunk, None],
                                target[:, start + lo:start + chunk])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1.)
            rates.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
            state = detach(state)
            losses.append(loss.item())
    return losses, rates


def test_base_matches_literal_legacy_updates_weights_loss_and_learning_rates():
    original = model()
    candidate = copy.deepcopy(original)
    host = host_batches()
    total, warm = 24, max(1, int(24 * .3))
    opt = torch.optim.AdamW(original.parameters(), lr=.002, weight_decay=.0001, betas=(.9, .99))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1., (s + 1) / warm) * .5 * (1 + math.cos(math.pi * min(1., s / total))))
    new_opt, new_sched = order.make_optimizer(candidate, total, warmup_frac=.3)
    for _ in range(2):
        losses, rates = legacy_epoch(original, host, opt, scheduler, chunk=4, warmup=5)
        receipts = []
        outcome = order.train_epoch(candidate, iter(batches(host)), new_opt, new_sched, arm="base",
                                    chunk=4, warmup=5, prefix_chunk=3, on_step=receipts.append)
        assert [item["loss"] for item in receipts] == losses
        assert [item["used_lr"] for item in receipts] == rates
        assert outcome["steps"] == 12 and outcome["chunks"] == 18 and outcome["prefix_rows"] == 0
        assert outcome["train_loss"] == sum(losses) / len(losses)
        for name, value in original.state_dict().items():
            torch.testing.assert_close(candidate.state_dict()[name], value, rtol=0, atol=0)
    assert new_sched.last_epoch == scheduler.last_epoch == 24
    assert new_sched.get_last_lr() == scheduler.get_last_lr() == [0.]


def test_two_permutations_and_complete_batch_dropping_match_legacy_for_every_epoch():
    left, right = np.random.default_rng(2), np.random.default_rng(2)
    ids = np.arange(10051)
    for _ in range(6):
        perm = left.permutation(ids)
        jobs = [perm[i:i + 128] for i in range(0, len(perm) - 128 + 1, 128)]
        expected = [jobs[i] for i in left.permutation(len(jobs))]
        actual = order.epoch_batches(ids, 128, right)
        assert len(actual) == 78
        assert all(np.array_equal(a, b) for a, b in zip(actual, expected, strict=True))
        assert len(np.unique(np.concatenate(actual))) == 9984
    assert optimizer_step_count([10051], 128, 1000, 6, 20000, 99) == 9360


def test_interleave_tail_pool_and_partial_final_chunk_cover_every_job_once():
    blocked = list(order.chunk_schedule(78, 20000, 1000, "base"))
    assert blocked == list(order.chunk_schedule(78, 20000, 1000, "refresh"))
    interleaved = list(order.chunk_schedule(78, 20000, 1000, "interleave"))
    assert Counter(blocked) == Counter(interleaved)
    assert interleaved[:8] == [(b, s, s + 1000) for s in (0, 1000) for b in range(4)]
    assert interleaved[-40:] == [(b, s, s + 1000) for s in range(0, 20000, 1000) for b in (76, 77)]
    assert list(order.chunk_schedule(2, 5, 3, "interleave")) == [(0, 0, 3), (1, 0, 3), (0, 3, 5), (1, 3, 5)]


def test_prefix_replay_uses_current_weights_all_raw_history_and_no_future_or_graph():
    candidate = model().double()
    x = host_batches(count=1)[0][0].double().requires_grad_()
    before = order.refresh_prefix(candidate, x, 9, chunk=4)
    with torch.no_grad():
        candidate.inp.weight.add_(.3)
        _, direct = candidate(x[:, :9])
    after = order.refresh_prefix(candidate, x, 9, chunk=4)
    assert candidate.training
    assert not torch.equal(before[1][0], after[1][0])
    assert torch.equal(after[0][0], x[:, 8])
    for expected, actual in zip((*direct[0], *direct[1]), (*after[0], *after[1]), strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-15, rtol=2e-14)
        assert actual.grad_fn is None and not actual.requires_grad
    changed = x.detach().clone()
    changed[:, 9:] += 100
    unseen = order.refresh_prefix(candidate, changed, 9, chunk=4)
    for a, b in zip((*after[0], *after[1]), (*unseen[0], *unseen[1]), strict=True):
        assert torch.equal(a, b)
    assert order.refresh_prefix(candidate, x, 0) is None
    # A suffix's gradient cannot reach the prefix through the refreshed state.
    prediction, _ = candidate(x[:, 9:], after)
    prediction.square().sum().backward()
    assert torch.equal(x.grad[:, :9], torch.zeros_like(x.grad[:, :9]))
    assert x.grad[:, 9:].norm() > 0


@pytest.mark.parametrize("arm", order.ARMS)
def test_epoch_targets_weights_rows_and_learning_rates_are_the_same_multiset(arm, monkeypatch):
    host = host_batches()
    candidate = model()
    opt, scheduler = order.make_optimizer(candidate, 12)
    observed = []

    def capture(prediction, y, row_w, target):
        observed.extend(zip(y.flatten().tolist(), row_w.expand_as(y).flatten().tolist(), target.flatten().tolist()))
        return weighted_mse(prediction, y, row_w, target)

    monkeypatch.setattr(order, "weighted_mse", capture)
    events = []
    result = order.train_epoch(candidate, batches(host), opt, scheduler, arm=arm, chunk=4,
                               warmup=5, prefix_chunk=3, on_step=events.append)
    expected = []
    for _, labels, p3, packet in host:
        weights = (p3.float() + .05)[..., None].expand_as(labels)
        target = packet.float().clamp(-2, 2)
        expected.extend(zip(labels[:, 5:].flatten().tolist(), weights[:, 5:].flatten().tolist(),
                            target[:, 5:].flatten().tolist()))
    assert Counter(observed) == Counter(expected)
    assert result["supervised_rows"] == 6 * 2 * 6 and result["target_elements"] == len(expected)
    assert result["batches"] == 6 and result["chunks"] == 18 and result["steps"] == 12
    assert result["prefix_rows"] == (0 if arm == "base" else 6 * 2 * (4 + 8))
    assert [(e["batch"], e["start"], e["stop"]) for e in events] == [
        entry for entry in order.chunk_schedule(6, 11, 4, arm) if entry[2] > 5]
    expected_rates = [.002 * (.5 * (1 + math.cos(math.pi * (step / 12)))) for step in range(12)]
    assert [event["used_lr"] for event in events] == expected_rates


@pytest.mark.parametrize("arm", ["refresh", "interleave"])
def test_replay_calls_never_mix_sequence_state_or_enable_prefix_gradients(arm):
    candidate = model()
    host = host_batches()
    for index, (x, *_rest) in enumerate(host):
        x[..., 0] = index * 100 + torch.arange(x.shape[1])
    calls = []

    def capture(_module, values):
        x, state = values
        calls.append((x[0, :, 0].tolist(), torch.is_grad_enabled(), state is None))
        if state is not None:
            assert state[0][0][0, 0].item() == x[0, 0, 0].item() - 1
            assert all(value.grad_fn is None for value in (*state[0], *state[1]))

    handle = candidate.register_forward_pre_hook(capture)
    opt, scheduler = order.make_optimizer(candidate, 12)
    try:
        order.train_epoch(candidate, batches(host), opt, scheduler, arm=arm, chunk=4,
                          warmup=5, prefix_chunk=3)
    finally:
        handle.remove()
    expected = []
    for batch, start, stop in order.chunk_schedule(6, 11, 4, arm):
        if stop > 5:
            for offset in range(0, start, 3):
                expected.append(([batch * 100 + r for r in range(offset, min(offset + 3, start))],
                                 False, offset == 0))
        expected.append(([batch * 100 + r for r in range(start, stop)], True, start == 0))
    assert calls == expected


@pytest.mark.parametrize("arguments", [(0, 4, 2, "base"), (2, 0, 2, "base"),
                                        (2, 4, 0, "base"), (2, 4, 2, "unknown")])
def test_invalid_schedule_rejected(arguments):
    with pytest.raises(ValueError):
        list(order.chunk_schedule(*arguments))


@pytest.mark.parametrize("ids", [[], [0], [0, 0], [-1, 0], [1., 2.], [[0, 1]]])
def test_invalid_fitting_ids_rejected(ids):
    with pytest.raises(ValueError):
        order.epoch_batches(ids, 2, np.random.default_rng(0))


@pytest.mark.parametrize("change", [{"arm": "unknown"}, {"chunk": 0}, {"prefix_chunk": 0},
                                   {"pool_size": 0}, {"warmup": -1}, {"clip": 0}, {"clip": float("nan")}])
def test_invalid_epoch_options_rejected(change):
    candidate = model()
    opt, scheduler = order.make_optimizer(candidate, 1)
    with pytest.raises(ValueError):
        order.train_epoch(candidate, [], opt, scheduler, **({"arm": "base"} | change))


def test_empty_warmup_only_malformed_or_nonfinite_batches_fail():
    for items, warmup in (([], 0), (batches(host_batches(1)), 11)):
        candidate = model()
        opt, scheduler = order.make_optimizer(candidate, 1)
        with pytest.raises(ValueError):
            order.train_epoch(candidate, items, opt, scheduler, arm="base", warmup=warmup)
    malformed = batches(host_batches(1))[0]
    with pytest.raises(ValueError, match="float32"):
        order.TrainingBatch(malformed.x.double(), malformed.y, malformed.row_w, malformed.target).validate()
    malformed.target.fill_(float("nan"))
    candidate = model()
    opt, scheduler = order.make_optimizer(candidate, 1)
    with pytest.raises(ValueError, match="nonfinite"):
        order.train_epoch(candidate, [malformed], opt, scheduler, arm="base", warmup=0)
    assert scheduler.last_epoch == 0


def test_nonfinite_gradient_fails_before_optimizer_or_scheduler_update():
    candidate = model()
    before = copy.deepcopy(candidate.state_dict())
    handle = next(candidate.parameters()).register_hook(lambda gradient: gradient * float("nan"))
    opt, scheduler = order.make_optimizer(candidate, 1)
    try:
        with pytest.raises(ValueError, match="nonfinite chunk gradient"):
            order.train_epoch(candidate, batches(host_batches(1)), opt, scheduler, arm="base", warmup=0)
    finally:
        handle.remove()
    assert scheduler.last_epoch == 0 and not opt.state
    assert all(torch.equal(value, before[name]) for name, value in candidate.state_dict().items())


def test_interleaved_pool_rejects_inconsistent_lengths_and_data_gradients():
    candidate = model()
    opt, scheduler = order.make_optimizer(candidate, 1)
    with pytest.raises(ValueError, match="same length"):
        order.train_epoch(candidate, batches(host_batches(1) + host_batches(1, length=12)),
                          opt, scheduler, arm="interleave", warmup=0)
    data = batches(host_batches(1))[0]
    data.x.requires_grad_()
    with pytest.raises(ValueError, match="must not require gradients"):
        data.validate()
    assert scheduler.last_epoch == 0


@pytest.mark.parametrize("stop,chunk", [(-1, 3), (12, 3), (1.5, 3), (2, 0)])
def test_invalid_prefix_bounds_rejected(stop, chunk):
    with pytest.raises(ValueError):
        order.refresh_prefix(model(), host_batches(1)[0][0], stop, chunk)


@pytest.mark.parametrize("kwargs", [{"total_steps": 0}, {"lr": 0}, {"wd": -.1},
                                   {"warmup_frac": 2}, {"lr": float("inf")}])
def test_invalid_optimizer_recipe_rejected(kwargs):
    with pytest.raises(ValueError):
        order.make_optimizer(model(), **({"total_steps": 2} | kwargs))
