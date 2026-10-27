import copy
import sys

import pytest
import torch

from connectome.model import ModelConfig, SeqModel
from connectome.train import backward_mse_microbatches, detach, main, weighted_mse


def fixture():
    torch.manual_seed(81)
    model = SeqModel(ModelConfig(rnn="mingru", hidden=4, d_in=4, layers=2, residual=True,
                                extra={"min_gru_tau_max": 16})).double()
    x = torch.randn(7, 13, 112, dtype=torch.float64)
    scales = torch.stack([torch.linspace(0.01, 3, 7), torch.linspace(3, 0.01, 7)], -1)
    y = torch.randn(7, 13, 2, dtype=torch.float64) * scales[:, None]
    target = torch.randn_like(y) * 0.3
    row = torch.linspace(0.01, 1.5, 7, dtype=torch.float64)[:, None, None].expand(-1, 13, 1)
    weights = torch.rand_like(y) * scales[:, None]
    return model, x, y, target, row, weights


@pytest.mark.parametrize("lo", [0, 5])
@pytest.mark.parametrize("use_row", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_microbatch_loss_gradients_and_compact_state_match_full_batch(lo, use_row, override):
    full, x, y, target, row, weights = fixture()
    micro = copy.deepcopy(full)
    row = row if use_row else None
    weights = weights if override else None
    pred, expected_state = full(x)
    expected = weighted_mse(pred[:, lo:], y[:, lo:], None if row is None else row[:, lo:],
                            target[:, lo:], None if weights is None else weights[:, lo:])
    expected.backward()
    actual, states = backward_mse_microbatches(micro, x, y, 3, row_w=row, target=target, weight_y=weights, lo=lo)
    torch.testing.assert_close(actual, expected.detach(), atol=1e-12, rtol=1e-12)
    assert not actual.requires_grad and len(states) == 3
    for a, b in zip(full.parameters(), micro.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-11, rtol=1e-10)
    for j, state in enumerate(states):
        start, stop = j * 3, min(j * 3 + 3, len(x))
        for got, want in zip(state[0], expected_state[0]):
            torch.testing.assert_close(got, want[start:stop], atol=1e-12, rtol=1e-12)
        for got, want in zip(state[1], expected_state[1]):
            torch.testing.assert_close(got, want[:, start:stop], atol=1e-12, rtol=1e-12)
            assert not got.requires_grad
            assert got.untyped_storage().nbytes() == got.numel() * got.element_size()


def test_chunk_carry_and_one_optimizer_update_per_original_chunk():
    full, x, y, target, row, weights = fixture()
    micro = copy.deepcopy(full)
    opts = [torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.0001) for m in (full, micro)]
    full_state = micro_state = None
    for _ in range(3):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        pred, full_state = full(x, full_state)
        loss = weighted_mse(pred, y, row, target, weights)
        loss.backward()
        got, micro_state = backward_mse_microbatches(micro, x, y, 3, micro_state, row, target, weights)
        torch.testing.assert_close(got, loss.detach(), atol=1e-11, rtol=1e-11)
        for model, opt in zip((full, micro), opts):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        full_state = detach(full_state)
        for a, b in zip(full.parameters(), micro.parameters()):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
    for opt in opts:
        assert all(int(s["step"]) == 3 for s in opt.state.values())


def test_warmup_only_chunk_advances_state_without_gradient_or_loss():
    full, x, y, _, _, _ = fixture()
    micro = copy.deepcopy(full)
    with torch.no_grad():
        _, full_state = full(x)
    loss, states = backward_mse_microbatches(micro, x, y, 3, lo=99)
    assert loss is None and all(p.grad is None for p in micro.parameters())
    pred, _ = full(x, full_state)
    expected = weighted_mse(pred, y)
    expected.backward()
    got, _ = backward_mse_microbatches(micro, x, y, 3, states)
    torch.testing.assert_close(got, expected.detach(), atol=1e-12, rtol=1e-12)
    for a, b in zip(full.parameters(), micro.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-11, rtol=1e-10)


def test_zero_weight_target_stays_finite():
    full, x, y, _, row, _ = fixture()
    y[..., 0] = 0
    micro = copy.deepcopy(full)
    expected = weighted_mse(full(x)[0], y, row)
    expected.backward()
    got, _ = backward_mse_microbatches(micro, x, y, 3, row_w=row)
    torch.testing.assert_close(got, expected.detach(), atol=1e-12, rtol=1e-12)
    for a, b in zip(full.parameters(), micro.parameters()):
        assert torch.isfinite(b.grad).all()
        torch.testing.assert_close(a.grad, b.grad, atol=1e-11, rtol=1e-10)


@pytest.mark.parametrize("size,lo", [(0, 0), (-1, 0), (3, -1)])
def test_invalid_microbatch_inputs(size, lo):
    model, x, y, *_ = fixture()
    with pytest.raises(ValueError):
        backward_mse_microbatches(model, x, y, size, lo=lo)
    with pytest.raises(ValueError, match="state count"):
        backward_mse_microbatches(model, x, y, 3, state=[])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_fp32_microbatch_gradient_equivalence():
    full, x, y, target, row, weights = fixture()
    full = full.float().cuda()
    micro = copy.deepcopy(full)
    x, y, target, row, weights = [t.float().cuda() for t in (x, y, target, row, weights)]
    expected = weighted_mse(full(x)[0][:, 5:], y[:, 5:], row[:, 5:], target[:, 5:], weights[:, 5:])
    expected.backward()
    actual, _ = backward_mse_microbatches(micro, x, y, 3, row_w=row, target=target, weight_y=weights, lo=5)
    torch.testing.assert_close(actual, expected.detach(), atol=2e-6, rtol=2e-5)
    for a, b in zip(full.parameters(), micro.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("options", [
    ["--micro-batch", "-1"], ["--micro-batch", "129"], ["--micro-batch", "2"],
    ["--rnn", "mingru", "--micro-batch", "2", "--loss", "corr"],
    ["--rnn", "mingru", "--micro-batch", "2", "--amp", "bf16"],
    ["--rnn", "mingru", "--micro-batch", "2", "--aux", "1"],
    ["--rnn", "mingru", "--micro-batch", "2", "--hist-bins", "8"],
    ["--rnn", "mingru", "--micro-batch", "2", "--dropout", "0.1"],
])
def test_unsupported_cli_modes_fail_before_work(options, monkeypatch, tmp_path):
    out = tmp_path / "not-created"
    monkeypatch.setattr(sys, "argv", ["train", "--name", str(out), *options])
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2 and not out.exists()
