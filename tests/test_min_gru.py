"""Synthetic-only minGRU recurrence, causality, checkpoint and opt-in checks."""
import copy
import sys

import pytest
import torch

from connectome import train
from connectome.export import export_submission
from connectome.min_gru import MinGRU, _min_gru_log_scan, min_gru_scan
from connectome.model import ModelConfig, SeqModel


@pytest.fixture(autouse=True, scope="module")
def bounded_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def sequential(gate, value, h0):
    """Independent ordinary-space recurrence; h0 is materialized, not a preactivation."""
    h = h0
    rows = []
    for k, v in zip(gate.unbind(1), value.unbind(1)):
        candidate = torch.where(v >= 0, v + 0.5, v.sigmoid())
        h = (-k).sigmoid() * h + k.sigmoid() * candidate
        rows.append(h)
    return torch.stack(rows, 1)


def sequential_block(block, x, h0):
    gate, value = block.proj(block.norm(x)).chunk(2, -1)
    states = sequential(gate, value, h0[0])
    return block.out(states), states[:, -1].unsqueeze(0)


def check_error(name, actual, expected, atol, record_property, rtol=0):
    delta = (actual.detach().double() - expected.detach().double()).abs()
    error = delta.max().item()
    scaled = (delta / expected.detach().double().abs().clamp_min(1)).max().item()
    record_property(name, error)
    record_property(f"{name}_scaled", scaled)
    print(f" {name}={error:.9g}, scaled_error={scaled:.9g}")
    torch.testing.assert_close(actual, expected.to(actual.dtype), atol=atol, rtol=rtol)


@pytest.mark.parametrize("initial", ["zero", "positive", "mixed"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_parallel_block_outputs_and_all_gradients(initial, dtype, record_property):
    torch.manual_seed(10)
    block = MinGRU(7, 6, batch_first=True).to(dtype)
    ref = copy.deepcopy(block)
    x = torch.randn(2, 73, 7, dtype=dtype, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    h = torch.rand(1, 2, 6, dtype=dtype)
    if initial == "zero":
        h.zero_()
    elif initial == "mixed":
        h[..., ::2] = 0
    h.requires_grad_()
    hr = h.detach().clone().requires_grad_()
    y, hn = block(x, h)
    yr, hnr = sequential_block(ref, xr, hr)
    tol = 2e-6 if dtype == torch.float32 else 2e-13
    check_error("output_error", y, yr, tol, record_property)
    check_error("state_error", hn, hnr, tol, record_property)
    weights = torch.randn_like(y)
    ((y * weights).sum() + hn.sum()).backward()
    ((yr * weights).sum() + hnr.sum()).backward()
    for name, a, b in [("input", x.grad, xr.grad), ("initial", h.grad, hr.grad)] + [
        (name, p.grad, q.grad) for (name, p), q in zip(block.named_parameters(), ref.parameters())
    ]:
        assert torch.isfinite(a).all(), name
        check_error(f"{name}_gradient_error", a, b, 5 * tol, record_property, rtol=tol)


def test_zero_initial_state_has_correct_nonzero_gradient():
    gate = torch.zeros(1, 3, 2, dtype=torch.float64, requires_grad=True)
    value = torch.zeros_like(gate, requires_grad=True)
    h0 = torch.zeros(1, 2, dtype=torch.float64, requires_grad=True)
    out = min_gru_scan(gate, value, h0)
    out.sum().backward()
    torch.testing.assert_close(h0.grad, torch.full_like(h0, 0.875))
    assert torch.isfinite(gate.grad).all() and torch.isfinite(value.grad).all()
    torch.testing.assert_close(out[:, 0], torch.full_like(h0, 0.25))
    # The >=0 candidate branch has derivative 1 at exactly zero. A raw ReLU
    # in log_g would incorrectly make this derivative zero.
    torch.testing.assert_close(value.grad, torch.tensor([[[0.875, 0.875], [0.75, 0.75], [0.5, 0.5]]],
                                                       dtype=torch.float64))


@pytest.mark.parametrize("initial", ["zero", "positive"])
def test_carried_block_states_and_gradients_match_across_chunks(initial, record_property):
    torch.manual_seed(11)
    block = MinGRU(5, 8).double()
    x = torch.randn(2, 311, 5, dtype=torch.float64, requires_grad=True)
    h0 = torch.rand(1, 2, 8, dtype=torch.float64) if initial == "positive" else torch.zeros(1, 2, 8, dtype=torch.float64)
    h0.requires_grad_()
    full, full_h = block(x, h0)
    state, parts = h0, []
    for s in range(0, 311, 37):
        y, state = block(x[:, s:s + 37], state)
        parts.append(y)
    chunked = torch.cat(parts, 1)
    check_error("chunk_output_error", chunked, full, 2e-12, record_property)
    check_error("chunk_state_error", state, full_h, 2e-12, record_property)
    inputs = (x, h0, *block.parameters())
    grads = torch.autograd.grad(full.square().mean() + full_h.sum(), inputs)
    chunk_grads = torch.autograd.grad(chunked.square().mean() + state.sum(), inputs)
    for a, b in zip(grads, chunk_grads):
        torch.testing.assert_close(a, b, atol=2e-11, rtol=2e-11)


@pytest.mark.parametrize("initial", ["zero", "mixed"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_internal_chunk_carry_matches_sequential_outputs_and_gradients(initial, dtype, record_property):
    torch.manual_seed(18)
    gate = (-6 + 0.2 * torch.randn(2, 1003, 4, dtype=dtype)).requires_grad_()
    value = torch.randn_like(gate, requires_grad=True)
    h0 = torch.rand(2, 4, dtype=dtype)
    if initial == "zero":
        h0.zero_()
    else:
        h0[:, ::2] = 0
    h0.requires_grad_()
    inputs = gate, value, h0
    ref_inputs = [t.detach().clone().requires_grad_() for t in inputs]
    actual = min_gru_scan(*inputs)
    expected = sequential(*ref_inputs)
    tol = 3e-6 if dtype == torch.float32 else 2e-13
    check_error("internal_chunk_output_error", actual, expected, tol, record_property)
    # Last-row loss must backpropagate through the carry into the first chunk.
    grads = torch.autograd.grad(actual[:, -1].sum(), inputs)
    ref_grads = torch.autograd.grad(expected[:, -1].sum(), ref_inputs)
    for name, a, b in zip(("gate", "candidate", "initial"), grads, ref_grads):
        check_error(f"internal_chunk_{name}_gradient_error", a, b, 5 * tol, record_property, rtol=tol)
    assert (grads[0][:, :1000].abs() > 0).any()
    assert (grads[2] > 0).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_affine_scan_matches_preserved_log_reference(dtype, record_property):
    torch.manual_seed(19)
    gate = torch.randn(2, 137, 4, dtype=dtype, requires_grad=True)
    value = torch.randn_like(gate, requires_grad=True)
    h0 = torch.tensor([[0., 0.2, 2., 0.], [0.3, 0., 0., 1.]], dtype=dtype, requires_grad=True)
    inputs = gate, value, h0
    refs = [t.detach().clone().requires_grad_() for t in inputs]
    actual = min_gru_scan(*inputs)
    expected = _min_gru_log_scan(*refs)
    tol = 2e-6 if dtype == torch.float32 else 2e-13
    check_error("log_reference_output_error", actual, expected, tol, record_property)
    weights = torch.randn_like(actual)
    grads = torch.autograd.grad((actual * weights).sum(), inputs)
    ref_grads = torch.autograd.grad((expected * weights).sum(), refs)
    for name, a, b in zip(("gate", "candidate", "initial"), grads, ref_grads):
        check_error(f"log_reference_{name}_gradient_error", a, b, 5 * tol, record_property, rtol=tol)


@pytest.mark.parametrize("tau_max", [0, 512])
def test_full_model_prefix_chunk_and_row_parity(tau_max, record_property):
    torch.manual_seed(12)
    model = SeqModel(ModelConfig(rnn="mingru", hidden=128, d_in=128, layers=4, residual=True,
                                 extra={"min_gru_tau_max": tau_max})).eval()
    x = torch.randn(2, 1003, 112)
    with torch.no_grad():
        full, full_state = model(x)
        prefix, _ = model(x[:, :137])
        changed = x.clone()
        changed[:, 137:] = 100 * torch.randn_like(changed[:, 137:])
        changed_y, _ = model(changed)
        state, rows = None, []
        for t in range(x.shape[1]):
            y, state = model(x[:, t:t + 1], state)
            rows.append(y)
        chunk_state, chunks = None, []
        for s in range(0, x.shape[1], 1000):
            y, chunk_state = model(x[:, s:s + 1000], chunk_state)
            chunks.append(y)
    check_error("prefix_error", prefix, full[:, :137], 3e-6, record_property)
    check_error("future_perturbation_error", changed_y[:, :137], full[:, :137], 0, record_property)
    check_error("row_error", torch.cat(rows, 1), full, 3e-6, record_property)
    check_error("model_chunk_error", torch.cat(chunks, 1), full, 3e-6, record_property)
    for a, b in zip(state[1], full_state[1]):
        assert a.shape == (1, 2, 128) and a.dtype == torch.float32
        check_error("model_state_error", a, b, 3e-6, record_property)


@pytest.mark.parametrize("length", [1000, 20000])
@pytest.mark.parametrize("scale", [1., 1000.])
def test_long_scan_and_extreme_logits(length, scale, record_property):
    torch.manual_seed(13)
    gate = (torch.randn(1, length, 6) * scale).requires_grad_()
    value = (torch.randn_like(gate) * scale).requires_grad_()
    h0 = torch.tensor([[0., 0.2, 4., 1e-12, 100., 0.]], requires_grad=True)
    actual = min_gru_scan(gate, value, h0)
    with torch.no_grad():
        expected = sequential(gate.double(), value.double(), h0.double())
    check_error("long_scan_error", actual, expected, 5e-5, record_property, rtol=2e-5)
    with torch.no_grad():
        carried, parts = h0.detach(), []
        for s in range(0, length, 1000):
            part = min_gru_scan(gate[:, s:s + 1000], value[:, s:s + 1000], carried)
            parts.append(part)
            carried = part[:, -1]
        check_error("production_chunk_error", torch.cat(parts, 1), expected, 5e-5, record_property, rtol=2e-5)
    actual.mean().backward()
    assert all(torch.isfinite(t.grad).all() for t in (gate, value, h0))


@pytest.mark.parametrize("scale", [0., 1., 80., 1000.])
def test_scan_gradients_with_extreme_logits(scale, record_property):
    torch.manual_seed(17)
    gate = (torch.randn(2, 257, 4) * scale).requires_grad_()
    value = (torch.randn_like(gate) * scale).requires_grad_()
    h0 = torch.tensor([[0., 2., 0., 0.3], [1., 0., 0.2, 0.]], requires_grad=True)
    inputs = gate, value, h0
    ref_inputs = [t.detach().double().requires_grad_() for t in inputs]
    actual = min_gru_scan(*inputs)
    expected = sequential(*ref_inputs)
    weights = torch.randn_like(actual)
    grads = torch.autograd.grad((actual * weights).mean(), inputs)
    ref_grads = torch.autograd.grad((expected * weights.double()).mean(), ref_inputs)
    for name, a, b in zip(("gate", "candidate", "initial"), grads, ref_grads):
        assert torch.isfinite(a).all()
        check_error(f"extreme_{name}_gradient_error", a, b, 2e-5, record_property, rtol=2e-5)


def test_carried_state_is_not_transformed_or_clamped(record_property):
    gate = torch.tensor([[[-1000., -30., 0., 30., 1000.]]])
    value = torch.tensor([[[-1000., -30., 0., 30., 1000.]]])
    h0 = torch.tensor([[1e30, 1e-30, 0., 1e8, 1e30]], requires_grad=True)
    actual = min_gru_scan(gate, value, h0)
    expected = sequential(gate.double(), value.double(), h0.double())
    check_error("unclamped_state_error", actual, expected, 1e-5, record_property, rtol=2e-6)
    actual.sum().backward()
    assert torch.isfinite(h0.grad).all()


@pytest.mark.parametrize("tau_max", [0., 2., 512.])
def test_tau_bias_initialization(tau_max):
    torch.manual_seed(14)
    block = MinGRU(8, 16, tau_max=tau_max)
    gate_bias, candidate_bias = block.proj.bias.chunk(2)
    torch.testing.assert_close(candidate_bias, torch.zeros_like(candidate_bias))
    if tau_max:
        tau = torch.logspace(torch.log10(torch.tensor(2.)), torch.log10(torch.tensor(tau_max)), 16)
        retention = (-gate_bias.double()).sigmoid()
        torch.testing.assert_close(-1 / retention.log(), tau.double(), atol=1e-4, rtol=2e-6)
    else:
        torch.testing.assert_close(gate_bias, torch.zeros_like(gate_bias))
    assert block.norm.normalized_shape == (8,)
    assert block.out.in_features == block.out.out_features == 16


@pytest.mark.parametrize("rnn,tau", [("gru", 512), ("lstm", 512), ("mingru", -1), ("mingru", 1),
                                     ("mingru", float("nan")), ("mingru", float("inf"))])
def test_invalid_tau_config_is_rejected(rnn, tau):
    with pytest.raises(ValueError, match="min_gru_tau_max"):
        SeqModel(ModelConfig(rnn=rnn, extra={"min_gru_tau_max": tau}))


@pytest.mark.parametrize("args", [["--rnn", "gru", "--min-gru-tau-max", "512"],
                                   ["--rnn", "lstm", "--min-gru-tau-max", "512"],
                                   ["--rnn", "mingru", "--min-gru-tau-max", "1"],
                                   ["--rnn", "mingru", "--min-gru-tau-max", "nan"]])
def test_invalid_cli_flags_fail_before_gpu_or_data(monkeypatch, capsys, args):
    monkeypatch.setattr(sys, "argv", ["train", "--name", "unused", *args])
    with pytest.raises(SystemExit) as exc:
        train.main()
    assert exc.value.code == 2
    assert "min_gru_tau_max" in capsys.readouterr().err


@pytest.mark.parametrize("tau_max", [0, 512])
def test_cli_stores_tau_and_preserves_seed_without_starting_training(monkeypatch, tmp_path, tau_max):
    class StopBeforeData(Exception):
        pass

    captured = []
    def capture(cfg):
        captured.append(SeqModel(cfg))
        raise StopBeforeData

    monkeypatch.setattr(train, "SeqModel", capture)
    monkeypatch.setattr(train, "RUNS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train", "--name", "unused", "--rnn", "mingru", "--layers", "4",
                                     "--residual", "--min-gru-tau-max", str(tau_max)])
    with pytest.raises(StopBeforeData):
        train.main()
    model = captured[0]
    assert model.cfg.extra["min_gru_tau_max"] == tau_max
    assert model.cfg.rnn == "mingru" and len(model.rnns) == 4
    torch.manual_seed(0)
    expected = SeqModel(model.cfg)
    for a, b in zip(model.parameters(), expected.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("rnn", ["gru", "lstm", "mingru"])
def test_checkpoint_reconstruction_and_legacy_rnn_paths(tmp_path, rnn):
    torch.manual_seed(15)
    cfg = ModelConfig(rnn=rnn, d_in=8, hidden=8, layers=2)
    if rnn == "mingru":
        cfg.extra["min_gru_tau_max"] = 512
    model = SeqModel(cfg).eval()
    if rnn != "mingru":
        cls = torch.nn.GRU if rnn == "gru" else torch.nn.LSTM
        assert all(isinstance(m, cls) for m in model.rnns)
        # Same constructor RNG draws, parameter names and values as the original path.
        torch.manual_seed(15)
        inp = torch.nn.Linear(224, 8)
        rnns = torch.nn.ModuleList([cls(8, 8, batch_first=True) for _ in range(2)])
        head = torch.nn.Linear(8, 2)
        for module, original in [(model.inp, inp), (model.rnns, rnns), (model.head, head)]:
            assert module.state_dict().keys() == original.state_dict().keys()
            for a, b in zip(module.parameters(), original.parameters()):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
    path = tmp_path / "checkpoint.pt"
    torch.save({"config": cfg.to_json(), "state_dict": model.state_dict()}, path)
    ckpt = torch.load(path, weights_only=True)
    restored = SeqModel(ModelConfig.from_json(ckpt["config"])).eval()
    restored.load_state_dict(ckpt["state_dict"], strict=True)
    x = torch.randn(2, 37, 112)
    with torch.no_grad():
        torch.testing.assert_close(restored(x)[0], model(x)[0], atol=0, rtol=0)
    assert ModelConfig().rnn == "gru"


@pytest.mark.parametrize("ensemble", [False, True])
def test_export_explicitly_rejects_mingru_without_writing(tmp_path, ensemble):
    model = SeqModel(ModelConfig(rnn="mingru", hidden=8, d_in=8))
    models = [SeqModel(ModelConfig(hidden=8, d_in=8)), model] if ensemble else [model]
    output = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="mingru.*unsupported.*runtime"):
        export_submission(models, [1 / len(models)] * len(models), output)
    assert not output.exists()


def test_cuda_bf16_scan_and_carried_state_stay_float32(monkeypatch, record_property):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 unavailable")
    torch.cuda.set_per_process_memory_fraction(0.1)
    import connectome.min_gru as impl
    original_scan = impl.min_gru_scan
    seen = []
    def capture(gate, value, h0):
        seen.append((gate.dtype, value.dtype, h0.dtype))
        return original_scan(gate, value, h0)
    monkeypatch.setattr(impl, "min_gru_scan", capture)
    original_affine_scan = impl._affine_scan
    scan_dtypes = []
    def capture_affine_scan(a, b):
        scan_dtypes.append((a.dtype, b.dtype))
        return original_affine_scan(a, b)
    monkeypatch.setattr(impl, "_affine_scan", capture_affine_scan)
    original_logcumsumexp = torch.logcumsumexp
    reference_dtypes = []
    def capture_logcumsumexp(x, dim):
        reference_dtypes.append(x.dtype)
        return original_logcumsumexp(x, dim=dim)
    monkeypatch.setattr(torch, "logcumsumexp", capture_logcumsumexp)
    torch.manual_seed(16)
    block = MinGRU(16, 16).cuda()
    x = torch.randn(2, 1000, 16, device="cuda", requires_grad=True)
    h0 = torch.zeros(1, 2, 16, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y, state = block(x, h0)
        y2, state2 = block(x[:, :31], state)
    assert seen == [(torch.float32,) * 3, (torch.float32,) * 3]
    assert scan_dtypes == [(torch.float32, torch.float32)] * 2
    assert state.dtype == state2.dtype == torch.float32
    (y.float().square().mean() + y2.float().square().mean() + state2.mean()).backward()
    assert all(torch.isfinite(t.grad).all() for t in (x, h0, *block.parameters()))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        gate, value = block.proj(block.norm(x.detach())).chunk(2, -1)
    expected = sequential(gate.float(), value.float(), h0.detach()[0])
    check_error("bf16_state_error", state[0], expected[:, -1], 3e-6, record_property)
    reference = _min_gru_log_scan(gate.float(), value.float(), h0.detach()[0])
    check_error("bf16_log_reference_state_error", state[0], reference[:, -1], 3e-6, record_property)
    assert reference_dtypes and set(reference_dtypes) == {torch.float64}
    # Saturated gates also exercise CUDA affine-scan backward, not just CPU.
    gate = (torch.randn(2, 1000, 8, device="cuda") * 1000).requires_grad_()
    value = (torch.randn_like(gate) * 1000).requires_grad_()
    initial = torch.zeros(2, 8, device="cuda", requires_grad=True)
    extreme = original_scan(gate, value, initial)
    with torch.no_grad():
        expected = sequential(gate.double(), value.double(), initial.double())
    check_error("cuda_extreme_error", extreme, expected, 5e-5, record_property, rtol=2e-5)
    extreme.mean().backward()
    assert all(torch.isfinite(t.grad).all() for t in (gate, value, initial))
    model = SeqModel(ModelConfig(rnn="mingru", layers=4, hidden=32, d_in=32, residual=True)).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y, model_state = model(torch.randn(2, 1000, 112, device="cuda"))
    assert all(s.dtype == torch.float32 for s in model_state[1])
    y.float().square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    record_property("cuda_peak_bytes", torch.cuda.max_memory_allocated())
    print(f" cuda_peak_bytes={torch.cuda.max_memory_allocated()}")
    assert torch.cuda.max_memory_allocated() < torch.cuda.get_device_properties(0).total_memory * 0.1
