import copy
import json
import random

import numpy as np
import pytest
import torch

from connectome.model import ModelConfig, SeqModel
from connectome.train import detach
from scripts.loss_normalizer_core import audit


def fixture(dtype=torch.float64, device="cpu", ema=()):
    torch.manual_seed(43)
    model = SeqModel(ModelConfig(hidden=4, d_in=5, layers=2, ema_alphas=ema)).to(device=device, dtype=dtype)
    x = torch.randn(2, 12, 112, device=device, dtype=dtype)
    y = torch.randn(2, 12, 2, device=device, dtype=dtype) * 1.5
    teacher = torch.randn_like(y) * 1.4
    p3 = torch.rand(2, 12, device=device, dtype=dtype)
    fixed = torch.tensor([7., 31.], device=device, dtype=dtype)
    return model, x, y, teacher, p3, fixed


def flatten_gradient(model, loss, retain_graph=False):
    params = [p for p in model.parameters() if p.requires_grad]
    values = torch.autograd.grad(loss, params, retain_graph=retain_graph)
    return torch.cat([g.flatten() for g in values]).detach().double().cpu()


def state_tensors(state):
    return [*state[0], *state[1]]


def test_independent_double_precision_gradients_match_literal_losses():
    model, x, y, teacher, p3, fixed = fixture()
    report, vectors, blocks, _ = audit(model, x, y, teacher, p3, fixed, alpha=.7, floor=.13, lo=3)
    pred, _ = model(x)
    target = .7 * teacher[:, 3:].clamp(-2, 2) + .3 * y[:, 3:].clamp(-2, 2)
    weight = y[:, 3:].clamp(-2, 2).abs() * (p3[:, 3:] + .13)[..., None]
    numerator = (weight * (pred[:, 3:] - target).square()).sum((0, 1))
    local = (numerator / weight.sum((0, 1))).mean()
    fixed_loss = (numerator / fixed).mean()
    expected_local = flatten_gradient(model, local, retain_graph=True)
    expected_fixed = flatten_gradient(model, fixed_loss)
    torch.testing.assert_close(vectors["local"], expected_local, atol=2e-13, rtol=2e-12)
    torch.testing.assert_close(vectors["fixed"], expected_fixed, atol=2e-13, rtol=2e-12)
    assert report["losses"] == pytest.approx({"local": local.item(), "fixed": fixed_loss.item()})
    assert set(blocks) == {"inp", "rnns.0", "rnns.1", "head"}
    assert report["comparison"]["all"]["difference_norm"] > .01
    assert report["loss_rows"] == 18
    assert all(v.dtype == torch.float64 and v.device.type == "cpu" and not v.requires_grad for v in vectors.values())
    json.dumps(report, allow_nan=False)
    for arm in ("local", "fixed"):
        assert report["reconstruction"][arm]["loss_abs"] < 1e-14
        assert report["reconstruction"][arm]["gradients"]["all"]["relative_to_long"] < 1e-12
    assert report["repeat_local"]["loss_abs"] == 0
    assert report["repeat_local"]["gradients"]["all"]["difference_norm"] == 0


def test_each_target_keeps_its_own_full_suffix_denominator():
    model, x, y, teacher, p3, _ = fixture()
    y[0, :, 0], y[1, :, 0] = .1, 1.7
    y[..., 1] = .35
    p3[0], p3[1] = 0., .9
    weight = y[:, 4:].abs() * (p3[:, 4:] + .05)[..., None]
    fixed = weight.sum((0, 1))
    report, vectors, _, _ = audit(model, x, y, teacher, p3, fixed, lo=4)
    assert report["weight_sums"] == pytest.approx(fixed.tolist())
    torch.testing.assert_close(vectors["local"], vectors["fixed"], atol=0, rtol=0)
    assert report["local_multipliers"] == [1., 1.]
    # A single pooled denominator would incorrectly redistribute the two tasks.
    _, pooled, _, _ = audit(model, x, y, teacher, p3, fixed.mean().expand(2), lo=4)
    assert (vectors["fixed"] - pooled["fixed"]).norm() > .01


def test_warmup_targets_do_not_contribute_but_inputs_still_advance_state():
    model, x, y, teacher, p3, fixed = fixture()
    report, before, _, _ = audit(model, x, y, teacher, p3, fixed, lo=4)
    y[:, :4], teacher[:, :4], p3[:, :4] = 1000., -1000., 0.
    after_report, after, _, _ = audit(model, x, y, teacher, p3, fixed, lo=4)
    assert report == after_report
    for name in before:
        torch.testing.assert_close(before[name], after[name], atol=0, rtol=0)
    changed_x = x.clone()
    changed_x[:, :4] += 10
    _, changed, _, _ = audit(model, changed_x, y, teacher, p3, fixed, lo=4)
    assert (after["local"] - changed["local"]).norm() > 1e-5


@pytest.mark.parametrize("zero_targets", [1, 2])
def test_zero_target_mass_and_small_positive_denominators_are_json_safe(zero_targets):
    model, x, y, teacher, p3, fixed = fixture()
    y[..., :zero_targets] = 0
    fixed[0] = 1e-9
    report, vectors, _, _ = audit(model, x, y, teacher, p3, fixed)
    assert report["weight_sums"][0] == 0
    assert report["effective_local_denominator"][0] == 1e-6
    assert report["fixed_denominator"][0] == 1e-9
    assert report["effective_fixed_denominator"][0] == 1e-6
    json.dumps(report, allow_nan=False)
    if zero_targets == 2:
        assert all(torch.count_nonzero(v) == 0 for v in vectors.values())
        assert report["comparison"]["all"]["cosine"] is None
        assert report["comparison"]["all"]["relative_to_long"] is None


def test_one_forward_with_carried_state_matches_detached_literal_computation(monkeypatch):
    model, x, y, teacher, p3, fixed = fixture(ema=(.2, .5))
    _, incoming = model(x[:, :3])
    incoming_values = [v.clone() for v in state_tensors(incoming)]
    p, expected_state = model(x, detach(incoming, clone=True))
    weight = y.clamp(-2, 2).abs() * (p3 + .05)[..., None]
    expected = flatten_gradient(model, ((weight * (p - teacher.clamp(-2, 2)).square()).sum((0, 1)) / fixed).mean())
    calls, original = [], model.forward

    def forward(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result[0].detach().clone())
        return result

    monkeypatch.setattr(model, "forward", forward)
    with torch.no_grad():
        report, vectors, _, returned = audit(model, x, y, teacher, p3, fixed, state=incoming)
    assert len(calls) == 1 and report["forward"] == {"calls": 1, "shared_predictions_and_state": True}
    torch.testing.assert_close(calls[0], p, atol=0, rtol=0)
    torch.testing.assert_close(vectors["fixed"], expected, atol=2e-13, rtol=2e-12)
    for actual, want in zip(state_tensors(returned), state_tensors(expected_state)):
        torch.testing.assert_close(actual, want, atol=0, rtol=0)
        assert not actual.requires_grad and actual.grad_fn is None
        assert actual.numel() == 0 or actual.data_ptr() != want.data_ptr()
    for actual, saved in zip(state_tensors(incoming), incoming_values):
        torch.testing.assert_close(actual, saved, atol=0, rtol=0)


@pytest.mark.parametrize("fail", [False, True])
def test_preserves_parameters_buffers_gradients_modes_rng_and_caller_state(monkeypatch, fail):
    model, x, y, teacher, p3, fixed = fixture()
    _, incoming = model(x[:, :3])
    model.eval()
    model.rnns[0].train()
    parameters = list(model.parameters())
    for parameter in parameters[::2]:
        parameter.grad = torch.randn_like(parameter)
    model.aux_out, model.hist_out, model.lattice_feat = (torch.randn(2) for _ in range(3))
    saved_state = copy.deepcopy(model.state_dict())
    modes = [module.training for module in model.modules()]
    grads = [(p.grad, None if p.grad is None else p.grad.clone()) for p in parameters]
    transient = {name: (getattr(model, name), getattr(model, name).clone())
                 for name in ("aux_out", "hist_out", "lattice_feat")}
    input_values = [v.clone() for v in (x, y, teacher, p3, fixed, *state_tensors(incoming))]
    original = model.forward

    def forward(inputs, state):
        random.random()
        np.random.rand(2)
        torch.rand(2)
        result = original(inputs, state)
        if fail:
            with torch.no_grad():
                inputs.add_(1)
                state[0][0].add_(1)
                parameters[0].add_(1)
                parameters[0].grad.add_(1)
                model.feat_mean.add_(1)
                transient["aux_out"][0].add_(1)
            raise RuntimeError("injected failure")
        return result

    monkeypatch.setattr(model, "forward", forward)
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
    if fail:
        with pytest.raises(RuntimeError, match="injected failure"):
            audit(model, x, y, teacher, p3, fixed, state=incoming)
    else:
        audit(model, x, y, teacher, p3, fixed, state=incoming)
    assert random.getstate() == rng[0]
    numpy_after = np.random.get_state()
    assert numpy_after[0] == rng[1][0] and numpy_after[2:] == rng[1][2:]
    np.testing.assert_array_equal(numpy_after[1], rng[1][1])
    torch.testing.assert_close(torch.get_rng_state(), rng[2], atol=0, rtol=0)
    assert [module.training for module in model.modules()] == modes
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, saved_state[name], atol=0, rtol=0)
    for parameter, (reference, saved) in zip(parameters, grads):
        assert parameter.grad is reference
        if saved is not None:
            torch.testing.assert_close(parameter.grad, saved, atol=0, rtol=0)
    for name, (reference, saved) in transient.items():
        assert getattr(model, name) is reference
        torch.testing.assert_close(reference, saved, atol=0, rtol=0)
    for value, saved in zip((x, y, teacher, p3, fixed, *state_tensors(incoming)), input_values):
        torch.testing.assert_close(value, saved, atol=0, rtol=0)


@pytest.mark.parametrize("option,value", [
    ("alpha", -1), ("alpha", 1.1), ("alpha", float("nan")), ("alpha", True),
    ("floor", -1), ("floor", float("inf")), ("lo", -1), ("lo", 12), ("lo", .5), ("lo", True),
])
def test_invalid_options_raise(option, value):
    with pytest.raises(ValueError):
        audit(*fixture(), **{option: value})


@pytest.mark.parametrize("bad", [
    "x_shape", "x_dtype", "empty", "y_shape", "teacher_shape", "teacher_nan", "p3_shape", "p3_high",
    "p3_inf", "fixed_shape", "fixed_zero", "fixed_negative", "fixed_nan", "extras", "frozen", "state",
    "state_layers", "state_shape", "state_nan", "state_dtype",
])
def test_invalid_inputs_models_and_states_raise(bad):
    model, x, y, teacher, p3, fixed = fixture()
    _, state = model(x[:, :2])
    if bad == "x_shape":
        x = x[..., :-1]
    elif bad == "x_dtype":
        x = x.float()
    elif bad == "empty":
        x = x[:, :0]
    elif bad == "y_shape":
        y = y[:, :-1]
    elif bad == "teacher_shape":
        teacher = torch.cat([teacher, teacher], -1)
    elif bad == "teacher_nan":
        teacher[0, 0, 0] = float("nan")
    elif bad == "p3_shape":
        p3 = p3[..., None]
    elif bad == "p3_high":
        p3[0, 0] = 1.1
    elif bad == "p3_inf":
        p3[0, 0] = float("inf")
    elif bad == "fixed_shape":
        fixed = fixed[:1]
    elif bad in ("fixed_zero", "fixed_negative", "fixed_nan"):
        fixed[0] = {"fixed_zero": 0, "fixed_negative": -1, "fixed_nan": float("nan")}[bad]
    elif bad == "extras":
        model.cfg.extra["dropout"] = .1
    elif bad == "frozen":
        model.requires_grad_(False)
    elif bad == "state":
        state = (state[0],)
    elif bad == "state_layers":
        state = (state[0], state[1][:1])
    elif bad == "state_shape":
        state = ((state[0][0][:1], state[0][1]), state[1])
    elif bad == "state_nan":
        with torch.no_grad():
            state[1][0][0, 0, 0] = float("nan")
    elif bad == "state_dtype":
        state = ((state[0][0].float(), state[0][1]), state[1])
    with pytest.raises(ValueError):
        audit(model, x, y, teacher, p3, fixed, state=state)


def test_half_precision_packets_use_float32_weight_arithmetic():
    model, x, y, teacher, p3, fixed = fixture(dtype=torch.float32)
    teacher, p3 = teacher.half(), p3.half()
    report, vectors, _, _ = audit(model, x, y, teacher, p3, fixed)
    mass = (y.clamp(-2, 2).abs() * (p3.float() + .05)[..., None]).sum((0, 1))
    assert report["weight_sums"] == mass.tolist()
    assert report["reconstruction"]["local"]["gradients"]["all"]["relative_to_long"] < 2e-6
    assert vectors["fixed"].dtype == torch.float64


def test_numpy_population_denominators_are_converted_to_model_precision():
    model, x, y, teacher, p3, _ = fixture(dtype=torch.float32)
    fixed = np.array([17.141234567, 25.998765432], dtype=np.float64)
    report, vectors, _, _ = audit(model, x, y, teacher, p3, fixed)
    reference, expected, _, _ = audit(model, x, y, teacher, p3, torch.from_numpy(fixed).float())
    assert report == reference
    assert report["fixed_denominator"] == fixed.astype(np.float32).tolist()
    torch.testing.assert_close(vectors["fixed"], expected["fixed"], atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_one_graph_reconstruction_and_rng_preservation(monkeypatch):
    # The diagnostic protocol uses full FP32, including recurrent backward kernels.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    model, x, y, teacher, p3, fixed = fixture(dtype=torch.float32, device="cuda")
    before = torch.cuda.get_rng_state().clone()
    report, vectors, _, state = audit(model, x, y, teacher.half(), p3.half(), fixed, lo=2)
    torch.testing.assert_close(torch.cuda.get_rng_state(), before, atol=0, rtol=0)
    for arm in ("local", "fixed"):
        assert report["reconstruction"][arm]["gradients"]["all"]["relative_to_long"] < 1e-5
    assert report["repeat_local"]["gradients"]["all"]["relative_to_long"] < 1e-5
    assert all(v.device.type == "cpu" for v in vectors.values())
    assert all(v.device.type == "cuda" and not v.requires_grad for v in state_tensors(state))
