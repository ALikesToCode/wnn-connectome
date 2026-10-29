import copy
import json
import random

import numpy as np
import pytest
import torch

from connectome.model import ModelConfig, SeqModel
from connectome.train import weighted_mse
from scripts.gradient_audit import gradient_vectors
from scripts.gradient_horizon_core import audit_window, gradient_difference


def fixture(start=13, width=12, tail=4, dtype=torch.float64, device="cpu"):
    torch.manual_seed(37)
    model = SeqModel(ModelConfig(hidden=4, d_in=5, layers=2)).to(device=device, dtype=dtype)
    x = torch.randn(2, start + width + tail, 112, device=device, dtype=dtype)
    y = torch.randn(2, width, 2, device=device, dtype=dtype) * 1.8
    teacher = torch.randn_like(y) * 1.3
    p3 = torch.rand(2, width, device=device, dtype=dtype)
    return model, x, y, teacher, p3


def run(model, x, y, teacher, p3, start=13, **kwargs):
    return audit_window(model, x, y, teacher, p3, start, warmup=0, replay_step=7, **kwargs)


def test_full_retained_prefix_matches_literal_full_unroll_gradient():
    model, x, y, teacher, p3 = fixture()
    report, vectors, blocks = run(model, x, y, teacher, p3, horizons=(0, 4, 13), alpha=0.7)
    pred, _ = model(x[:, :25])
    target = 0.7 * teacher.clamp(-2, 2) + 0.3 * y.clamp(-2, 2)
    expected, expected_blocks = gradient_vectors(model, {
        "production": weighted_mse(pred[:, 13:25], y, (p3 + 0.05)[..., None], target)})
    assert blocks == expected_blocks
    torch.testing.assert_close(vectors["13"]["production"], expected["production"].cpu(),
                               atol=2e-13, rtol=2e-12)
    assert report["segmentation"] == [0, 7, 9, 13, 14, 21, 25]
    assert report["horizons"]["13"]["prediction_parity"]["max_abs"] < 1e-14
    json.dumps(report, allow_nan=False)
    assert all(value.dtype == torch.float64 and value.device.type == "cpu" and not value.requires_grad
               for gradients in vectors.values() for value in gradients.values())


def test_retained_prefix_changes_input_and_recurrent_gradients_but_not_head():
    model, x, y, teacher, p3 = fixture()
    _, vectors, blocks = run(model, x, y, teacher, p3, horizons=(13,))
    a, b = vectors["0"]["production"], vectors["13"]["production"]
    for name in ("inp", "rnns.0", "rnns.1"):
        lo, hi = blocks[name]
        assert float((a[lo:hi] - b[lo:hi]).norm()) > 1e-8
    lo, hi = blocks["head"]
    torch.testing.assert_close(a[lo:hi], b[lo:hi], atol=2e-14, rtol=2e-13)


def test_partition_gradients_and_losses_use_original_suffix_denominators():
    model, x, y, teacher, p3 = fixture(start=4, width=270, tail=0)
    report, vectors, _ = run(model, x, y, teacher, p3, start=4, horizons=(0, 4))
    expected_mass = (y.clamp(-2, 2).abs() * (p3 + 0.05)[..., None]).sum((0, 1))
    assert report["weight_sums"] == pytest.approx(expected_mass.tolist())
    for key, gradients in vectors.items():
        total = sum(gradients[name] for name in ("first64", "next192", "remainder"))
        torch.testing.assert_close(total, gradients["production"], atol=2e-13, rtol=2e-12)
        losses = report["horizons"][key]["losses"]
        assert sum(losses[k] for k in ("first64", "next192", "remainder")) == pytest.approx(losses["production"])
        assert report["horizons"][key]["partition_reconstruction"]["relative"] < 1e-12


def test_start_zero_warmup_and_repeat_are_null_controls():
    model, x, y, teacher, p3 = fixture(start=0, width=110, tail=0)
    report, vectors, _ = audit_window(model, x, y, teacher, p3, 0, horizons=(0, 12, 4000))
    assert report["effective_horizons"] == {"0": 0, "12": 0, "4000": 0}
    assert report["loss_offset"] == 99 and report["loss_rows"] == 22
    assert report["horizons"]["0"]["losses"]["first64"] == 0
    assert report["horizons"]["0"]["losses"]["remainder"] == 0
    for gradients in vectors.values():
        for name, value in gradients.items():
            torch.testing.assert_close(value, vectors["0"][name], atol=0, rtol=0)
    assert report["zero_repeat"]["prediction_parity"]["max_abs"] == 0
    assert all(record["all"]["difference_norm"] == 0 for record in report["zero_repeat"]["gradients"].values())


def test_future_inputs_and_unpassed_prefix_targets_do_not_affect_comparison():
    model, x, y, teacher, p3 = fixture()
    full_targets = torch.randn(2, x.shape[1], 2, dtype=x.dtype)
    full_targets[:, 13:25] = y
    baseline, before, _ = run(model, x, full_targets[:, 13:25], teacher, p3, horizons=(0, 13))
    full_targets[:, :13] = float("nan")
    full_targets[:, 25:] = 1e20
    x[:, 25:] = float("nan")
    after_report, after, _ = run(model, x, full_targets[:, 13:25], teacher, p3, horizons=(0, 13))
    assert after_report == baseline
    for key in before:
        for name in before[key]:
            torch.testing.assert_close(after[key][name], before[key][name], atol=0, rtol=0)
    with pytest.raises(ValueError, match="suffix"):
        run(model, x, full_targets, teacher, p3)


@pytest.mark.parametrize("fail", [False, True])
def test_audit_preserves_rng_modes_state_gradients_and_transients(monkeypatch, fail):
    model, x, y, teacher, p3 = fixture()
    model.eval()
    model.rnns[0].train()
    params = list(model.parameters())
    for p in params[::2]:
        p.grad = torch.randn_like(p)
    for name in ("aux_out", "hist_out", "lattice_feat"):
        setattr(model, name, torch.randn(2, dtype=x.dtype))
    state, modes = copy.deepcopy(model.state_dict()), [m.training for m in model.modules()]
    grads = [(p.grad, None if p.grad is None else p.grad.clone()) for p in params]
    transients = {name: getattr(model, name) for name in ("aux_out", "hist_out", "lattice_feat")}
    original_transients = {name: value.clone() for name, value in transients.items()}
    original = model.forward
    if fail:
        def broken(*args, **kwargs):
            torch.rand(3)
            np.random.rand(2)
            random.random()
            with torch.no_grad():
                params[0].add_(1)
                model.feat_mean.add_(1)
                params[0].grad.add_(1)
                model.aux_out.add_(1)
            original(*args, **kwargs)
            raise RuntimeError("injected failure")
        monkeypatch.setattr(model, "forward", broken)
    cpu_rng, numpy_rng, python_rng = torch.get_rng_state().clone(), np.random.get_state(), random.getstate()
    if fail:
        with pytest.raises(RuntimeError, match="injected failure"):
            run(model, x, y, teacher, p3, horizons=(0, 4))
    else:
        run(model, x, y, teacher, p3, horizons=(0, 4))
    torch.testing.assert_close(torch.get_rng_state(), cpu_rng, atol=0, rtol=0)
    after_numpy = np.random.get_state()
    assert after_numpy[0] == numpy_rng[0] and after_numpy[2:] == numpy_rng[2:]
    np.testing.assert_array_equal(after_numpy[1], numpy_rng[1])
    assert random.getstate() == python_rng
    assert [m.training for m in model.modules()] == modes
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, state[name], atol=0, rtol=0)
    for p, (original_grad, saved_grad) in zip(params, grads):
        assert p.grad is original_grad
        if saved_grad is not None:
            torch.testing.assert_close(p.grad, saved_grad, atol=0, rtol=0)
    for name, value in transients.items():
        assert getattr(model, name) is value
        torch.testing.assert_close(value, original_transients[name], atol=0, rtol=0)


@pytest.mark.parametrize("option,value", [
    ("horizons", (-1,)), ("horizons", (1.5,)), ("horizons", (True,)), ("horizons", 3),
    ("start", -1), ("start", True), ("alpha", float("nan")), ("alpha", 1.1),
    ("floor", -1), ("replay_step", 0), ("warmup", -1), ("warmup", 1000),
])
def test_invalid_options_raise(option, value):
    args = {"start": 13, "horizons": (0, 4), "warmup": 0, "replay_step": 7}
    args[option] = value
    with pytest.raises(ValueError):
        audit_window(*fixture(), **args)


@pytest.mark.parametrize("which", ["x", "y", "teacher", "p3", "probability", "nonfinite", "extras", "frozen"])
def test_invalid_shapes_or_models_raise(which):
    model, x, y, teacher, p3 = fixture()
    if which == "x":
        x = x[..., :-1]
    elif which == "y":
        y = y[:, :-1]
    elif which == "teacher":
        teacher = teacher[:1]
    elif which == "p3":
        p3 = p3[..., None]
    elif which == "probability":
        p3[0, 0] = 2
    elif which == "nonfinite":
        y[0, 0, 0] = float("nan")
    elif which == "extras":
        model.cfg.extra["dropout"] = 0.1
    elif which == "frozen":
        model.requires_grad_(False)
    with pytest.raises(ValueError):
        run(model, x, y, teacher, p3)


def test_zero_weights_and_gradient_difference_are_json_safe():
    model, x, y, teacher, p3 = fixture()
    y.zero_()
    report, vectors, blocks = run(model, x, y, teacher, p3, horizons=(0, 4))
    json.dumps(report, allow_nan=False)
    comparison = gradient_difference(vectors["0"]["production"], vectors["4"]["production"], blocks)
    assert comparison["all"] == {"norm_short": 0, "norm_long": 0, "difference_norm": 0,
                                 "relative_to_long": None, "cosine": None}
    with pytest.raises(ValueError):
        gradient_difference(torch.ones(2), torch.ones(3), {})
    with pytest.raises(ValueError):
        gradient_difference(torch.tensor([float("nan")]), torch.ones(1), {})
    with pytest.raises(ValueError):
        gradient_difference(torch.ones(2), torch.ones(2), {"bad": (0, 3)})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_retained_prefix_and_numerical_control():
    model, x, y, teacher, p3 = fixture(dtype=torch.float32, device="cuda")
    before = torch.cuda.get_rng_state().clone()
    report, vectors, blocks = run(model, x, y, teacher, p3, horizons=(0, 4, 13))
    torch.testing.assert_close(torch.cuda.get_rng_state(), before, atol=0, rtol=0)
    assert report["horizons"]["13"]["prediction_parity"]["max_abs"] < 2e-6
    assert report["horizons"]["13"]["partition_reconstruction"]["relative"] < 1e-5
    assert report["zero_repeat"]["gradients"]["production"]["all"]["relative_to_long"] < 1e-5
    lo, hi = blocks["rnns.0"]
    assert (vectors["0"]["production"][lo:hi] - vectors["13"]["production"][lo:hi]).norm() > 1e-8
