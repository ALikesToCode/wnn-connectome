"""Compare chunk and fixed loss normalization on one frozen forward graph."""
import math
from numbers import Integral, Real

import torch

from connectome.train import detach, weighted_mse
from scripts.gradient_audit import gradient_vectors
from scripts.gradient_horizon_core import _preserve, gradient_difference


def _finite_tensor(value, name, shape, device, dtype=None):
    if not isinstance(value, torch.Tensor) or value.shape != shape:
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    if (value.device != device or not value.is_floating_point()
            or (dtype is not None and value.dtype != dtype)):
        raise ValueError(f"{name} must have a compatible floating-point dtype and device")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain finite values")


def _state(model, state, batch, device, dtype):
    if state is None:
        return None
    if not isinstance(state, (tuple, list)) or len(state) != 2:
        raise ValueError("state must contain feature and recurrent states")
    features, recurrent = state
    if (not isinstance(features, (tuple, list)) or len(features) != 2
            or not isinstance(recurrent, (tuple, list)) or len(recurrent) != len(model.rnns)):
        raise ValueError("state must match the plain GRU feature and recurrent structure")
    shapes = ((batch, 112), (batch, len(model.cfg.ema_alphas), 112))
    for i, (value, shape) in enumerate(zip(features, shapes)):
        _finite_tensor(value, f"feature state {i}", shape, device, dtype)
    for i, value in enumerate(recurrent):
        _finite_tensor(value, f"recurrent state {i}", (1, batch, model.cfg.hidden), device, dtype)
    # Detachment defines the diagnostic boundary; cloning protects the caller's state.
    return detach(state, clone=True)


def _validate(model, x, y, teacher, p3, fixed_denominator, state, alpha, floor, lo):
    cfg = getattr(model, "cfg", None)
    if cfg is None or cfg.rnn != "gru" or cfg.extra or cfg.head_hidden:
        raise ValueError("normalizer audit requires a plain GRU with a linear head and no extras")
    if (not isinstance(model.head, torch.nn.Linear)
            or any(not isinstance(rnn, torch.nn.GRU) or rnn.dropout or rnn.bidirectional
                   or rnn.num_layers != 1 for rnn in model.rnns)):
        raise ValueError("normalizer audit requires ordinary deterministic GRU layers")
    if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in (alpha, floor)):
        raise ValueError("alpha and floor must be finite real numbers")
    if not 0 <= alpha <= 1 or floor < 0:
        raise ValueError("alpha must be in [0, 1] and floor must be nonnegative")
    if not isinstance(x, torch.Tensor) or x.ndim != 3 or not x.shape[0] or not x.shape[1] or x.shape[2] != 112:
        raise ValueError("x must have nonempty shape (batch, time, 112)")
    if isinstance(lo, bool) or not isinstance(lo, Integral) or not 0 <= lo < x.shape[1]:
        raise ValueError("lo must be an integer selecting a nonempty supervised suffix")
    parameters = list(model.parameters())
    if not parameters or not any(p.requires_grad for p in parameters):
        raise ValueError("model needs at least one trainable parameter")
    device, dtype = parameters[0].device, parameters[0].dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("normalizer audit requires float32 or float64 model parameters")
    if any(t.device != device or t.dtype != dtype for t in (*parameters, *model.buffers())):
        raise ValueError("model parameters and buffers must share a dtype and device")
    for name, value, shape in (("x", x, x.shape), ("y", y, (*x.shape[:2], 2)),
                               ("teacher", teacher, (*x.shape[:2], 2)), ("p3", p3, x.shape[:2])):
        _finite_tensor(value, name, shape, device, dtype if name == "x" else None)
    if (p3 < 0).any() or (p3 > 1).any():
        raise ValueError("p3 probabilities must be in [0, 1]")
    try:
        fixed = torch.as_tensor(fixed_denominator, device=device, dtype=dtype).detach().clone()
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError("fixed denominator must contain two finite positive values") from error
    _finite_tensor(fixed, "fixed denominator", (2,), device, dtype)
    if (fixed <= 0).any():
        raise ValueError("fixed denominator must be strictly positive")
    return fixed, _state(model, state, len(x), device, dtype)


def _losses(pred, y, teacher, p3, fixed, alpha, floor, lo):
    # Match the FP32 trainer, while retaining FP64 for literal arithmetic tests.
    p = pred[:, lo:]
    yy = y[:, lo:].to(p.dtype).clamp(-2, 2)
    target = alpha * teacher[:, lo:].to(p.dtype).clamp(-2, 2) + (1 - alpha) * yy
    row = (p3[:, lo:].to(p.dtype) + floor)[..., None]
    weight = yy.abs() * row
    mass = weight.sum((0, 1))
    numerator = (weight * (p - target).square()).sum((0, 1))
    losses = {"target0": numerator[0], "target1": numerator[1],
              "local": weighted_mse(p, yy, row, target),
              "fixed": weighted_mse(p, yy, row, target, normalizer=fixed),
              "repeat_local": weighted_mse(p, yy, row, target)}
    if not torch.isfinite(pred).all() or not all(torch.isfinite(v) for v in losses.values()):
        raise ValueError("nonfinite prediction or loss in normalizer audit")
    return losses, mass, numerator


def _norms(vector, blocks):
    return {"all": float(vector.norm()),
            **{name: float(vector[a:b].norm()) for name, (a, b) in blocks.items()}}


def _report(x, lo, mass, fixed, numerator, normalizers, losses, gradients, vectors, blocks):
    local_d, fixed_d = normalizers["local"], normalizers["fixed"]
    algebraic_losses = {"local": float((numerator / local_d).mean()),
                        "fixed": float((numerator / fixed_d).mean())}
    return {
        "batch": len(x), "suffix_width": x.shape[1], "loss_offset": int(lo),
        "loss_rows": len(x) * (x.shape[1] - lo),
        "weight_sums": mass.tolist(), "fixed_denominator": fixed.tolist(),
        "effective_local_denominator": local_d.tolist(), "effective_fixed_denominator": fixed_d.tolist(),
        "local_multipliers": (fixed_d / local_d).tolist(),
        "losses": {name: losses[name] for name in ("local", "fixed")},
        "target_numerators": numerator.tolist(),
        "gradient_norms": {name: _norms(vector, blocks) for name, vector in vectors.items()},
        "reconstruction": {name: {
            "loss_abs": abs(algebraic_losses[name] - losses[name]),
            "gradients": gradient_difference(vectors[name], gradients[name], blocks),
        } for name in ("local", "fixed")},
        "repeat_local": {"loss_abs": abs(losses["local"] - losses["repeat_local"]),
                         "gradients": gradient_difference(gradients["local"], gradients["repeat_local"], blocks)},
        "comparison": gradient_difference(vectors["local"], vectors["fixed"], blocks),
        "forward": {"calls": 1, "shared_predictions_and_state": True},
    }


def audit(model, x, y, teacher, p3, fixed_denominator, state=None, alpha=1., floor=.05, lo=0):
    """Return report, two CPU float64 vectors, block ranges, and detached next state.

    All targets and probabilities describe the same chunk as x. Only rows lo:
    contribute losses. An incoming state is detached; no prefix loss or retained
    prefix graph is included. The supplied denominator stays fixed for both targets
    and follows weighted_mse's numerical floor. No optimizer or data loading occurs.
    """
    fixed, state = _validate(model, x, y, teacher, p3, fixed_denominator, state, alpha, floor, lo)
    x = x.detach().clone()
    y, teacher, p3 = (value.detach() for value in (y, teacher, p3))
    with _preserve(model):
        pred, next_state = model(x, state)
        losses, mass, numerator = _losses(pred, y, teacher, p3, fixed, alpha, floor, lo)
        gradients, blocks = gradient_vectors(model, losses)
        if not all(torch.isfinite(v).all() for v in gradients.values()):
            raise ValueError("nonfinite parameter gradient in normalizer audit")
        gradients = {name: value.detach().cpu() for name, value in gradients.items()}
        values = {name: float(value.detach()) for name, value in losses.items()}
        normalizers = {name: value.clamp_min(1e-6).detach().double().cpu()
                       for name, value in (("local", mass), ("fixed", fixed))}
        mass, fixed, numerator = (v.detach().double().cpu() for v in (mass, fixed, numerator))
        vectors = {name: sum(gradients[f"target{k}"] / denominator[k] for k in range(2)) / 2
                   for name, denominator in normalizers.items()}
        next_state = _state(model, next_state, len(x), x.device, x.dtype)
        report = _report(x, lo, mass, fixed, numerator, normalizers, values, gradients, vectors, blocks)
    return report, vectors, blocks, next_state
