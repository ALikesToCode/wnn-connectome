"""Frozen-weight gradient comparisons with an identical supervised suffix.

All arms use the same forward segmentation and numerical entry states. Only the
point where parameter derivatives stop changes; no optimizer step occurs here.
"""
import math
import random
from contextlib import contextmanager
from itertools import pairwise
from numbers import Integral

import numpy as np
import torch

from connectome.train import detach, weighted_mse
from scripts.gradient_audit import cosine, gradient_vectors

_TRANSIENT = ("aux_out", "hist_out", "lattice_feat")
_MISSING = object()


def _difference(short, long):
    ns, nl = float(short.norm()), float(long.norm())
    difference = float((short - long).norm())
    if not all(math.isfinite(v) for v in (ns, nl, difference)):
        raise ValueError("gradient comparison overflowed")
    return {"norm_short": ns, "norm_long": nl, "difference_norm": difference,
            "relative_to_long": None if nl == 0 else difference / nl,
            "cosine": cosine(short, long)}


def gradient_difference(short, long, blocks):
    """Compare signed parameter vectors globally and by contiguous parameter block."""
    if short.ndim != 1 or short.shape != long.shape:
        raise ValueError("gradient vectors must have identical one-dimensional shapes")
    if not torch.isfinite(short).all() or not torch.isfinite(long).all():
        raise ValueError("gradient vectors must be finite")
    if any(not 0 <= a < b <= short.numel() for a, b in blocks.values()):
        raise ValueError("gradient blocks must be nonempty valid vector ranges")
    return {"all": _difference(short, long),
            **{name: _difference(short[a:b], long[a:b]) for name, (a, b) in blocks.items()}}


def _restore_tensor(tensor, saved):
    # Avoid incrementing version counters for the normal, non-mutating path.
    if not torch.equal(tensor, saved):
        tensor.copy_(saved)


@contextmanager
def _preserve(model):
    modes = [(module, module.training) for module in model.modules()]
    tensors = [(v, v.detach().clone()) for v in (*model.parameters(), *model.buffers())]
    grads = [(p, p.grad, None if p.grad is None else p.grad.detach().clone()) for p in model.parameters()]
    transient = {name: getattr(model, name, _MISSING) for name in _TRANSIENT}
    transient_values = {name: value.detach().clone() for name, value in transient.items()
                        if isinstance(value, torch.Tensor)}
    devices = sorted({v.device.index for v, _ in tensors if v.device.type == "cuda"})
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices), torch.enable_grad():
            model.train()
            yield
    finally:
        with torch.no_grad():
            for tensor, saved in tensors:
                _restore_tensor(tensor, saved)
            for parameter, original, saved in grads:
                parameter.grad = original
                if saved is not None:
                    _restore_tensor(original, saved)
            for name, value in transient.items():
                if value is _MISSING:
                    if hasattr(model, name):
                        delattr(model, name)
                else:
                    setattr(model, name, value)
                    if name in transient_values:
                        _restore_tensor(value, transient_values[name])
        for module, mode in modes:
            module.training = mode
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _validate(model, x, y, teacher, p3, start, horizons, alpha, floor, warmup, replay_step):
    cfg = model.cfg
    if cfg.rnn != "gru" or cfg.extra or cfg.head_hidden:
        raise ValueError("gradient horizon audit requires a plain GRU with a linear head and no extras")
    start, warmup = _integer(start, "start"), _integer(warmup, "warmup")
    replay_step = _integer(replay_step, "replay_step", 1)
    try:
        horizons = sorted({0, *(_integer(h, "horizon") for h in horizons)})
    except TypeError as error:
        raise ValueError("horizons must be an iterable of nonnegative integers") from error
    if not math.isfinite(alpha) or not 0 <= alpha <= 1 or not math.isfinite(floor) or floor < 0:
        raise ValueError("alpha must be in [0, 1] and floor must be finite and nonnegative")
    if x.ndim != 3 or not x.shape[0] or x.shape[2] != 112:
        raise ValueError("x must have nonempty shape (batch, time, 112)")
    if (y.ndim != 3 or y.shape[0] != len(x) or not y.shape[1] or y.shape[2] != 2
            or teacher.shape != y.shape or p3.shape != y.shape[:2]):
        raise ValueError("y, teacher and p3 must describe only the same nonempty supervised suffix")
    end = start + y.shape[1]
    lo = max(0, warmup - start)
    if end > x.shape[1] or lo >= y.shape[1]:
        raise ValueError("suffix must fit x and contain post-warmup supervised rows")
    parameters = list(model.parameters())
    if not parameters or not any(p.requires_grad for p in parameters):
        raise ValueError("model needs at least one trainable parameter")
    device, dtype = parameters[0].device, parameters[0].dtype
    if x.dtype != dtype or any(t.device != device for t in (*parameters, *model.buffers(), x, y, teacher, p3)):
        raise ValueError("model and inputs must share a device, and x must match the model dtype")
    for name, value in (("x prefix", x[:, :end]), ("y", y), ("teacher", teacher), ("p3", p3)):
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f"{name} must contain finite floating-point values")
    if (p3 < 0).any() or (p3 > 1).any():
        raise ValueError("p3 probabilities must be in [0, 1]")
    return start, end, lo, horizons, replay_step


def _entry_states(model, x, points, start):
    cache, state = {0: None}, None
    with torch.no_grad():
        for a, b in pairwise(points):
            if a >= start:
                break
            _, state = model(x[:, a:b], state)
            state = detach(state, clone=True)
            cache[b] = state
    return cache


def _losses(pred, y, teacher, p3, alpha, floor, lo):
    pred, yy = pred[:, lo:], y[:, lo:].clamp(-2, 2)
    target = alpha * teacher[:, lo:].clamp(-2, 2) + (1 - alpha) * yy
    row = (p3[:, lo:] + floor)[..., None]
    denominator = (yy.abs() * row).sum((0, 1))
    losses = {"production": weighted_mse(pred, yy, row, target, normalizer=denominator),
              "label_proxy": weighted_mse(pred, yy, row, normalizer=denominator)}
    positions = torch.arange(lo, y.shape[1], device=pred.device)
    for name, selected in (("first64", positions < 64),
                           ("next192", (positions >= 64) & (positions < 256)),
                           ("remainder", positions >= 256)):
        losses[name] = weighted_mse(pred, yy, row * selected[None, :, None], target,
                                    normalizer=denominator)
    return losses, denominator


def _arm(model, x, points, cache, start, horizon, y, teacher, p3, alpha, floor, lo):
    cut = start - min(horizon, start)
    entry = cache[cut]
    state = None if entry is None else detach(entry, clone=True)
    predictions = []
    for a, b in pairwise(points):
        if a < cut:
            continue
        pred, state = model(x[:, a:b], state)
        if a >= start:
            predictions.append(pred)
    pred = torch.cat(predictions, dim=1)
    losses, denominator = _losses(pred, y, teacher, p3, alpha, floor, lo)
    if not torch.isfinite(pred).all() or not all(torch.isfinite(loss) for loss in losses.values()):
        raise ValueError("nonfinite prediction or loss in horizon audit")
    vectors, blocks = gradient_vectors(model, losses)
    if not all(torch.isfinite(v).all() for v in vectors.values()):
        raise ValueError("nonfinite parameter gradient in horizon audit")
    return (pred.detach().cpu(), {name: float(loss.detach()) for name, loss in losses.items()},
            {name: value.detach().cpu() for name, value in vectors.items()}, blocks,
            denominator.detach().cpu().tolist())


def _parity(value, reference):
    delta = (value.double() - reference.double()).abs()
    return {"max_abs": float(delta.max()), "rms": float(delta.square().mean().sqrt())}


def _partition(vectors):
    production = vectors["production"]
    error = sum(vectors[k] for k in ("first64", "next192", "remainder")) - production
    absolute, norm = float(error.norm()), float(production.norm())
    return {"absolute": absolute, "relative": absolute / norm if norm else (0.0 if absolute == 0 else None)}


def audit_window(model, x, y, teacher, p3, start, horizons=(0, 64, 256, 1000, 4000),
                 alpha=1.0, floor=0.05, warmup=99, replay_step=1000):
    """Return JSON-safe diagnostics, CPU float64 gradient vectors, and block ranges.

    y/teacher/p3 contain only the suffix beginning at start. Partition names refer
    to original suffix positions 0:64, 64:256, and 256:; warmup rows are excluded.
    The longest horizon remains a finite reference, not a full-gradient guarantee.
    """
    start, end, lo, horizons, replay_step = _validate(
        model, x, y, teacher, p3, start, horizons, alpha, floor, warmup, replay_step)
    effective = {str(h): min(h, start) for h in horizons}
    points = sorted({0, start, end, *range(0, end, replay_step),
                     *(start - h for h in effective.values())})
    x, y, teacher, p3 = (value.detach() for value in (x, y, teacher, p3))
    with _preserve(model):
        cache = _entry_states(model, x, points, start)
        outputs = {str(h): _arm(model, x, points, cache, start, h, y, teacher, p3, alpha, floor, lo)
                   for h in horizons}
        repeat = _arm(model, x, points, cache, start, 0, y, teacher, p3, alpha, floor, lo)
    reference, baseline = str(horizons[-1]), outputs["0"]
    blocks = baseline[3]
    vectors = {key: value[2] for key, value in outputs.items()}
    records = {}
    for key, (pred, losses, grads, _, _) in outputs.items():
        records[key] = {
            "effective_horizon": effective[key], "losses": losses,
            "prediction_parity": _parity(pred, baseline[0]),
            "loss_parity": {name: abs(value - baseline[1][name]) for name, value in losses.items()},
            "gradient_norms": {name: {"all": float(v.norm()),
                **{block: float(v[a:b].norm()) for block, (a, b) in blocks.items()}}
                for name, v in grads.items()},
            "partition_reconstruction": _partition(grads),
            "vs_zero": {name: gradient_difference(baseline[2][name], v, blocks) for name, v in grads.items()},
            "vs_longest": {name: gradient_difference(v, vectors[reference][name], blocks)
                           for name, v in grads.items()},
        }
    report = {
        "start": start, "suffix_width": y.shape[1], "loss_offset": lo,
        "loss_rows": len(x) * (y.shape[1] - lo), "requested_horizons": horizons,
        "effective_horizons": effective, "segmentation": points,
        "weight_sums": baseline[4], "reference_horizon": reference, "horizons": records,
        "zero_repeat": {"prediction_parity": _parity(repeat[0], baseline[0]),
            "loss_parity": {name: abs(value - baseline[1][name]) for name, value in repeat[1].items()},
            "gradients": {name: gradient_difference(baseline[2][name], v, blocks)
                          for name, v in repeat[2].items()}},
    }
    return report, vectors, blocks
