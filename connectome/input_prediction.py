"""Training-only future-input innovations and a detachable recurrent auxiliary head.

Targets are horizon-major: each horizon contributes all raw input channels. Their
normalizer is RMS about zero, not a centered standard deviation. The production
predictor and its checkpoint format never acquire the auxiliary head.
"""
from __future__ import annotations

from itertools import pairwise
from numbers import Integral

import torch
from torch import nn

HORIZONS = (16, 64, 256)


def validate_horizons(horizons):
    values = tuple(horizons)
    if (not values or any(isinstance(h, bool) or not isinstance(h, Integral) or h <= 0 for h in values)
            or any(a >= b for a, b in pairwise(values))):
        raise ValueError("horizons must be positive, unique, sorted integers")
    return tuple(int(h) for h in values)


def eligible_bounds(length, horizons=HORIZONS, warmup=99):
    """Half-open common row range; every horizon has a complete future window."""
    horizons = validate_horizons(horizons)
    if (isinstance(length, bool) or not isinstance(length, Integral)
            or isinstance(warmup, bool) or not isinstance(warmup, Integral)
            or warmup < 0 or length - horizons[-1] <= warmup):
        raise ValueError("sequence must contain eligible rows after warmup and before the longest horizon")
    return int(warmup), int(length - horizons[-1])


@torch.no_grad()
def innovation_targets(x, start, stop, horizons=HORIZONS):
    """Return mean(X[t+1:t+h+1])-X[t] for start <= t < stop, as detached FP32.

    Only the requested chunk and its future extension are converted and summed;
    unrelated sequence prefixes and suffixes are not read. A local anchor avoids
    cumulative-sum cancellation when raw levels are large relative to innovations.
    """
    horizons = validate_horizons(horizons)
    if (not isinstance(x, torch.Tensor) or x.ndim != 3 or min(x.shape) <= 0
            or not x.is_floating_point()):
        raise ValueError("x must be a nonempty floating (batch, rows, channels) tensor")
    if (any(isinstance(v, bool) or not isinstance(v, Integral) for v in (start, stop))
            or not 0 <= start < stop <= x.shape[1] - horizons[-1]):
        raise ValueError("target row bounds must leave complete future windows")
    block = x[:, start:stop + horizons[-1]].detach().double()
    if not torch.isfinite(block).all():
        raise ValueError("requested input window must be finite")
    relative = block - block[:, :1]
    prefix = torch.cat([torch.zeros_like(relative[:, :1]), relative.cumsum(1)], 1)
    count = stop - start
    prior = prefix[:, 1:count + 1]
    current = relative[:, :count]
    targets = torch.stack([(prefix[:, h + 1:h + count + 1] - prior) / h - current
                           for h in horizons], 2).flatten(2).float()
    if not torch.isfinite(targets).all():
        raise ValueError("innovation targets must remain finite in float32")
    return targets


class InnovationStats:
    """Merge raw target blocks in FP64; callers supply fitting-only rows."""

    def __init__(self, channels=112, horizons=HORIZONS):
        if isinstance(channels, bool) or not isinstance(channels, Integral) or channels < 1:
            raise ValueError("channels must be a positive integer")
        self.channels, self.horizons = int(channels), validate_horizons(horizons)
        self.count = 0
        self._mean = torch.zeros(self.channels * len(self.horizons), dtype=torch.float64)
        self._m2 = torch.zeros_like(self._mean)

    @torch.no_grad()
    def update(self, targets):
        if (not isinstance(targets, torch.Tensor) or targets.ndim < 2 or not targets.is_floating_point()
                or targets.shape[-1] != len(self._mean) or not targets.numel()):
            raise ValueError("target blocks need nonempty rows and the configured horizon/channel width")
        values = targets.detach().reshape(-1, len(self._mean)).double()
        if not torch.isfinite(values).all():
            raise ValueError("statistics require finite targets")
        n = len(values)
        block_mean = values.mean(0)
        block_m2 = (values - block_mean).square().sum(0).cpu()
        block_mean = block_mean.cpu()
        total = self.count + n
        delta = block_mean - self._mean
        self._m2 += block_m2 + delta.square() * (self.count * n / total)
        self._mean += delta * (n / total)
        self.count = total

    @torch.no_grad()
    def finalize(self, raw_feature_std):
        if not self.count:
            raise ValueError("cannot finalize empty fitting statistics")
        raw_std = torch.as_tensor(raw_feature_std, dtype=torch.float64, device="cpu").detach()
        if (raw_std.shape != (self.channels,) or not torch.isfinite(raw_std).all()
                or not (raw_std > 0).all()):
            raise ValueError("raw_feature_std must contain one finite positive fitted scale per channel")
        rms = (self._m2 / self.count + self._mean.square()).sqrt()
        scale = torch.maximum(rms, 0.01 * raw_std.repeat(len(self.horizons)))
        if not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError("fitted innovation scales must be finite and positive")
        return {"mean": self._mean.clone(), "scale": scale, "count": self.count,
                "horizons": self.horizons, "channels": self.channels}


def _normalized_values(prediction, targets, scale):
    if (not isinstance(prediction, torch.Tensor) or not isinstance(targets, torch.Tensor)
            or prediction.shape != targets.shape or targets.ndim < 2 or not targets.numel()
            or not prediction.is_floating_point() or not targets.is_floating_point()
            or prediction.device != targets.device):
        raise ValueError("prediction and targets must be matching nonempty floating tensors on one device")
    scale = torch.as_tensor(scale, device=targets.device, dtype=torch.float32).detach()
    if (scale.shape != (targets.shape[-1],) or not torch.isfinite(scale).all() or not (scale > 0).all()
            or not torch.isfinite(prediction).all() or not torch.isfinite(targets).all()):
        raise ValueError("finite predictions/targets and one positive finite scale per component are required")
    normalized = targets.detach().float() / scale
    if not torch.isfinite(normalized).all():
        raise ValueError("normalized targets must remain finite")
    return prediction.float(), normalized, scale


def normalized_mse(prediction, targets, scale):
    """Normalized prediction versus uncentered raw innovations; gradients reach only prediction."""
    prediction, normalized, _ = _normalized_values(prediction, targets, scale)
    return (prediction - normalized).square().mean()


@torch.no_grad()
def normalized_mse_metrics(prediction, targets, scale, fit_mean):
    """Row-count-weighted aggregation of these component MSEs preserves unequal batch sizes."""
    prediction, normalized, scale = _normalized_values(prediction, targets, scale)
    mean = torch.as_tensor(fit_mean, device=targets.device, dtype=torch.float32).detach()
    if mean.shape != scale.shape or not torch.isfinite(mean).all():
        raise ValueError("fit_mean must contain one finite fitted mean per component")
    errors = {"prediction": prediction.double() - normalized.double(), "zero": normalized.double(),
              "fit_mean": normalized.double() - (mean / scale).double()}
    components = {key: value.reshape(-1, len(scale)).square().mean(0).cpu() for key, value in errors.items()}
    return {"count": targets.numel() // len(scale),
            **{key: float(value.mean()) for key, value in components.items()}, "per_component": components}


class InputPredictionHead(nn.Module):
    """External linear head; staged attachment freezes only the production output layers, joint attachment
    (freeze_output=False) leaves them training on the main loss."""

    def __init__(self, hidden, channels=112, horizons=HORIZONS):
        super().__init__()
        if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in (hidden, channels)):
            raise ValueError("hidden and channels must be positive integers")
        self.horizons = validate_horizons(horizons)
        self.head = nn.Linear(int(hidden), int(channels) * len(self.horizons))
        self.top = None
        self._handle = None
        self._frozen = []

    def attach(self, model, freeze_output=True):
        if self._handle is not None:
            raise ValueError("auxiliary head is already attached")
        if not hasattr(model, "rnns") or not len(model.rnns):
            raise ValueError("a recurrent backbone is required")
        layers = ([model.head] if hasattr(model, "head") else
                  [model.head1, model.head2] if hasattr(model, "head1") and hasattr(model, "head2") else [])
        if not layers or getattr(layers[-1], "out_features", None) != 2:
            raise ValueError("a two-output production head is required")

        def capture(module, args, output):
            value = output[0]
            if value.ndim != 3 or value.shape[-1] != self.head.in_features:
                self.clear()
                raise ValueError("top recurrent output width differs from the auxiliary head")
            self.top = value

        self.clear()
        self._handle = model.rnns[-1].register_forward_hook(capture)
        if not freeze_output:
            return self
        self._frozen = [(parameter, parameter.requires_grad) for layer in layers for parameter in layer.parameters()]
        for parameter, _ in self._frozen:
            parameter.requires_grad_(False)
            parameter.grad = None
        return self

    def predict(self, lo=0, hi=None):
        if self.top is None:
            raise RuntimeError("run an attached backbone forward before predicting innovations")
        hi = self.top.shape[1] if hi is None else hi
        if (any(isinstance(n, bool) or not isinstance(n, Integral) for n in (lo, hi))
                or not 0 <= lo < hi <= self.top.shape[1]):
            raise ValueError("auxiliary row slice must be nonempty and within the captured chunk")
        return self.head(self.top[:, lo:hi].to(self.head.weight.dtype))

    def clear(self):
        self.top = None

    def detach(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        for parameter, required in self._frozen:
            parameter.requires_grad_(required)
        self._frozen.clear()
        self.clear()
