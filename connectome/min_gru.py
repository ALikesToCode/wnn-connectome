"""Positive diagonal minGRU with a causal affine parallel training scan.

Recurrence from Appendix B of https://arxiv.org/html/2410.01201v3:
    z = sigmoid(k), v = g(value), h = (1 - z) * h_prev + z * v.
LayerNorm and the output projection are row-local; the caller owns residuals.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def validate_min_gru_tau(rnn: str, tau_max: float):
    if not math.isfinite(tau_max) or (tau_max != 0 and tau_max < 2):
        raise ValueError("min_gru_tau_max must be 0 or finite and at least 2")
    if tau_max != 0 and rnn != "mingru":
        raise ValueError("min_gru_tau_max is only supported with rnn='mingru'")


def _positive(x):
    return torch.where(x >= 0, x + 0.5, x.sigmoid())


def _log_positive(x):
    # Both branches must be defined, including the unused branch in backward.
    # Unlike ReLU/clamp, this also preserves the >=0 branch derivative at zero.
    positive = torch.where(x >= 0, x, torch.zeros_like(x))
    return torch.where(x >= 0, (positive + 0.5).log(), -F.softplus(-x))


def _affine_scan(a, b):
    """Inclusive prefixes on contiguous time-last affine maps h -> a*h + b.

    A right map after a left map is (aR*aL, bR + aR*bL). Hillis-Steele
    doubling keeps every prefix causal, without dividing by an underflowed
    product or subtracting large log-prefixes. Autograd saves O(T log T) values.
    """
    offset = 1
    while offset < a.shape[-1]:
        next_b = torch.cat((b[..., :offset], b[..., offset:] + a[..., offset:] * b[..., :-offset]), -1)
        a = torch.cat((a[..., :offset], a[..., offset:] * a[..., :-offset]), -1)
        b = next_b
        offset *= 2
    return a, b


def min_gru_scan(gate: torch.Tensor, value: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
    """(B,T,H) logits and materialized nonnegative (B,H) h0 -> (B,T,H) states.

    Compose nonnegative affine maps directly in float32 (float64 for explicit
    double inputs). Construct both sigmoid signs, as in the one-row path:
    1-sigmoid(k) would lose small retention coefficients at saturated gates.
    Add the exact materialized h0 contribution, including its zero-state
    gradient. Carry states across 1000-row chunks without detaching them.
    """
    dtype = torch.float64 if gate.dtype == torch.float64 or h0.dtype == torch.float64 else torch.float32
    with torch.autocast(gate.device.type, enabled=False):
        gate, value, h = gate.to(dtype), value.to(dtype), h0.to(dtype)
        parts = []
        for s in range(0, gate.shape[1], 1000):
            k = gate[:, s:s + 1000].transpose(1, 2).contiguous()
            v = value[:, s:s + 1000].transpose(1, 2).contiguous()
            a, b = _affine_scan((-k).sigmoid(), k.sigmoid() * _positive(v))
            states = (b + a * h.unsqueeze(-1)).transpose(1, 2)
            parts.append(states)
            h = states[:, -1]
        return torch.cat(parts, 1)


def _min_gru_log_scan(gate: torch.Tensor, value: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
    """Precision-safe log-space reference for the affine scan.

    For A_t = sum_{i<=t} log(a_i), the zero-start solution is
    exp(A_t + logcumsumexp(log(b_i) - A_i)). Add exp(A_t)*h0 separately:
    this handles exact zeros AND their gradients without log(0), a fake padded
    root, g(h0), or a clamp. Restart prefixes every 1000 rows to bound prefix
    magnitudes on long streams; carry the actual state without detaching it.
    Prefix/logcumsumexp arithmetic uses float64: float32 cancellation also harms
    gradients, especially for saturated gates. Materialized states stay float32
    (or float64 when explicitly requested); autocast never lowers scan precision.
    Scan a contiguous last/time axis so CUDA can parallelize along time, rather
    than assigning each feature a serial strided scan.
    """
    dtype = torch.float64 if gate.dtype == torch.float64 or h0.dtype == torch.float64 else torch.float32
    with torch.autocast(gate.device.type, enabled=False):
        gate, value, h = gate.to(dtype), value.to(dtype), h0.to(dtype)
        parts = []
        for s in range(0, gate.shape[1], 1000):
            k, v = gate[:, s:s + 1000], value[:, s:s + 1000]
            log_a = (-F.softplus(k)).double().transpose(1, 2).contiguous()
            log_b = (-F.softplus(-k) + _log_positive(v)).double().transpose(1, 2).contiguous()
            prefix = log_a.cumsum(-1)
            states = (prefix + torch.logcumsumexp(log_b - prefix, dim=-1)).exp()
            states = (states + prefix.exp() * h.double().unsqueeze(-1)).to(dtype).transpose(1, 2)
            parts.append(states)
            h = states[:, -1]
        return torch.cat(parts, 1)


class MinGRU(nn.Module):
    """One pre-normalized block with the batch-first, one-layer GRU state API.

    Hidden state is always float32 under mixed precision (float64 for explicit
    double-precision tests). A single-row call uses the same recurrence directly.
    There is no residual here: SeqModel adds it, when configured.
    """
    def __init__(self, input_size: int, hidden_size: int, batch_first: bool = True, tau_max: float = 0):
        super().__init__()
        if not batch_first:
            raise ValueError("MinGRU requires batch_first=True")
        validate_min_gru_tau("mingru", tau_max)
        self.input_size, self.hidden_size = input_size, hidden_size
        self.batch_first = batch_first
        self.norm = nn.LayerNorm(input_size)
        self.proj = nn.Linear(input_size, 2 * hidden_size)
        self.out = nn.Linear(hidden_size, hidden_size)
        with torch.no_grad():
            self.proj.bias.zero_()
            if tau_max:
                tau = torch.logspace(math.log10(2), math.log10(tau_max), hidden_size, dtype=torch.float64)
                self.proj.bias[:hidden_size].copy_(torch.expm1(tau.reciprocal()).log())

    def forward(self, x: torch.Tensor, h0: torch.Tensor | None = None):
        if x.ndim != 3 or x.shape[1] == 0 or x.shape[2] != self.input_size:
            raise ValueError("MinGRU input must have shape (B, T>0, input_size)")
        if h0 is not None and h0.shape != (1, x.shape[0], self.hidden_size):
            raise ValueError("MinGRU state must have shape (1, B, hidden_size)")
        gate, value = self.proj(self.norm(x)).chunk(2, -1)
        dtype = torch.float64 if gate.dtype == torch.float64 else torch.float32
        with torch.autocast(x.device.type, enabled=False):
            gate, value = gate.to(dtype), value.to(dtype)
            h = gate.new_zeros(x.shape[0], self.hidden_size) if h0 is None else h0[0].to(dtype)
            if x.shape[1] == 1:
                states = (-gate).sigmoid() * h.unsqueeze(1) + gate.sigmoid() * _positive(value)
            else:
                states = min_gru_scan(gate, value, h)
        return self.out(states), states[:, -1].unsqueeze(0)
