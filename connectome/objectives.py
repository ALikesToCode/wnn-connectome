"""Training-only distributional supervision for the two-output recurrent student."""
import math

import torch
from torch.nn import functional as F


@torch.no_grad()
def gaussian_histogram(target, bins, sigma):
    """Gaussian mass in equal bins on [-2, 2], absorbing tail mass into the endpoint bins."""
    if bins < 2 or sigma <= 0 or not math.isfinite(sigma):
        raise ValueError("need at least two bins and a finite positive sigma")
    target = target.float().clamp(-2, 2)
    edges = torch.linspace(-2, 2, bins + 1, device=target.device)
    cdf = 0.5 * (1 + torch.erf((edges - target.unsqueeze(-1)) / (sigma * math.sqrt(2))))
    probs = cdf[..., 1:] - cdf[..., :-1]
    probs[..., 0] += cdf[..., 0]
    probs[..., -1] += 1 - cdf[..., -1]
    return probs


def histogram_mean(logits):
    """Expectation of bin midpoints, for probing the trained distributional head."""
    bins = logits.shape[-1]
    if bins < 2:
        raise ValueError("need at least two bins")
    centers = -2 + (torch.arange(bins, device=logits.device, dtype=torch.float32) + 0.5) * (4 / bins)
    return logits.float().softmax(-1) @ centers


def weighted_histogram_loss(logits, y, row_w=None, target=None, sigma=0.1):
    """Auxiliary HL-Gauss cross entropy, with the same true-label and row weights as MSE."""
    probs = gaussian_histogram(y if target is None else target, logits.shape[-1], sigma)
    ce = -(probs * F.log_softmax(logits.float(), -1)).sum(-1)
    w = y.clamp(-2, 2).abs()
    if row_w is not None:
        w = w * row_w
    return ((w * ce).sum((0, 1)) / w.sum((0, 1)).clamp_min(1e-6)).mean()
