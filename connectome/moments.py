"""Ordinary-density teacher moments and training-only distillation packet helpers.

For nested context C=(X,Z), W=|clip(Y)|, A=E[W|C], B=E[W*clip(Y)|C], T=B/A,
E[W*(f(X)-T)|C] = A*(f(X)-T). This also matches the conditional gradient of
fitting the original label. Context-measurable row weights preserve the identity.
It assumes exact moments, nested context, and an unnormalized loss or a fixed
(population) denominator. weighted_mse uses random minibatch weight sums: its
expected ratio/gradient need NOT be identical after replacing W by A.

The finite-window teacher need not contain the student's entire history. Estimated
probabilities, Gaussian label smoothing, midpoint quadrature and float16 storage
introduce further approximation. In particular |T| is not A, true-label weighting
is not inherently double counting, and no improvement is guaranteed. For even bins,
midpoints exclude zero, so even a zero label has positive decoded magnitude;
Gaussian smoothing adds another magnitude bias. The teacher is never submitted.
"""
import torch
from torch.nn import functional as F

from connectome.objectives import gaussian_histogram

DISTILL_WEIGHTS = ("label", "teacher", "uniform", "moments")


def density_moments(probs):
    """Decode normalized (..., 2, bins) probabilities to [T0,T1,A0,A1].

    This is the magnitude-weighted mean, NOT the ordinary histogram expectation.
    A zero-magnitude point mass (possible with odd bins) gets T=0 via the clamp.
    """
    if probs.ndim < 2 or probs.shape[-2] != 2 or probs.shape[-1] < 2:
        raise ValueError("density must have shape (..., 2, bins), bins >= 2")
    probs = probs.float()
    if not torch.isfinite(probs).all() or (probs < 0).any():
        raise ValueError("density must be finite and nonnegative")
    mass = probs.sum(-1)
    if not torch.allclose(mass, torch.ones_like(mass), atol=1e-5, rtol=1e-5):
        raise ValueError("density must have unit mass")
    # Renormalize roundoff only; malformed input is rejected above.
    probs = probs / mass.unsqueeze(-1)
    bins = probs.shape[-1]
    centers = -2 + (torch.arange(bins, device=probs.device, dtype=torch.float32) + 0.5) * (4 / bins)
    a = probs @ centers.abs()
    b = probs @ (centers.abs() * centers)
    return torch.cat([b / a.clamp_min(1e-8), a], -1)


def histogram_packet(logits):
    """Softmax logits and decode a finite four-channel moment packet."""
    return density_moments(logits.float().softmax(-1))


def density_loss(logits, y, row_w=None, sigma=0.1):
    """Gaussian-bin CE with row weights ONLY, estimating the ordinary label law.

    Using |y| here instead would learn a magnitude-tilted density and would not
    estimate E[|Y||context] by the decoder above. Zero labels must contribute.
    """
    if logits.shape[:-1] != y.shape or y.ndim != 3 or y.shape[-1] != 2:
        raise ValueError("need logits (B,T,2,bins) and labels (B,T,2)")
    probs = gaussian_histogram(y, logits.shape[-1], sigma)
    ce = -(probs * F.log_softmax(logits.float(), -1)).sum(-1)
    if row_w is None:
        w = torch.ones_like(ce)
    else:
        if row_w.shape != (*y.shape[:2], 1):
            raise ValueError("row weights must have shape (B,T,1)")
        if not torch.isfinite(row_w).all() or (row_w < 0).any():
            raise ValueError("row weights must be finite and nonnegative")
        w = row_w.expand_as(ce)
    return ((w * ce).sum((0, 1)) / w.sum((0, 1)).clamp_min(1e-6)).mean()


def validate_distillation(mode, teacher, alpha, alpha_valid=-1.0):
    """Validate CLI options before constructing a GPU model or reading batches."""
    if mode not in DISTILL_WEIGHTS:
        raise ValueError(f"unknown distillation weight mode: {mode}")
    if mode != "label" and not teacher:
        raise ValueError(f"--distill-weight {mode} requires --distill")
    if mode == "moments" and (alpha != 1.0 or alpha_valid not in (-1.0, 1.0)):
        raise ValueError("--distill-weight moments requires --distill-alpha 1 and valid alpha unset or 1")


def validate_teacher_shape(shape, label_shape, mode="label"):
    """Check file headers or batch shapes without scanning an entire target file."""
    if (len(label_shape) != 3 or label_shape[-1] != 2 or len(shape) != 3
            or tuple(shape[:2]) != tuple(label_shape[:2]) or shape[-1] not in (2, 4)):
        raise ValueError("teacher packet must match labels (N,T) with 2 or 4 channels")
    if mode == "moments" and shape[-1] != 4:
        raise ValueError("--distill-weight moments requires a four-channel teacher packet")


def distillation_targets(packet, y, alpha, mode="label"):
    """Use only the first two channels as targets; optionally use A as weights.

    Ordinary two-channel targets retain their legacy clipping behavior. Four-channel
    packets are checked even in label mode, so corrupt ignored metadata fails closed.
    Checking values per batch avoids materializing/scanning the whole target file.
    """
    validate_distillation(mode, True, alpha)
    validate_teacher_shape(packet.shape, y.shape, mode)
    packet = packet.float()
    if not torch.isfinite(packet).all():
        raise ValueError("teacher packet must be finite")
    if packet.shape[-1] == 4:
        a = packet[..., 2:4]
        if (a < 0).any() or (a > 2).any() or (packet[..., :2].abs() > 2).any():
            raise ValueError("moment packet needs T in [-2,2] and A in [0,2]")
    tch = packet[..., :2].clamp(-2, 2)
    target = alpha * tch + (1 - alpha) * y.clamp(-2, 2)
    weight_y = None
    if mode == "teacher":
        weight_y = tch
    elif mode == "uniform":
        weight_y = torch.ones_like(y)
    elif mode == "moments":
        weight_y = packet[..., 2:4]
    return target, weight_y
