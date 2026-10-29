"""Per-row transforms on the two ordinary GRU input boundaries.

The recurrent hidden states remain raw GRU states. Normalization reduces only the
channel axis of each input row and has no running statistics or sequence state.
"""
from __future__ import annotations

from numbers import Integral
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

MODES = ("", "affine", "layer")
EPS = 1e-5
WIDTH = 128
_MODEL_EXTRAS = ("dropout", "aux", "drop_cols", "events", "anchor", "in_mlp",
                 "input_interaction", "interaction_rank", "causal_scale", "event_rnn",
                 "instrument_memory", "fe_xs", "fe_vol", "fe_evd", "fe_ext", "fe_ofi",
                 "book_encoder", "hist_bins", "hist_readout", "min_gru_tau_max", "lattice_aux")
_TRAINING_SWITCHES = ("micro_batch", "input_whiten", "event_aux", "feat_kd_dim", "state_replay",
                     "seq_mixup", "dens_drop", "aug_noise", "aug_scale", "aug_shift", "aug_group_drop")


def validate_boundary_norm(cfg):
    """Keep this comparison on the fixed raw/difference GRU128 architecture."""
    mode = cfg.extra.get("boundary_norm", "")
    if mode not in MODES:
        raise ValueError("boundary_norm must be empty, affine or layer")
    if not mode:
        return
    if (cfg.rnn != "gru" or cfg.d_in != WIDTH or cfg.hidden != WIDTH or cfg.layers != 2
            or cfg.in_act != "silu" or not cfg.feat_diff or cfg.ema_alphas
            or cfg.head_hidden or cfg.residual or cfg.out_scale != 1.
            or any(value for name, value in cfg.extra.items() if name != "boundary_norm")):
        raise ValueError("boundary_norm requires ordinary GRU128x2 with raw/difference inputs, "
                         "SiLU projection, linear head and no other active model options")


def validate_boundary_training(args):
    """Reject incompatible CLI options before opening cohort files or CUDA."""
    if not args.boundary_norm:
        return
    extra = {name: getattr(args, name) for name in _MODEL_EXTRAS}
    extra["boundary_norm"] = args.boundary_norm
    cfg = SimpleNamespace(extra=extra, rnn=args.rnn, d_in=args.d_in, hidden=args.hidden,
                          layers=args.layers, in_act=args.in_act, feat_diff=not args.no_diff,
                          ema_alphas=args.ema, head_hidden=args.head_hidden,
                          residual=args.residual, out_scale=1.)
    validate_boundary_norm(cfg)
    if (args.amp != "none" or args.loss != "mse"
            or any(getattr(args, name) for name in _TRAINING_SWITCHES)):
        raise ValueError("boundary_norm training requires FP32 MSE without augmentation, "
                         "whitening, replay, microbatches or auxiliary hooks")


class BoundaryNorm(nn.Module):
    """Identical affine parameters for the normalization and affine-only arms."""

    def __init__(self, width, mode):
        super().__init__()
        if isinstance(width, bool) or not isinstance(width, Integral) or width < 1:
            raise ValueError("boundary width must be a positive integer")
        if mode not in MODES[1:]:
            raise ValueError("active boundary mode must be affine or layer")
        self.mode, self.width, self.eps = mode, int(width), EPS
        self.weight = nn.Parameter(torch.ones(self.width))
        self.bias = nn.Parameter(torch.zeros(self.width))

    def forward(self, value):
        if value.ndim < 1 or value.shape[-1] != self.width:
            raise ValueError("boundary input must end with its configured channel width")
        if self.mode == "affine":
            return value * self.weight + self.bias
        return F.layer_norm(value, (self.width,), self.weight, self.bias, EPS)
