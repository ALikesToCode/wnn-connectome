"""Fixed-horizon causal scale features alongside the unchanged raw input path."""
from __future__ import annotations

import json
from itertools import pairwise

import torch
from torch import nn

RATE = 0.01
N_CURRENT = 112
N_GROUPS = 13
WIDTH = 128
MODES = ("", "normalized", "unscaled")


def validate_causal_scale(cfg):
    """Limit this experiment to the plain raw/difference GRU with a SiLU projection."""
    kind = cfg.extra.get("causal_scale", "")
    if kind not in MODES:
        raise ValueError("causal_scale must be normalized or unscaled")
    if not kind:
        return
    if (cfg.rnn != "gru" or cfg.d_in != WIDTH or cfg.in_act != "silu" or not cfg.feat_diff
            or cfg.ema_alphas or cfg.head_hidden or cfg.residual
            or any(v for k, v in cfg.extra.items() if k != "causal_scale")):
        raise ValueError("causal_scale requires a plain GRU with raw/difference features, "
                         "input width 128, SiLU, and a linear head")


class CausalScale(nn.Module):
    """Equal-size normalized/control branches with explicit, per-sequence EMA state.

    The mean and group innovation energies are updated before each row's features
    are formed. FP64 statistics avoid accumulating FP32 rounding at chunk boundaries;
    only the 125 projection inputs are converted back to the predictor's dtype.
    The caller supplies the shared EMA scan, keeping recurrence implementation in
    one place without making the feature module depend on the sequence model.
    """

    def __init__(self, kind, groups):
        super().__init__()
        if kind not in MODES[1:]:
            raise ValueError("causal_scale needs an active normalized or unscaled mode")
        groups = tuple(tuple(g) for g in groups)
        if (len(groups) != N_GROUPS or groups[0][0] != 0 or groups[-1][1] != N_CURRENT
                or any(a >= b for a, b in groups)
                or any(left[1] != right[0] for left, right in pairwise(groups))):
            raise ValueError("causal_scale needs 13 contiguous groups covering 112 inputs")
        self.kind, self.groups = kind, groups
        self.projection = nn.Linear(N_CURRENT + N_GROUPS, WIDTH)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def features(self, current, state, scan):
        """Return causal features and (mean112, energy13); consume no targets or future rows."""
        if current.ndim != 3 or current.shape[-1] != N_CURRENT or current.shape[1] < 1:
            raise ValueError("causal_scale current inputs must have shape (B, T>0, 112)")
        z = current.double()
        if state is None:
            mean0 = z[:, 0]
            energy0 = z.new_ones(len(z), N_GROUPS)
        else:
            if (not isinstance(state, (tuple, list)) or len(state) != 2
                    or any(not isinstance(t, torch.Tensor) for t in state)
                    or state[0].shape != (len(z), N_CURRENT) or state[1].shape != (len(z), N_GROUPS)
                    or any(t.device != z.device or t.dtype != torch.float64 for t in state)):
                raise ValueError("causal_scale state must contain FP64 mean (B,112) and energy (B,13)")
            mean0, energy0 = state
        rates = torch.tensor([RATE], dtype=torch.float64)
        means = scan(z, mean0.unsqueeze(1), rates).squeeze(2)
        innovation = z - means
        squares = torch.stack([innovation[..., a:b].square().mean(-1) for a, b in self.groups], -1)
        energy = scan(squares, energy0.unsqueeze(1), rates).squeeze(2)
        scale = (0.5 + 0.5 * energy).sqrt()
        values = innovation
        if self.kind == "normalized":
            values = torch.cat([innovation[..., a:b] / scale[..., k:k + 1]
                                for k, (a, b) in enumerate(self.groups)], -1)
        features = torch.cat([values, scale.log()], -1).to(current.dtype)
        return features, (means[:, -1].clone(), energy[:, -1].clone())

    def forward(self, current, state, scan):
        features, state = self.features(current, state, scan)
        return self.projection(features), state


def _source_mode(model, config):
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except (TypeError, ValueError) as error:
            raise RuntimeError("invalid causal_scale initializer config") from error
    if not isinstance(config, dict) or not isinstance(config.get("extra", {}), dict):
        raise TypeError("invalid causal_scale initializer config")
    try:
        source = type(model.cfg).from_json(json.dumps(config))
    except (TypeError, ValueError) as error:
        raise RuntimeError("invalid causal_scale initializer config") from error
    base_configs = []
    for cfg in (source, model.cfg):
        base = json.loads(cfg.to_json())
        base["extra"] = {k: v for k, v in base["extra"].items() if k != "causal_scale" and v}
        if not base["head_hidden"]:
            base["head_act"] = "unused"
        base_configs.append(base)
    different = sorted(k for k in base_configs[0] if base_configs[0][k] != base_configs[1][k])
    if different:
        raise RuntimeError(f"invalid causal_scale initializer config: base semantics differ: {', '.join(different)}")
    return source.extra.get("causal_scale", "")


def load_scale_warmstart(model, state_dict, source_config=None):
    """Load a full branch checkpoint or a plain checkpoint with exactly two new keys.

    A plain initializer keeps every existing tensor and supplies zeros only for the
    new projection. Partial branches, other missing keys, unexpected keys and shape
    mismatches fail before changing the model. Source config must preserve the base
    semantics. Complete branch checkpoints require the same mode, because the two
    modes have identical shapes but different projection inputs.
    """
    expected = model.state_dict()
    branch_keys = {"causal_scale.projection.weight", "causal_scale.projection.bias"}
    missing, unexpected = set(expected) - set(state_dict), set(state_dict) - set(expected)
    if not hasattr(model, "causal_scale") or unexpected or missing not in (set(), branch_keys):
        raise RuntimeError(f"invalid causal_scale initializer: missing={sorted(missing)}, "
                           f"unexpected={sorted(unexpected)}")
    source_mode = _source_mode(model, source_config)
    if ((missing and source_mode) or (not missing and source_mode != model.cfg.extra["causal_scale"])):
        raise RuntimeError("invalid causal_scale initializer mode: allow plain to active or the same active mode")
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor) or value.shape != expected[key].shape:
            raise RuntimeError(f"invalid causal_scale initializer shape for {key}")
    complete = dict(state_dict)
    complete.update({key: torch.zeros_like(expected[key]) for key in missing})
    model.load_state_dict(complete, strict=True)
