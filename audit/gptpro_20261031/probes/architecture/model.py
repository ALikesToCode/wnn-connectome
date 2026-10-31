"""Warm-start GRU plus small, every-row gated-delta memory.

The signed arm permits a negative *carry eigenvalue*, not a negative beta.
The beta maps share their value and first derivative at zero.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from connectome.model import ModelConfig, SeqModel

from architecture.delta import chunked, recurrent as recurrent_core

FORMAT = "connectome_architecture_pilot_v2"


@dataclasses.dataclass(frozen=True)
class BranchConfig:
    mode: str = "signed"
    heads: int = 4
    width: int = 16
    timescales: tuple[float, ...] = (16., 64., 256., 1024.)
    chunk: int = 16
    norm_eps: float = 1e-6
    erase_max: float = 1.8
    min_decay: float = 1e-4

    def __post_init__(self):
        if self.mode not in ("signed", "unsigned"):
            raise ValueError("branch mode must be signed or unsigned")
        if self.heads < 1 or self.width < 1 or self.chunk < 1:
            raise ValueError("positive architecture dimensions required")
        if len(self.timescales) != self.heads or any(not math.isfinite(t) or t <= 1 for t in self.timescales):
            raise ValueError("one finite timescale >1 per head required")
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0:
            raise ValueError("positive finite normalization epsilon required")
        if not 1 < self.erase_max < 2 or not math.isfinite(self.min_decay) or self.min_decay <= 0:
            raise ValueError("1<erase_max<2 and positive decay floor required")
        if any(1/t <= self.min_decay for t in self.timescales):
            raise ValueError("initial timescales must decay faster than the common numerical floor")


def beta_gate(z, mode, maximum=1.8):
    if mode == "signed":
        return maximum * torch.sigmoid((maximum/(2*maximum-1))*z - math.log(2*maximum-1))
    if mode == "unsigned":
        return torch.sigmoid(z)
    raise ValueError(mode)


def validate_base(base):
    cfg = base.cfg
    if (cfg.rnn != "gru" or not cfg.feat_diff or cfg.ema_alphas or cfg.n_feat != 224
            or any(bool(v) for v in cfg.extra.values())):
        raise ValueError("pilot requires an ordinary GRU with raw+diff features and no active extras/EMAs")
    if not torch.isfinite(base.feat_mean).all() or not torch.isfinite(base.feat_std).all() or (base.feat_std <= 0).any():
        raise ValueError("finite positive pretrained normalization required")


class DeltaBranch(nn.Module):
    def __init__(self, cfg: BranchConfig):
        super().__init__()
        self.cfg = cfg
        self.qkv = nn.Linear(224, 3 * cfg.heads * cfg.width, bias=False)
        self.gates = nn.Linear(224, 2 * cfg.heads)
        self.head = nn.Linear(cfg.heads * cfg.width, 2, bias=False)
        nn.init.zeros_(self.gates.weight)
        nn.init.zeros_(self.gates.bias)
        # alpha=exp(-softplus(a)-floor); compensate the floor to preserve tau.
        with torch.no_grad():
            self.gates.bias[:cfg.heads].copy_(torch.tensor([math.log(math.expm1(1/t-cfg.min_decay)) for t in cfg.timescales]))
        nn.init.zeros_(self.head.weight)
        self.last_diagnostics = None
        self.evaluation_erase_cap = None

    def forward(self, u, state=None, *, recurrent=False, diagnostics=False):
        B, L = u.shape[:2]
        H, D = self.cfg.heads, self.cfg.width
        if state is None:
            state = u.new_zeros(B, H, D, D)
        q, k, v = self.qkv(u).reshape(B, L, 3, H, D).unbind(2)
        q, k = (F.normalize(z, dim=-1, eps=self.cfg.norm_eps).transpose(1, 2) for z in (q, k))
        v = v.tanh().transpose(1, 2)
        a, z = self.gates(u).transpose(1, 2).chunk(2, 1)
        log_a = -F.softplus(a) - self.cfg.min_decay
        erase, write = beta_gate(z, self.cfg.mode, self.cfg.erase_max), torch.sigmoid(z)
        if self.evaluation_erase_cap is not None:
            if self.training or self.evaluation_erase_cap != 1.0:
                raise ValueError("erase cap is an evaluation-only diagnostic fixed at one")
            erase = erase.clamp(max=1.)
        # This spike is explicitly FP32, including the WY solve and recurrent state.
        if u.dtype != torch.float32 or state.dtype != torch.float32:
            raise ValueError("architecture pilot supports FP32 only")
        core = recurrent_core if recurrent else chunked
        if recurrent:
            o, state = core(q, k, v, log_a, erase, write, state)
        else:
            o, state = core(q, k, v, log_a, erase, write, state, chunk=self.cfg.chunk)
        # A linear head retains memory amplitude. No RMS normalization confound.
        correction = self.head(o.transpose(1, 2).reshape(B, L, H * D))
        if diagnostics:
            self.last_diagnostics = {
                "erase_gt_one_fraction": float((erase > 1).float().mean().detach()),
                "erase_max": float(erase.max().detach()),
                "write_max": float(write.max().detach()),
                "alpha_max": float(log_a.exp().max().detach()),
                "memory_abs_max": float(state.abs().max().detach()),
                "memory_frobenius_max": float(torch.linalg.matrix_norm(state).max().detach()),
                "head_frobenius": float(torch.linalg.vector_norm(self.head.weight).detach()),
                "key_norm_max": float(torch.linalg.vector_norm(k, dim=-1).max().detach()),
            }
        return correction, state


class DeltaGRU(nn.Module):
    def __init__(self, base: SeqModel, branch_cfg: BranchConfig):
        super().__init__()
        validate_base(base)
        self.base = base
        self.branch = DeltaBranch(branch_cfg)

    def forward(self, x, state=None, *, recurrent=False, diagnostics=False):
        base_state, memory = (None, None) if state is None else state
        fs = self.base.init_feat_state(x[:, 0]) if base_state is None else base_state[0]
        # Use exactly the base's causal feature transform and frozen pretrained statistics.
        features, _ = self.base.features(x, fs)
        u = (features - self.base.feat_mean) / self.base.feat_std
        pred, next_base = self.base(x, base_state)
        correction, memory = self.branch(u, memory, recurrent=recurrent, diagnostics=diagnostics)
        return pred + correction, (next_base, memory)


def detach_tree(state):
    if isinstance(state, torch.Tensor):
        # Compact final-row views so a carried state cannot retain a full activation chunk.
        return state.detach().clone()
    if state is None:
        return None
    return type(state)(detach_tree(s) for s in state)


def load_initializer(path, mode):
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    if ckpt.get("architecture_format") == FORMAT:
        model = model_from_checkpoint(ckpt)
        actual = model.branch.cfg.mode if isinstance(model, DeltaGRU) else "base"
        if actual != mode:
            raise ValueError("continuation architecture must match its initializer")
        return model, ckpt
    if ckpt.get("architecture_format"):
        raise ValueError("unsupported prototype version; refusing to reinterpret an uncapped checkpoint")
    base = SeqModel(ModelConfig.from_json(ckpt["config"]))
    base.load_state_dict(ckpt["state_dict"], strict=True)
    validate_base(base)
    model = base if mode == "base" else DeltaGRU(base, BranchConfig(mode=mode))
    return model, ckpt


def checkpoint_payload(model, metadata):
    base = model.base if isinstance(model, DeltaGRU) else model
    return {
        "architecture_format": FORMAT,
        "config": base.cfg.to_json(),
        "branch_config": dataclasses.asdict(model.branch.cfg) if isinstance(model, DeltaGRU) else None,
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "metadata": metadata,
    }


def model_from_checkpoint(ckpt):
    if ckpt.get("architecture_format") != FORMAT:
        raise ValueError("not an architecture pilot checkpoint")
    base = SeqModel(ModelConfig.from_json(ckpt["config"]))
    bc = ckpt["branch_config"]
    if bc is not None and not all(k in bc for k in ("erase_max", "min_decay", "chunk", "norm_eps")):
        raise ValueError("checkpoint lacks explicit numerical contract")
    model = base if bc is None else DeltaGRU(base, BranchConfig(**bc))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    validate_base(model.base if isinstance(model, DeltaGRU) else model)
    return model
