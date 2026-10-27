"""Conditional readout: a ridge correction of a frozen model's prediction from the current book row.

The recurrent head is linear in its hidden state, so it cannot rescale or shift its prediction by the current
book shape. This head outputs clip(p + c0 + C @ clip((phi - mu) / sd, -20, 20), -2, 2), where g(x) holds 64
summaries of the current row (bid/ask volume shares and concentration, sign-aligned price shape, for both
instruments) and phi = [p, p^2, p0 p1, p^3, g, p0 g, p1 g, |g|, g^2] (327 values). It is fit after training on
frozen predictions with scripts/readout_head.py. Stateless, so streaming needs no extra state.
"""
from __future__ import annotations

import numpy as np
import torch

N_G = 64
N_PHI = 7 + 5 * N_G
INSTRUMENTS = (0, 52)  # first column of each instrument: 22 prices then 22 volumes


def book_summaries(x: torch.Tensor, xmean: torch.Tensor, xstd: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """x (..., 112) raw rows -> g (..., 64). signs (112,) align the price columns of each instrument."""
    out = []
    for off in INSTRUMENTS:
        z = (x[..., off:off + 44] - xmean[off:off + 44]) / xstd[off:off + 44]
        q, vz = z[..., :22] * signs[off:off + 22], z[..., 22:]
        v = torch.exp(vz.clamp(-4, 4))
        sb, sa = v[..., :11].sum(-1), v[..., 11:].sum(-1)
        common = q.mean(-1)
        qc = q - common.unsqueeze(-1)
        out += [torch.stack([sb / (sb + sa), torch.log(sb / sa), v[..., :11].amax(-1) / sb,
                             v[..., 11:].amax(-1) / sa, vz[..., :11].mean(-1), vz[..., 11:].mean(-1)], -1),
                qc,
                torch.stack([common, q[..., :11].mean(-1) - q[..., 11:].mean(-1), qc.pow(2).mean(-1).sqrt(),
                             q.amax(-1) - q.amin(-1)], -1)]
    return torch.cat(out, -1)


def design(p: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """p (..., 2), g (..., 64) -> phi (..., 327)."""
    p = p.clamp(-2, 2)
    p0, p1 = p[..., :1], p[..., 1:]
    return torch.cat([p, p * p, p0 * p1, p ** 3, g, p0 * g, p1 * g, g.abs(), g * g], -1)


class Head:
    """Fitted readout; arrays as saved by scripts/readout_head.py."""
    KEYS = ("xmean", "xstd", "signs", "fmean", "fstd", "coef")

    def __init__(self, arrays: dict, device="cpu"):
        self.t = {k: torch.as_tensor(np.asarray(arrays[k]), dtype=torch.float32, device=device) for k in self.KEYS}

    @classmethod
    def load(cls, path, device="cpu"):
        return cls(dict(np.load(path)), device)

    def phi(self, p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t = self.t
        f = design(p, book_summaries(x, t["xmean"], t["xstd"], t["signs"]))
        return ((f - t["fmean"]) / t["fstd"]).clamp(-20, 20)

    def __call__(self, p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        c = self.t["coef"]                                      # (2, 1 + N_PHI)
        return (p + c[:, 0] + self.phi(p, x) @ c[:, 1:].T).clamp(-2, 2)
