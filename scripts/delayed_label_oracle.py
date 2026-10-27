"""Oracle diagnostic for online adaptation: correct a frozen model's prediction with residuals of rows
whose labels would be known by now (true labels, delay H rows). True labels are unavailable on the scorer.

A non-causal TCN reaches valid 0.988 with roughly 1000 future rows. This motivates testing delayed
reconstruction, but does not establish that sufficiently accurate labels can be recovered at a useful delay.

uv run python scripts/delayed_label_oracle.py runs/lstm128_kd12/best.valid.npy [--labels runs/x/best.valid.npy]
--labels replaces the true labels used for the corrections (not for scoring), e.g. by reconstructed ones.
For a lookahead-L label generator, declare --label-lookahead L and use --delays L ...; smaller delays leak
future input. This diagnostic does not establish the cost or accuracy of a deployable causal reconstructor.
"""
import argparse

import numpy as np
import torch

from connectome.data import ROOT, WARMUP
from connectome.metric import _wp_from_moments
from connectome.train import VALID_B


def decayed_cumsum(v, lam):
    """out[t] = sum_{u<=t} lam^(t-u) v[u] along dim 1, by blocks in float64 (v (S, T, K))."""
    S, T, K = v.shape
    out = torch.empty_like(v)
    carry = torch.zeros(S, K, dtype=v.dtype, device=v.device)
    block = 256
    for s in range(0, T, block):
        vb = v[:, s:s + block]
        n = vb.shape[1]
        j = torch.arange(n, device=v.device, dtype=v.dtype)
        # lam^(i-j) for j <= i
        e = (j.view(-1, 1) - j.view(1, -1))
        m = torch.where(e >= 0, lam ** e.clamp(min=0), torch.zeros_like(e))
        ob = torch.einsum("ij,sjk->sik", m, vb) + (lam ** (j + 1)).view(1, -1, 1) * carry.unsqueeze(1)
        out[:, s:s + n] = ob
        carry = ob[:, -1]
    return out


def shift(v, H):
    """v[t - H], zeros before."""
    if H == 0:
        return v
    return torch.cat([torch.zeros_like(v[:, :H]), v[:, :-H]], 1)


def moments(p, y, m, sel):
    y, p = y[sel].clamp(-2, 2), p[sel].clamp(-2, 2)
    w = y.abs() * m[sel].unsqueeze(-1)
    wy, wp = w * y, w * p
    s = torch.stack([w.sum(0), wy.sum(0), wp.sum(0), (wy * y).sum(0), (wp * p).sum(0), (wy * p).sum(0)]).cpu().numpy()
    return float(np.mean([_wp_from_moments(s[:, k]) for k in range(2)]))


def validate_delays(delays, lookahead):
    """A reconstructed label at u is unavailable until u + its generator's lookahead."""
    if lookahead < 0 or not delays or any(h < 0 or h < lookahead for h in delays):
        raise ValueError("delays must be nonnegative and at least the label generator's lookahead")
    return tuple(delays)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds")
    ap.add_argument("--labels", default="", help="labels used for the corrections (default: true labels)")
    ap.add_argument("--seqs", type=int, default=400, help="valid-B sequences to use")
    ap.add_argument("--delays", nargs="+", type=int, default=[16, 64, 256, 1024])
    ap.add_argument("--label-lookahead", type=int, default=0,
                    help="declare cached label generator's future context; all delays must be at least this")
    args = ap.parse_args()
    try:
        delays = validate_delays(args.delays, args.label_lookahead)
    except ValueError as e:
        ap.error(str(e))
    dev = torch.device("cuda")
    idx = np.sort(VALID_B)[:args.seqs]
    Y = torch.from_numpy(np.load(ROOT / "valid" / "Y.npy", mmap_mode="r")[idx]).to(dev).double()
    M = torch.from_numpy(np.load(ROOT / "valid" / "M.npy", mmap_mode="r")[idx]).to(dev).double()
    P = torch.from_numpy(np.load(args.preds, mmap_mode="r")[idx].astype(np.float32)).to(dev).double()
    L = Y if not args.labels else torch.from_numpy(np.load(args.labels, mmap_mode="r")[idx].astype(np.float32)).to(dev).double()
    sel = torch.zeros(Y.shape[1], dtype=torch.bool, device=dev)
    sel[WARMUP:] = True
    sel = sel.view(1, -1).expand(len(idx), -1)
    base = moments(P, Y, M, sel)
    print(f"{len(idx)} B sequences, base {base:.5f}")
    if args.labels:
        print(f"label source vs truth on scored rows: {moments(L, Y, M, sel):.5f}")
    lab = L.clamp(-2, 2)
    w = lab.abs()
    w[:, :WARMUP] = 0
    r = lab - P.clamp(-2, 2)
    pc = P.clamp(-2, 2)
    for H in delays:
        for hl in (300, 1000, 3000, 20000):
            lam = 0.5 ** (1 / hl)
            # weighted regression of label on [1, p] over rows known by now, with forgetting, shrunk to identity
            stats = torch.stack([w, w * pc, w * pc * pc, w * lab, w * pc * lab], -1)   # (S, T, 2, 5)
            S_, T_, K_, F_ = stats.shape
            cs = shift(decayed_cumsum(stats.reshape(S_, T_, K_ * F_), lam), H).reshape(S_, T_, K_, F_)
            sw, sp, spp, sy, spy = cs.unbind(-1)
            res = []
            for k0 in (30.0, 300.0):
                # bias only: mean residual
                c = (sy - sp) / (sw + k0)
                bias = moments(P + c, Y, M, sel)
                # affine: ridge toward a=0, b=1 with strength k0 on both
                a11, a12, a22 = sw + k0, sp, spp + k0
                b1, b2 = sy, spy + k0
                det = a11 * a22 - a12 * a12
                a = (b1 * a22 - a12 * b2) / det
                b = (a11 * b2 - a12 * b1) / det
                aff = moments(a + b * P, Y, M, sel)
                res.append(f"k{k0:g} bias {bias - base:+.5f} affine {aff - base:+.5f}")
            print(f"H {H:5d} half-life {hl:6d}: " + " | ".join(res), flush=True)


if __name__ == "__main__":
    main()
