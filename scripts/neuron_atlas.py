"""Neuron atlas: what each recurrent unit of a GRU student encodes, how much the forecast needs it, and
whether it behaves differently between the train period and valid B.

PYTHONPATH=. python scripts/neuron_atlas.py gru128_ens6_e6 [--compare ftA_ens6base_ENS6_a0.5_s0]
Per unit (both layers): activation sd and saturation, autocorrelation timescale, correlation with a
dictionary of causal market signals and with the targets, teacher-minus-student residuals and outputs,
R^2 of a ridge fit on the causal signals, i0-event sign selectivity, B change when the unit's output is
replaced by its mean (downstream ablation), and the train-holdout vs B standardized mean shift.
Writes runs/probes/neuron_atlas_<run>.json.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from connectome.data import WARMUP, Split, T, holdout_split
from connectome.metric import predict_split, score
from connectome.model import PRICE_COLS
from connectome.train import VALID_B
from scripts.student_anatomy import load

I0, I1 = list(PRICE_COLS[:22]), list(PRICE_COLS[22:])
I0_OTHER, I1_OTHER = list(range(22, 52)), list(range(74, 112))
LAGS = (1, 16, 64, 256, 1024)
HORIZONS = (16, 64, 256, 1024)


def first_pc(z):
    """Leading principal direction of z (n, d), sign fixed so its first coordinate is positive."""
    z = z - z.mean(0)
    v = torch.linalg.eigh(z.T @ z / len(z))[1][:, -1]
    return v * torch.sign(v[0] + 1e-12)


def top_pcs(z, k):
    z = z - z.mean(0)
    return torch.linalg.eigh(z.T @ z / len(z))[1][:, -k:].flip(1)


def fit_axes(x):
    """Price-change and size axes from a sample of sequences x (n, T, 112)."""
    dx = x[:, 1:] - x[:, :-1]
    axes = {}
    for name, cols in (("p0", I0), ("p1", I1)):
        d = dx[..., cols].reshape(-1, len(cols))
        d = d[(d != 0).any(1)]
        axes[name] = first_pc(d.double()).float()
    for name, cols in (("s0", I0_OTHER), ("s1", I1_OTHER)):
        z = x[..., cols].reshape(-1, len(cols))[:: 7].double()
        axes[name] = (top_pcs((z - z.mean(0)) / (z.std(0) + 1e-9), 2).float(), z.mean(0).float(), z.std(0).float() + 1e-9)
    return axes


def since_last(ev):
    """Rows since the last True in ev (n, T) along T; T when there was none yet."""
    t = torch.arange(ev.shape[1], device=ev.device).expand_as(ev)
    last = torch.where(ev, t, torch.full_like(t, -10 ** 6)).cummax(1).values
    return (t - last).clamp(max=ev.shape[1]).float()


def held(v, ev):
    """Value of v at the last row where ev is True, 0 before the first event."""
    t = torch.arange(ev.shape[1], device=ev.device).expand_as(ev)
    idx = torch.where(ev, t, torch.zeros_like(t)).cummax(1).values
    out = torch.gather(v, 1, idx)
    return torch.where(ev.cumsum(1) > 0, out, torch.zeros_like(out))


def signals(x, axes):
    """Causal market signals (n, T, S) and their names."""
    prev = torch.cat([x[:, :1], x[:, :-1]], 1)
    dx = x - prev
    out, names = [], []
    for k, cols in (("0", I0), ("1", I1)):
        dp = dx[..., cols] @ axes["p" + k]
        p = dp.cumsum(1)
        ev = (dx[..., cols] != 0).any(-1)
        evf = ev.float()
        for h in HORIZONS:
            out.append(p - torch.cat([torch.zeros_like(p[:, :h]), p[:, :-h]], 1))
            names.append(f"ret{k}_{h}")
        out.append(torch.log1p(since_last(ev)))
        names.append(f"log_since_ev{k}")
        out.append(held(dp, ev))
        names.append(f"last_move{k}")
        c = evf.cumsum(1)
        out.append((c - torch.cat([torch.zeros_like(c[:, :256]), c[:, :-256]], 1)) / 256)
        names.append(f"rate{k}_256")
        pcs, mu, sd = axes["s" + k]
        z = ((x[..., I0_OTHER if k == "0" else I1_OTHER] - mu) / sd) @ pcs
        for j in range(z.shape[-1]):
            out.append(z[..., j])
            names.append(f"size{k}_pc{j + 1}")
        if k == "0":
            ev0 = ev
    p1 = (dx[..., I1] @ axes["p1"]).cumsum(1)
    out.append(p1 - held(p1, ev0))
    names.append("ret1_since_ev0")
    out.append(torch.linspace(0, 1, x.shape[1], device=x.device).expand(x.shape[0], -1))
    names.append("position")
    return torch.stack(out, -1), names


class Capture:
    """Forward hooks on each GRU layer: record outputs, or replace one unit's output by a constant."""

    def __init__(self, model):
        self.model, self.record, self.ablate, self.hs = model, False, None, []
        self.handles = [r.register_forward_hook(self.hook(i)) for i, r in enumerate(model.rnns)]

    def hook(self, layer):
        def fn(_, __, output):
            out, h = output
            if self.record:
                self.hs[layer].append(out.detach())
            if self.ablate is not None and self.ablate[0] == layer:
                out = out.clone()
                out[..., self.ablate[1]] = self.ablate[2]
                return out, h
            return None
        return fn

    @torch.no_grad()
    def run(self, x, chunk=1000):
        self.hs = [[] for _ in self.model.rnns]
        self.record, state, ys = True, None, []
        for s in range(0, x.shape[1], chunk):
            y, state = self.model(x[:, s:s + chunk], state)
            ys.append(y.float())
        self.record = False
        return [torch.cat(h, 1) for h in self.hs], torch.cat(ys, 1)


def corr_matrix(a, b):
    """Pearson correlations between columns of a (n, p) and b (n, q), float64."""
    a = a.double() - a.double().mean(0)
    b = b.double() - b.double().mean(0)
    num = a.T @ b
    return num / torch.sqrt((a * a).sum(0)[:, None] * (b * b).sum(0)[None, :]).clamp_min(1e-30)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--compare", default="")
    ap.add_argument("--n-seq", type=int, default=160)
    ap.add_argument("--ablate-seq", type=int, default=300, help="B sequences used for the unit ablations")
    ap.add_argument("--teachers", default="LA16,LA64,ENS6")
    ap.add_argument("--max-ablate", type=int, default=10 ** 6, help="ablate only the first N units per layer (smoke tests)")
    args = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    valid, train = Split("valid"), Split("train")
    rng = np.random.default_rng(0)
    b_all = np.sort(VALID_B)
    b_idx = np.sort(rng.choice(b_all, args.n_seq, replace=False))
    h_idx = np.sort(rng.choice(holdout_split(train.n, 400, seed=0)[1], args.n_seq, replace=False))
    model = load(args.run, dev)
    cap = Capture(model)
    head = model.head.weight.detach().double()          # (2, hidden of the last layer)

    xb = torch.from_numpy(np.asarray(valid.X[b_idx], np.float32)).to(dev)
    axes = fit_axes(xb[:32])
    (hb, yb_out) = cap.run(xb)
    sig, names = signals(xb, axes)
    yb = torch.from_numpy(np.asarray(valid.Y[b_idx], np.float32)).to(dev)
    extra = {"y0": yb[..., 0], "y1": yb[..., 1], "out0": yb_out[..., 0], "out1": yb_out[..., 1]}
    for t in [s for s in args.teachers.split(",") if s]:
        tp = torch.from_numpy(np.asarray(np.load(f"data/valid/{t}.npy", mmap_mode="r")[b_idx], np.float32)).to(dev)
        extra[f"{t}_minus_out0"] = tp[..., 0] - yb_out[..., 0]
        extra[f"{t}_minus_out1"] = tp[..., 1] - yb_out[..., 1]
    del xb
    rows = slice(WARMUP, T, 4)                                 # every fourth row for the statistics
    S = sig[:, rows].reshape(-1, sig.shape[-1])
    E = torch.stack([v[:, rows] for v in extra.values()], -1).reshape(-1, len(extra))
    report = {"run": args.run, "n_seq": args.n_seq, "signals": names, "targets": list(extra), "layers": []}

    # downstream ablation on a fixed B subsample: the unit's output replaced by its mean on the probe sample
    base_pred, yB, mB = predict_split(model, valid, b_all, dev)
    report["B"] = score(base_pred, yB, mB)["wp_mask"]
    b_abl = np.sort(rng.choice(b_all, min(args.ablate_seq, len(b_all)), replace=False))
    base_pred, yB, mB = predict_split(model, valid, b_abl, dev)
    base = score(base_pred, yB, mB)["wp_mask"]
    report["ablation_subset_B"] = base

    for layer, H in enumerate(hb):
        Hf = H[:, rows].reshape(-1, H.shape[-1])
        n_units = Hf.shape[1]
        mu, sd = Hf.mean(0), Hf.std(0)
        sat = (Hf.abs() > 0.95).float().mean(0)
        cs = corr_matrix(Hf, S)                                    # (units, signals)
        ce = corr_matrix(Hf, E)
        Sz = (S - S.mean(0)) / (S.std(0) + 1e-9)
        Hz = (Hf - mu) / (sd + 1e-9)
        G = Sz.double().T @ Sz.double() / len(Sz)
        coef = torch.linalg.solve(G + 1e-3 * torch.eye(len(G), device=dev, dtype=torch.float64),
                                  Sz.double().T @ Hz.double() / len(Sz))
        r2 = 1 - ((Hz.double() - Sz.double() @ coef) ** 2).mean(0)
        ac = []
        for lag in LAGS:
            a, b = H[:, WARMUP:-lag], H[:, WARMUP + lag:]
            a = a - a.mean((0, 1))
            b = b - b.mean((0, 1))
            ac.append(((a * b).mean((0, 1)) / (a.std((0, 1)) * b.std((0, 1)) + 1e-12)).double())
        ac = torch.stack(ac, 1)                                    # (units, lags)
        # i0-event sign selectivity: mean activation change over the 16 rows after an up vs a down i0 move
        lm = sig[..., names.index("last_move0")]
        since = sig[..., names.index("log_since_ev0")]
        recent = (since <= math.log1p(16)) & (torch.arange(T, device=dev) >= WARMUP)
        up, dn = recent & (lm > 0), recent & (lm < 0)
        sel = (H[up].mean(0) - H[dn].mean(0)) / (sd + 1e-9)
        # train-period shift
        xh = torch.from_numpy(np.asarray(train.X[h_idx], np.float32)).to(dev)
        hh, _ = cap.run(xh)
        del xh
        Hh = hh[layer][:, rows].reshape(-1, n_units)
        shift = (mu - Hh.mean(0)) / torch.sqrt((sd ** 2 + Hh.std(0) ** 2) / 2 + 1e-12)
        sd_ratio = sd / (Hh.std(0) + 1e-12)
        del hh, Hh
        contrib = (head.abs() * sd.double()[None, :]).sum(0) if layer == len(hb) - 1 else None
        dB = []
        for u in range(min(n_units, args.max_ablate)):
            cap.ablate = (layer, u, float(mu[u]))
            p, _, _ = predict_split(model, valid, b_abl, dev)
            dB.append(score(p, yB, mB)["wp_mask"] - base)
            cap.ablate = None
        dB += [float("nan")] * (n_units - len(dB))
        units = []
        for u in range(n_units):
            order = torch.argsort(-cs[u].abs())[:3].tolist()
            units.append({
                "unit": u, "sd": float(sd[u]), "saturated": float(sat[u]),
                "autocorr": dict(zip(map(str, LAGS), [round(float(v), 4) for v in ac[u]])),
                "top_signals": {names[i]: round(float(cs[u, i]), 4) for i in order},
                "r2_signals": round(float(r2[u]), 4),
                "corr_targets": {k: round(float(ce[u, i]), 4) for i, k in enumerate(extra)},
                "sign_selectivity": round(float(sel[u]), 4),
                "shift_train_to_B": round(float(shift[u]), 4), "sd_ratio_B_over_train": round(float(sd_ratio[u]), 4),
                "ablation_dB": round(dB[u], 6),
                "head_weight": [round(float(w), 5) for w in head[:, u]] if contrib is not None else None,
                "output_share": round(float(contrib[u] / contrib.sum()), 5) if contrib is not None else None,
            })
        ev_ = torch.linalg.eigvalsh(torch.cov(Hf.T.double()))
        pr = float(ev_.sum() ** 2 / (ev_ ** 2).sum())
        report["layers"].append({"layer": layer, "participation_ratio": pr,
                                 "pcs_for_90pct": int((torch.cumsum(ev_.flip(0), 0) / ev_.sum() < 0.9).sum()) + 1,
                                 "units": units,
                                 "signal_unit_max_abs_corr": {n: round(float(cs[:, i].abs().max()), 4)
                                                              for i, n in enumerate(names)},
                                 "target_unit_max_abs_corr": {k: round(float(ce[:, i].abs().max()), 4)
                                                              for i, k in enumerate(extra)}})
        print(json.dumps({"layer": layer, "pr": round(pr, 2), "median_r2": round(float(r2.median()), 3),
                          "max_abs_dB": round(float(np.nanmax(np.abs(dB))), 5)}), flush=True)

    if args.compare:
        other = load(args.compare, dev)
        cap2 = Capture(other)
        xb = torch.from_numpy(np.asarray(valid.X[b_idx], np.float32)).to(dev)
        h2, _ = cap2.run(xb)
        report["compare"] = {"run": args.compare, "layers": []}
        for layer, (a, b) in enumerate(zip(hb, h2)):
            A = a[:, rows].reshape(-1, a.shape[-1])
            Bm = b[:, rows].reshape(-1, b.shape[-1])
            same = torch.diagonal(corr_matrix(A, Bm)).tolist()
            report["compare"]["layers"].append({"layer": layer, "unit_corr": [round(v, 4) for v in same]})
        hw = other.head.weight.detach().double()
        report["compare"]["head_delta"] = (hw - head).tolist()

    out = Path("runs/probes") / f"neuron_atlas_{args.run}.json"
    out.write_text(json.dumps(report, indent=1))
    print(out, flush=True)


if __name__ == "__main__":
    main()
