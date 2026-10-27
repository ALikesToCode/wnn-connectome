"""Fit the conditional readout (connectome.readout) on a frozen model's valid predictions and score it.

uv run python scripts/readout_head.py --base runs/lstm128_kd12/best.pt --fit A --out runs/heads/lstmkd12_A.npz \
    --apply runs/ft_lstmkd12_vA_kd5/best.pt
--fit A: fit on valid half A; report valid half B for the base and for every --apply checkpoint, which reuses
the head unchanged. --fit all: fit on all valid (for submissions); nothing is held out. --fit hold: fit on the
400 train holdout sequences (train period, unseen in training; train has no is_scored labels, so rows with
P3 >= 0.5 stand in for scored rows); report valid B.
Ridge strength and a shrinkage factor come from held-out weighted squared error over 4 sequence folds of the
fit set. Input constants and price signs come from 64 train sequences.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from connectome.data import WARMUP, Prefetcher, Split, T, holdout_split
from connectome.metric import _wp_from_moments, predict_split
from connectome.model import ModelConfig, SeqModel
from connectome.readout import INSTRUMENTS, N_PHI, Head, book_summaries, design
from connectome.train import VALID_B

BLOCK = 16
LAMBDAS = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1)   # times the total weight of the fit rows
SHRINK = (0.25, 0.5, 0.75, 1.0)


def load(ckpt, dev):
    ck = torch.load(ckpt, weights_only=False, map_location="cpu")
    m = SeqModel(ModelConfig.from_json(ck["config"]))
    m.load_state_dict(ck["state_dict"])
    return m.to(dev)


def input_constants(train: Split, dev, n=64):
    """Mean/sd of every column and the sign of each price column in the first PCA axis of its
    instrument's price changes."""
    idx = np.sort(np.random.default_rng(0).choice(train.n, n, replace=False))
    x = torch.from_numpy(train.batch(idx)[0][:, WARMUP:]).to(dev).double()
    xmean, xstd = x.mean((0, 1)), x.std((0, 1)).clamp_min(1e-6)
    signs = torch.ones(112, dtype=torch.float64, device=dev)
    for off in INSTRUMENTS:
        z = (x[..., off:off + 22] - xmean[off:off + 22]) / xstd[off:off + 22]
        d = (z[:, 1:] - z[:, :-1]).reshape(-1, 22)
        d = d[(d != 0).any(1)]
        v = torch.linalg.eigh(d.T @ d)[1][:, -1]
        s = torch.where(v >= 0, 1.0, -1.0)
        signs[off:off + 22] = s * s[0]
    return xmean.float(), xstd.float(), signs.float()


def blocks(split: Split, idx, with_p=False):
    """(block idx, (x, y, m[, p])) for blocks of sorted idx; drains its Prefetcher so buffers are recycled."""
    idx = np.sort(idx)
    bl = [idx[i:i + BLOCK] for i in range(0, len(idx), BLOCK)]
    for j, item in enumerate(Prefetcher(split, bl, with_p=with_p, reuse=True)):
        yield bl[j], item


def scored_rows(split, idx, preds, consts, dev, proxy=False):
    """Yields (block idx, phi, raw p, clipped y, block-local row mask) over the scored rows."""
    for b, (x, y, m, *pm) in blocks(split, idx, with_p=proxy):
        mm = (pm[0] >= 0.5 if proxy else m)[:, WARMUP:].to(dev)
        x = x.to(dev, non_blocking=True)[:, WARMUP:][mm]
        yy = y.to(dev)[:, WARMUP:][mm].clamp(-2, 2)
        p = torch.from_numpy(preds[b, WARMUP:]).to(dev)[mm]
        yield b, design(p, book_summaries(x, *consts)), p, yy, mm


def seq_moments(adj, Y, M, dev):
    """Per-sequence weighted moments (n, 6, 2) on scored rows, for paired sequence bootstraps."""
    out = []
    for i in range(0, len(Y), 64):
        y = torch.from_numpy(Y[i:i + 64, WARMUP:]).to(dev).clamp(-2, 2).double()
        p = torch.from_numpy(adj[i:i + 64, WARMUP:]).to(dev).clamp(-2, 2).double()
        w = y.abs() * torch.from_numpy(M[i:i + 64, WARMUP:]).to(dev).unsqueeze(-1)
        wy, wp = w * y, w * p
        out.append(torch.stack([w.sum(1), wy.sum(1), wp.sum(1), (wy * y).sum(1), (wp * p).sum(1), (wy * p).sum(1)], 1))
    return torch.cat(out).cpu().numpy()


def wp_of(mom):
    return float(np.mean([_wp_from_moments(mom.sum(0)[:, k]) for k in range(2)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="checkpoint whose valid predictions the head is fit on")
    ap.add_argument("--fit", choices=["A", "all", "hold"], default="A")
    ap.add_argument("--out", required=True)
    ap.add_argument("--apply", nargs="*", default=[], help="more checkpoints to score with the same head")
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda")
    train, valid = Split("train", "P3"), Split("valid", "P3")
    consts = input_constants(train, dev)
    base = load(args.base, dev)
    preds = predict_split(base, valid, np.arange(valid.n), dev)[0]
    if args.fit == "hold":
        fit_split, fit_idx = train, holdout_split(train.n, 400, seed=0)[1]
        fit_preds = np.zeros((train.n, T, 2), np.float32)   # only the holdout rows are ever touched
        fit_preds[fit_idx] = predict_split(base, train, fit_idx, dev)[0]
    else:
        fit_split, fit_preds = valid, preds
        fit_idx = np.arange(valid.n) if args.fit == "all" else np.setdiff1d(np.arange(valid.n), VALID_B)
    fold_of = np.random.default_rng(7).permutation(len(fit_idx)) % 4
    fold = np.full(fit_split.n, -1)
    fold[fit_idx] = fold_of

    # pass 1: standardization of phi over the scored fit rows
    s1 = torch.zeros(N_PHI, dtype=torch.float64, device=dev)
    s2, cnt = torch.zeros_like(s1), 0
    for _, f, *_ in scored_rows(fit_split, fit_idx, fit_preds, consts, dev, args.fit == "hold"):
        f = f.double()
        s1 += f.sum(0)
        s2 += (f * f).sum(0)
        cnt += len(f)
    fmean = s1 / cnt
    fstd = (s2 / cnt - fmean ** 2).clamp_min(1e-12).sqrt()

    # pass 2: per-fold weighted normal equations for the residual clip(y) - p
    A = torch.zeros(4, 2, N_PHI + 1, N_PHI + 1, dtype=torch.float64, device=dev)
    bv = torch.zeros(4, 2, N_PHI + 1, dtype=torch.float64, device=dev)
    c = torch.zeros(4, 2, dtype=torch.float64, device=dev)
    for b, f, p, y, mm in scored_rows(fit_split, fit_idx, fit_preds, consts, dev, args.fit == "hold"):
        z = ((f.double() - fmean) / fstd).clamp(-20, 20)
        z = torch.cat([torch.ones(len(z), 1, dtype=z.dtype, device=dev), z], 1)
        r = y.double() - p.double()
        w = y.double().abs()
        fo = torch.from_numpy(fold[b]).to(dev).view(-1, 1).expand_as(mm)[mm]
        for k in range(4):
            sel = fo == k
            zk = z[sel]
            for t in range(2):
                wt = w[sel, t]
                A[k, t] += zk.T @ (zk * wt[:, None])
                bv[k, t] += zk.T @ (wt * r[sel, t])
                c[k, t] += (wt * r[sel, t] ** 2).sum()

    pen = torch.eye(N_PHI + 1, dtype=torch.float64, device=dev)
    pen[0, 0] = 0
    coef = torch.zeros(2, N_PHI + 1, dtype=torch.float64, device=dev)
    chosen = []
    for t in range(2):
        W = A[:, t, 0, 0].sum()
        best = None
        for lam in LAMBDAS:
            sse = np.zeros(len(SHRINK))
            try:
                for k in range(4):
                    o = [j for j in range(4) if j != k]
                    beta = torch.linalg.solve(A[o, t].sum(0) + lam * W * pen, bv[o, t].sum(0))
                    q, l = float(beta @ A[k, t] @ beta), float(beta @ bv[k, t])
                    sse += [float(c[k, t]) - 2 * a * l + a * a * q for a in SHRINK]
            except torch.linalg.LinAlgError:  # constant columns in a small fit set
                continue
            j = int(sse.argmin())
            if best is None or sse[j] < best[0]:
                best = (float(sse[j]), lam, SHRINK[j])
        _, lam, a = best
        coef[t] = a * torch.linalg.solve(A[:, t].sum(0) + lam * W * pen, bv[:, t].sum(0))
        chosen.append({"lambda": lam, "shrink": a, "sse_gain": float(1 - best[0] / c[:, t].sum())})
        print(f"t{t}: lambda {lam:g} x W, shrink {a}, held-out weighted SSE -{chosen[-1]['sse_gain']:.5f}", flush=True)

    arrays = dict(xmean=consts[0], xstd=consts[1], signs=consts[2], fmean=fmean, fstd=fstd, coef=coef)
    arrays = {k: v.float().cpu().numpy() for k, v in arrays.items()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **arrays)
    head = Head(arrays, dev)

    rep = dict(base=args.base, fit=args.fit, rows_fit=cnt, chosen=chosen, models={})
    Y, M = np.asarray(valid.Y), np.asarray(valid.M)
    ev = np.arange(valid.n) if args.fit == "all" else np.sort(VALID_B)
    rng = np.random.default_rng(11)
    boots = [np.bincount(rng.integers(0, len(ev), len(ev)), minlength=len(ev)) for _ in range(1000)]
    for ck in [args.base] + args.apply:
        p0 = preds if ck == args.base else predict_split(load(ck, dev), valid, np.arange(valid.n), dev)[0]
        adj = p0.copy()
        with torch.no_grad():
            for b, (x, _, _) in blocks(valid, np.arange(valid.n)):
                x = x.to(dev, non_blocking=True)[:, WARMUP:]
                adj[b, WARMUP:] = head(torch.from_numpy(p0[b, WARMUP:]).to(dev), x).cpu().numpy()
        m0, m1 = seq_moments(p0[ev], Y[ev], M[ev], dev), seq_moments(adj[ev], Y[ev], M[ev], dev)
        gains = [float(np.mean([_wp_from_moments((bw @ m1.reshape(len(ev), -1)).reshape(6, 2)[:, k]) -
                                _wp_from_moments((bw @ m0.reshape(len(ev), -1)).reshape(6, 2)[:, k]) for k in range(2)]))
                 for bw in boots]
        r = dict(base=wp_of(m0), head=wp_of(m1), gain=wp_of(m1) - wp_of(m0),
                 ci95=[float(np.quantile(gains, .025)), float(np.quantile(gains, .975))])
        rep["models"][ck] = r
        print(f"{ck}: {'valid (in-sample)' if args.fit == 'all' else 'B'} {r['base']:.5f} -> {r['head']:.5f} "
              f"({r['gain']:+.5f}, 95% [{r['ci95'][0]:+.5f}, {r['ci95'][1]:+.5f}])", flush=True)
    rep["secs"] = time.time() - t0
    Path(args.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
