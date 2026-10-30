"""Did hard-example training improve the parts the model is weak at? (RESEARCH_20261030_HARD_EXAMPLES.md)

Blocks of 500 rows after warm-up are ranked by the error of a reference that defines "hard" the same way
scripts/hard_weights.py did on train: out-of-fold fold students (gru128_la16oof_f4_*), error relative to the mean
block error of the tick class, quartiles within class. Each run's score is split exactly into additive quartile
contributions (scripts/error_anatomy.contributions), so its change from the control decomposes too; the
within-quartile correlation and |y|-weighted sign error are reported beside it.
- valid B (out of sample for every run): reference = mean of the four fold students, weights |y| on the true mask;
  again after recalibrating each run on valid A (weighted least squares y ~ a p + b per tick class, and per tick
  class x row type), to separate rescaling from better predictions;
- train (in sample for the fine-tunes): N non-holdout sequences, each scored by the fold student that never saw
  it, weights |y| x P3 as in training.
Quartiles use labels, so this is a diagnostic, not a selection rule.
PYTHONPATH=. python scripts/hard_eval.py hardctl_s0 hardw_s0 hard25_s0 [--train-seq 800]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from connectome.data import WARMUP, Split, T, holdout_split, train_folds
from connectome.metric import predict_split
from connectome.train import VALID_B
from scripts.error_anatomy import contributions, row_features, wp
from scripts.student_anatomy import load

BLOCK = 500
QS = np.array([0.125433, 0.241330, 0.468536, 0.656868])
EDGES = np.array(list(range(0, T - WARMUP, BLOCK)) + [T - WARMUP])   # on rows after warm-up
NAMES = ("easiest", "q2", "q3", "hardest")


def predict(name, split, idx, dev):
    return np.clip(predict_split(load(name, dev), split, idx, dev)[0][:, WARMUP:], -2, 2)


def quartiles(ref, Y, W, cls):
    """Per-row quartile (0 easiest .. 3 hardest, 4 = block without weight) of block hardness within class."""
    e = (W * (Y - ref) ** 2).sum(-1)
    ws = W.sum(-1)
    nb = len(EDGES) - 1
    raw = np.full((len(Y), nb), np.nan)
    for j in range(nb):
        den = ws[:, EDGES[j]:EDGES[j + 1]].sum(1)
        raw[:, j] = np.where(den > 0, e[:, EDGES[j]:EDGES[j + 1]].sum(1) / np.maximum(den, 1e-12), np.nan)
    quart = np.full(raw.shape, 4)
    for c in range(4):
        v = raw[cls == c]
        ok = ~np.isnan(v)
        rel = np.where(ok, v / v[ok].mean(), 0.0)
        cuts = np.quantile(rel[ok], [0.25, 0.5, 0.75])
        quart[cls == c] = np.where(ok, np.searchsorted(cuts, rel, side="right"), 4)
    return np.repeat(quart, np.diff(EDGES), axis=1)


def decompose(P, Y, W, bucket):
    """Mean over targets: score, per-quartile additive contribution, weight share, within correlation, sign error."""
    out = {"score": 0.0} | {n: {"contribution": 0.0, "weight_share": 0.0, "within_corr": 0.0, "sign_error": 0.0}
                            for n in NAMES}
    for k in range(2):
        m = W[..., k] > 0
        y, p, w, b = Y[..., k][m], P[..., k][m], W[..., k][m], bucket[m]
        con, _ = contributions(y, p, w, b, 5)
        out["score"] += float(con.sum()) / 2
        for q, n in enumerate(NAMES):
            s = b == q
            out[n]["contribution"] += float(con[q]) / 2
            out[n]["weight_share"] += float(w[s].sum() / w.sum()) / 2
            out[n]["within_corr"] += float(wp(y[s], p[s], w[s])) / 2
            out[n]["sign_error"] += float((w[s] * (np.sign(p[s]) != np.sign(y[s]))).sum() / w[s].sum()) / 2
    return {k: round(v, 5) if isinstance(v, float) else {kk: round(vv, 5) for kk, vv in v.items()}
            for k, v in out.items()}


def calibrate(PA, YA, WA, cellA, PB, cellB, ncell):
    """Per-cell weighted least squares y ~ a p + b on A, applied to B; one fit per target."""
    out = PB.copy()
    for k in range(2):
        for c in range(ncell):
            m = (cellA == c) & (WA[..., k] > 0)
            if not m.any():
                continue
            p, y, w = PA[..., k][m].astype(np.float64), YA[..., k][m], WA[..., k][m]
            Z = np.stack([p, np.ones_like(p)], 1) * np.sqrt(w)[:, None]
            a, b = np.linalg.lstsq(Z, y * np.sqrt(w), rcond=None)[0]
            out[..., k][cellB == c] = a * PB[..., k][cellB == c] + b
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="control first")
    ap.add_argument("--train-seq", type=int, default=800)
    ap.add_argument("--out", default="runs/probes/hard_eval.json")
    args = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    report = {"block_rows": BLOCK, "runs": args.runs}

    valid = Split("valid")
    b = np.sort(VALID_B)
    cls = np.abs(np.load("runs/probes/valid_tick.npy")[b][:, None] - QS[None, :]).argmin(1)
    Y = np.clip(np.asarray(valid.Y[b], np.float32)[:, WARMUP:], -2, 2)
    W = np.abs(Y) * np.asarray(valid.M[b])[:, WARMUP:, None]
    ref = sum(predict(f"gru128_la16oof_f4_{k}", valid, b, dev) for k in range(4)) / 4
    bucket = quartiles(ref, Y, W, cls)
    a = np.setdiff1d(np.arange(valid.n), VALID_B)
    cls_a = np.abs(np.load("runs/probes/valid_tick.npy")[a][:, None] - QS[None, :]).argmin(1)
    YA = np.clip(np.asarray(valid.Y[a], np.float32)[:, WARMUP:], -2, 2)
    WA = np.abs(YA) * np.asarray(valid.M[a])[:, WARMUP:, None]
    cells = {"class": (np.repeat(cls_a[:, None], YA.shape[1], 1), np.repeat(cls[:, None], Y.shape[1], 1), 4)}
    cells["class_x_rowtype"] = (cells["class"][0] * 3 + row_features(a)[1], cells["class"][1] * 3 + row_features(b)[1], 12)
    report["valid_B"], report["valid_B_calibrated"] = {}, {c: {} for c in cells}
    for n in args.runs:
        PB = predict(n, valid, b, dev)
        report["valid_B"][n] = decompose(PB, Y, W, bucket)
        PA = predict(n, valid, a, dev)
        for c, (ca, cb, nc) in cells.items():
            report["valid_B_calibrated"][c][n] = decompose(calibrate(PA, YA, WA, ca, PB, cb, nc), Y, W, bucket)
        del PA, PB
    print(json.dumps(report["valid_B"]), json.dumps(report["valid_B_calibrated"]), flush=True)

    train = Split("train", "P3")
    tr_cls = np.abs(np.load("runs/probes/train_tick.npy")[:, None] - QS[None, :]).argmin(1)
    pool = np.setdiff1d(np.arange(train.n), holdout_split(train.n, 400, seed=0)[1])
    idx = np.sort(np.random.default_rng(0).choice(pool, args.train_seq, replace=False))
    Y = np.clip(np.asarray(train.Y[idx], np.float32)[:, WARMUP:], -2, 2)
    W = np.abs(Y) * np.asarray(train.Pa.mm[idx], np.float32)[:, WARMUP:, None]
    ref = np.empty_like(Y)
    for k, fold in enumerate(train_folds(train.n, 4, 400)):
        sel = np.isin(idx, fold)
        ref[sel] = predict(f"gru128_la16oof_f4_{k}", train, idx[sel], dev)
    bucket = quartiles(ref, Y, W, tr_cls[idx])
    report["train_in_sample"] = {n: decompose(predict(n, train, idx, dev), Y, W, bucket) for n in args.runs}
    print(json.dumps(report["train_in_sample"]), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
