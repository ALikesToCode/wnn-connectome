"""Do label-trained students fit their own training sequences better than unseen ones? (diagnostic)

Two bagged models A and B (connectome.train --bag-frac) each left out a different random 20% of the
train sequences. On S_A = (in A's bag, out of B's) and S_B = (out of A's, in B's), the paired difference
(score_A - score_B) cancels sequence difficulty, so
    memorization = ((A - B) on S_A - (A - B) on S_B) / 2
is each model's in-bag advantage over the same model on sequences it never saw. Weights: |y| x P3.
The same paired contrast is reported for the correlation of per-sequence levels and of within-sequence
deviations, to locate what is memorized.

PYTHONPATH=. python scripts/memorization_probe.py gru128_bag1 gru128_bag2 [--n 600]
"""
import argparse
import json

import numpy as np
import torch

from connectome.data import WARMUP, Split, holdout_split
from connectome.metric import predict_split, score
from connectome.train import RUNS
from scripts.student_anatomy import load


def level_within(pred, y, p3):
    """Weighted correlation of per-sequence levels and of within-sequence deviations, mean over targets."""
    yc = np.clip(y[:, WARMUP:], -2, 2).astype(np.float64)
    pc = np.clip(pred[:, WARMUP:], -2, 2).astype(np.float64)
    w = np.abs(yc) * p3[:, WARMUP:, None]
    W = w.sum(1)
    ly, lp = (w * yc).sum(1) / W, (w * pc).sum(1) / W
    out = []
    for k in range(2):
        a, b, v = ly[:, k], lp[:, k], W[:, k]
        a, b = a - (v * a).sum() / v.sum(), b - (v * b).sum() / v.sum()
        lev = (v * a * b).sum() / np.sqrt((v * a * a).sum() * (v * b * b).sum())
        dy, dp, ww = yc[..., k] - ly[:, None, k], pc[..., k] - lp[:, None, k], w[..., k]
        within = (ww * dy * dp).sum() / np.sqrt((ww * dy * dy).sum() * (ww * dp * dp).sum())
        out.append((lev, within))
    return [round(float(np.mean([o[i] for o in out])), 5) for i in range(2)]


def bag_of(name, n_train):
    a = json.loads((RUNS / name / "meta.json").read_text())["args"]
    tr, _ = holdout_split(n_train, a["holdout"], seed=0)
    rb = np.random.default_rng(1000 + a["bag_seed"])
    return np.sort(rb.choice(tr, int(len(tr) * a["bag_frac"]), replace=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--n", type=int, default=600)
    args = ap.parse_args()
    dev = torch.device("cuda")
    train = Split("train", "P3")
    bag_a = bag_of(args.a, train.n)
    bag_b = bag_of(args.b, train.n)
    rng = np.random.default_rng(0)
    sets = {"S_A": np.setdiff1d(bag_a, bag_b), "S_B": np.setdiff1d(bag_b, bag_a)}
    sets = {k: np.sort(rng.choice(v, min(args.n, len(v)), replace=False)) for k, v in sets.items()}
    res, lw = {}, {}
    for k, idx in sets.items():
        p3 = np.asarray(train.Pa.mm[idx], np.float32)
        for name in (args.a, args.b):
            pred, y, _ = predict_split(load(name, dev), train, idx, dev)
            res[(k, name)] = score(pred, y, p3)["wp_mask"]
            lw[(k, name)] = level_within(pred, y, p3)
    d_a = res[("S_A", args.a)] - res[("S_A", args.b)]
    d_b = res[("S_B", args.a)] - res[("S_B", args.b)]
    out = {f"{k}/{n}": round(v, 5) for (k, n), v in res.items()}
    out["memorization"] = round((d_a - d_b) / 2, 5)
    for i, part in enumerate(("level_corr", "within_corr")):
        da = lw[("S_A", args.a)][i] - lw[("S_A", args.b)][i]
        db = lw[("S_B", args.a)][i] - lw[("S_B", args.b)][i]
        out[f"memorization_{part}"] = round((da - db) / 2, 5)
        out[f"{part}_oob_mean"] = round((lw[("S_A", args.b)][i] + lw[("S_B", args.a)][i]) / 2, 5)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
