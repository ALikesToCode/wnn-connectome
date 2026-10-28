"""How predictable is is_scored once FUTURE rows are allowed? (training-weight question, not inference)

Row weights in training may use future inputs; only the submitted predictor must be causal. This probe
fits gradient-boosted trees on per-row change indicators of the seven raw column groups at offsets
-K..+K, plus the current a0-a7 values, with and without the causal GRU mask probability P3 as an input.
P3 was fitted on valid half A, so both the fitting and the evaluation sequences are disjoint halves of
valid half B, where P3 is out of sample. The key comparison is P3 + future window versus P3 alone.
PYTHONPATH=. python -m scripts.mask_window_probe --out runs/probes/mask_window_v1.json
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

from connectome.data import ROOT, WARMUP
from connectome.model import EVENT_GROUPS
from connectome.train import VALID_B


def row_features(x, k):
    """(T - WARMUP, n) features for rows WARMUP.. of one sequence; offsets beyond the edges read as no change."""
    chg = np.zeros((len(x), len(EVENT_GROUPS)), np.uint8)
    chg[1:] = np.stack([(x[1:, a:b] != x[:-1, a:b]).any(1) for a, b in EVENT_GROUPS], 1)
    pad = np.zeros((k, chg.shape[1]), np.uint8)
    padded = np.concatenate([pad, chg, pad])
    rows = np.arange(WARMUP, len(x))
    cols, names = [], []
    for j in range(-k, k + 1):
        cols.append(padded[rows + k + j])
        names += [f"g{g}@{j:+d}" for g in range(chg.shape[1])]
    cols.append(x[WARMUP:, 104:112].astype(np.float32))
    names += [f"a{i}" for i in range(8)]
    return np.concatenate([c.astype(np.float32) for c in cols], 1), names


def build(ids, X, M, P3, k):
    feats, labels = [], []
    for sid in ids:
        x = np.asarray(X[sid])
        f, names = row_features(x, k)
        feats.append(np.concatenate([f, np.asarray(P3[sid, WARMUP:], np.float32)[:, None]], 1))
        labels.append(np.asarray(M[sid, WARMUP:]))
    return np.concatenate(feats), np.concatenate(labels), [*names, "P3"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--fit", type=int, default=100, help="valid B sequences used for fitting")
    ap.add_argument("--eval", type=int, default=100, help="disjoint valid B sequences used for AUC")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("choose a new output path; existing results are never overwritten")
    X = np.load(ROOT / "valid" / "X.npy", mmap_mode="r")
    M = np.load(ROOT / "valid" / "M.npy", mmap_mode="r")
    P3 = np.load(ROOT / "valid" / "P3.npy", mmap_mode="r")
    rng = np.random.default_rng(20261028)
    pick = rng.choice(VALID_B, args.fit + args.eval, replace=False)
    fit, ev = np.sort(pick[:args.fit]), np.sort(pick[args.fit:])
    Xf, yf, names = build(fit, X, M, P3, args.k)
    Xe, ye, _ = build(ev, X, M, P3, args.k)
    p3 = Xe[:, -1]
    offset = np.array([int(n.split("@")[1]) if "@" in n else 0 for n in names])
    is_p3 = np.array([n == "P3" for n in names])
    is_a = np.array([n.startswith("a") for n in names])
    window = ~is_p3
    windows = {"causal": window & (offset <= 0), "two_sided": window,
               "P3_plus_causal": (offset <= 0), "P3_plus_future": is_p3 | is_a | (offset > 0),
               "P3_plus_two_sided": np.ones(len(names), bool)}
    report = {"k": args.k, "fit_sequences": fit.tolist(), "eval_sequences": ev.tolist(),
              "scored_rate_fit": float(yf.mean()), "scored_rate_eval": float(ye.mean()),
              "P3_auc_eval": float(roc_auc_score(ye, p3)), "windows": {}}
    params = {"objective": "binary", "learning_rate": 0.1, "num_leaves": 63, "min_data_in_leaf": 200,
              "feature_fraction": 0.8, "bagging_fraction": 0.5, "bagging_freq": 1, "num_threads": 2,
              "verbose": -1, "seed": 0}
    for name, keep in windows.items():
        model = lgb.train(params, lgb.Dataset(Xf[:, keep], yf), num_boost_round=300)
        score = model.predict(Xe[:, keep])
        gain = model.feature_importance("gain")
        top = np.argsort(gain)[::-1][:12]
        kept = np.array(names)[keep]
        report["windows"][name] = {"features": int(keep.sum()), "auc": float(roc_auc_score(ye, score)),
                                   "top_features": [[kept[i], float(gain[i] / gain.sum())] for i in top]}
        print(json.dumps({name: report["windows"][name]["auc"]}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=1)
    print(f"P3 AUC on the same rows {report['P3_auc_eval']:.4f}; saved {args.out}")


if __name__ == "__main__":
    main()
