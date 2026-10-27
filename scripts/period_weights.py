"""Importance weights that make train sequences look like the valid period (covariate-shift correction).

Per sequence summaries (change rate of each feature group, mean and within-sequence sd of every column) feed a
logistic classifier of train vs valid. A train sequence's weight is its density ratio p / (1 - p), rescaled to
mean 1 and clipped. connectome.train --seq-weight NAME resamples train sequences each epoch in proportion to it.

uv run python scripts/period_weights.py --out SW1
Writes data/train/<out>_seqw.npy (float64, (n_train,)) and runs/period_weights_<out>.json (fit report).
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from connectome.data import ROOT, WARMUP
from connectome.model import EVENT_GROUPS


def summaries(split, n_threads=8):
    X = np.load(ROOT / split / "X.npy", mmap_mode="r")

    def one(i):
        x = np.asarray(X[i, WARMUP:])
        chg = x[1:] != x[:-1]
        rates = [chg[:, a:b].any(1).mean() for a, b in EVENT_GROUPS]
        return np.concatenate([rates, x.mean(0), x.std(0)])

    with ThreadPoolExecutor(n_threads) as ex:
        return np.stack(list(ex.map(one, range(X.shape[0]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--C", type=float, default=0.1, help="inverse L2 strength of the classifier")
    ap.add_argument("--clip", type=float, default=10.0, help="clip weights to [1/clip, clip] before rescaling")
    args = ap.parse_args()
    s_tr, s_va = summaries("train"), summaries("valid")
    X = np.concatenate([s_tr, s_va])
    y = np.r_[np.zeros(len(s_tr)), np.ones(len(s_va))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=2000, class_weight="balanced"))
    # out-of-fold probabilities, so a sequence's weight does not come from a model that saw it
    p = cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, p)
    pt = np.clip(p[:len(s_tr)], 1e-4, 1 - 1e-4)
    w = np.clip(pt / (1 - pt), 1 / args.clip, args.clip)
    w = w / w.mean()
    ess = w.sum() ** 2 / (w ** 2).sum()
    np.save(ROOT / "train" / f"{args.out}_seqw.npy", w)
    rep = dict(auc=auc, ess=ess, n_train=len(w), w_quantiles=np.quantile(w, [0, .1, .5, .9, .99, 1]).tolist(),
               rate_i0_train=float(s_tr[:, 0].mean()), rate_i0_valid=float(s_va[:, 0].mean()),
               rate_i0_train_weighted=float((w * s_tr[:, 0]).sum() / w.sum()), C=args.C, clip=args.clip)
    with open(f"runs/period_weights_{args.out}.json", "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
