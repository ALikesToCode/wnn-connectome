"""Look for a local score that tracks the public leaderboard: weighted Pearson on valid sequences ranked by how
unlike train they look (out-of-fold logit of the scripts/period_weights.py classifier).

uv run python scripts/shift_proxy.py
Writes data/valid/period_logit.npy and prints each scored submission's local subsets next to its public score.
Only models that never trained on valid are comparable.
"""
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from connectome.data import ROOT, WARMUP
from connectome.metric import _wp_from_moments
from connectome.train import VALID_B
from period_weights import summaries

# train-only submissions with cached valid predictions (tools/ensemble.py) and their public scores
SCORED = {"gru128_diff": 0.64861, "gru128_rw1": 0.65376, "gru128_rw2": 0.65268, "lstm128_kd10": 0.65578,
          "lstm128_kd12": 0.65671}


def period_logits():
    s_tr, s_va = summaries("train"), summaries("valid")
    X = np.concatenate([s_tr, s_va])
    y = np.r_[np.zeros(len(s_tr)), np.ones(len(s_va))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    return cross_val_predict(clf, X, y, cv=5, method="decision_function")[len(s_tr):]


def seq_moments(preds, Y, M, dev):
    out = []
    for i in range(0, len(Y), 64):
        y = torch.from_numpy(np.ascontiguousarray(Y[i:i + 64, WARMUP:])).to(dev).clamp(-2, 2).double()
        p = torch.from_numpy(np.ascontiguousarray(preds[i:i + 64, WARMUP:])).to(dev).float().clamp(-2, 2).double()
        w = y.abs() * torch.from_numpy(np.ascontiguousarray(M[i:i + 64, WARMUP:])).to(dev).unsqueeze(-1)
        wy, wp = w * y, w * p
        out.append(torch.stack([w.sum(1), wy.sum(1), wp.sum(1), (wy * y).sum(1), (wp * p).sum(1), (wy * p).sum(1)], 1))
    return torch.cat(out).cpu().numpy()


def wp(mom, sel):
    s = mom[sel].sum(0)
    return float(np.mean([_wp_from_moments(s[:, k]) for k in range(2)]))


def main():
    path = ROOT / "valid" / "period_logit.npy"
    if not path.exists():
        np.save(path, period_logits())
    logit = np.load(path)
    n = len(logit)
    rank = np.argsort(np.argsort(logit)) / n          # 0 = most train-like, 1 = most unlike train
    isB = np.isin(np.arange(n), VALID_B)
    subsets = {"all": np.ones(n, bool), "B": isB, "far50": rank >= 0.5, "near50": rank < 0.5,
               "far25": rank >= 0.75, "near25": rank < 0.25, "near10": rank < 0.1}
    dev = torch.device("cuda")
    Y, M = np.load(ROOT / "valid" / "Y.npy", mmap_mode="r"), np.load(ROOT / "valid" / "M.npy", mmap_mode="r")
    rows = {}
    for name, lb in SCORED.items():
        mom = seq_moments(np.load(f"runs/{name}/best.valid.npy", mmap_mode="r"), Y, M, dev)
        rows[name] = dict(lb=lb, **{k: wp(mom, v) for k, v in subsets.items()})
        # train holdout, all rows (no is_scored labels on train), as logged for the saved checkpoint
        rows[name]["hold"] = torch.load(f"runs/{name}/best.pt", weights_only=False, map_location="cpu")["rec"]["hold_all"]
    keys = list(subsets) + ["hold"]
    print(f"{'model':14s} {'public':>8s} " + " ".join(f"{k:>8s}" for k in keys))
    for name, r in rows.items():
        print(f"{name:14s} {r['lb']:8.5f} " + " ".join(f"{r[k]:8.5f}" for k in keys))
    lb = np.array([r["lb"] for r in rows.values()])
    print("corr with public " + " ".join(f"{k}={np.corrcoef(lb, [r[k] for r in rows.values()])[0, 1]:+.3f}" for k in keys))
    d, w = rows["gru128_diff"], rows["gru128_rw1"]
    print("row weighting gain (public +0.00515): " + " ".join(f"{k}={w[k] - d[k]:+.5f}" for k in keys))
    print(json.dumps({k: float(np.mean(v)) for k, v in subsets.items()}))


if __name__ == "__main__":
    main()
