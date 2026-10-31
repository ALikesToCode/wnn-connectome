"""Per-column tail check of the standardized 224 model inputs (raw 112 + first differences), CPU only.

Standardizes 50 random train and 50 random valid sequences (rows >= 99) with the gru128_ens6_e6 statistics and
reports kurtosis, the share of rows beyond 8 standard deviations and extremes (RESEARCH_20261031_INPUT_SQUASH.md).
PYTHONPATH=. CUDA_VISIBLE_DEVICES= python scripts/input_tails.py
"""
import json
from pathlib import Path

import numpy as np
import torch

from connectome.data import Split

ck = torch.load("runs/gru128_ens6_e6/last.pt", map_location="cpu", weights_only=False)
sd = ck.get("model", ck) if isinstance(ck, dict) else ck
sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
mean, std = sd["feat_mean"].numpy(), sd["feat_std"].numpy()
out = {}
for split_name, n in (("train", 50), ("valid", 50)):
    s = Split(split_name)
    idx = np.sort(np.random.default_rng(7).choice(s.n, n, replace=False))
    X = np.asarray(s.X[idx], np.float32)                       # (n, T, 112)
    D = np.diff(X, axis=1, prepend=X[:, :1])
    U = (np.concatenate([X, D], -1) - mean) / std               # (n, T, 224)
    U = U[:, 99:].reshape(-1, 224).astype(np.float64)
    m, v = U.mean(0), U.var(0)
    kurt = ((U - m) ** 4).mean(0) / np.maximum(v, 1e-12) ** 2 - 3
    a = np.abs(U)
    q = np.quantile(a, [0.5, 0.99, 0.9999], axis=0)
    # share of the column's second moment carried by its largest 0.1% of |u|
    thr = np.quantile(a, 0.999, axis=0)
    top_share = ((U ** 2) * (a >= thr)).sum(0) / np.maximum((U ** 2).sum(0), 1e-12)
    out[split_name] = {"kurt": kurt.round(1).tolist(), "frac_gt8": (a > 8).mean(0).round(6).tolist(),
                       "max": a.max(0).round(1).tolist(), "median": q[0].round(3).tolist(),
                       "p99": q[1].round(2).tolist(), "p9999": q[2].round(1).tolist(),
                       "top01_share": top_share.round(3).tolist(), "mean": m.round(3).tolist(),
                       "var": v.round(3).tolist()}
    names = [f"x{j}" for j in range(112)] + [f"d{j}" for j in range(112)]
    order = np.argsort(-top_share)
    print(split_name, "columns with >50% of second moment in top 0.1% of rows:", int((top_share > 0.5).sum()),
          "| >90%:", int((top_share > 0.9).sum()), "| kurtosis>100:", int((kurt > 100).sum()),
          "| any |u|>8 share>1e-3:", int(((a > 8).mean(0) > 1e-3).sum()))
    print("  worst 12:", [(names[j], round(float(top_share[j]), 2), round(float(kurt[j])), round(float(a.max(0)[j]), 1),
                           round(float(q[0][j]), 3)) for j in order[:12]])
    print("  var range raw:", float(v[:112].min()), float(v[:112].max()), " diff:", float(v[112:].min()), float(v[112:].max()))
    print("  median |u| raw cols <0.05:", int((q[0][:112] < 0.05).sum()), " diff cols median 0:", int((q[0][112:] == 0).sum()))
Path("runs/input_tails_20261031").mkdir(parents=True, exist_ok=True)
Path("runs/input_tails_20261031/tails.json").write_text(json.dumps(out))
