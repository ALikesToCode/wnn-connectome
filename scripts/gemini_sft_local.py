"""Local controls for the Gemini arm: models fitted on exactly Gemini's numeric inputs (RESEARCH_20261031_SCALE_LLM.md).

Ridge (penalty picked on the 500 validation rows) and a two-layer MLP (early stopping on the same rows) read the
same (8, 112) contexts as the text examples, fitted on the same 35,000 training rows. Both are scored with ENS6
on the 5,000 matched valid-B rows. If they match tuned Gemini, the input representation limits Gemini.

    PYTHONPATH=. .venv/bin/python scripts/gemini_sft_local.py runs/gemini_sft_20261031
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from connectome.metric import weighted_pearson


def score(y, p) -> float:
    return float(np.mean([weighted_pearson(y[:, k], p[:, k]) for k in range(2)]))


def ridge(xtr, ytr, xva, yva):
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    a, b = (xtr - mu) / sd, (xva - mu) / sd
    a1, b1 = np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]
    best = None
    for lam in 10.0 ** np.arange(-1, 6):
        reg = lam * np.eye(a1.shape[1])
        reg[-1, -1] = 0
        w = np.linalg.solve(a1.T @ a1 + reg, a1.T @ ytr)
        s = score(yva, b1 @ w)
        if best is None or s > best[0]:
            best = (s, lam, w)
    return best[1], lambda x: np.c_[(x - mu) / sd, np.ones(len(x))] @ best[2]


def mlp(xtr, ytr, xva, yva, seed=0, epochs=60):
    torch.manual_seed(seed)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    f = lambda x: torch.tensor((x - mu) / sd, dtype=torch.float32)
    a, b, ya = f(xtr), f(xva), torch.tensor(ytr, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(a.shape[1], 512), torch.nn.GELU(), torch.nn.Dropout(0.2),
                              torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Dropout(0.2),
                              torch.nn.Linear(512, 2))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    best = (-np.inf, None, 0)
    for ep in range(epochs):
        net.train()
        for idx in torch.randperm(len(a)).split(256):
            opt.zero_grad()
            torch.nn.functional.mse_loss(net(a[idx]), ya[idx].clamp(-5, 5)).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            s = score(yva, net(b).numpy())
        if s > best[0]:
            best = (s, {k: v.clone() for k, v in net.state_dict().items()}, ep)
    net.load_state_dict(best[1])
    net.eval()

    def predict(x):
        with torch.no_grad():
            return net(f(x)).numpy()
    return best[2], predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    args = ap.parse_args()
    data = Path(args.data)
    tr, va, ev = (np.load(data / f"{k}.npz") for k in ("train", "val", "eval"))
    flat = lambda z: z["ctx"].reshape(len(z["ctx"]), -1).astype(np.float64)
    xtr, xva, xev = flat(tr), flat(va), flat(ev)
    lam, ridge_pred = ridge(xtr, tr["y"], xva, va["y"])
    ep, mlp_pred = mlp(xtr.astype(np.float32), tr["y"], xva.astype(np.float32), va["y"])
    res = {"rows": len(xev), "ens6": round(score(ev["y"], ev["ens6"]), 5),
           "ridge": round(score(ev["y"], ridge_pred(xev)), 5), "ridge_lambda": lam,
           "mlp": round(score(ev["y"], mlp_pred(xev.astype(np.float32))), 5), "mlp_best_epoch": ep}
    (data / "local_controls.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
