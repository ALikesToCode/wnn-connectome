"""Score ensembles of the cached causal students (scripts/pool_predict.py) on valid B.

PYTHONPATH=. python scripts/pool_ensemble.py --cache DIR

Selection never looks at B except the labelled B-oracle rows, which are an optimistic ceiling.
Pools: "train-only" (no valid data; selection on valid A or the train holdout) and "all" (adds valid-A
fine-tunes; selection on the train holdout). Greedy = Caruana forward selection with replacement.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

dev = torch.device("cuda")


class Set:
    """Rows of one evaluation set: targets (2, N) clipped, weights (2, N), predictions (2, K, N) float16."""

    def __init__(self, y, w, P):
        self.y = torch.from_numpy(np.clip(y, -2, 2).T.copy()).to(dev, torch.float64)
        self.w = torch.from_numpy(w.T.copy()).to(dev, torch.float64)
        self.P = P
        self.W = self.w.sum(1)
        self.yc = self.y - (self.w * self.y).sum(1, keepdim=True) / self.W[:, None]
        self.vy = (self.w * self.yc ** 2).sum(1)
        self.a = self.dot(self.w * self.yc)               # (2, K) sum w yc p_i
        self.b = self.dot(self.w, sq=True)                # sum w p_i^2
        self.c = self.dot(self.w)                         # sum w p_i

    def dot(self, v, sq=False, step=1 << 20):
        out = torch.zeros(2, self.P.shape[1], dtype=torch.float64, device=dev)
        for k in range(2):
            for s in range(0, self.P.shape[2], step):
                p = self.P[k, :, s:s + step].float()
                vv = v[k, s:s + step].float()
                out[k] += ((p * p) @ vv if sq else p @ vv).double()
        return out

    def score(self, weights):
        """Exact metric (predictions clipped) of the weighted average sum_i weights_i p_i / sum_i weights_i."""
        wt = torch.as_tensor(np.asarray(weights, np.float64) / np.sum(weights), device=dev)
        r = []
        for k in range(2):
            p = torch.zeros(self.P.shape[2], dtype=torch.float64, device=dev)
            for i in torch.nonzero(wt).flatten().tolist():
                p += wt[i].double() * self.P[k, i].double()
            p = p.clamp(-2, 2)
            w, y = self.w[k], self.y[k]
            pc = p - (w * p).sum() / self.W[k]
            yc = y - (w * y).sum() / self.W[k]
            r.append(float((w * yc * pc).sum() / torch.sqrt((w * yc * yc).sum() * (w * pc * pc).sum())))
        return float(np.mean(r))

    def candidates(self, s):
        """Unclipped correlation of s + p_i for every member i, mean over targets: (K,)."""
        if s is None:
            cov, var = self.a, self.b - self.c ** 2 / self.W[:, None]
        else:
            s = s.double()
            ws = self.w * s
            d = self.dot(ws)
            ss, s1 = (ws * s).sum(1, keepdim=True), ws.sum(1, keepdim=True)
            cov = (ws * self.yc).sum(1, keepdim=True) + self.a
            var = ss + 2 * d + self.b - (s1 + self.c) ** 2 / self.W[:, None]
        return (cov / torch.sqrt(var.clamp_min(1e-30) * self.vy[:, None])).mean(0)

    def combo(self, weights):
        wt = torch.as_tensor(np.asarray(weights, np.float32), device=dev)
        out = torch.zeros(2, self.P.shape[2], dtype=torch.float32, device=dev)
        for i in torch.nonzero(wt).flatten().tolist():
            out += wt[i] * self.P[:, i].float()
        return out


def greedy(sel, members, steps=60):
    """Forward selection with replacement on `sel`, restricted to member indices; returns count vectors."""
    K = sel.P.shape[1]
    mask = torch.full((K,), float("-inf"), device=dev, dtype=torch.float64)
    mask[members] = 0
    counts, path = np.zeros(K), []
    for _ in range(steps):
        s = sel.combo(counts) if counts.any() else None
        i = int(torch.argmax(sel.candidates(s) + mask))
        counts[i] += 1
        path.append(counts.copy())
    return path


def best_pair(sel, members):
    K = sel.P.shape[1]
    mask = torch.full((K,), float("-inf"), device=dev, dtype=torch.float64)
    mask[members] = 0
    best = (-1.0, None)
    for i in members:
        e = np.zeros(K)
        e[i] = 1
        sc = sel.candidates(sel.combo(e)) + mask
        sc[i] = float("-inf")
        j = int(torch.argmax(sc))
        if float(sc[j]) > best[0]:
            best = (float(sc[j]), (i, j))
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    D = ap.parse_args().cache
    inv = json.loads((D / "inventory.json").read_text())
    t = np.load(D / "targets.npz")
    names = sorted(p.stem for p in (D / "preds").glob("*.npz"))
    pv = [np.load(D / "preds" / f"{n}.npz") for n in names]
    isB = t["isB"]
    yv = t["yv"]

    def stack(rows):
        return torch.from_numpy(np.stack([p["pv"][rows] for p in pv], 1).transpose(2, 1, 0).copy()).to(dev)

    A = Set(yv[~isB], np.abs(np.clip(yv[~isB], -2, 2)), stack(~isB))
    B = Set(yv[isB], np.abs(np.clip(yv[isB], -2, 2)), stack(isB))
    hold_names = [n for n, p in zip(names, pv) if "ph" in p.files]
    hidx = [names.index(n) for n in hold_names]
    yh = t["yh"].reshape(-1, 2)
    wh = np.abs(np.clip(yh, -2, 2)) * t["p3"].reshape(-1, 1)
    Ph = np.zeros((2, len(names), yh.shape[0]), np.float16)
    for i in hidx:
        Ph[:, i] = pv[i]["ph"].reshape(-1, 2).T
    H = Set(yh, wh, torch.from_numpy(Ph).to(dev))
    del Ph

    K = len(names)
    one = np.eye(K)
    single = {n: {"A": A.score(one[i]), "B": B.score(one[i]),
                  "hold": H.score(one[i]) if i in hidx else None, "valid": inv[n]["valid"]}
              for i, n in enumerate(names)}
    (D / "singles.json").write_text(json.dumps(single, indent=1))
    clean = [i for i, n in enumerate(names) if inv[n]["valid"] == "none"]
    clean_h = [i for i in clean if i in hidx]
    res = {"n_models": K, "n_train_only": len(clean), "n_holdout_clean": len(hidx)}

    def describe(w):
        w = np.asarray(w, float) / np.sum(w)
        top = np.argsort(-w)[:12]
        return {"B": round(B.score(w), 5), "A": round(A.score(w), 5),
                "hold": round(H.score(w), 5) if set(np.nonzero(w)[0]) <= set(hidx) else None,
                "members": int((w > 0).sum()), "top": {names[i]: round(float(w[i]), 3) for i in top if w[i] > 0}}

    def mean_of(idx):
        w = np.zeros(K)
        w[idx] = 1
        return w

    def run_greedy(tag, sel, members):
        path = greedy(sel, members)
        scores = [sel.score(c) for c in path]
        k = int(np.argmax(scores))
        res[tag] = describe(path[k]) | {"steps": k + 1, "sel_score": round(scores[k], 5)}
        print(tag, res[tag], flush=True)

    def pick_single(tag, sel, members):
        i = max(members, key=lambda j: sel.score(one[j]))
        res[tag] = describe(one[i])
        print(tag, res[tag], flush=True)

    def pair(tag, sel, members):
        i, j = best_pair(sel, members)
        res[tag] = describe(mean_of([i, j]))
        print(tag, res[tag], flush=True)

    res["train_only_mean_all"] = describe(mean_of(clean))
    res["all_mean_all"] = describe(mean_of(list(range(K))))
    print("means", res["train_only_mean_all"]["B"], res["all_mean_all"]["B"], flush=True)
    pick_single("train_only_best_single_by_A", A, clean)
    pair("train_only_best_pair_by_A", A, clean)
    run_greedy("train_only_greedy_by_A", A, clean)
    run_greedy("train_only_greedy_by_hold", H, clean_h)
    pick_single("all_best_single_by_hold", H, hidx)
    pair("all_best_pair_by_hold", H, hidx)
    run_greedy("all_greedy_by_hold", H, hidx)
    pick_single("oracle_best_single_by_B", B, list(range(K)))
    pair("oracle_best_pair_by_B", B, list(range(K)))
    run_greedy("oracle_greedy_by_B", B, list(range(K)))
    (D / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
