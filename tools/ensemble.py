"""Cache validation predictions per checkpoint and score weighted ensembles.

uv run python tools/ensemble.py runs/a/best.pt runs/b/best.pt [--weights 0.5,0.5] [--greedy]
Predictions are cached next to each checkpoint as <ckpt>.valid.npy (float16, (1873, 20000, 2)).
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

from connectome.data import WARMUP, Split, T
from connectome.metric import predict_split, weighted_pearson
from connectome.model import ModelConfig, SeqModel
from connectome.train import VALID_B


def cached_preds(ckpt: Path, valid: Split, device):
    cache = ckpt.with_suffix(".valid.npy")
    if cache.exists() and cache.stat().st_mtime >= ckpt.stat().st_mtime:
        return np.load(cache, mmap_mode="r")
    ck = torch.load(ckpt, weights_only=False, map_location="cpu")
    m = SeqModel(ModelConfig.from_json(ck["config"]))
    m.load_state_dict(ck["state_dict"])
    m = m.to(device)
    preds, _, _ = predict_split(m, valid, np.arange(valid.n), device, batch=32)
    np.save(cache, preds.astype(np.float16))
    return np.load(cache, mmap_mode="r")


def wp(preds, Y, sel):
    return float(np.mean([weighted_pearson(Y[..., k][sel], preds[..., k][sel]) for k in range(2)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+", type=Path)
    ap.add_argument("--weights", default="")
    ap.add_argument("--greedy", action="store_true", help="greedy forward selection with replacement")
    a = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    valid = Split("valid")
    dev = torch.device("cuda")
    Y = np.asarray(valid.Y)
    M = np.array(valid.M)
    M[:, :WARMUP] = False
    sel = M
    selB = np.zeros_like(M)
    selB[VALID_B] = M[VALID_B]
    P = [cached_preds(c, valid, dev) for c in a.ckpts]
    # standardise scale per model so weights mean the same thing for every member
    Pm = [np.asarray(p[sel], np.float32) for p in P]          # (n_sel, 2) each
    Ys = Y[sel]
    PmB = [np.asarray(p[selB], np.float32) for p in P]
    YB = Y[selB]

    def score(ws, which="all"):
        pm, yy = (Pm, Ys) if which == "all" else (PmB, YB)
        comb = sum(w * p for w, p in zip(ws, pm))
        return float(np.mean([weighted_pearson(yy[:, k], comb[:, k]) for k in range(2)]))

    for c, p in zip(a.ckpts, Pm):
        print(f"{c}: valid {score([1.0 if q is p else 0.0 for q in Pm]):.5f}  "
              f"B {score([1.0 if q is p else 0.0 for q in Pm], 'B'):.5f}")
    n = len(P)
    ws = [float(w) for w in a.weights.split(",")] if a.weights else [1.0 / n] * n
    print(f"weights {ws}: valid {score(ws):.5f}  B {score(ws, 'B'):.5f}")
    if a.greedy:
        chosen = []
        for _ in range(2 * n):
            best = max(range(n), key=lambda i: score([(chosen + [i]).count(j) for j in range(n)]))
            chosen.append(best)
            w = [chosen.count(j) / len(chosen) for j in range(n)]
            print(f"greedy {len(chosen)}: {np.round(w, 3).tolist()} valid {score(w):.5f} B {score(w, 'B'):.5f}")
    if n >= 2:
        for i, j in itertools.combinations(range(n), 2):
            w = [0.0] * n
            w[i] = w[j] = 0.5
            print(f"pair {i},{j}: valid {score(w):.5f}  B {score(w, 'B'):.5f}")


if __name__ == "__main__":
    main()
