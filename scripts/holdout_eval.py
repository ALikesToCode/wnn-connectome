"""Score runs on valid B (true mask) and on the 400 model-unseen train holdout sequences (|y| x P3 weights).

The train split has no is_scored mask (M is all False), so the holdout uses P3 as a soft mask; compare runs
with each other on it, not with valid scores.
PYTHONPATH=. python scripts/holdout_eval.py RUN [RUN ...]
"""
import argparse
import json

import numpy as np
import torch

from connectome.data import WARMUP, Split, holdout_split
from connectome.metric import predict_split, score
from connectome.train import VALID_B
from scripts.student_anatomy import load


def soft_wp(pred, y, p3):
    """Mean over targets of the clipped |y| x P3 weighted Pearson after warm-up."""
    out = []
    for k in range(2):
        yk = np.clip(y[:, WARMUP:, k], -2, 2).astype(np.float64).ravel()
        pk = np.clip(pred[:, WARMUP:, k], -2, 2).astype(np.float64).ravel()
        w = np.abs(yk) * p3[:, WARMUP:].astype(np.float64).ravel()
        W = w.sum()
        my, mp = (w * yk).sum() / W, (w * pk).sum() / W
        out.append((w * (yk - my) * (pk - mp)).sum() / np.sqrt((w * (yk - my) ** 2).sum() * (w * (pk - mp) ** 2).sum()))
    return round(float(np.mean(out)), 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--batch", type=int, default=128, help="sequences per prediction batch (memory only)")
    args = ap.parse_args()
    dev = torch.device("cuda")
    train, valid = Split("train", "P3"), Split("valid", "P3")
    _, hold = holdout_split(train.n, 400, seed=0)
    hold = np.sort(hold)
    p3 = np.asarray(train.Pa.mm[hold], np.float32)
    for name in args.runs:
        model = load(name, dev)
        pb, yb, mb = predict_split(model, valid, np.sort(VALID_B), dev, batch=args.batch)
        ph, yh, _ = predict_split(model, train, hold, dev, batch=args.batch)
        print(json.dumps({"run": name, "B": round(score(pb, yb, mb)["wp_mask"], 5),
                          "train_holdout_p3": soft_wp(ph, yh, p3)}), flush=True)


if __name__ == "__main__":
    main()
