"""Valid-B score of the noncausal lookahead teachers, which see k rows past the predicted row.

Measures how much of the distance from our causal score to 1 is information that only the future holds.
PYTHONPATH=. CUDA_VISIBLE_DEVICES= python scripts/lookahead_ladder.py
"""
import numpy as np

from connectome.data import Split
from connectome.train import VALID_B


def wp(y, p):
    w = np.abs(y)
    W = w.sum()
    my, mp = (w * y).sum() / W, (w * p).sum() / W
    return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum())


def main():
    v = Split("valid")
    b = np.sort(VALID_B)
    Y = np.clip(np.asarray(v.Y[b], np.float64), -2, 2)
    M = np.asarray(v.M[b]).copy()
    M[:, :99] = False
    for name in ["ENS6", "LA8", "LA16", "LA16ENS", "LA32", "LA64"]:
        try:
            P = np.load(f"data/valid/{name}.npy", mmap_mode="r")
        except FileNotFoundError:
            print(name, "missing")
            continue
        P = np.clip(np.asarray(P[b], np.float64), -2, 2)
        s = [wp(Y[..., k][M], P[..., k][M]) for k in range(2)]
        print(f"{name:8s} B {np.mean(s):.5f}  (t0 {s[0]:.5f}, t1 {s[1]:.5f})", flush=True)


if __name__ == "__main__":
    main()
