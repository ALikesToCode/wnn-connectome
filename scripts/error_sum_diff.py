"""Split the valid-B error of gru128_ens6_e6 into its t0+t1 part and its t0-t1 (direction) part.

PYTHONPATH=. CUDA_VISIBLE_DEVICES= python scripts/error_sum_diff.py
"""
import numpy as np

from connectome.data import Split
from connectome.train import VALID_B


def wp(y, p, w):
    W = w.sum()
    my, mp = (w * y).sum() / W, (w * p).sum() / W
    return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum())


def main():
    v = Split("valid")
    b = np.sort(VALID_B)
    P = np.load("runs/gru128_ens6_e6/last.valid.npy", mmap_mode="r")
    Y = np.clip(np.asarray(v.Y[b], np.float64), -2, 2)
    Pb = np.clip(np.asarray(P[b], np.float64), -2, 2)
    m = np.asarray(v.M[b]).copy()
    m[:, :99] = False
    y0, y1, p0, p1 = Y[..., 0][m], Y[..., 1][m], Pb[..., 0][m], Pb[..., 1][m]
    s0, s1 = wp(y0, p0, np.abs(y0)), wp(y1, p1, np.abs(y1))
    print(f"metric t0 {s0:.5f} t1 {s1:.5f} mean {(s0 + s1) / 2:.5f}")
    S, D, u = y0 + y1, y0 - y1, np.ones_like(y0)
    print(f"unweighted corr: sum {wp(S, p0 + p1, u):.4f} diff {wp(D, p0 - p1, u):.4f} | "
          f"variance share of the sum {np.var(S) / (np.var(S) + np.var(D)):.3f}")
    print(f"var t0 {np.var(y0):.4f} t1 {np.var(y1):.4f} sum {np.var(S):.4f} diff {np.var(D):.4f} "
          f"corr(t0,t1) {np.corrcoef(y0, y1)[0, 1]:.4f}")
    e0, e1 = y0 - p0, y1 - p1
    print(f"error var t0 {np.var(e0):.4f} = sum part {np.var((e0 + e1) / 2):.4f} + "
          f"difference part {np.var((e0 - e1) / 2):.4f} (+ cross term)")
    print("t0+t1 quantiles 1/10/50/90/99%", np.round(np.quantile(S, [0.01, 0.1, 0.5, 0.9, 0.99]), 3))


if __name__ == "__main__":
    main()
