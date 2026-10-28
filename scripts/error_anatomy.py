"""Where does the best causal model lose to future-seeing teachers? (valid B, diagnostic only)

For each bucket of scored rows the global weighted Pearson splits additively:
    WP = sum_b C_b,  C_b = sum_{rows in b} w (y - mean_y)(p - mean_p) / (S_y S_p)
with the global weighted means and norms, so C_b(teacher) - C_b(causal) is bucket b's exact share of the gap.
Buckets: sequence position, |y| size, causal i0 volatility (mean |d mid| over the past 200 rows; edges from
valid A) and row type (i0 mid change / trade-column change / quiet).
Calibration check: a per-bucket affine map of the causal prediction fitted on valid A and applied to B. The
buckets are causal, so any gain it finds could be deployed; none means scale/offset is not the problem.

PYTHONPATH=. python scripts/error_anatomy.py [--causal ENS6] [--teachers LA16 LA64] [--out runs/anatomy.json]
"""
import argparse
import json

import numpy as np

from connectome.data import ROOT, WARMUP
from connectome.train import VALID_B

POS_EDGES = [WARMUP, 500, 2000, 5000, 10000, 20000]


def load(name, idx):
    a = np.load(ROOT / "valid" / f"{name}.npy", mmap_mode="r")
    return np.clip(np.asarray(a[idx, WARMUP:], np.float32), -2, 2)


def row_features(idx):
    """Causal per-row descriptors: 200-row mean |d mid| of i0 and the row type."""
    X = np.load(ROOT / "valid" / "X.npy", mmap_mode="r")
    vol, kind = [], []
    for s in idx:
        x = np.asarray(X[s])
        mid = (x[:, 0] + x[:, 11]) / 2
        dm = np.abs(np.diff(mid, prepend=mid[0]))
        cs = np.concatenate([[0.0], np.cumsum(dm, dtype=np.float64)])
        t = np.arange(len(mid))
        lo = np.maximum(t + 1 - 200, 0)
        vol.append(((cs[t + 1] - cs[lo]) / (t + 1 - lo))[WARMUP:])
        trade = np.any(np.diff(x[:, 44:52], axis=0, prepend=x[:1, 44:52]) != 0, axis=1)
        kind.append(np.where(dm > 0, 2, np.where(trade, 1, 0))[WARMUP:])
    return np.stack(vol), np.stack(kind)


def contributions(y, p, w, bucket, nb):
    """Additive per-bucket share of the global weighted Pearson, one target."""
    W = w.sum()
    my, mp = (w * y).sum() / W, (w * p).sum() / W
    sy = np.sqrt((w * (y - my) ** 2).sum())
    sp = np.sqrt((w * (p - mp) ** 2).sum())
    num = np.bincount(bucket, w * (y - my) * (p - mp), nb)
    var_share = np.bincount(bucket, w * (y - my) ** 2, nb) / sy**2
    return num / (sy * sp), var_share


def wp(y, p, w):
    W = w.sum()
    my, mp = (w * y).sum() / W, (w * p).sum() / W
    return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum())


def calibrate(yA, pA, wA, bA, pB, bB, nb):
    """Per-bucket weighted least squares y ~ a_b p + c_b on A, applied to B."""
    out = pB.copy()
    for b in range(nb):
        m = bA == b
        if wA[m].sum() == 0:
            continue
        W = wA[m].sum()
        mp, my = (wA[m] * pA[m]).sum() / W, (wA[m] * yA[m]).sum() / W
        a = (wA[m] * (pA[m] - mp) * (yA[m] - my)).sum() / max((wA[m] * (pA[m] - mp) ** 2).sum(), 1e-12)
        out[bB == b] = a * (pB[bB == b] - mp) + my
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--causal", default="ENS6")
    ap.add_argument("--teachers", nargs="+", default=["LA16", "LA64"])
    ap.add_argument("--out", default="runs/anatomy.json")
    args = ap.parse_args()
    idx_b = VALID_B
    idx_a = np.setdiff1d(np.arange(1873), VALID_B)
    rep = {}
    data = {}
    for half, idx in (("A", idx_a), ("B", idx_b)):
        M = np.asarray(np.load(ROOT / "valid" / "M.npy", mmap_mode="r")[idx, WARMUP:], bool)
        vol, kind = row_features(idx)
        pos = np.broadcast_to(np.arange(WARMUP, 20000), M.shape)
        data[half] = {"M": M, "vol": vol, "kind": kind, "pos": pos, "Y": load("Y", idx),
                      "P": load(args.causal, idx),
                      "T": {t: load(t, idx) for t in args.teachers} if half == "B" else {}}
    A, B = data["A"], data["B"]
    vol_edges = np.quantile(A["vol"][A["M"]], [0.2, 0.4, 0.6, 0.8])
    for D in (A, B):
        D["buckets"] = {
            "position": (np.digitize(D["pos"], POS_EDGES[1:-1]), len(POS_EDGES) - 1),
            "vol_quintile": (np.digitize(D["vol"], vol_edges), 5),
            "row_type(quiet,trade,mid)": (D["kind"], 3),
        }
    for k in range(2):
        tk = f"t{k}"
        yB, mB = B["Y"][..., k][B["M"]], B["M"]
        wB = np.abs(yB)
        pB = B["P"][..., k][mB]
        res = {"WP_" + args.causal: round(float(wp(yB, pB, wB)), 5)}
        for t in args.teachers:
            res["WP_" + t] = round(float(wp(yB, B["T"][t][..., k][mB], wB)), 5)
        ay = np.abs(yB)
        yq = np.quantile(ay, [0.5, 0.8, 0.95, 0.99])
        bks = {n: (b[mB], nb) for n, (b, nb) in B["buckets"].items()}
        bks["abs_y(<p50,<p80,<p95,<p99,top1%)"] = (np.digitize(ay, yq), 5)
        for name, (b, nb) in bks.items():
            c_p, share = contributions(yB, pB, wB, b, nb)
            row = {"target_var_share": np.round(share, 4).tolist(), "C_" + args.causal: np.round(c_p, 5).tolist()}
            for t in args.teachers:
                c_t, _ = contributions(yB, B["T"][t][..., k][mB], wB, b, nb)
                row["gap_" + t] = np.round(c_t - c_p, 5).tolist()
            res[name] = row
        yA, mA = A["Y"][..., k][A["M"]], A["M"]
        cal = {}
        for name, (bAll, nb) in A["buckets"].items():
            pBc = calibrate(yA, A["P"][..., k][mA], np.abs(yA), bAll[mA], pB, B["buckets"][name][0][mB], nb)
            cal[name] = round(float(wp(yB, pBc, wB) - wp(yB, pB, wB)), 5)
        res["calibration_gain_B"] = cal
        rep[tk] = res
        print(tk, json.dumps(res), flush=True)
    rep["vol_edges"] = vol_edges.tolist()
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=1)


if __name__ == "__main__":
    main()
