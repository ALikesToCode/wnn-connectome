"""Can the per-sequence prediction level be improved from information the student could compute?

The student anatomy probe shows that replacing each valid sequence's |y|-weighted mean prediction with the
realized mean lifts B by ~0.036, while the student's sequence levels correlate only ~0.85 with the realized
ones. This probe asks where better level information could come from. Ridge models are fit on valid half A
and scored on half B, predicting the realized level from the student's own level plus per-sequence summaries:
- input means / stds / mean absolute row changes over the whole sequence (a NON-causal ceiling for a
  sequence-context pathway), and over the first 2,000 rows only (what an early prefix already reveals);
- lookahead-teacher levels (also non-causal: they show whether local future windows know the level).
Each fitted level replaces the student's level exactly in the moment algebra of scripts/student_anatomy.py
(not re-clipped). Diagnostics only; nothing here is usable at inference as is.

Usage: PYTHONPATH=. python scripts/level_probe.py --anatomy runs/probes/student_anatomy_v1.npz \
       --out runs/probes/level_probe_v1.json
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from connectome.data import ROOT, WARMUP
from connectome.train import VALID_B
from scripts.student_anatomy import score

EARLY = 2000


def summaries(batch=16):
    X = np.load(ROOT / "valid" / "X.npy", mmap_mode="r")
    out = {k: np.zeros((X.shape[0], X.shape[2])) for k in ("mu", "sd", "act", "mu_early", "sd_early")}
    for lo in range(0, X.shape[0], batch):
        x = np.asarray(X[lo:lo + batch, WARMUP:], dtype=np.float64)
        out["mu"][lo:lo + batch] = x.mean(1)
        out["sd"][lo:lo + batch] = x.std(1)
        out["act"][lo:lo + batch] = np.abs(np.diff(x, axis=1)).mean(1)
        e = x[:, :EARLY - WARMUP]
        out["mu_early"][lo:lo + batch] = e.mean(1)
        out["sd_early"][lo:lo + batch] = e.std(1)
        if lo % 320 == 0:
            print(f"{lo}/{X.shape[0]} sequences", flush=True)
    return out


def teacher_levels(names):
    Y = np.load(ROOT / "valid" / "Y.npy", mmap_mode="r")
    M = np.load(ROOT / "valid" / "M.npy", mmap_mode="r")
    T = {n: np.load(ROOT / "valid" / f"{n}.npy", mmap_mode="r") for n in names}
    W = np.zeros((Y.shape[0], 2))
    lev = {n: np.zeros((Y.shape[0], 2)) for n in names}
    for lo in range(0, Y.shape[0], 64):
        y = np.clip(np.asarray(Y[lo:lo + 64], np.float64), -2, 2)
        m = np.asarray(M[lo:lo + 64], np.float64)
        m[:, :WARMUP] = 0
        w = np.abs(y) * m[..., None]
        W[lo:lo + 64] = w.sum(1)
        for n in names:
            lev[n][lo:lo + 64] = (w * np.asarray(T[n][lo:lo + 64], np.float64)).sum(1)
    return W, {n: v / np.maximum(W, 1e-12) for n, v in lev.items()}


def ridge_fit(F, y, w, lam):
    mu = (w[:, None] * F).sum(0) / w.sum()
    sd = np.sqrt((w[:, None] * (F - mu) ** 2).sum(0) / w.sum()) + 1e-12
    Z = (F - mu) / sd
    ym = (w * y).sum() / w.sum()
    A = Z.T @ (w[:, None] * Z) + lam * w.sum() * np.eye(Z.shape[1])
    beta = np.linalg.solve(A, Z.T @ (w * (y - ym)))
    return lambda G: ym + ((G - mu) / sd) @ beta


def cv_lambda(F, y, w, lams=(1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0), folds=5, seed=0):
    perm = np.random.default_rng(seed).permutation(len(y))
    best = None
    for lam in lams:
        err = 0.0
        for f in range(folds):
            te = perm[f::folds]
            tr = np.setdiff1d(perm, te)
            pred = ridge_fit(F[tr], y[tr], w[tr], lam)(F[te])
            err += (w[te] * (pred - y[te]) ** 2).sum()
        if best is None or err < best[1]:
            best = (lam, err)
    return best[0]


def weighted_corr(a, b, w):
    w = w / w.sum()
    a, b = a - (w * a).sum(), b - (w * b).sum()
    return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum()))


def replace_level(six, new_level):
    """Moments after p -> p - pbar_s + new_level_s per sequence and target (not re-clipped)."""
    W, WY, WP, WYY, WPP, WYP = np.moveaxis(six, 1, 0)
    c = new_level - WP / np.maximum(W, 1e-12)
    return np.stack([W, WY, WP + c * W, WYY, WPP + 2 * c * WP + c * c * W, WYP + c * WY], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anatomy", default="runs/probes/student_anatomy_v1.npz")
    ap.add_argument("--reference", default="gru128_la16a1_e6")
    ap.add_argument("--teachers", nargs="+", default=["LA16", "LA64"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists")

    z = np.load(args.anatomy)
    names = [str(n) for n in z["names"]]
    k = names.index(args.reference)
    base, lin, cross, pair = z["base"], z["lin"][:, k], z["cross"][:, k], z["pair"][:, k, k]
    W, WY, WYY = base[:, 0], base[:, 1], base[:, 2]
    six = np.stack([W, WY, lin, WYY, pair, cross], 1)          # (N, 6, 2)
    level_y, level_p = WY / np.maximum(W, 1e-12), lin / np.maximum(W, 1e-12)

    Wt, tlev = teacher_levels(args.teachers)
    assert np.allclose(Wt, W, rtol=1e-4), "teacher-level weights disagree with the anatomy moments"
    S = summaries()
    density = z["density"]

    B = np.zeros(len(W), bool)
    B[VALID_B] = True
    A = ~B
    rep = {"reference": args.reference, "B_base": score(six[B]).tolist(),
           "B_oracle_level": score(replace_level(six[B], level_y[B])).tolist(),
           "notes": "Ridge fit on valid A, scored on B; summaries over rows >= WARMUP. NOT causal: diagnostics "
                    "of where level information lives. Moments are not re-clipped.",
           "level_corr_B": {}, "B_with_fitted_level": {}, "lambda": {}}
    for tname, lev in tlev.items():
        rep["level_corr_B"][f"teacher_{tname}_raw"] = [weighted_corr(lev[B, d], level_y[B, d], W[B, d]) for d in range(2)]
    rep["level_corr_B"]["student_raw"] = [weighted_corr(level_p[B, d], level_y[B, d], W[B, d]) for d in range(2)]

    sets = {
        "student_level": lambda d: level_p[:, [d]],
        "student_both_levels": lambda d: level_p,
        "+density": lambda d: np.c_[level_p, density],
        "+early_summaries": lambda d: np.c_[level_p, density, S["mu_early"], S["sd_early"]],
        "+full_summaries": lambda d: np.c_[level_p, density, S["mu"], S["sd"], S["act"]],
        "full_summaries_only": lambda d: np.c_[density, S["mu"], S["sd"], S["act"]],
    }
    for tname in args.teachers:
        sets[f"+teacher_{tname}"] = lambda d, t=tname: np.c_[level_p, tlev[t]]
    for tag, make in sets.items():
        fitted = np.zeros_like(level_y)
        lams = []
        for d in range(2):
            F = make(d)
            lam = cv_lambda(F[A], level_y[A, d], W[A, d])
            fitted[:, d] = ridge_fit(F[A], level_y[A, d], W[A, d], lam)(F)
            lams.append(lam)
        rep["lambda"][tag] = lams
        rep["level_corr_B"][tag] = [weighted_corr(fitted[B, d], level_y[B, d], W[B, d]) for d in range(2)]
        rep["B_with_fitted_level"][tag] = score(replace_level(six[B], fitted[B])).tolist()
        print(tag, np.round(rep["level_corr_B"][tag], 4), np.round(np.mean(rep["B_with_fitted_level"][tag]), 5),
              flush=True)

    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, indent=2))
    os.link(tmp, out)
    tmp.unlink()
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
