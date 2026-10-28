"""Exact-lattice support audit of the labels, before any lattice training head is built.

Per split: integrality of Y / q, per-class support of clipped lattice cells, metric-weighted mass per
(k0, k1) cell, terminal clip-cell shares, and how much the joint departs from its two marginals.
Train rows are weighted by P3 (no true mask exists there); valid rows by the true scored mask. Row mass
for the joint uses the preregistered rule mean(|clip y0|, |clip y1|); marginals use each target's own
|clip y|. This describes labels only: marginal structure is an upper bound, not a conditional gain.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from connectome.data import ROOT, WARMUP
from connectome.lattice import SUPPORT, half_width, lattice_index
from connectome.mixup import LATTICE_Q, lattice_classes


def entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def summarize(joint, m0, m1, q):
    c = half_width(q)
    total = joint.sum()
    if total <= 0:
        return {"rows_weight": 0.0}
    p = joint / total
    p0, p1 = m0 / m0.sum(), m1 / m1.sum()
    a, b = p.sum(1), p.sum(0)
    k = np.arange(-c - 1, c + 2)
    sums = {}
    for i in range(len(k)):
        for j in range(len(k)):
            if p[i, j] > 0:
                key = int(k[i] + k[j])
                sums[key] = sums.get(key, 0.0) + float(p[i, j])
    mean0, mean1 = (a * k).sum(), (b * k).sum()
    cov = (p * np.outer(k - mean0, k - mean1)).sum()
    corr = cov / np.sqrt((a * (k - mean0) ** 2).sum() * (b * (k - mean1) ** 2).sum())
    return {
        "q": float(q), "half_width": c, "cells_per_target": len(k), "joint_cells": len(k) ** 2,
        "occupied_joint_cells_99pct": int((np.cumsum(np.sort(p.ravel())[::-1]) < .99).sum() + 1),
        "clip_cell_share_t0": float(p0[[0, -1]].sum()), "clip_cell_share_t1": float(p1[[0, -1]].sum()),
        "marginal_t0": {int(v): float(w) for v, w in zip(k, p0) if w > 1e-4},
        "marginal_t1": {int(v): float(w) for v, w in zip(k, p1) if w > 1e-4},
        "sum_k0_k1": {key: round(v, 6) for key, v in sorted(sums.items()) if v > 1e-4},
        "weighted_corr_k": float(corr),
        "entropy_k0": entropy(a), "entropy_k1": entropy(b), "entropy_joint": entropy(p.ravel()),
        "mutual_information_nats": entropy(a) + entropy(b) - entropy(p.ravel()),
    }


def audit_split(name, ids=None):
    y_all = np.load(ROOT / name / "Y.npy", mmap_mode="r")
    rows = np.load(ROOT / name / ("M.npy" if name == "valid" else "P3.npy"), mmap_mode="r")
    ids = np.arange(len(y_all)) if ids is None else np.asarray(ids)
    classes = lattice_classes(y_all, ids)
    joint = [np.zeros((s, s)) for s in SUPPORT]
    marg = [[np.zeros(s), np.zeros(s)] for s in SUPPORT]
    worst, resid_hist, n_rows = 0.0, np.zeros(7, np.int64), 0
    off = []
    for sid in ids:
        cls = int(classes[sid])
        q = LATTICE_Q[cls]
        y = np.asarray(y_all[sid, WARMUP:], dtype=np.float64)
        r = np.asarray(rows[sid, WARMUP:], dtype=np.float64)
        resid = np.abs(y / q - np.rint(y / q))
        seq_worst = float(resid.max())
        worst = max(worst, seq_worst)
        if seq_worst > 1e-3:
            off.append({"sequence": int(sid), "class": cls, "max_residual": seq_worst})
        # residual decades: <1e-6, <1e-5, ..., <1e-1, >=1e-1
        resid_hist += np.bincount(np.clip(np.floor(np.log10(np.maximum(resid.ravel(), 1e-12))) + 7, 0, 6)
                                  .astype(int), minlength=7)
        n_rows += resid.size
        w = np.abs(np.clip(y, -2, 2))
        idx = lattice_index(y, q)
        np.add.at(joint[cls], (idx[:, 0], idx[:, 1]), w.mean(1) * r)
        np.add.at(marg[cls][0], idx[:, 0], w[:, 0] * r)
        np.add.at(marg[cls][1], idx[:, 1], w[:, 1] * r)
    by_class = {}
    weight_total = sum(j.sum() for j in joint)
    for cls, q in enumerate(LATTICE_Q):
        s = summarize(joint[cls], *marg[cls], q)
        s["sequences"] = int((classes[ids] == cls).sum())
        s["joint_weight_share"] = float(joint[cls].sum() / weight_total)
        by_class[str(cls)] = s
    return {"sequences": len(ids), "row_weight": "true scored mask" if name == "valid" else "P3",
            "max_residual": worst, "off_lattice_sequences": off,
            "residual_decade_counts": {lab: int(v) for lab, v in zip(
                ["<1e-6", "1e-6", "1e-5", "1e-4", "1e-3", "1e-2", ">=1e-1"], resid_hist)},
            "rows_checked": n_rows, "classes": by_class}, classes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N sequences per split (smoke runs only)")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("choose a new output path; existing results are never overwritten")
    report = {"lattice_q": LATTICE_Q.tolist(), "support_per_class": list(SUPPORT),
              "joint_row_weight": "mean(|clip y0|, |clip y1|) x row weight", "splits": {}}
    for name in ("train", "valid"):
        n = len(np.load(ROOT / name / "Y.npy", mmap_mode="r"))
        ids = np.arange(min(n, args.limit)) if args.limit else None
        report["splits"][name], classes = audit_split(name, ids)
        # agreement with the class arrays derived in the external review, when present
        ext = Path("runs/probes") / f"{name}_tick.npy"
        if ext.exists():
            q_ext = np.load(ext)
            use = np.arange(len(classes)) if ids is None else ids
            report["splits"][name]["agreement_with_tick_array"] = float(
                np.mean(np.isclose(LATTICE_Q[classes[use]], q_ext[use], atol=1e-5)))
            report["splits"][name]["tick_array_sha256"] = hashlib.sha256(ext.read_bytes()).hexdigest()
        print(json.dumps({"split": name, "max_residual": report["splits"][name]["max_residual"],
                          "off": len(report["splits"][name]["off_lattice_sequences"])}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=1, allow_nan=False)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
