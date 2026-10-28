"""Mechanism check for lattice-auxiliary students on valid B (true scored mask).

Per run: global B, within-class B WP per lattice class (classes derived in-repo from the labels), and the
class-3 tail direction: |clip y|-weighted sign AUC on scored rows with |y/q| >= 2. Paired chain-bootstrap
B gains against the first (reference) run. Diagnostic only: B is reused, and these are not new gates.
PYTHONPATH=. python -m scripts.lattice_eval --out PATH REFERENCE RUN [RUN ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from connectome.data import WARMUP, Split
from connectome.metric import predict_split
from connectome.mixup import LATTICE_Q, lattice_classes
from connectome.train import RUNS, VALID_B
from scripts.layer_probe import bootstrap, six_moments, wp
from scripts.student_anatomy import load


def weighted_auc(score, positive, weight):
    """P(score_pos > score_neg) under product weights, ties counted half."""
    order = np.argsort(score, kind="mergesort")
    s, pos, w = score[order], positive[order], weight[order]
    _, start, counts = np.unique(s, return_index=True, return_counts=True)
    auc = 0.0
    neg_below = 0.0
    for a, n in zip(start, counts):
        wp_, wn = w[a:a + n][pos[a:a + n]].sum(), w[a:a + n][~pos[a:a + n]].sum()
        auc += wp_ * (neg_below + 0.5 * wn)
        neg_below += wn
    total = w[pos].sum() * w[~pos].sum()
    return float(auc / total) if total > 0 else float("nan")


def tail_auc(pred, y, mask, q):
    out = []
    for k in range(2):
        rows = mask & (np.abs(y[..., k]) / q >= 2 - 1e-6)
        yk, pk = y[..., k][rows], pred[..., k][rows]
        out.append(weighted_auc(pk.astype(np.float64), yk > 0, np.abs(np.clip(yk, -2, 2)).astype(np.float64)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists() or len(args.runs) < 2:
        ap.error("need a reference and at least one run, and a new output path")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    valid = Split("valid", "P3")
    idx = np.sort(VALID_B)
    classes = lattice_classes(valid.Y, idx)[idx]
    groups = np.load(RUNS / "probes/chain_ids_m2.npy")[-valid.n:][idx]
    report = {"reference": args.runs[0], "sequences": len(idx),
              "class_sequences": np.bincount(classes, minlength=4).tolist(), "runs": {}}
    base = None
    for name in args.runs:
        pred, y, m = predict_split(load(name, dev), valid, idx, dev)
        pred, y, m = pred[:, WARMUP:], y[:, WARMUP:], m[:, WARMUP:]
        mom = six_moments(torch.from_numpy(y), torch.from_numpy(pred), torch.from_numpy(m.astype(np.float64))).numpy()
        r = {"B": wp(mom), "class_wp": {}}
        for c in range(4):
            r["class_wp"][str(c)] = wp(mom[classes == c])
        s3 = classes == 3
        r["class3_tail_sign_auc"] = tail_auc(pred[s3], y[s3], m[s3], LATTICE_Q[3])
        if base is None:
            base = mom
        else:
            r["B_gain_vs_reference"] = r["B"] - wp(base)
            r["ci95_chain"] = bootstrap(base, mom, groups)
            r["class3_gain_ci95_chain"] = bootstrap(base[s3], mom[s3], groups[s3])
        report["runs"][name] = r
        print(json.dumps({name: r}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
