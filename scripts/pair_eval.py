"""Score a fixed-weight blend of runs on valid B (true mask) against a reference run, with a paired chain bootstrap.

No weights are fitted: valid-A fine-tuned members have seen A, so A cannot choose them. Also reports each member's
B and the members' weighted prediction correlation per target on B.
PYTHONPATH=. python -m scripts.pair_eval --reference RUN --members RUN RUN [--weights 0.5 0.5] --out PATH
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from connectome.data import WARMUP, Split
from connectome.metric import predict_split
from connectome.train import RUNS, VALID_B
from scripts.layer_probe import bootstrap, six_moments, wp
from scripts.student_anatomy import load


def blend(preds, weights):
    weights = np.asarray(weights, np.float64)
    if len(preds) != len(weights) or not len(preds) or not np.isfinite(weights).all() or (weights < 0).any() \
            or weights.sum() <= 0:
        raise ValueError("one finite nonnegative weight per member, with a positive total")
    weights = weights / weights.sum()
    return sum(float(w) * np.clip(p, -2, 2) for w, p in zip(weights, preds)).astype(np.float32)


def weighted_corr(a, b, y, m):
    """Per-target correlation of two prediction arrays under the metric weights |clip y| on scored rows."""
    out = []
    for k in range(2):
        w = (np.abs(np.clip(y[..., k], -2, 2)) * m).astype(np.float64).ravel()
        x, z = np.clip(a[..., k], -2, 2).astype(np.float64).ravel(), np.clip(b[..., k], -2, 2).astype(np.float64).ravel()
        mx, mz = (w * x).sum() / w.sum(), (w * z).sum() / w.sum()
        cov = (w * (x - mx) * (z - mz)).sum()
        out.append(float(cov / np.sqrt((w * (x - mx) ** 2).sum() * (w * (z - mz) ** 2).sum())))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("choose a new output path; existing results are never overwritten")
    weights = args.weights or [1.0] * len(args.members)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    valid = Split("valid", "P3")
    idx = np.sort(VALID_B)
    groups = np.load(RUNS / "probes/chain_ids_m2.npy")[-valid.n:][idx]

    def moments(pred, y, m):
        return six_moments(torch.from_numpy(y), torch.from_numpy(pred), torch.from_numpy(m.astype(np.float64))).numpy()

    ref, y, m = predict_split(load(args.reference, dev), valid, idx, dev)
    ref, y, m = ref[:, WARMUP:], y[:, WARMUP:], m[:, WARMUP:]
    base = moments(ref, y, m)
    preds, report = [], {"reference": args.reference, "reference_B": wp(base), "members": {}, "weights": weights}
    for name in args.members:
        p = predict_split(load(name, dev), valid, idx, dev)[0][:, WARMUP:]
        preds.append(p)
        report["members"][name] = {"B": wp(moments(p, y, m)), "corr_with_reference": weighted_corr(p, ref, y, m)}
    if len(preds) == 2:
        report["member_corr"] = weighted_corr(preds[0], preds[1], y, m)
    mixed = moments(blend(preds, weights), y, m)
    report["blend_B"] = wp(mixed)
    report["gain_vs_reference"] = report["blend_B"] - report["reference_B"]
    report["ci95_chain"] = bootstrap(base, mixed, groups)
    print(json.dumps(report, indent=1), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
