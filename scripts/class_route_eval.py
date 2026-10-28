"""Score tick-class specialists routed by the causal warm-up router against a pooled control (valid B).

PYTHONPATH=. python scripts/class_route_eval.py CONTROL SPEC0 SPEC1 SPEC2 SPEC3
Reports within-class WP (true class) for the control and each class's specialist, and the global B WP of
the control and of the routed prediction (each B sequence predicted by the specialist of its routed class,
runs/probes/valid_router_class.npy). A SPEC may repeat CONTROL to leave that class unspecialised.
"""
import argparse
import json

import numpy as np
import torch

from connectome.data import WARMUP, Split
from connectome.metric import predict_split
from connectome.train import VALID_B
from scripts.student_anatomy import load


def wp(y, p, w):
    W = w.sum()
    my, mp = (w * y).sum() / W, (w * p).sum() / W
    return float((w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum()))


def score(pred, y, m):
    """Mean over targets of the clipped |y|-weighted Pearson on scored rows."""
    out = []
    for k in range(2):
        yk = np.clip(y[:, WARMUP:, k][m], -2, 2)
        pk = np.clip(pred[:, WARMUP:, k][m], -2, 2)
        out.append(wp(yk, pk, np.abs(yk)))
    return round(float(np.mean(out)), 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("control")
    ap.add_argument("specs", nargs=4)
    args = ap.parse_args()
    dev = torch.device("cuda")
    valid = Split("valid", "P3")
    idx = np.sort(VALID_B)
    ticks = np.load("runs/probes/valid_tick.npy")
    true_c = np.searchsorted(np.unique(ticks), ticks)[idx]
    route = np.load("runs/probes/valid_router_class.npy")[idx]
    preds = {}
    for name in dict.fromkeys([args.control, *args.specs]):
        preds[name], y, m = predict_split(load(name, dev), valid, idx, dev)
    m = m[:, WARMUP:]
    routed = preds[args.control].copy()
    for c, name in enumerate(args.specs):
        routed[route == c] = preds[name][route == c]
    rep = {"control": args.control, "specs": args.specs,
           "B_control": score(preds[args.control], y, m), "B_routed": score(routed, y, m),
           "router_accuracy_B": round(float((route == true_c).mean()), 5)}
    for c, name in enumerate(args.specs):
        s = true_c == c
        rep[f"class{c}"] = {"control": score(preds[args.control][s], y[s], m[s]),
                            "specialist": score(preds[name][s], y[s], m[s])}
    rep["delta_routed"] = round(rep["B_routed"] - rep["B_control"], 5)
    print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
