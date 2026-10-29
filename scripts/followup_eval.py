"""Compare fixed A-fine-tuned checkpoints on B, unlinked B, and train holdout.

Uses FP32 inference with TF32 disabled and the existing clipped weighted-Pearson
moments. No weights or thresholds are selected by this evaluator.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from connectome.data import WARMUP, Split, holdout_split
from connectome.metric import _wp_from_moments, predict_split
from connectome.model import ModelConfig, SeqModel
from connectome.train import RUNS, VALID_B, git_sha
from scripts.layer_probe import bootstrap, six_moments


def moments(pred, labels, weights):
    """Bounded-memory per-sequence moments; callers exclude warmup rows."""
    pred, labels = np.asarray(pred, np.float32), np.asarray(labels, np.float32)
    weights = np.asarray(weights)
    if pred.shape != labels.shape or pred.ndim != 3 or pred.shape[-1] != 2:
        raise ValueError("predictions and labels must have matching (N,T,2) shapes")
    if weights.shape != pred.shape[:2] or not len(pred) or not pred.shape[1]:
        raise ValueError("weights must match a nonempty sequence cohort")
    out = []
    for start in range(0, len(pred), 32):
        p, y, w = pred[start:start + 32], labels[start:start + 32], weights[start:start + 32]
        if not all(np.isfinite(a).all() for a in (p, y, w)) or (w < 0).any():
            raise ValueError("finite predictions, labels and nonnegative weights required")
        out.append(six_moments(torch.from_numpy(y), torch.from_numpy(p),
                               torch.from_numpy(w.astype(np.float64))).numpy())
    return np.concatenate(out)


def summary(value):
    totals = value.sum(0)
    targets = [_wp_from_moments(totals[:, k]) for k in range(2)]
    return {"wp": float(np.mean(targets)), "t0": targets[0], "t1": targets[1]}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_run(name, device):
    path = RUNS / name / "last.pt"
    meta = json.loads(path.with_name("meta.json").read_text())
    if meta["args"].get("train_on_valid") not in ("", "A"):
        raise ValueError(f"{name} trained on B; cannot evaluate as a held-out candidate")
    if meta["args"].get("holdout") != 400:
        raise ValueError(f"{name} does not use the fixed 400-sequence train holdout")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = SeqModel(ModelConfig.from_json(ck["config"]))
    model.load_state_dict(ck["state_dict"], strict=True)
    return model.to(device).eval(), {"checkpoint": str(path), "sha256": sha256(path), "meta": meta}


def evaluate_run(name, valid, train, indices, unlinked, holdout, p3, device):
    model, report = load_run(name, device)
    pred, labels, mask = predict_split(model, valid, indices, device, batch=64)
    pred, labels, mask = pred[:, WARMUP:], labels[:, WARMUP:], mask[:, WARMUP:]
    masked = moments(pred, labels, mask)
    all_rows = moments(pred, labels, np.ones(mask.shape, dtype=bool))
    report["B"] = {"masked": summary(masked), "all_rows": summary(all_rows)}
    report["B_unlinked"] = {"masked": summary(masked[unlinked]),
                            "all_rows": summary(all_rows[unlinked])}
    del pred, labels, mask, all_rows
    pred, labels, _ = predict_split(model, train, holdout, device, batch=64)
    report["train_holdout_p3"] = summary(moments(pred[:, WARMUP:], labels[:, WARMUP:], p3[:, WARMUP:]))
    return report, masked


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if len(args.runs) < 2 or len(set(args.runs)) != len(args.runs) or args.out.exists():
        ap.error("supply distinct reference/candidate runs and a new output path")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.3, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    valid, train = Split("valid"), Split("train", "P3")
    indices = np.sort(VALID_B)
    chain_path = RUNS / "probes/chain_ids_m2.npy"
    chains = np.load(chain_path)[-valid.n:]
    a = np.setdiff1d(np.arange(valid.n), indices)
    unlinked = ~np.isin(chains[indices], chains[a])
    if not unlinked.any():
        raise ValueError("no B sequences remain after known A-chain exclusions")
    _, holdout = holdout_split(train.n, 400, seed=0)
    holdout = np.sort(holdout)
    p3 = np.asarray(train.Pa.mm[holdout], np.float32)
    report = {"git": git_sha(), "precision": "FP32, TF32 disabled", "n_B": len(indices),
              "source_sha256": {str(path): sha256(path) for path in
                                sorted(Path("connectome").glob("*.py")) + [Path(__file__)]},
              "n_unlinked_B": int(unlinked.sum()), "n_holdout": len(holdout),
              "chain_sha256": sha256(chain_path), "models": {}, "comparisons": [],
              "limitations": ["B is repeatedly reused, not a fresh confirmation set.",
                              "Known chain exclusions do not remove every dependence.",
                              "P3-weighted train holdout is a proxy, not the official mask."]}
    masked = {}
    for name in args.runs:
        report["models"][name], masked[name] = evaluate_run(
            name, valid, train, indices, unlinked, holdout, p3, device)
        print(json.dumps({"run": name, **{k: report["models"][name][k]
                                         for k in ("B", "B_unlinked", "train_holdout_p3")}}), flush=True)
    for reference, candidate in itertools.combinations(args.runs, 2):
        delta = summary(masked[candidate])["wp"] - summary(masked[reference])["wp"]
        report["comparisons"].append({"reference": reference, "candidate": candidate,
                                      "masked_B_gain": delta,
                                      "ci95_chain": bootstrap(masked[reference], masked[candidate], chains[indices])})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"comparisons": report["comparisons"]}), flush=True)


if __name__ == "__main__":
    main()
