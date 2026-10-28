"""Merge K cross-fitted teachers into out-of-fold distillation targets (training-only; never submitted).

A teacher's predictions on its own training sequences carry memorized label noise (scripts/
memorization_probe.py: +0.0165 in-bag advantage for a four-epoch GRU128), and the student copies them.
Here every non-holdout train sequence is predicted by the fold model that never trained on it; the 400
holdout train sequences and all valid sequences get the mean of the K fold models.

PYTHONPATH=. python scripts/oof_teacher.py runs/la16_f0 runs/la16_f1 runs/la16_f2 runs/la16_f3 --out LA16OOF
The run directories must be in fold order and come from scripts/tcn_teacher.py (best.pt) or
connectome.train (last.pt) with --folds K --fold k.
Writes data/{train,valid}/<out>.npy (float16, (n_seq, 20000, 2)) exclusively and runs/oof_<out>.json with
the memorization estimate: mean over folds of (in-sample models' score - out-of-fold model's score) on
a sample of that fold's sequences, |y| x P3 weights.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from connectome.data import ROOT, Split, T, holdout_split, train_folds
from connectome.metric import predict_split, score
from connectome.model import ModelConfig, SeqModel
from connectome.train import RUNS
from scripts.tcn_teacher import TCN
from scripts.tcn_teacher import predict as tcn_predict


def load(run, dev):
    """A fold model and its predict(split, idx) -> float16 (n, T, 2)."""
    run = Path(run)
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", weights_only=False, map_location="cpu")
        m = SeqModel(ModelConfig.from_json(ck["config"]))
        m.load_state_dict(ck["state_dict"])
        m = m.to(dev).eval()
        return lambda split, idx: predict_split(m, split, idx, dev)[0].astype(np.float16)
    ck = torch.load(run / "best.pt", weights_only=False, map_location=dev)
    c = ck["config"]
    m = TCN(c["channels"], c["kernel"], tuple(c["dilations"]), center=c["center"], lookahead=c["lookahead"])
    m.load_state_dict(ck["state_dict"])
    m = m.to(dev).eval()
    return lambda split, idx: tcn_predict(m, split, idx, dev)


def write(path, arr_fn, n):
    if path.exists():
        raise SystemExit(f"{path} exists")
    tmp = path.with_suffix(".npy.tmp")
    mm = np.lib.format.open_memmap(tmp, "w+", np.float16, (n, T, 2))
    arr_fn(mm)
    mm.flush()
    del mm
    tmp.rename(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--probe", type=int, default=200, help="sequences per fold for the memorization estimate")
    args = ap.parse_args()
    dev = torch.device("cuda")
    K = len(args.runs)
    models = [load(r, dev) for r in args.runs]
    train, valid = Split("train", "P3"), Split("valid", "P3")
    folds = train_folds(train.n, K)
    _, hold = holdout_split(train.n, 400, seed=0)

    def mean_pred(split, idx):
        acc = np.zeros((len(idx), T, 2), np.float32)
        for m in models:
            acc += m(split, idx).astype(np.float32)
        return acc / K

    def fill_train(mm):
        for k, f in enumerate(folds):
            for s in range(0, len(f), 256):
                idx = f[s:s + 256]
                mm[idx] = models[k](train, idx)
        for s in range(0, len(hold), 256):
            mm[hold[s:s + 256]] = mean_pred(train, hold[s:s + 256]).astype(np.float16)

    def fill_valid(mm):
        for s in range(0, valid.n, 256):
            idx = np.arange(s, min(s + 256, valid.n))
            mm[idx[0]:idx[-1] + 1] = mean_pred(valid, idx).astype(np.float16)

    rep = {"runs": args.runs, "folds": []}
    rng = np.random.default_rng(0)
    for k, f in enumerate(folds):
        idx = np.sort(rng.choice(f, min(args.probe, len(f)), replace=False))
        y = np.asarray(train.Y[idx], np.float32)
        p3 = np.asarray(train.Pa.mm[idx], np.float32)
        s = [score(m(train, idx).astype(np.float32), y, p3)["wp_mask"] for m in models]
        ins = float(np.mean([v for j, v in enumerate(s) if j != k]))
        rep["folds"].append({"fold": k, "oof": round(s[k], 5), "in_sample_mean": round(ins, 5),
                             "memorization": round(ins - s[k], 5)})
        print(json.dumps(rep["folds"][-1]), flush=True)
    rep["memorization"] = round(float(np.mean([f["memorization"] for f in rep["folds"]])), 5)
    print("memorization", rep["memorization"], flush=True)
    write(ROOT / "valid" / f"{args.out}.npy", fill_valid, valid.n)
    write(ROOT / "train" / f"{args.out}.npy", fill_train, train.n)
    (RUNS / f"oof_{args.out}.json").write_text(json.dumps(rep, indent=1))
    print("written", args.out, flush=True)


if __name__ == "__main__":
    main()
