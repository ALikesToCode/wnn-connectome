"""Cross-fitted valid-period adaptation of a lookahead TCN teacher (training-only; never submitted).

Valid-period fine-tuning is the one change whose public gain exceeded its local gain (+0.0033 vs ~+0.0015),
yet the student's valid fine-tune still distills a teacher fit only on train. This fine-tunes copies of an
existing teacher on valid labels with K-fold cross-fitting: each fitted sequence gets predictions from a
teacher that never saw its labels, so its targets keep their denoising value instead of echoing labels.
Sequences outside the fitted set (e.g. half B when --fit A) get the mean of the K fold teachers.

Weights match the student's fine-tune: |clip(y)| * (true mask + row_floor) after warm-up.

PYTHONPATH=. python scripts/adapt_teacher.py --base runs/tcn_la16/best.pt --fit A --out LA16VA
Writes data/valid/<out>.npy (float16, (1873, 20000, 2)) exclusively, hard-links data/train/<out>.npy to
the base teacher's train file when --train-file is given (train sequences are not refit), and writes
runs/teacher_adapt_<out>.json with per-fold out-of-fold and B scores of the base and adapted teachers.
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch

from connectome.data import ROOT, WARMUP, Prefetcher, Split, T
from connectome.metric import score
from connectome.train import RUNS, VALID_B, weighted_mse
from scripts.tcn_teacher import TCN, predict


def folds_of(idx, k, seed):
    perm = np.random.default_rng(seed).permutation(idx)
    return [np.sort(perm[f::k]) for f in range(k)]


def finetune(model, valid, idx, dev, epochs, batch, lr, wd, row_floor, seed):
    rng = np.random.default_rng(seed)
    total = max(1, epochs * (len(idx) // batch))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.99))
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(idx)
        batches = [perm[i:i + batch] for i in range(0, len(perm) - batch + 1, batch)]
        t0, run = time.time(), 0.0
        for x, y, m in Prefetcher(valid, batches, reuse=True):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            rw = (m.to(dev, non_blocking=True).float() + row_floor)[:, WARMUP:, None]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x)
            loss = weighted_mse(pred.float()[:, WARMUP:], y[:, WARMUP:], rw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item()
        print(f"  epoch {ep}: loss {run / max(1, len(batches)):.5f} {time.time() - t0:.0f}s", flush=True)
    model.eval()
    return model


def wp(p, valid, idx):
    return float(score(p.astype(np.float32), np.asarray(valid.Y[idx]), np.asarray(valid.M[idx]))["wp_mask"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="teacher checkpoint written by scripts/tcn_teacher.py")
    ap.add_argument("--fit", choices=["A", "all"], required=True)
    ap.add_argument("--out", required=True, help="teacher name for data/valid/<out>.npy")
    ap.add_argument("--train-file", default="", help="hard-link data/train/<out>.npy to this base train file")
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--row-floor", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dst = ROOT / "valid" / f"{args.out}.npy"
    report_path = RUNS / f"teacher_adapt_{args.out}.json"
    for p in (dst, report_path) + ((ROOT / "train" / f"{args.out}.npy",) if args.train_file else ()):
        if p.exists():
            raise SystemExit(f"{p} exists")
    mem_frac = float(os.environ.get("CONNECTOME_MEM_FRAC", "0"))
    if mem_frac:
        torch.cuda.set_per_process_memory_fraction(mem_frac)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")

    ck = torch.load(args.base, weights_only=False, map_location=dev)
    cfg = ck["config"]
    base = TCN(cfg["channels"], cfg["kernel"], tuple(cfg["dilations"]), center=cfg["center"],
               lookahead=cfg["lookahead"]).to(dev)
    base.load_state_dict(ck["state_dict"])
    base.eval()
    valid = Split("valid", "P3")
    all_idx = np.arange(valid.n)
    fit_idx = np.setdiff1d(all_idx, VALID_B) if args.fit == "A" else all_idx
    rest = np.setdiff1d(all_idx, fit_idx)
    folds = folds_of(fit_idx, args.folds, args.seed)

    base_pred = predict(base, valid, all_idx, dev)
    out = np.zeros((valid.n, T, 2), np.float32)
    rest_sum = np.zeros((len(rest), T, 2), np.float32)
    rep = {"args": vars(args), "base_config": cfg, "folds": []}
    for f, held in enumerate(folds):
        fit = np.setdiff1d(fit_idx, held)
        print(f"fold {f}: fit {len(fit)} sequences, predict {len(held)}", flush=True)
        model = finetune(copy.deepcopy(base), valid, fit, dev, args.epochs, args.batch, args.lr, args.wd,
                         args.row_floor, args.seed + f)
        out[held] = predict(model, valid, held, dev)
        if len(rest):
            rest_sum += predict(model, valid, rest, dev)
        rep["folds"].append({"n_fit": len(fit), "n_held": len(held),
                                 "base_held": wp(base_pred[held], valid, held), "adapted_held": wp(out[held], valid, held)})
        print(json.dumps(rep["folds"][-1]), flush=True)
    if len(rest):
        out[rest] = rest_sum / args.folds
    rep["fit_oof"] = {"base": wp(base_pred[fit_idx], valid, fit_idx), "adapted": wp(out[fit_idx], valid, fit_idx)}
    if len(rest):
        rep["rest"] = {"base": wp(base_pred[rest], valid, rest), "adapted_fold_mean": wp(out[rest], valid, rest)}
    print(json.dumps({k: rep[k] for k in ("fit_oof", "rest") if k in rep}), flush=True)

    tmp = dst.with_suffix(".npy.tmp")
    with open(tmp, "wb") as fh:      # a path argument would get ".npy" appended
        np.save(fh, out.astype(np.float16))
    os.link(tmp, dst)
    tmp.unlink()
    if args.train_file:
        os.link(args.train_file, ROOT / "train" / f"{args.out}.npy")
    tmp = report_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, indent=1))
    os.link(tmp, report_path)
    tmp.unlink()
    print("written", dst, flush=True)


if __name__ == "__main__":
    main()
