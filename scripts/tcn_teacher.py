"""Causal dilated-convolution (WaveNet-style) teacher, trained on whole sequences.

A different inductive bias from the GRU/LSTM family: a fixed receptive field instead of a recurrent
state. Causal by default; --lookahead and --center allow privileged training-only future context.
This teacher never runs on the scorer. Submitted recurrent students must remain strictly causal.

uv run python scripts/tcn_teacher.py --name tcn128 --epochs 5 [--write-teacher C1]
Writes runs/<name>/best.pt, runs/<name>/best.valid.npy (float16, (1873, 20000, 2)) and, with
--write-teacher, data/{train,valid}/<NAME>.npy like scripts/teacher_preds.py.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from connectome.data import (
    ROOT,
    WARMUP,
    Prefetcher,
    Split,
    T,
    holdout_split,
    train_folds,
)
from connectome.metric import score
from connectome.train import RUNS, VALID_B, weighted_mse


class TCN(nn.Module):
    def __init__(self, channels=128, kernel=3, dilations=tuple(2 ** i for i in range(10)), nf=224, center=False,
                 lookahead=0):
        super().__init__()
        self.kernel, self.dilations, self.center, self.lookahead = kernel, dilations, center, lookahead
        self.register_buffer("feat_mean", torch.zeros(nf))
        self.register_buffer("feat_std", torch.ones(nf))
        self.inp = nn.Conv1d(nf, channels, 1)
        self.convs = nn.ModuleList(nn.Conv1d(channels, 2 * channels, kernel, dilation=d) for d in dilations)
        self.res = nn.ModuleList(nn.Conv1d(channels, channels, 1) for _ in dilations)
        self.skip = nn.ModuleList(nn.Conv1d(channels, channels, 1) for _ in dilations)
        self.head1 = nn.Conv1d(channels, channels, 1)
        self.head2 = nn.Conv1d(channels, 2, 1)

    def features(self, x):
        """x (B, T, 112) -> normalized [x, x - x_prev] as (B, 224, T); the first row has diff 0."""
        d = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], 1)
        f = torch.cat([x, d], -1)
        return ((f - self.feat_mean) / self.feat_std).transpose(1, 2)

    def forward(self, x, features=False):
        """features: also return the activation fed to head2, (B, T, channels)."""
        if self.lookahead:
            # row t sees rows up to t + lookahead (the last row repeats past the end)
            L = self.lookahead
            x = torch.cat([x[:, L:], x[:, -1:].expand(-1, L, -1)], 1)
        h = self.inp(self.features(x))
        s = 0
        for conv, res, skip, d in zip(self.convs, self.res, self.skip, self.dilations):
            span = (self.kernel - 1) * d
            pad = (span // 2, span - span // 2) if self.center else (span, 0)
            a, b = conv(F.pad(h, pad)).chunk(2, 1)
            g = torch.tanh(a) * torch.sigmoid(b)
            h = h + res(g)
            s = s + skip(g)
        z = F.silu(self.head1(F.silu(s)))
        out = self.head2(z).transpose(1, 2)    # (B, T, 2)
        return (out, z.transpose(1, 2)) if features else out


@torch.no_grad()
def predict(model, split, idx, dev, batch=16, amp=torch.bfloat16):
    model.eval()
    out = np.empty((len(idx), T, 2), np.float16)
    batches = [idx[i:i + batch] for i in range(0, len(idx), batch)]
    pos = 0
    for x, _, _ in Prefetcher(split, batches, reuse=True):
        with torch.autocast("cuda", dtype=amp):
            p = model(x.to(dev, non_blocking=True))
        out[pos:pos + len(x)] = p.float().cpu().numpy().astype(np.float16)
        pos += len(x)
    model.train()
    return out


def evaluate(model, valid, dev):
    p = predict(model, valid, np.arange(valid.n), dev)
    Y = np.asarray(valid.Y)
    M = np.asarray(valid.M)
    full = score(p.astype(np.float32), Y, M)["wp_mask"]
    b = score(p[VALID_B].astype(np.float32), Y[VALID_B], M[VALID_B])["wp_mask"]
    return full, b, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--kernel", type=int, default=3)
    ap.add_argument("--levels", type=int, default=10, help="dilations 1, 2, ..., 2^(levels-1)")
    ap.add_argument("--stacks", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--p-name", default="P3")
    ap.add_argument("--row-floor", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lookahead", type=int, default=0, help="non-causal probe: row t also sees the next N rows")
    ap.add_argument("--center", action="store_true",
                    help="training-only non-causal probe: center each convolution's receptive field")
    ap.add_argument("--write-teacher", default="", help="also write data/{train,valid}/<NAME>.npy")
    ap.add_argument("--folds", type=int, default=0, help="cross-fitting: split train into this many folds")
    ap.add_argument("--fold", type=int, default=0, help="with --folds, leave this fold out of training")
    args = ap.parse_args()
    mem_frac = float(os.environ.get("CONNECTOME_MEM_FRAC", "0"))
    if mem_frac:
        torch.cuda.set_per_process_memory_fraction(mem_frac)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)

    train, valid = Split("train", args.p_name), Split("valid", args.p_name)
    tr_idx, _ = holdout_split(train.n, 400, seed=0)
    if args.folds:      # merge the fold models with scripts/oof_teacher.py
        tr_idx = np.setdiff1d(tr_idx, train_folds(train.n, args.folds)[args.fold])
    dil = tuple(2 ** i for i in range(args.levels)) * args.stacks
    model = TCN(args.channels, args.kernel, dil, center=args.center, lookahead=args.lookahead).to(dev)
    with torch.no_grad():
        x = torch.from_numpy(train.batch(tr_idx[:48])[0]).to(dev)
        f = torch.cat([x, torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], 1)], -1)
        f = f.reshape(-1, f.shape[-1]).double()
        model.feat_mean.copy_(f.mean(0).float())
        model.feat_std.copy_(f.std(0).clamp_min(1e-4).float())
        del x, f
    rf = 1 + (args.kernel - 1) * sum(dil)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.name}: {n_params} params, receptive field {rf} rows", flush=True)
    cfg = dict(channels=args.channels, kernel=args.kernel, dilations=list(dil), center=args.center,
               lookahead=args.lookahead)
    if args.epochs:     # --epochs 0 --write-teacher NAME only writes predictions from an existing best.pt
        (out / "meta.json").write_text(json.dumps(dict(args=vars(args), config=cfg, params=n_params), indent=1))

    rng = np.random.default_rng(args.seed)
    steps_per_epoch = len(tr_idx) // args.batch
    total = max(1, args.epochs * steps_per_epoch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.99))
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    log = open(out / "log.jsonl", "a")
    best = -1.0
    for ep in range(args.epochs):
        perm = rng.permutation(tr_idx)
        batches = [perm[i:i + args.batch] for i in range(0, len(perm) - args.batch + 1, args.batch)]
        t0, run, n = time.time(), 0.0, 0
        for bi, (x, y, _, p) in enumerate(Prefetcher(train, batches, with_p=True, reuse=True)):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            rw = (p.to(dev, non_blocking=True).float() + args.row_floor)[:, WARMUP:, None]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x)
            loss = weighted_mse(pred.float()[:, WARMUP:], y[:, WARMUP:], rw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item()
            n += 1
            if bi % 50 == 0:
                print(f"ep {ep} batch {bi}/{len(batches)} loss {run / n:.5f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{time.time() - t0:.0f}s", flush=True)
        full, b, preds = evaluate(model, valid, dev)
        rec = dict(epoch=ep, train_loss=run / max(1, n), secs=time.time() - t0, valid_wp=full, valid_B=b)
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if full > best:
            best = full
            torch.save({"config": cfg, "state_dict": model.state_dict(), "rec": rec}, out / "best.pt")
            np.save(out / "best.valid.npy", preds)

    if args.write_teacher:
        model.load_state_dict(torch.load(out / "best.pt", weights_only=False)["state_dict"])
        for name, split in (("valid", valid), ("train", train)):
            tmp = ROOT / name / f"{args.write_teacher}.npy.tmp"
            mm = np.lib.format.open_memmap(tmp, "w+", np.float16, (split.n, T, 2))
            for s in range(0, split.n, 256):
                idx = np.arange(s, min(s + 256, split.n))
                mm[idx[0]:idx[-1] + 1] = predict(model, split, idx, dev)
            mm.flush()
            del mm
            tmp.rename(ROOT / name / f"{args.write_teacher}.npy")
            print(name, "teacher written", flush=True)


if __name__ == "__main__":
    main()
