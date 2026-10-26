"""Bidirectional mask model: P(is_scored) from the whole sequence, for training-row weights only.

Row weights do not need to be causal (the deployed model never sees them), and scored rows come in short
bursts, so context on both sides of a row should identify them better than the causal mask model.
Trained on valid half A like scripts/mask_model.py; writes data/{train,valid}/<out>.npy (float16, (n, T)).

uv run python scripts/mask_bidir.py --out PB --epochs 12
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from connectome.data import ROOT, WARMUP, Prefetcher, Split, T
from scripts.mask_model import auc, valid_halves


class BiMask(nn.Module):
    def __init__(self, hidden=128, layers=2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(224))
        self.register_buffer("std", torch.ones(224))
        self.inp = nn.Linear(224, hidden)
        self.rnn = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * hidden, 1)

    @staticmethod
    def raw_features(x):
        return torch.cat([x, torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], 1)], -1)

    def forward(self, x):
        u = F.silu(self.inp((self.raw_features(x) - self.mean) / self.std))
        return self.head(self.rnn(u)[0])[..., 0]


@torch.no_grad()
def predict(m, split, idx, dev, out=None, batch=16):
    m.eval()
    res = []
    for j, (x, _, _) in enumerate(Prefetcher(split, [idx[i:i + batch] for i in range(0, len(idx), batch)])):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.sigmoid(m(x.to(dev)).float()).cpu().numpy().astype(np.float16)
        if out is not None:
            out[idx[j * batch:j * batch + len(p)]] = p
        else:
            res.append(p)
    m.train()
    return None if out is not None else np.concatenate(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-valid", action="store_true", help="train on every valid sequence (production weights)")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    mem_frac = float(os.environ.get("CONNECTOME_MEM_FRAC", "0"))
    if mem_frac:
        torch.cuda.set_per_process_memory_fraction(mem_frac)
    torch.manual_seed(0)
    dev = torch.device("cuda")
    valid, train = Split("valid"), Split("train")
    a, b = valid_halves(valid.n)
    if args.all_valid:
        a = np.arange(valid.n)
    m = BiMask(args.hidden, args.layers).to(dev)
    with torch.no_grad():
        f = BiMask.raw_features(torch.from_numpy(valid.batch(a[:32])[0]).to(dev)).reshape(-1, 224).double()
        m.mean.copy_(f.mean(0).float())
        m.std.copy_(f.std(0).clamp_min(1e-4).float())
        del f
    steps = args.epochs * (len(a) // args.batch)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(0)
    for ep in range(args.epochs):
        perm = rng.permutation(a)
        batches = [np.sort(perm[i:i + args.batch]) for i in range(0, len(a) - args.batch + 1, args.batch)]
        for x, _, mk in Prefetcher(valid, batches):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(x.to(dev, non_blocking=True))
            loss = F.binary_cross_entropy_with_logits(o.float()[:, WARMUP:], mk.to(dev).float()[:, WARMUP:])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
        if not args.all_valid:
            pb = predict(m, valid, b, dev)
            lab = np.asarray(valid.M[b])[:, WARMUP:].ravel()
            print(f"epoch {ep} loss {loss.item():.4f} AUC(valid B) "
                  f"{auc(pb[:, WARMUP:].ravel().astype(np.float32), lab):.4f}", flush=True)
    torch.save({"state_dict": m.state_dict(), "args": vars(args)}, f"runs/mask_model_{args.out}.pt")
    for name, split in [("valid", valid), ("train", train)]:
        tmp = ROOT / name / f"{args.out}.npy.tmp"
        out = np.lib.format.open_memmap(tmp, "w+", np.float16, (split.n, T))
        predict(m, split, np.arange(split.n), dev, out=out)
        out.flush()
        del out
        tmp.rename(ROOT / name / f"{args.out}.npy")
        print(name, "P written", flush=True)


if __name__ == "__main__":
    main()
