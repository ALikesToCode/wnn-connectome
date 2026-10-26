"""Learn P(is_scored | causal history) on valid half A and write it for every row of train.

The target model can then weight training rows like the hidden test mask does. Valid half B
(sequences not used here) stays clean for measuring that target model.

Writes data/train/P.npy and data/valid/P.npy (float16, (n_seq, 20000)) and runs/mask_model.pt.
"""
import json

import numpy as np
import torch
import torch.nn.functional as F

from connectome.data import ROOT, WARMUP, Prefetcher, Split, T
from connectome.model import ModelConfig, SeqModel
from connectome.train import detach, fit_feature_stats


def auc(score, label):
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = label.sum()
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * (len(label) - pos)))


def valid_halves(n):
    perm = np.random.default_rng(123).permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2:])


def look(x, k):
    """Shift inputs forward by k rows, so the causal model's state at row t has seen rows up to t + k.
    Training weights do not have to be causal; the deployed target model stays causal."""
    return x if not k else torch.cat([x[:, k:], x[:, -1:].expand(-1, k, -1)], 1)


@torch.no_grad()
def predict(m, split, idx, dev, out=None, k=0):
    m.eval()
    res = []
    for b, (x, _, _) in zip(range(10**9), Prefetcher(split, [idx[i:i + 128] for i in range(0, len(idx), 128)])):
        st, outs = None, []
        x = look(x.to(dev), k)
        for s in range(0, T, 1000):
            o, st = m(x[:, s:s + 1000], st)
            outs.append(torch.sigmoid(o[..., 0].float()))
        p = torch.cat(outs, 1).cpu().numpy().astype(np.float16)
        if out is not None:
            out[idx[b * 128:b * 128 + len(p)]] = p
        else:
            res.append(p)
    return None if out is not None else np.concatenate(res)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-valid", action="store_true", help="train on every valid sequence (production weights)")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lookahead", type=int, default=0, help="rows of future input the mask model may see")
    ap.add_argument("--out", default="P", help="writes data/<split>/<out>.npy")
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    valid, train = Split("valid"), Split("train")
    a, b = valid_halves(valid.n)
    if args.all_valid:
        a = np.arange(valid.n)
    cfg = ModelConfig(d_in=args.hidden, hidden=args.hidden, layers=args.layers, ema_alphas=(0.1, 0.01))
    m = SeqModel(cfg).to(dev)
    fit_feature_stats(m, valid, a[:32], dev)
    epochs = args.epochs
    steps = epochs * (len(a) // 64) * (T // 1000)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        m.train()
        perm = rng.permutation(a)
        for x, _, mk in Prefetcher(valid, [np.sort(perm[i:i + 64]) for i in range(0, len(a) - 63, 64)]):
            x, mk = look(x.to(dev), args.lookahead), mk.to(dev).float()
            st = None
            for s in range(0, T, 1000):
                o, st = m(x[:, s:s + 1000], st)
                lo = max(0, WARMUP - s)
                loss = F.binary_cross_entropy_with_logits(o[:, lo:, 0].float(), mk[:, s + lo:s + 1000])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sched.step()
                st = detach(st)
        pb = predict(m, valid, b, dev, k=args.lookahead)
        lab = np.asarray(valid.M[b])[:, WARMUP:].ravel()
        print(f"epoch {ep} loss {loss.item():.4f} AUC(valid B) {auc(pb[:, WARMUP:].ravel().astype(np.float32), lab):.4f}",
              flush=True)
    torch.save({"config": cfg.to_json(), "state_dict": m.state_dict()}, f"runs/mask_model_{args.out}.pt")
    for name, split in [("valid", valid), ("train", train)]:
        out = np.lib.format.open_memmap(ROOT / name / f"{args.out}.npy", "w+", np.float16, (split.n, T))
        predict(m, split, np.arange(split.n), dev, out=out, k=args.lookahead)
        out.flush()
        print(name, "P written; mean", float(np.asarray(out[::50]).astype(np.float32).mean()), flush=True)
    json.dump({"valid_A": a.tolist(), "valid_B": b.tolist()}, open("runs/mask_halves.json", "w"))


if __name__ == "__main__":
    main()
