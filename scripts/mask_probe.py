"""How predictable is is_scored from causal features? Train a GRU classifier on valid sequences.

Writes runs/mask_probe/probe.pt; prints AUC on held-out valid sequences.
"""
import numpy as np
import torch
import torch.nn.functional as F

from connectome.data import WARMUP, Prefetcher, Split, T
from connectome.model import ModelConfig, SeqModel
from connectome.train import detach, fit_feature_stats


def auc(score, label):
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = label.sum()
    return (ranks[label].sum() - pos * (pos + 1) / 2) / (pos * (len(label) - pos))


def main():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    valid = Split("valid")
    rng = np.random.default_rng(0)
    perm = rng.permutation(valid.n)
    tr, te = np.sort(perm[:1500]), np.sort(perm[1500:])
    cfg = ModelConfig(d_in=128, hidden=128, layers=2, ema_alphas=(0.1, 0.01))
    m = SeqModel(cfg).to(dev)
    fit_feature_stats(m, valid, tr[:32], dev)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    for ep in range(3):
        b = [rng.permutation(tr)[i:i + 64] for i in range(0, 1500 - 63, 64)]
        for x, _, mk in Prefetcher(valid, b):
            x, mk = x.to(dev), mk.to(dev).float()
            st = None
            for s in range(0, T, 1000):
                out, st = m(x[:, s:s + 1000], st)
                lo = max(0, WARMUP - s)
                loss = F.binary_cross_entropy_with_logits(out[:, lo:, 0], mk[:, s + lo:s + 1000])
                opt.zero_grad()
                loss.backward()
                opt.step()
                st = detach(st)
        print("epoch", ep, "loss", loss.item(), flush=True)
    m.eval()
    scores, labels = [], []
    with torch.no_grad():
        for x, _, mk in Prefetcher(valid, [te[i:i + 128] for i in range(0, len(te), 128)]):
            out, _ = m(x.to(dev))
            scores.append(out[:, WARMUP:, 0].float().cpu().numpy().ravel())
            labels.append(mk[:, WARMUP:].numpy().ravel())
    s, lab = np.concatenate(scores), np.concatenate(labels).astype(bool)
    print("held-out AUC", auc(s, lab), "base rate", lab.mean())
    p = 1 / (1 + np.exp(-s))
    for q in [0.5, 0.8, 0.9, 0.95]:
        thr = np.quantile(p, q)
        print(f"top {1 - q:.0%} by score: P(scored) = {lab[p >= thr].mean():.3f}")
    torch.save({"config": cfg.to_json(), "state_dict": m.state_dict()}, "runs/mask_probe.pt")


if __name__ == "__main__":
    main()
