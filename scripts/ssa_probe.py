"""Label-free test-time alignment of a frozen model's head input (SSA, Adachi et al., ICLR 2025).

Fit the top-K principal directions V of the head input u on train rows. On a new period, replace u's
coordinates along V by the train mean/scale: u' = u + V (s * (V^T (u - mu_new)) + V^T mu_tr - V^T u).
The head is linear, so the prediction moves by W V (...). Statistics of the new period come from its
unlabeled rows (valid half A, or half B itself as a transductive diagnostic). Whole-B statistics are
not causal per-sequence inference; running causal estimates would require a separate implementation.

uv run python scripts/ssa_probe.py runs/lstm128_kd12/best.pt
"""
import sys

import numpy as np
import torch

from connectome.data import WARMUP, Prefetcher, Split, holdout_split
from connectome.metric import _wp_from_moments
from connectome.model import ModelConfig, SeqModel
from connectome.train import VALID_B


@torch.no_grad()
def head_inputs(model, split, idx, dev, fn, batch=16):
    """Calls fn(u (n, H) float64 over rows >= WARMUP, p (n, 2), y (n, 2), m (n,), seq ids (n,))."""
    cap = {}
    hook = model.head.register_forward_pre_hook(lambda mod, a: cap.__setitem__("u", a[0]))
    idx = np.sort(idx)
    bl = [idx[i:i + batch] for i in range(0, len(idx), batch)]
    for b, (x, y, m) in zip(bl, Prefetcher(split, bl)):
        x = x.to(dev, non_blocking=True)
        state, us, ps = None, [], []
        for s in range(0, x.shape[1], 1000):
            p, state = model(x[:, s:s + 1000], state)
            us.append(cap["u"].float())
            ps.append(p.float())
        u = torch.cat(us, 1)[:, WARMUP:]
        p = torch.cat(ps, 1)[:, WARMUP:]
        sid = torch.from_numpy(np.repeat(b, u.shape[1])).to(dev)
        fn(u.reshape(-1, u.shape[-1]).double(), p.reshape(-1, 2).double(),
           y.to(dev)[:, WARMUP:].reshape(-1, 2).double(), m.to(dev)[:, WARMUP:].reshape(-1).double(), sid)
    hook.remove()


class Moments:
    def __init__(self, H, dev):
        self.n, self.s1, self.s2 = 0, torch.zeros(H, dtype=torch.float64, device=dev), torch.zeros(H, H, dtype=torch.float64, device=dev)

    def __call__(self, u, *_):
        self.n += len(u)
        self.s1 += u.sum(0)
        self.s2 += u.T @ u

    def mean_cov(self):
        mu = self.s1 / self.n
        return mu, self.s2 / self.n - torch.outer(mu, mu)


def main():
    dev = torch.device("cuda")
    ck = torch.load(sys.argv[1], weights_only=False, map_location="cpu")
    model = SeqModel(ModelConfig.from_json(ck["config"]))
    model.load_state_dict(ck["state_dict"])
    model = model.to(dev).eval()
    W = model.head.weight.detach().double()             # (2, H)
    H = W.shape[1]
    train, valid = Split("train", "P3"), Split("valid", "P3")
    tr_idx = holdout_split(train.n, 400, seed=0)[0]
    tr_idx = np.random.default_rng(0).choice(tr_idx, 300, replace=False)
    A = np.setdiff1d(np.arange(valid.n), VALID_B)
    B = np.sort(VALID_B)
    mt, ma, mb = Moments(H, dev), Moments(H, dev), Moments(H, dev)
    head_inputs(model, train, tr_idx, dev, mt)
    head_inputs(model, valid, A, dev, ma)
    mu_tr, C_tr = mt.mean_cov()
    evals, evecs = torch.linalg.eigh(C_tr)
    order = torch.argsort(evals, descending=True)
    evals, evecs = evals[order], evecs[:, order]
    # pass over B: statistics from all rows, and the scored rows kept to evaluate every variant at once
    store = []

    def keep(u, p, y, m, sid):
        mb(u)
        k = m > 0
        store.append((u[k].float(), p[k], y[k], m[k]))
    head_inputs(model, valid, B, dev, keep)
    mu_a, C_a = ma.mean_cov()
    mu_b, C_b = mb.mean_cov()

    def score(delta_fn):
        s = torch.zeros(6, 2, dtype=torch.float64, device=dev)
        for u, p, y, m in store:
            q = (p + delta_fn(u.double())).clamp(-2, 2)
            yc = y.clamp(-2, 2)
            w = yc.abs() * m.unsqueeze(-1)
            wy, wq = w * yc, w * q
            s += torch.stack([w.sum(0), wy.sum(0), wq.sum(0), (wy * yc).sum(0), (wq * q).sum(0), (wy * q).sum(0)])
        s = s.cpu().numpy()
        return float(np.mean([_wp_from_moments(s[:, k]) for k in range(2)]))

    base = score(lambda u: 0.0)
    print(f"B base {base:.5f}; head-input mean shift train->A {torch.linalg.norm(mu_a - mu_tr):.3f}, "
          f"train->B {torch.linalg.norm(mu_b - mu_tr):.3f}; top eigenvalues {evals[:6].cpu().numpy().round(3)}")
    for src, (mu_n, C_n) in (("A stats", (mu_a, C_a)), ("B stats", (mu_b, C_b))):
        for K in (2, 4, 8, 16, 32, 128):
            V = evecs[:, :K]
            sd_tr = evals[:K].clamp_min(1e-12).sqrt()
            sd_n = torch.einsum("hk,hj,jk->k", V, C_n, V).clamp_min(1e-12).sqrt()
            res = []
            for scale in (False, True):
                s = sd_tr / sd_n if scale else torch.ones_like(sd_tr)

                def delta(u, V=V, s=s, mu_n=mu_n):
                    z = (u - mu_n) @ V                      # coordinates in the new period
                    coord_target = z * s + mu_tr @ V
                    return (coord_target - u @ V) @ (W @ V).T
                res.append(f"{'mean+scale' if scale else 'mean'} {score(delta) - base:+.5f}")
            print(f"{src} K {K:3d}: " + " | ".join(res), flush=True)


if __name__ == "__main__":
    main()
