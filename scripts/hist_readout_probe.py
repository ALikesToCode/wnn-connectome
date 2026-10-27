"""Probe histogram expectations and an A-selected convex blend; never tune the blend on B.

This does not change SeqModel inference or export. A successful alternate readout needs an explicit
matching runtime before it can be submitted.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from connectome.data import Prefetcher, Split, WARMUP
from connectome.metric import _wp_from_moments
from connectome.model import ModelConfig, SeqModel
from connectome.objectives import histogram_mean
from connectome.train import VALID_B

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def mixture_moments(mom, alpha):
    """(N, 10, 2) sufficient statistics -> (N, 6, 2) for (1-a)*clip(p) + a*q.

    q is a histogram expectation inside [-2, 2], so convex mixtures need no additional clipping.
    Input order: w, wy, wp, wq, wyy, wpp, wqq, wyp, wyq, wpq.
    """
    a = np.broadcast_to(np.asarray(alpha, np.float64), (2,))
    if not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
        raise ValueError("convex blend strengths must be in [0, 1]")
    w, wy, wp, wq, wyy, wpp, wqq, wyp, wyq, wpq = np.moveaxis(mom, 1, 0)
    return np.stack([w, wy, (1 - a) * wp + a * wq, wyy,
                     (1 - a) ** 2 * wpp + a ** 2 * wqq + 2 * a * (1 - a) * wpq,
                     (1 - a) * wyp + a * wyq], 1)


def pair_score(mom):
    return np.array([_wp_from_moments(mom[:, k]) for k in range(2)])


def choose_alpha(mom_a):
    """Receives only A moments; ties prefer the unchanged point head."""
    trials = [{"alpha": a, "targets": pair_score(mixture_moments(mom_a, a).sum(0)).tolist()}
              for a in GRID]
    alpha = []
    for k in range(2):
        best = max(trials, key=lambda r: r["targets"][k])
        alpha.append(best["alpha"] if best["targets"][k] > trials[0]["targets"][k] + 1e-10 else 0.0)
    return alpha, trials


@torch.no_grad()
def extract(base, batch=16, device="cuda"):
    dev = torch.device(device)
    ck = torch.load(base, weights_only=False, map_location="cpu")
    model = SeqModel(ModelConfig.from_json(ck["config"])).to(dev).eval()
    model.load_state_dict(ck["state_dict"])
    if model.cfg.extra.get("hist_readout") or not hasattr(model, "hist_head") or not hasattr(model, "head"):
        raise ValueError("probe requires a histogram auxiliary head and an ordinary linear point readout")
    bins = int(model.cfg.extra["hist_bins"])
    cap = {}
    hook = model.head.register_forward_pre_hook(lambda _, a: cap.__setitem__("u", a[0]))
    valid = Split("valid")
    batches = [np.arange(i, min(i + batch, valid.n)) for i in range(0, valid.n, batch)]
    out = []
    try:
        for i, (x, y, mask) in enumerate(Prefetcher(valid, batches, reuse=dev.type == "cuda")):
            x, y, mask = x.to(dev), y.to(dev).clamp(-2, 2).double(), mask.to(dev)
            mask[:, :WARMUP] = False
            sums = torch.zeros(len(x), 10, 2, dtype=torch.float64, device=dev)
            state = None
            for s in range(0, x.shape[1], 1000):
                p, state = model(x[:, s:s + 1000], state)
                q = histogram_mean(model.hist_head(cap["u"]).reshape(len(x), p.shape[1], 2, bins)).double()
                p = p.clamp(-2, 2).double()
                yy = y[:, s:s + p.shape[1]]
                w = yy.abs() * mask[:, s:s + p.shape[1], None]
                wy, wp, wq = w * yy, w * p, w * q
                sums += torch.stack([w.sum(1), wy.sum(1), wp.sum(1), wq.sum(1),
                                     (wy * yy).sum(1), (wp * p).sum(1), (wq * q).sum(1),
                                     (wy * p).sum(1), (wy * q).sum(1), (wp * q).sum(1)], 1)
            out.append(sums.cpu().numpy())
            if (i + 1) % 20 == 0 or i + 1 == len(batches):
                print(f"extracted {sum(len(a) for a in out)}/{valid.n} sequences", flush=True)
    finally:
        hook.remove()
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = ap.parse_args()
    for p in (args.out, args.out.with_suffix(".npz")):
        if p.exists():
            raise FileExistsError(p)
    if args.batch < 1:
        ap.error("batch must be positive")
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.1)
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    mom = extract(args.base, args.batch, args.device)
    if not np.isfinite(mom).all():
        raise ValueError("nonfinite head predictions or moments")
    a_idx = np.setdiff1d(np.arange(len(mom)), VALID_B)
    alpha, trials = choose_alpha(mom[a_idx])
    b = mom[VALID_B]
    scores = {name: pair_score(mixture_moments(b, a).sum(0))
              for name, a in (("point", 0), ("histogram", 1), ("A_selected", alpha))}
    rng = np.random.default_rng(41)
    changes = []
    for _ in range(1000):
        idx = rng.integers(0, len(b), len(b))
        sampled = b[idx].sum(0, keepdims=True)
        changes.append(float((pair_score(mixture_moments(sampled, alpha)[0]) -
                              pair_score(mixture_moments(sampled, 0)[0])).mean()))
    rep = {"base": str(args.base), "alpha_from_A": alpha, "A_trials": trials,
           "B": {k: {"mean": float(v.mean()), "targets": v.tolist()} for k, v in scores.items()},
           "gain_B": float((scores["A_selected"] - scores["point"]).mean()),
           "paired_ci95": np.quantile(changes, [.025, .975]).tolist(),
           "caveat": "A-only blend selection; B is a reused research holdout. Alternate histogram readout is not exported."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_suffix(".npz").open("xb") as f:
        np.savez(f, moments=mom)
    with args.out.open("x") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
