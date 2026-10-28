"""Locate linearly recoverable target information in a frozen two-layer GRU.

Fit residual ridge readouts of h2, [h1,h2], [u,h2], and [h2,h2**2]. The latter three
have matched widths. Select ridge/shrinkage only inside four recording-chain folds
of the fit data. Evaluate true-mask valid B and P3-weighted train holdout separately.
This tests accessible information, not a causal upper bound or neuronal semantics.

python -m scripts.layer_probe --run gru128_ens6_e6 --fit train --fit-sequences 1024 \
    --out runs/probes/layer_train_v1.json
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from connectome.data import ROOT, WARMUP, holdout_split
from connectome.metric import _wp_from_moments
from connectome.model import ModelConfig, SeqModel
from connectome.train import RUNS, VALID_B, detach

KINDS = ("h2", "h1_h2", "u_h2", "h2_squared")
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
SHRINK = (0.0, 0.25, 0.5, 1.0)


class Capture:
    def __init__(self, model):
        self.values = {}
        self.hooks = [
            model.rnns[0].register_forward_pre_hook(lambda m, a: self.values.__setitem__("u", a[0])),
            model.rnns[0].register_forward_hook(lambda m, a, o: self.values.__setitem__("h1", o[0])),
            model.rnns[1].register_forward_hook(lambda m, a, o: self.values.__setitem__("h2", o[0])),
        ]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for hook in self.hooks:
            hook.remove()
        self.values.clear()


def design(f, kind):
    u, h1, h2 = f.chunk(3, -1)
    if kind == "h2":
        z = h2
    elif kind == "h1_h2":
        z = torch.cat([h1, h2], -1)
    elif kind == "u_h2":
        z = torch.cat([u, h2], -1)
    elif kind == "h2_squared":
        z = torch.cat([h2, h2.square()], -1)
    else:
        raise ValueError(kind)
    return torch.cat([torch.ones_like(z[..., :1]), z], -1)


def fold_ids(groups, nfold=4, seed=7):
    unique, inverse = np.unique(groups, return_inverse=True)
    if len(unique) < nfold:
        raise ValueError("too few recording groups for folds")
    assignments = np.random.default_rng(seed).permutation(len(unique)) % nfold
    return assignments[inverse]


def ridge(A, b, lam):
    if float(A[0, 0]) == 0:
        return torch.zeros_like(b)
    # Equivalent to weighted standardization on THIS fit fold, with an unpenalized intercept.
    variance_mass = (A.diag() - A[:, 0].square() / A[0, 0]).clamp_min(A[0, 0] * 1e-10)
    variance_mass[0] = 0
    return torch.linalg.solve(A + lam * torch.diag(variance_mass), b)


def select_ridge(A, b, c):
    """Fold-moment CV for one target; zero shrinkage is a genuine no-change control."""
    best = (float(c.sum()), LAMBDAS[-1], 0.0)
    total_A, total_b = A.sum(0), b.sum(0)
    for lam in LAMBDAS:
        error = np.zeros(len(SHRINK))
        for k in range(len(A)):
            coef = ridge(total_A - A[k], total_b - b[k], lam)
            quad, linear = float(coef @ A[k] @ coef), float(coef @ b[k])
            error += [float(c[k]) - 2 * a * linear + a * a * quad for a in SHRINK]
        j = int(error.argmin())
        if error[j] < best[0]:
            best = (float(error[j]), lam, SHRINK[j])
    sse, lam, shrink = best
    return shrink * ridge(total_A, total_b, lam), {
        "lambda": lam, "shrink": shrink, "cv_sse_gain": 1 - sse / float(c.sum()) if float(c.sum()) else 0.0}


def six_moments(y, p, row_weight):
    y, p = y.double().clamp(-2, 2), p.double().clamp(-2, 2)
    w = y.abs() * row_weight[..., None]
    wy, wp_ = w * y, w * p
    return torch.stack([w.sum(1), wy.sum(1), wp_.sum(1), (wy * y).sum(1),
                        (wp_ * p).sum(1), (wy * p).sum(1)], 1)


def wp(mom):
    total = mom.sum(0)
    return float(np.mean([_wp_from_moments(total[:, k]) for k in range(2)]))


def bootstrap(base, new, groups, seed=42, repeats=1000):
    unique, inverse = np.unique(groups, return_inverse=True)
    a, b = np.zeros((len(unique), 6, 2)), np.zeros((len(unique), 6, 2))
    np.add.at(a, inverse, base)
    np.add.at(b, inverse, new)
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(repeats):
        ids = rng.integers(0, len(unique), len(unique))
        gains.append(wp(b[ids]) - wp(a[ids]))
    return np.quantile(gains, [.025, .975]).tolist()


def open_split(name):
    return {k: np.load(ROOT / name / f"{k}.npy", mmap_mode="r") for k in ("X", "Y", "M", "P3")}


@torch.no_grad()
def extract_fit(model, arrays, ids, groups, rows, batch, device, proxy):
    folds = fold_ids(groups)
    features, labels, preds, weights, fold_rows = [], [], [], [], []
    length = arrays["X"].shape[1]
    with Capture(model) as cap:
        for a in range(0, len(ids), batch):
            seqs = ids[a:a + batch]
            positions, inverse_rates = [], []
            for sid in seqs:
                candidates = (np.arange(WARMUP, length) if proxy else
                              np.flatnonzero(arrays["M"][sid, WARMUP:]) + WARMUP)
                n = min(rows, len(candidates))
                positions.append(np.sort(np.random.default_rng(20261028 + int(sid)).choice(candidates, n, replace=False)))
                inverse_rates.append(len(candidates) / n if n else 0)
            state = None
            for s in range(0, length, 1000):
                x = torch.from_numpy(np.array(arrays["X"][seqs, s:s + 1000], copy=True)).to(device)
                p, state = model(x, state)
                state = detach(state, clone=True)
                bi, ti = [], []
                for j, pos in enumerate(positions):
                    selected = pos[(pos >= s) & (pos < s + x.shape[1])] - s
                    bi.extend([j] * len(selected))
                    ti.extend(selected.tolist())
                if not bi:
                    continue
                bi, ti = np.array(bi), np.array(ti)
                features.append(torch.cat([cap.values[k][bi, ti] for k in ("u", "h1", "h2")], -1).cpu().numpy())
                preds.append(p[bi, ti].cpu().numpy())
                labels.append(np.array(arrays["Y"][seqs[bi], s + ti], copy=True))
                w = np.array(arrays["P3"][seqs[bi], s + ti], dtype=np.float64) if proxy else np.ones(len(bi))
                weights.append(w * np.asarray(inverse_rates)[bi])
                fold_rows.append(folds[a:a + len(seqs)][bi])
    return [np.concatenate(v) for v in (features, labels, preds, weights, fold_rows)]


@torch.no_grad()
def fit_heads(data, device):
    f, y, p, row, folds = [torch.from_numpy(v).to(device) for v in data]
    y = y.double().clamp(-2, 2)
    r, w = y - p.double(), y.abs() * row[:, None]
    heads, choices = {}, {}
    for kind in KINDS:
        z = design(f.double(), kind)
        d = z.shape[-1]
        A = torch.zeros(4, 2, d, d, dtype=torch.float64, device=device)
        b = torch.zeros(4, 2, d, dtype=torch.float64, device=device)
        c = torch.zeros(4, 2, dtype=torch.float64, device=device)
        for k in range(4):
            selected = folds == k
            zk, wk, rk = z[selected], w[selected], r[selected]
            for target in range(2):
                A[k, target] = zk.T @ (zk * wk[:, target, None])
                b[k, target] = zk.T @ (wk[:, target] * rk[:, target])
                c[k, target] = (wk[:, target] * rk[:, target].square()).sum()
        coef, chosen = zip(*(select_ridge(A[:, t], b[:, t], c[:, t]) for t in range(2)))
        heads[kind] = torch.stack(coef, -1)
        choices[kind] = list(chosen)
        print(json.dumps({"fit": kind, "chosen": choices[kind]}), flush=True)
    return heads, choices


@torch.no_grad()
def evaluate(model, arrays, ids, heads, batch, device, proxy):
    moments = {k: [] for k in ("base", *KINDS)}
    length = arrays["X"].shape[1]
    with Capture(model) as cap:
        for a in range(0, len(ids), batch):
            seqs = ids[a:a + batch]
            state = None
            sums = {k: torch.zeros(len(seqs), 6, 2, dtype=torch.float64, device=device) for k in moments}
            for s in range(0, length, 1000):
                x = torch.from_numpy(np.array(arrays["X"][seqs, s:s + 1000], copy=True)).to(device)
                p, state = model(x, state)
                state = detach(state, clone=True)
                y = torch.from_numpy(np.array(arrays["Y"][seqs, s:s + 1000], copy=True)).to(device)
                row = torch.from_numpy(np.array(arrays["P3" if proxy else "M"][seqs, s:s + 1000],
                                                dtype=np.float32)).to(device)
                row[:, :max(0, WARMUP - s)] = 0
                f = torch.cat([cap.values[k] for k in ("u", "h1", "h2")], -1).double()
                sums["base"] += six_moments(y, p, row)
                for kind, coef in heads.items():
                    q = p.double() + design(f, kind) @ coef
                    sums[kind] += six_moments(y, q, row)
            for k, value in sums.items():
                moments[k].append(value.cpu().numpy())
    return {k: np.concatenate(v) for k, v in moments.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="gru128_ens6_e6")
    ap.add_argument("--fit", choices=["train", "A"], default="train")
    ap.add_argument("--fit-sequences", type=int, default=1024)
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--eval-sequences", type=int, default=0, help="0 means every B/holdout sequence")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists() or args.out.with_suffix(".npz").exists():
        ap.error("report or coefficient file exists; use a new output")
    if min(args.fit_sequences, args.rows, args.batch) < 1 or args.eval_sequences < 0:
        ap.error("positive sample/batch sizes required")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    ck_path = RUNS / args.run / "last.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    cfg = ModelConfig.from_json(ck["config"])
    if cfg.layers != 2 or cfg.d_in != cfg.hidden or cfg.extra or cfg.head_hidden or cfg.rnn != "gru":
        ap.error("probe supports plain two-layer equal-width GRUs with a linear head")
    model = SeqModel(cfg).to(device).eval()
    model.load_state_dict(ck["state_dict"])
    train, valid = open_split("train"), open_split("valid")
    meta = json.loads((RUNS / args.run / "meta.json").read_text())
    if meta["args"]["train_on_valid"] or meta["args"]["init"]:
        ap.error("use a train-only base; adapted checkpoints need explicit provenance support")
    fit, hold = holdout_split(len(train["X"]), meta["args"]["holdout"], seed=0)
    A = np.setdiff1d(np.arange(len(valid["X"])), VALID_B)
    pool = fit if args.fit == "train" else A
    fit_ids = np.sort(np.random.default_rng(2810).choice(pool, min(args.fit_sequences, len(pool)), replace=False))
    chain_path = RUNS / "probes" / "chain_ids_m2.npy"
    chains = np.load(chain_path)
    if chains.shape != (len(train["X"]) + len(valid["X"]),) or (chains < 0).any():
        ap.error("invalid recording-chain metadata")
    train_groups, valid_groups = chains[:len(train["X"])], chains[len(train["X"]):]
    fit_groups = (train_groups if args.fit == "train" else valid_groups)[fit_ids]
    t0 = time.monotonic()
    data = extract_fit(model, train if args.fit == "train" else valid, fit_ids, fit_groups,
                       args.rows, args.batch, device, args.fit == "train")
    heads, choices = fit_heads(data, device)
    report = {"run": args.run, "checkpoint_sha256": hashlib.sha256(ck_path.read_bytes()).hexdigest(),
              "fit": args.fit, "fit_ids": fit_ids.tolist(), "sampled_fit_rows": len(data[0]),
              "rows_per_sequence_cap": args.rows, "chain_sha256": hashlib.sha256(chain_path.read_bytes()).hexdigest(),
              "choices": choices, "results": {},
              "limitations": ["B is reused for research; paired intervals omit family-selection uncertainty",
                              "readout access measures accessible information, not all information encoded",
                              "train weights are P3 without floor; valid weights are the true mask",
                              "fit row subsampling uses inverse inclusion weights",
                              "fixed controls; no B-selected ridge, shrinkage or coefficient fitting"],
              "promotion_gate": "B >= base+0.002 and >= h2+0.001, holdout >= base-0.0005, positive B chain-bootstrap lower bound"}
    del data
    saved = {f"coef_{k}": v.cpu().numpy() for k, v in heads.items()}
    for cohort, arrays, ids, groups, proxy in (("B", valid, VALID_B, valid_groups, False),
                                             ("holdout", train, hold, train_groups, True)):
        if args.eval_sequences:
            ids = np.sort(np.random.default_rng(900).choice(ids, min(args.eval_sequences, len(ids)), replace=False))
        moments = evaluate(model, arrays, ids, heads, args.batch, device, proxy)
        unlinked = ~np.isin(groups[ids], fit_groups)
        for suffix, selected in (("", np.ones(len(ids), bool)), ("_unlinked", unlinked)):
            if not selected.any():
                continue
            base = moments["base"][selected]
            row = {"n_sequences": int(selected.sum()), "base": wp(base), "models": {}}
            for kind in KINDS:
                new = moments[kind][selected]
                row["models"][kind] = {"wp": wp(new), "gain": wp(new) - wp(base),
                                        "ci95_chain": bootstrap(base, new, groups[ids][selected])}
            report["results"][cohort + suffix] = row
            print(json.dumps({"cohort": cohort + suffix, **row}), flush=True)
        saved.update({f"{cohort}_{k}": v for k, v in moments.items()})
        saved[f"{cohort}_ids"] = ids
    report["elapsed_seconds"] = time.monotonic() - t0
    if device.type == "cuda":
        report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=1, allow_nan=False)
    with args.out.with_suffix(".npz").open("xb") as f:
        np.savez(f, **saved)
    print(f"Saved {args.out}; {report['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
