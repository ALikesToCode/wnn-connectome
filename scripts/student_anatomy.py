"""Where the remaining causal-student error lives: model diversity, sequence level, position, event density.

Streams valid once, runs every listed final checkpoint (runs/<name>/last.pt, never best.pt: best.pt
was chosen on all-valid, which includes B), and keeps only per-sequence weighted moments:

    base   (N, 3, 2)        W, WY, WYY
    lin    (N, K, 2)        WP_k
    cross  (N, K, 2)        WYP_k
    pair   (N, K, K, 2)     WP_k P_l
    bucket (N, NB, 3+3K, 2) per position bucket: W, WY, WYY, then WP_k, WYP_k, WP_k P_k

W = |clip(y)| on scored rows after warm-up; predictions are clipped to +-2 first, so every convex blend
stays inside +-2 and its exact moments follow from these sums. Ensemble weights and any other choices
use ONLY valid half A; B is scored afterwards. B remains a reused research holdout.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from connectome.data import Prefetcher, Split, T, WARMUP
from connectome.metric import _wp_from_moments
from connectome.model import ModelConfig, SeqModel
from connectome.train import RUNS, VALID_B

NB = 10


def load(name, dev):
    ck = torch.load(RUNS / name / "last.pt", weights_only=False, map_location="cpu")
    model = SeqModel(ModelConfig.from_json(ck["config"]))
    model.load_state_dict(ck["state_dict"])
    return model.to(dev).eval()


@torch.no_grad()
def extract(names, batch, dev):
    models = [load(n, dev) for n in names]
    K = len(models)
    valid = Split("valid")
    batches = [np.arange(i, min(i + batch, valid.n)) for i in range(0, valid.n, batch)]
    edges = np.linspace(WARMUP, T, NB + 1).astype(int)
    out = {k: [] for k in ("base", "lin", "cross", "pair", "bucket", "density")}
    for bi, (x, y, m) in enumerate(Prefetcher(valid, batches, reuse=dev.type == "cuda")):
        x, y, m = x.to(dev), y.to(dev).double().clamp(-2, 2), m.to(dev)
        m[:, :WARMUP] = False
        n = len(x)
        P = torch.empty(K, n, T, 2, dtype=torch.float64, device=dev)
        for k, model in enumerate(models):
            state = None
            for s in range(0, T, 1000):
                p, state = model(x[:, s:s + 1000], state)
                P[k, :, s:s + p.shape[1]] = p.double().clamp(-2, 2)
        w = y.abs() * m[..., None]
        wy = w * y
        out["base"].append(torch.stack([w.sum(1), wy.sum(1), (wy * y).sum(1)], 1).cpu().numpy())
        wp = w * P                                                    # (K, n, T, 2)
        out["lin"].append(wp.sum(2).permute(1, 0, 2).cpu().numpy())
        out["cross"].append((wp * y).sum(2).permute(1, 0, 2).cpu().numpy())
        out["pair"].append(torch.einsum("kntd,lntd->nkld", wp, P).cpu().numpy())
        bucket = []
        for a, b in zip(edges[:-1], edges[1:]):
            ws, ys, ps = w[:, a:b], y[:, a:b], P[:, :, a:b]
            wps = ws * ps
            bucket.append(torch.cat([
                torch.stack([ws.sum(1), (ws * ys).sum(1), (ws * ys * ys).sum(1)], 1),
                wps.sum(2).permute(1, 0, 2), (wps * ys).sum(2).permute(1, 0, 2),
                (wps * ps).sum(2).permute(1, 0, 2)], 1))
        out["bucket"].append(torch.stack(bucket, 1).cpu().numpy())
        dx = (x[:, WARMUP:] != x[:, WARMUP - 1:-1])
        out["density"].append(torch.stack([dx[..., 0:22].any(-1).double().mean(1),
                                           dx[..., 52:74].any(-1).double().mean(1)], 1).cpu().numpy())
        if (bi + 1) % 10 == 0 or bi + 1 == len(batches):
            print(f"{(bi + 1) * batch if bi + 1 < len(batches) else valid.n}/{valid.n} sequences", flush=True)
    return {k: np.concatenate(v) for k, v in out.items()}


def blend(mom, wts):
    """Six standard moments (N, 6, 2) of sum_k wts_k * clip(p_k); wts convex."""
    wts = np.asarray(wts, np.float64)
    return np.stack([mom["base"][:, 0], mom["base"][:, 1],
                     np.einsum("k,nkd->nd", wts, mom["lin"]), mom["base"][:, 2],
                     np.einsum("k,l,nkld->nd", wts, wts, mom["pair"]),
                     np.einsum("k,nkd->nd", wts, mom["cross"])], 1)


def score(six):
    s = six.sum(0)
    return np.array([_wp_from_moments(s[:, d]) for d in range(2)])


def level_shift(six, mode):
    """Exact moments after an oracle per-sequence transform (diagnostic only; NOT re-clipped to +-2)."""
    W, WY, WP, WYY, WPP, WYP = np.moveaxis(six, 1, 0)
    safe = np.maximum(W, 1e-12)
    ybar, pbar = WY / safe, WP / safe
    if mode == "true_level":                       # p - pbar_s + ybar_s
        c = ybar - pbar
        return np.stack([W, WY, WP + c * W, WYY, WPP + 2 * c * WP + c * c * W, WYP + c * WY], 1)
    if mode == "level_only":                       # pbar_s on every row of the sequence
        return np.stack([W, WY, pbar * W, WYY, pbar * pbar * W, pbar * WY], 1)
    if mode == "within_only":                      # p - pbar_s
        return np.stack([W, WY, WP - pbar * W, WYY, WPP - 2 * pbar * WP + pbar * pbar * W,
                         WYP - pbar * WY], 1)
    raise ValueError(mode)


def greedy(mom, idx, rounds=40):
    """Caruana forward selection with replacement, entirely on sequences idx."""
    sub = {k: v[idx] for k, v in mom.items()}
    K, counts = sub["lin"].shape[1], np.zeros(sub["lin"].shape[1])
    for _ in range(rounds):
        trials = []
        for k in range(K):
            c = counts.copy()
            c[k] += 1
            trials.append(score(blend(sub, c / c.sum())).mean())
        best = int(np.argmax(trials))
        if counts.sum() and trials[best] <= score(blend(sub, counts / counts.sum())).mean() + 1e-7:
            break
        counts[best] += 1
    return counts / counts.sum()


def weighted_corr(a, b, w):
    w = w / w.sum()
    ma, mb = (w * a).sum(), (w * b).sum()
    return float((w * (a - ma) * (b - mb)).sum() / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum()))


def report(names, mom, reference, logged):
    N, K = mom["lin"].shape[:2]
    A = np.setdiff1d(np.arange(N), VALID_B)
    def sub(idx):
        return {k: v[idx] for k, v in mom.items()}

    MB = sub(VALID_B)
    rep = {"models": names, "reference": reference, "B_individual": {}, "notes": __doc__}
    for k, n in enumerate(names):
        e = np.eye(K)[k]
        rep["B_individual"][n] = {"B": float(score(blend(MB, e)).mean()), "logged_B": logged.get(n)}
    ref = names.index(reference)
    eq = np.full(K, 1 / K)
    wA = greedy(mom, A)
    rep["ensembles_B"] = {"equal_all": float(score(blend(MB, eq)).mean()),
                          "greedy_A_selected": float(score(blend(MB, wA)).mean()),
                          "greedy_A_weights": {names[k]: float(v) for k, v in enumerate(wA) if v}}
    best_single_A = int(np.argmax([score(blend(sub(A), np.eye(K)[k])).mean() for k in range(K)]))
    rep["best_single_on_A"] = {"name": names[best_single_A],
                               "B": float(score(blend(MB, np.eye(K)[best_single_A])).mean())}
    rng = np.random.default_rng(61)
    diffs = []
    for _ in range(1000):
        i = rng.integers(0, len(VALID_B), len(VALID_B))
        s = sub(VALID_B[i])
        diffs.append(float(score(blend(s, wA)).mean() - score(blend(s, np.eye(K)[ref])).mean()))
    rep["greedy_minus_reference_B"] = {"mean": float(np.mean(diffs)), "ci95": np.quantile(diffs, [.025, .975]).tolist()}
    # Pairwise prediction correlation on B (weighted by |y|, scored rows)
    s = MB["base"].sum(0)
    W = s[0]
    lin, pair = MB["lin"].sum(0), MB["pair"].sum(0)
    mean = lin / W
    cov = pair / W - np.einsum("kd,ld->kld", mean, mean)
    sd = np.sqrt(np.einsum("kkd->kd", cov))
    corr = (cov / np.einsum("kd,ld->kld", sd, sd)).mean(-1)
    off = corr[~np.eye(K, dtype=bool)]
    rep["prediction_corr_B"] = {"min": float(off.min()), "median": float(np.median(off)), "max": float(off.max()),
                                "reference_row": {names[k]: float(corr[ref, k]) for k in range(K)}}
    # Sequence-level anatomy for the reference and the A-selected ensemble
    anat = {}
    for tag, wts in (("reference", np.eye(K)[ref]), ("greedy_ensemble", wA)):
        six = blend(MB, wts)
        Ws, ybar, pbar = six[:, 0], six[:, 1] / np.maximum(six[:, 0], 1e-12), six[:, 2] / np.maximum(six[:, 0], 1e-12)
        anat[tag] = {"B": score(six).tolist(),
                     "oracle_true_sequence_level": score(level_shift(six, "true_level")).tolist(),
                     "level_only": score(level_shift(six, "level_only")).tolist(),
                     "within_only": score(level_shift(six, "within_only")).tolist(),
                     "level_corr_across_sequences": [weighted_corr(ybar[:, d], pbar[:, d], Ws[:, d]) for d in range(2)],
                     "level_sd_ratio_pred_over_true": [
                         float(np.sqrt(np.cov(pbar[:, d], aweights=Ws[:, d]) / np.cov(ybar[:, d], aweights=Ws[:, d])))
                         for d in range(2)]}
    rep["sequence_anatomy_B"] = anat
    # Position buckets and event-density terciles (reference vs equal ensemble), B only
    bk = MB["bucket"]
    pos = []
    for j in range(NB):
        b = bk[:, j]
        W_, WY_, WYY_ = b[:, 0], b[:, 1], b[:, 2]
        row = {}
        for tag, k in (("reference", ref),):
            six = np.stack([W_, WY_, b[:, 3 + k], WYY_, b[:, 3 + 2 * K + k], b[:, 3 + K + k]], 1)
            row[tag] = float(score(six).mean())
        row["weight_share"] = float(W_.sum() / bk[:, :, 0].sum())
        pos.append(row)
    rep["position_buckets_B"] = pos
    dens = mom["density"][VALID_B, 0]
    terc = np.quantile(dens, [1 / 3, 2 / 3])
    groups = np.digitize(dens, terc)
    rep["i0_event_density_terciles_B"] = []
    for g in range(3):
        sel = groups == g
        s = {k: v[sel] for k, v in MB.items()}
        rep["i0_event_density_terciles_B"].append({
            "density_range": [float(dens[sel].min()), float(dens[sel].max())],
            "reference": float(score(blend(s, np.eye(K)[ref])).mean()),
            "greedy_ensemble": float(score(blend(s, wA)).mean()),
            "weight_share": float(s["base"][:, 0].sum() / MB["base"][:, 0].sum())})
    rep["event_density_mean"] = {"A": float(mom["density"][A, 0].mean()), "B": float(dens.mean())}
    # Concentration: share of B covariance contributed by the top sequences
    six = blend(MB, np.eye(K)[ref])
    Wt = six[:, 0].sum(0)
    my, mp = six[:, 1].sum(0) / Wt, six[:, 2].sum(0) / Wt
    contrib = (six[:, 5] - my * six[:, 2] - mp * six[:, 1] + my * mp * six[:, 0]).mean(-1)
    order = np.sort(contrib)[::-1]
    rep["covariance_concentration_B"] = {f"top_{p}pct": float(order[:max(1, len(order) * p // 100)].sum() / order.sum())
                                         for p in (1, 5, 10, 25)}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--mem-frac", type=float, default=0.1)
    args = ap.parse_args()
    if args.reference not in args.runs or len(set(args.runs)) != len(args.runs):
        ap.error("reference must be one of the distinct --runs")
    for p in (args.out, args.out.with_suffix(".npz")):
        if p.exists():
            raise FileExistsError(p)
    for n in args.runs:
        if not (RUNS / n / "last.pt").exists():
            ap.error(f"missing final checkpoint for {n}")
    torch.set_num_threads(2)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    logged = {}
    for n in args.runs:
        recs = [json.loads(line) for line in (RUNS / n / "log.jsonl").read_text().splitlines() if line.strip()]
        logged[n] = recs[-1].get("valid_B")
    mom = extract(args.runs, args.batch, dev)
    for k, v in mom.items():
        if not np.isfinite(v).all():
            raise ValueError(f"nonfinite {k} moments")
    rep = report(args.runs, mom, args.reference, logged)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_suffix(".npz").open("xb") as f:
        np.savez(f, names=np.array(args.runs), **mom)
    with args.out.open("x") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps({k: v for k, v in rep.items() if k != "notes"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
