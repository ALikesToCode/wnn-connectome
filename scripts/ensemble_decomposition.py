"""Why can an equal-weight average of many students score below its best member? Exact decomposition on valid B.

For one target with metric weights w = |clip(y)|, let member i have weighted prediction sd s_i, metric
rho_i = corr_w(y, p_i) and weighted correlation rho_ij with member j. The equal-weight average scores exactly
    rho_avg = sum_i s_i rho_i / sqrt(sum_ij s_i s_j rho_ij)
            = Q x D,  Q = sum_i s_i rho_i / sum_i s_i  (scale-weighted mean member quality),
                      D = sum_i s_i / sqrt(sum_ij s_i s_j rho_ij)  (diversity factor, >= 1),
and averaging standardized members (s_i = 1) gives mean(rho_i) / sqrt(mean(rho_ij)). The formula ignores the
+-2 prediction clip; the exact clipped metric of each pool's raw average is reported beside it.
Reads the prediction cache written by scripts/pool_predict.py (valid scored rows, float16).
PYTHONPATH=. python scripts/ensemble_decomposition.py --cache DIR [--out runs/probes/ensemble_decomposition.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from connectome.metric import weighted_pearson


def family(inv_row):
    return inv_row["distill"] or "label"


def moments(names, cache, rows, y):
    """Per target: rho_i (K,), s_i (K,), member correlation matrix (K, K); float64 throughout."""
    out = []
    for k in range(2):
        yk = np.clip(y[:, k], -2, 2).astype(np.float64)
        w = np.abs(yk)
        W = w.sum()
        yc = yk - (w * yk).sum() / W
        P = np.empty((len(names), len(yk)), np.float64)
        for i, n in enumerate(names):
            P[i] = np.load(cache / "preds" / f"{n}.npz")["pv"][rows, k]
        P -= (P @ w / W)[:, None]
        C = (P * w) @ P.T / W
        s = np.sqrt(np.diag(C))
        rho = (P @ (w * yc) / W) / (s * np.sqrt((w * yc * yc).sum() / W))
        out.append({"rho": rho, "s": s, "R": C / np.outer(s, s)})
        del P
    return out


def avg_score(m, idx, standardized=False):
    """Formula score of the equal-weight average of members idx, mean over targets."""
    vals = []
    for t in m:
        s = np.ones(len(idx)) if standardized else t["s"][idx]
        R = t["R"][np.ix_(idx, idx)]
        vals.append(float(s @ t["rho"][idx] / np.sqrt(s @ R @ s)))
    return float(np.mean(vals))


def terms(m, idx):
    q, d, q0, d0, off = [], [], [], [], []
    for t in m:
        s, rho, R = t["s"][idx], t["rho"][idx], t["R"][np.ix_(idx, idx)]
        q.append(s @ rho / s.sum())
        d.append(s.sum() / np.sqrt(s @ R @ s))
        q0.append(rho.mean())
        d0.append(1 / np.sqrt(R.mean()))
        off.append((R.sum() - len(idx)) / (len(idx) * (len(idx) - 1)) if len(idx) > 1 else 1.0)
    f = lambda v: round(float(np.mean(v)), 5)
    return {"scale_weighted_quality_Q": f(q), "diversity_factor_D": f(d), "raw_average_formula": f(np.multiply(q, d)),
            "mean_member_quality": f(q0), "standardized_diversity_factor": f(d0),
            "standardized_average_formula": f(np.multiply(q0, d0)), "mean_pairwise_corr": f(off)}


def exact_average(names, cache, rows, y, idx):
    p = sum(np.load(cache / "preds" / f"{names[i]}.npz")["pv"][rows].astype(np.float64) for i in idx) / len(idx)
    return float(np.mean([weighted_pearson(y[:, k], p[:, k]) for k in range(2)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", default="runs/probes/ensemble_decomposition.json")
    args = ap.parse_args()
    inv = json.loads((args.cache / "inventory.json").read_text())
    single = json.loads((args.cache / "singles.json").read_text())
    t = np.load(args.cache / "targets.npz")
    rows = t["isB"]
    y = t["yv"][rows]
    names = sorted(single)
    m = moments(names, args.cache, rows, y)
    b_formula = np.mean([t_["rho"] for t_ in m], 0)
    scale = np.mean([t_["s"] for t_ in m], 0)
    report = {"n_models": len(names), "check_max_abs_single_diff": float(np.max(np.abs(
        b_formula - np.array([single[n]["B"] for n in names]))))}
    pools = {"train_only": [i for i, n in enumerate(names) if inv[n]["valid"] == "none"],
             "all": list(range(len(names)))}
    pools["train_only_distilled"] = [i for i in pools["train_only"] if family(inv[names[i]]) != "label"]
    pools["train_only_label"] = [i for i in pools["train_only"] if family(inv[names[i]]) == "label"]
    for name, idx in pools.items():
        r = terms(m, idx) | {"members": len(idx), "best_member_B": round(float(b_formula[idx].max()), 5),
                             "best_member": names[idx[int(np.argmax(b_formula[idx]))]],
                             "raw_average_exact_clipped": round(exact_average(names, args.cache, rows, y, idx), 5)}
        order = sorted(idx, key=lambda i: b_formula[i])
        med = float(np.median(scale[idx]))
        r["bottom10"] = [{"run": names[i], "B": round(float(b_formula[i]), 5), "family": family(inv[names[i]]),
                          "scale_vs_median": round(float(scale[i] / med), 3)} for i in order[:10]]
        r["largest_scale"] = [{"run": names[i], "B": round(float(b_formula[i]), 5),
                               "scale_vs_median": round(float(scale[i] / med), 3)}
                              for i in sorted(idx, key=lambda i: -scale[i])[:5]]
        report[name] = r
        print(name, {k: v for k, v in r.items() if k not in ("bottom10", "largest_scale")}, flush=True)
    fams = {}
    for i in pools["train_only"]:
        fams.setdefault(family(inv[names[i]]), []).append(i)
    report["families_train_only"] = {
        f: terms(m, idx) | {"members": len(idx), "best_member_B": round(float(b_formula[idx].max()), 5),
                            "mean_scale_vs_pool_median": round(float(scale[idx].mean() / np.median(scale[pools["train_only"]])), 3)}
        for f, idx in sorted(fams.items(), key=lambda kv: -len(kv[1])) if len(idx) >= 2}
    curves = {}
    rank_a = sorted(pools["train_only"], key=lambda i: -single[names[i]]["A"])
    curves["train_only_ranked_by_A"] = rank_a
    hold = [i for i in pools["all"] if single[names[i]]["hold"] is not None]
    curves["all_ranked_by_holdout"] = sorted(hold, key=lambda i: -single[names[i]]["hold"])
    report["topk_curves"] = {}
    for c, order in curves.items():
        ks = list(range(1, len(order) + 1))
        report["topk_curves"][c] = {
            "k": ks, "raw": [round(avg_score(m, order[:k]), 5) for k in ks],
            "standardized": [round(avg_score(m, order[:k], True), 5) for k in ks],
            "member_B": [round(float(b_formula[i]), 5) for i in order], "members": [names[i] for i in order]}
        raw = report["topk_curves"][c]["raw"]
        print(c, "k=1", raw[0], "best k", int(np.argmax(raw)) + 1, max(raw), "k=all", raw[-1], flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(args.out)


if __name__ == "__main__":
    main()
