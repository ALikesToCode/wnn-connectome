"""Where do the cached causal students agree, where are they all wrong, and which future fact would fix it?

Uses the prediction cache of scripts/pool_predict.py (every eligible causal student on all valid scored rows).
1. Calibrate each member per target on valid A (weighted least squares, w = |clip(y)|).
2. Shared vs individual error on B: with calibrated members p_i and their mean c, the members' mean weighted
   squared error splits exactly into the consensus error (y - c)^2 and the disagreement mean_i (p_i - c)^2.
   Reported overall and by tick class x row type, time since the last i0 price event, |y| in lattice steps,
   position, and whether the next i0 price move continues or reverses the last one.
3. Right and wrong: per row the share of members whose calibrated sign matches the label (rows with y != 0),
   and the metric weight on rows that nearly every member gets right, nearly every member gets wrong, or split.
4. Routing: B when each B sequence and target uses its best member in hindsight (an upper bound inflated by
   selection noise), and a temporal label-informed split: choose each sequence's member on rows before 10,000 and score the
   rows from 10,000 on, against the consensus and the best single member by train holdout on the same rows.
   First-half labels are unavailable at inference, so this diagnostic is not a deployable causal router.
5. Value of information: B of the train-only consensus plus future facts, each fitted on A with per-class
   coefficients and scored on B: timing of i0 activity (rows to the next i0 price event, events in the next
   16 / 64 rows), the 22-column change at the next i0 price event, the 22-column i0 and i1 changes over the
   next 16 rows, the realized sequence level, and all event facts together; also each fact alone.
i0 price events are rows where any of the 22 i0 price columns changes. Price columns are anonymized mixtures
relative to a moving reference, so the facts use all 22 columns rather than one price axis. The reversal
bucket uses the sign of the change along the first principal direction of i0 changes (fitted on valid A).
Row type (quiet / trade / mid) follows scripts/error_anatomy.py.
PYTHONPATH=. python scripts/consensus_anatomy.py --cache DIR [--out runs/probes/consensus_anatomy.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from connectome.data import ROOT, WARMUP, Split
from connectome.metric import weighted_pearson
from connectome.train import VALID_B
from scripts.error_anatomy import row_features

QS = np.array([0.125433, 0.241330, 0.468536, 0.656868])
I0, I1 = list(range(22)), list(range(52, 74))
SINCE_EDGES = [0, 1, 4, 16, 64, 256, 1024, 10 ** 6]
POS_EDGES = [WARMUP, 2000, 5000, 10000, 15000, 20001]
KINDS = ("quiet", "trade", "mid")
SPLIT_ROW = 10000
VECTORS = ("next_event_change", "i0_next_16", "i1_next_16")


def price_axis(X, seqs, cols):
    d = []
    for s in seqs:
        dx = np.diff(np.asarray(X[s][:, cols], np.float64), axis=0)
        d.append(dx[(dx != 0).any(1)])
    d = np.concatenate(d)
    d -= d.mean(0)
    v = np.linalg.eigh(d.T @ d)[1][:, -1]
    return v * np.sign(v[0] + 1e-12)


def seq_descriptors(x, ax0):
    """Per-row causal and future descriptors of one sequence (T rows)."""
    T = len(x)
    t = np.arange(T)
    dx0 = np.diff(x[:, I0], axis=0, prepend=x[:1, I0])
    ev = (dx0 != 0).any(1)
    dp0 = dx0 @ ax0
    ev_idx = np.nonzero(ev)[0]
    last = np.maximum.accumulate(np.where(ev, t, -1))
    j = np.searchsorted(ev_idx, t, side="right")
    has = j < len(ev_idx)
    nxt = ev_idx[np.minimum(j, len(ev_idx) - 1)] if len(ev_idx) else np.zeros(T, int)
    cev = np.cumsum(ev)
    a16, a64 = np.minimum(t + 16, T - 1), np.minimum(t + 64, T - 1)
    return {"since": np.where(last >= 0, t - last, T).astype(np.float64),
            "last_sign": np.where(last >= 0, np.sign(dp0[np.maximum(last, 0)]), 0.0),
            "next_sign": np.where(has, np.sign(dp0[nxt]), 0.0),
            "to_next": np.where(has, nxt - t, T - t).astype(np.float64),
            "events_next_16": (cev[a16] - cev).astype(np.float64),
            "events_next_64": (cev[a64] - cev).astype(np.float64),
            "next_event_change": np.where(has[:, None], dx0[nxt], 0.0).astype(np.float32),
            "i0_next_16": (x[a16][:, I0] - x[:, I0]).astype(np.float32),
            "i1_next_16": (x[a16][:, I1] - x[:, I1]).astype(np.float32)}


def wls_fit(Z, y, w):
    G = (Z * w[:, None]).T @ Z
    return np.linalg.solve(G + 1e-9 * np.trace(G) / len(G) * np.eye(len(G)), (Z * w[:, None]).T @ y)


def build(blocks, onehot, r):
    """Design rows r from (array, per-class) blocks; per-class blocks are multiplied by the class one-hot."""
    cols = []
    for arr, per_class in blocks:
        a = arr[r].astype(np.float64)
        a = a[:, None] if a.ndim == 1 else a
        cols.append((onehot[r][:, :, None] * a[:, None, :]).reshape(len(r), -1) if per_class else a)
    return np.concatenate(cols, 1)


def fit_predict(blocks, onehot, y, w, fit_rows, pred_rows, chunk=250_000):
    """Weighted least squares on fit_rows (normal equations accumulated in chunks); predictions on pred_rows."""
    G = h = None
    for s in range(0, len(fit_rows), chunk):
        r = fit_rows[s:s + chunk]
        Z = build(blocks, onehot, r)
        Zw = Z * w[r, None]
        G = Zw.T @ Z if G is None else G + Zw.T @ Z
        h = Zw.T @ y[r] if h is None else h + Zw.T @ y[r]
    beta = np.linalg.solve(G + 1e-9 * np.trace(G) / len(G) * np.eye(len(G)), h)
    return np.concatenate([build(blocks, onehot, pred_rows[s:s + chunk]) @ beta
                           for s in range(0, len(pred_rows), chunk)])


def bucket_table(labels, groups, w, parts):
    """Per group: each part's weighted share of its B total, the metric-weight share, disagreement / member error."""
    out = {}
    tot = {k: (w * v).sum() for k, v in parts.items()}
    for g in np.unique(groups):
        sel = groups == g
        if w[sel].sum() <= 0:
            continue
        r = {f"{k}_share": round(float((w[sel] * v[sel]).sum() / tot[k]), 4) for k, v in parts.items()}
        r["weight_share"] = round(float(w[sel].sum() / w.sum()), 4)
        r["disagreement_over_member_error"] = round(float((w[sel] * parts["disagreement"][sel]).sum()
                                                          / (w[sel] * parts["member_error"][sel]).sum()), 4)
        out[labels[g]] = r
    return out


def descriptors(cache, valid, M, seq, tt):
    dfile = cache / "descriptors_v2.npz"
    if dfile.exists():
        z = np.load(dfile)
        return z["kind"], {k[2:]: z[k] for k in z.files if k.startswith("d_")}
    X = np.load(ROOT / "valid" / "X.npy", mmap_mode="r")
    a_seqs = np.setdiff1d(np.arange(valid.n), VALID_B)
    pick = np.sort(np.random.default_rng(0).choice(a_seqs, 48, replace=False))
    ax0 = price_axis(X, pick, I0)
    _, kind_all = row_features(np.arange(valid.n))
    kind = kind_all[seq, tt - WARMUP]
    del kind_all
    D = {}
    for s in range(valid.n):
        d = seq_descriptors(np.asarray(X[s], np.float64), ax0)
        ts = np.nonzero(M[s])[0]
        for k, v in d.items():
            D.setdefault(k, []).append(v[ts])
    D = {k: np.concatenate(v) for k, v in D.items()}
    np.savez(dfile, kind=kind, **{f"d_{k}": v for k, v in D.items()})
    return kind, D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", default="runs/probes/consensus_anatomy.json")
    ap.add_argument("--max-models", type=int, default=0, help="first N members (smoke tests)")
    args = ap.parse_args()
    inv = json.loads((args.cache / "inventory.json").read_text())
    single = json.loads((args.cache / "singles.json").read_text())
    tg = np.load(args.cache / "targets.npz")
    Y = np.clip(tg["yv"].astype(np.float64), -2, 2)
    isB = tg["isB"]
    A = ~isB
    valid = Split("valid")
    M = np.array(valid.M)
    M[:, :WARMUP] = False
    seq, tt = np.nonzero(M)
    assert len(seq) == len(Y), (len(seq), len(Y))
    q_seq = np.load("runs/probes/valid_tick.npy")
    cls = np.abs(q_seq[:, None] - QS[None, :]).argmin(1)[seq]
    q = QS[cls]
    kind, D = descriptors(args.cache, valid, M, seq, tt)
    print("descriptors done; i0 event rate on scored rows", round(float((D["since"] == 0).mean()), 4), flush=True)

    names = sorted(single)[: args.max_models or None]
    pool_of = {"train_only": {n for n in names if inv[n]["valid"] == "none"}, "all": set(names)}
    hold_best = max((n for n in names if single[n]["hold"] is not None), key=lambda n: single[n]["hold"])
    bseq = seq[isB]
    ub = np.unique(bseq)
    pos_in = np.searchsorted(ub, bseq)
    first = tt[isB] < SPLIT_ROW
    acc = {p: {"s1": np.zeros_like(Y), "s2": np.zeros_like(Y), "right": np.zeros(Y.shape, np.int32), "K": 0}
           for p in pool_of}
    sse = np.zeros((len(names), len(ub), 2))
    sse_first = np.zeros((len(names), len(ub), 2))
    calib = {}

    def calibrated(n):
        p = np.load(args.cache / "preds" / f"{n}.npz")["pv"].astype(np.float64)
        if n not in calib:
            calib[n] = [wls_fit(np.stack([np.ones(A.sum()), p[A, k]], 1), Y[A, k], np.abs(Y[A, k])) for k in range(2)]
        for k in range(2):
            p[:, k] = calib[n][k][0] + calib[n][k][1] * p[:, k]
        return p

    for i, n in enumerate(names):
        p = calibrated(n)
        for pool, members in pool_of.items():
            if n in members:
                a = acc[pool]
                a["s1"] += p
                a["s2"] += p * p
                a["right"] += (np.sign(p) == np.sign(Y)).astype(np.int32)
                a["K"] += 1
        for k in range(2):
            e = np.abs(Y[isB, k]) * (Y[isB, k] - p[isB, k]) ** 2
            sse[i, :, k] = np.bincount(pos_in, e, len(ub))
            sse_first[i, :, k] = np.bincount(pos_in[first], e[first], len(ub))
    print("member pass done", flush=True)

    report = {"n_rows_B": int(isB.sum()), "n_rows_A": int(A.sum()), "pools": {}}
    cons = {}
    for pool, a in acc.items():
        K = a["K"]
        c = a["s1"] / K
        dis = np.maximum(a["s2"] / K - c * c, 0)
        cons[pool] = c
        res = {"members": K}
        for k in range(2):
            y, w = Y[isB, k], np.abs(Y[isB, k])
            ec = (y - c[isB, k]) ** 2
            parts = {"consensus_error": ec, "disagreement": dis[isB, k], "member_error": ec + dis[isB, k]}
            r = {"consensus_B": round(weighted_pearson(y, c[isB, k]), 5),
                 "shared_error_fraction": round(float((w * ec).sum() / (w * parts["member_error"]).sum()), 4)}
            groups = {
                "class_x_rowtype": (cls[isB] * 3 + kind[isB],
                                    {g: f"class{g // 3}_{KINDS[g % 3]}" for g in range(12)}),
                "since_last_i0_event": (np.digitize(D["since"][isB], SINCE_EDGES) - 1,
                                        {i: f"{SINCE_EDGES[i]}-{SINCE_EDGES[i + 1] - 1}" for i in range(7)}),
                "abs_y_in_q": (np.minimum(np.rint(np.abs(y) / q[isB]).astype(int), 5),
                               {i: (f"{i}q" if i < 5 else ">=5q") for i in range(6)}),
                "position": (np.digitize(tt[isB], POS_EDGES) - 1,
                             {i: f"{POS_EDGES[i]}-{POS_EDGES[i + 1] - 1}" for i in range(5)}),
                "next_move_vs_last": ((D["next_sign"][isB] * D["last_sign"][isB] < 0).astype(int)
                                      + 2 * (D["next_sign"][isB] == 0),
                                      {0: "continues_or_unknown", 1: "reverses", 2: "no_further_move"})}
            r["buckets"] = {g: bucket_table(lab, grp, w, parts) for g, (grp, lab) in groups.items()}
            frac = a["right"][isB, k] / K
            nz = y != 0
            cats = np.where(frac >= 0.95, 2, np.where(frac <= 0.05, 0, 1))
            r["sign_agreement"] = {
                lab: {"weight_share": round(float(w[nz & (cats == ci)].sum() / w[nz].sum()), 4),
                      "by_class": {f"class{cl}": round(float(w[nz & (cats == ci) & (cls[isB] == cl)].sum()
                                                             / w[nz & (cls[isB] == cl)].sum()), 4) for cl in range(4)},
                      "by_rowtype": {KINDS[kd]: round(float(w[nz & (cats == ci) & (kind[isB] == kd)].sum()
                                                            / w[nz & (kind[isB] == kd)].sum()), 4) for kd in range(3)}}
                for ci, lab in enumerate(("nearly_all_wrong", "split", "nearly_all_right"))}
            r["sign_agreement_histogram"] = np.histogram(frac[nz], bins=10, range=(0, 1), weights=w[nz] / w[nz].sum())[0].round(4).tolist()
            res[f"t{k}"] = r
            print(pool, k, r["consensus_B"], r["shared_error_fraction"],
                  {kk: v["weight_share"] for kk, v in r["sign_agreement"].items()}, flush=True)
        report["pools"][pool] = res

    # routing among all members: hindsight on whole sequences, and choose-on-first-half / score-second-half
    best, best_first = sse.argmin(0), sse_first.argmin(0)
    routed, routed2, hb = np.zeros((isB.sum(), 2)), np.zeros((isB.sum(), 2)), None
    for i, n in enumerate(names):
        if not ((best == i).any() or (best_first == i).any() or n == hold_best):
            continue
        p = calibrated(n)[isB]
        for k in range(2):
            sel = best[pos_in, k] == i
            routed[sel, k] = p[sel, k]
            sel = best_first[pos_in, k] == i
            routed2[sel, k] = p[sel, k]
        if n == hold_best:
            hb = p
    yb = Y[isB]
    second = ~first

    def score(pred, rows):
        return round(float(np.mean([weighted_pearson(yb[rows, k], pred[rows, k]) for k in range(2)])), 5)

    report["routing"] = {"hindsight_whole_sequence_B": score(routed, slice(None)),
                         "hindsight_distinct_members": len(np.unique(best)),
                         "second_half_rows": int(second.sum()),
                         "second_half_routed_on_first_half": score(routed2, second),
                         "second_half_consensus_all": score(cons["all"][isB], second),
                         "second_half_best_single_by_holdout": score(hb, second), "best_single_by_holdout": hold_best}
    print("routing", report["routing"], flush=True)

    # value of information on the train-only consensus (fit on A, score on B)
    c = cons["train_only"]
    onehot = (cls[:, None] == np.arange(4)[None, :]).astype(np.float64)
    fa, fb = np.nonzero(A)[0], np.nonzero(isB)[0]
    std = {v: np.where(D[v][fa].std(0) > 0, D[v][fa].std(0), 1.0).astype(np.float32) for v in VECTORS}
    V = {v: D[v] / std[v] for v in VECTORS}
    timing = np.stack([np.log1p(D["to_next"]), D["events_next_16"] / 16, D["events_next_64"] / 64], 1)
    decay = (1 / (1 + D["to_next"] / 16)).astype(np.float32)[:, None]
    voi = {}
    for k in range(2):
        y, w = Y[:, k], np.abs(Y[:, k])
        lv = np.bincount(seq, w * y, valid.n) / np.maximum(np.bincount(seq, w, valid.n), 1e-12)
        facts = {"timing_of_i0_activity": [timing],
                 "next_i0_event_change": [V["next_event_change"]],
                 "next_i0_event_change_and_timing": [V["next_event_change"], V["next_event_change"] * decay, timing],
                 "i0_change_next_16_rows": [V["i0_next_16"]],
                 "i1_change_next_16_rows": [V["i1_next_16"]],
                 "sequence_level": [lv[seq]],
                 "all_event_facts": [V["next_event_change"], V["next_event_change"] * decay, timing,
                                     V["i0_next_16"], V["i1_next_16"]]}
        base = [(onehot, False), (c[:, k], True)]
        r = {"class_intercepts_only": round(weighted_pearson(y[fb], fit_predict([(onehot, False)], onehot, y, w, fa, fb)), 5),
             "consensus_per_class_calibrated": round(weighted_pearson(y[fb], fit_predict(base, onehot, y, w, fa, fb)), 5)}
        for f, arrs in facts.items():
            extra = [(a_, True) for a_ in arrs]
            r[f] = {"B_with_consensus": round(weighted_pearson(y[fb], fit_predict(base + extra, onehot, y, w, fa, fb)), 5),
                    "B_fact_alone": round(weighted_pearson(y[fb], fit_predict([(onehot, False)] + extra, onehot, y, w, fa, fb)), 5)}
        voi[f"t{k}"] = r
        print("voi", k, json.dumps(r), flush=True)
    report["value_of_information"] = voi
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
