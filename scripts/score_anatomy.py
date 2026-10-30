"""Where a causal model's valid-B score comes from and what it gets wrong (diagnostic only).

PYTHONPATH=. python scripts/score_anatomy.py gru128_ens6_e6 [ftA_trlab_s0 ...] [--teachers LA16 LA64]
For each model (and the written teachers, for reference), per target, all on scored B rows:
- exact additive WP contributions by tick class x row type (quiet / trade / i0 mid change), with each cell's
  share of target variance, so contribution / share is the cell's efficiency;
- level vs within-sequence: WP of the per-sequence weighted-mean prediction alone, of the prediction with its
  sequence mean replaced by the global mean, and with the realized sequence mean (oracle level);
- per-sequence contributions: concentration, and the ten worst sequences with class, realized and predicted
  level, within-sequence correlation;
- tail sign errors: |y| x weighted share of rows with sign(p) != sign(y), by class, for |y| >= 2q;
- residual audit: weighted correlation of the label residual y - b p (b from the global weighted fit) with
  causal signals (neuron_atlas dictionary) per class, and with the next i0 mid move's sign (non-causal).
Writes runs/probes/score_anatomy.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from connectome.data import ROOT, WARMUP, Split
from connectome.metric import predict_split
from connectome.train import VALID_B
from scripts.error_anatomy import contributions, row_features, wp
from scripts.neuron_atlas import fit_axes, signals
from scripts.student_anatomy import load

QS = np.array([0.125433, 0.241330, 0.468536, 0.656868])
KINDS = ("quiet", "trade", "mid")


def weighted_corr(a, b, w):
    W = w.sum()
    a = a - (w * a).sum() / W
    b = b - (w * b).sum() / W
    return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum() + 1e-300))


def next_move_sign(x):
    """Sign of the next i0 mid change after each row (0 if none follows); non-causal, diagnostic."""
    mid = (x[:, 0] + x[:, 11]) / 2
    d = np.diff(mid, append=mid[-1])
    nz = np.nonzero(d)[0]
    nxt = np.searchsorted(nz, np.arange(len(mid)))
    out = np.zeros(len(mid))
    ok = nxt < len(nz)
    out[ok] = np.sign(d[nz[nxt[ok]]])
    return out


def anatomy(name, P, Y, M, cls, kind, sig, sig_names, nxt):
    """P, Y (n, T', 2) after warm-up, clipped; M (n, T') scored mask."""
    n = len(P)
    seq = np.repeat(np.arange(n), P.shape[1]).reshape(n, -1)
    out = {"model": name, "targets": []}
    for k in range(2):
        y, p = Y[..., k][M], P[..., k][M]
        w = np.abs(y)
        s, c, kd = seq[M], cls[seq][M], kind[M]
        r = {"wp": float(wp(y, p, w))}
        cell = c * 3 + kd
        con, share = contributions(y, p, w, cell, 12)
        r["cells"] = {f"class{ci}_{KINDS[ki]}": {"contribution": round(float(con[ci * 3 + ki]), 5),
                                                  "var_share": round(float(share[ci * 3 + ki]), 5)}
                      for ci in range(4) for ki in range(3)}
        cc, cs = contributions(y, p, w, c, 4)
        r["classes"] = {f"class{ci}": {"contribution": round(float(cc[ci]), 5), "var_share": round(float(cs[ci]), 5),
                                       "within_wp": round(float(wp(y[c == ci], p[c == ci], w[c == ci])), 5)}
                        for ci in range(4)}
        W_s = np.bincount(s, w, n)
        lvl_p = np.bincount(s, w * p, n) / np.maximum(W_s, 1e-12)
        lvl_y = np.bincount(s, w * y, n) / np.maximum(W_s, 1e-12)
        gm = (w * p).sum() / w.sum()
        r["level_only_wp"] = float(wp(y, lvl_p[s], w))
        r["within_only_wp"] = float(wp(y, p - lvl_p[s] + gm, w))
        r["oracle_level_wp"] = float(wp(y, p - lvl_p[s] + lvl_y[s], w))
        r["level_corr"] = weighted_corr(lvl_p, lvl_y, W_s)
        r["level_sd_ratio"] = float(np.sqrt(np.cov(lvl_p, aweights=W_s) / np.cov(lvl_y, aweights=W_s)))
        sc, _ = contributions(y, p, w, s, n)
        order = np.argsort(sc)
        r["seq_contrib_negative_total"] = round(float(sc[sc < 0].sum()), 5)
        r["seq_contrib_top10pct_share"] = round(float(np.sort(sc)[::-1][: n // 10].sum() / sc.sum()), 4)
        r["worst_sequences"] = [{"b_index": int(i), "class": int(cls[i]), "contribution": round(float(sc[i]), 5),
                                 "realized_level_q": round(float(lvl_y[i] / QS[cls[i]]), 3),
                                 "predicted_level_q": round(float(lvl_p[i] / QS[cls[i]]), 3),
                                 "within_wp": round(float(wp(y[s == i], p[s == i], w[s == i])), 4),
                                 "scored_rows": int((s == i).sum())} for i in order[:10]]
        q = QS[c]
        tail = np.abs(y) >= 2 * q - 1e-6
        r["tail_sign_error"] = {f"class{ci}": round(float((w * (np.sign(p) != np.sign(y)))[tail & (c == ci)].sum()
                                                         / w[tail & (c == ci)].sum()), 4) for ci in range(4)}
        b = (w * (y - (w * y).sum() / w.sum()) * p).sum() / (w * p * (p - (w * p).sum() / w.sum())).sum()
        res = y - b * p
        sg = sig[M]
        r["residual_vs_signals"] = {}
        for ci in list(range(4)) + ["all"]:
            sel = np.ones_like(c, bool) if ci == "all" else c == ci
            corrs = {nm: round(weighted_corr(res[sel], sg[sel, j], w[sel]), 4) for j, nm in enumerate(sig_names)}
            corrs["next_mid_move_sign (future)"] = round(weighted_corr(res[sel], nxt[M][sel], w[sel]), 4)
            corrs["prediction"] = round(weighted_corr(res[sel], p[sel], w[sel]), 4)
            r["residual_vs_signals"][f"class{ci}" if ci != "all" else "all"] = corrs
        out["targets"].append(r)
        print(json.dumps({"model": name, "target": k, "wp": round(r["wp"], 5),
                          "level_only": round(r["level_only_wp"], 4), "within_only": round(r["within_only_wp"], 4),
                          "oracle_level": round(r["oracle_level_wp"], 4),
                          "class_within": {kk: v["within_wp"] for kk, v in r["classes"].items()},
                          "tail_sign_error": r["tail_sign_error"]}), flush=True)
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--teachers", nargs="*", default=["LA16", "LA64"])
    ap.add_argument("--out", default="runs/probes/score_anatomy.json")
    ap.add_argument("--limit", type=int, default=0, help="first N B sequences only (smoke tests)")
    args = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    valid = Split("valid")
    b = np.sort(VALID_B)
    b = b[: args.limit] if args.limit else b
    q = np.load("runs/probes/valid_tick.npy")[b]
    cls = np.abs(q[:, None] - QS[None, :]).argmin(1)
    _, kind = row_features(b)
    Y = np.clip(np.asarray(valid.Y[b], np.float32)[:, WARMUP:], -2, 2)
    M = np.asarray(valid.M[b])[:, WARMUP:]
    X = np.load(ROOT / "valid" / "X.npy", mmap_mode="r")
    nxt = np.stack([next_move_sign(np.asarray(X[s], np.float64)) for s in b])[:, WARMUP:]
    sig_parts = []
    xs = torch.from_numpy(np.asarray(X[b[:32]], np.float32)).to(dev)
    axes = fit_axes(xs)
    del xs
    for i in range(0, len(b), 64):
        xb = torch.from_numpy(np.asarray(X[b[i:i + 64]], np.float32)).to(dev)
        sg, sig_names = signals(xb, axes)
        sig_parts.append(sg[:, WARMUP:].cpu().numpy().astype(np.float32))
    sig = np.concatenate(sig_parts)
    report = {"classes_q": QS.tolist(), "n_seq": len(b), "models": []}
    for name in args.runs:
        pred, _, _ = predict_split(load(name, dev), valid, b, dev)
        report["models"].append(anatomy(name, np.clip(pred[:, WARMUP:], -2, 2), Y, M, cls, kind, sig, sig_names, nxt))
    for t in args.teachers:
        P = np.clip(np.asarray(np.load(ROOT / "valid" / f"{t}.npy", mmap_mode="r")[b], np.float32)[:, WARMUP:], -2, 2)
        report["models"].append(anatomy(t, P, Y, M, cls, kind, sig, sig_names, nxt))
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
