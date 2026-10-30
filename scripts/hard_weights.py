"""Out-of-fold hardness weights for hard-example training (RESEARCH_20261030_HARD_EXAMPLES.md).

Each non-holdout train sequence is predicted by the fold student that never trained on it; rows after warm-up are
cut into 500-row blocks whose hardness is the |y| x P3-weighted mean squared error over both targets, divided by
the mean block hardness of the sequence's tick class.
PYTHONPATH=. python scripts/hard_weights.py
Writes data/train/P3HARD.npy (only the hardest 25% of blocks per class, weight x4, all other rows zero) and
data/train/P3HW.npy (weights x clip(hardness, 0.25, 4), renormalized), float16 like P3, so that the trainer's row
weight (P + row_floor) carries the factor; holdout sequences and warm-up rows keep P3. data/valid/{name}.npy
link to valid P3 (these runs score valid with the true mask). Report: runs/probes/hard_weights.json.
"""
import json
from pathlib import Path

import numpy as np
import torch

from connectome.data import ROOT, WARMUP, Split, T, holdout_split, train_folds
from connectome.metric import predict_split
from scripts.student_anatomy import load

BLOCK = 500
FLOOR = 0.05                    # the trainer's default --row-floor
QS = np.array([0.125433, 0.241330, 0.468536, 0.656868])
EDGES = list(range(WARMUP, T, BLOCK)) + [T]


@torch.no_grad()
def main():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    train = Split("train", "P3")
    cls = np.abs(np.load("runs/probes/train_tick.npy")[:, None] - QS[None, :]).argmin(1)
    hold = holdout_split(train.n, 400, seed=0)[1]
    nb = len(EDGES) - 1
    raw = np.full((train.n, nb), np.nan)
    for k, idx in enumerate(train_folds(train.n, 4, 400)):
        model = load(f"gru128_la16oof_f4_{k}", dev)
        for s in range(0, len(idx), 256):
            part = np.sort(idx[s:s + 256])
            pred, y, _ = predict_split(model, train, part, dev)
            p3 = np.asarray(train.Pa.mm[part], np.float32)
            y = np.clip(y, -2, 2)
            w = np.abs(y) * p3[..., None]
            e = (w * (y - np.clip(pred, -2, 2)) ** 2).sum(-1)
            ws = w.sum(-1)
            for b in range(nb):
                sl = slice(EDGES[b], EDGES[b + 1])
                den = ws[:, sl].sum(1)
                raw[part, b] = np.where(den > 0, e[:, sl].sum(1) / np.maximum(den, 1e-12), np.nan)
        print(f"fold {k} done", flush=True)
    rel = np.ones_like(raw)
    report = {"block_rows": BLOCK, "blocks_per_sequence": nb, "classes": {}}
    hard = np.zeros(raw.shape, bool)
    for c in range(4):
        rows = (cls == c) & ~np.isin(np.arange(train.n), hold)
        v = raw[rows]
        ok = ~np.isnan(v)
        mean = v[ok].mean()
        r = np.where(ok, v / mean, 1.0)
        rel[rows] = r
        thr = np.quantile(r[ok], 0.75)
        hard[rows] = ok & (r >= thr)
        report["classes"][f"class{c}"] = {"sequences": int(rows.sum()), "mean_block_mse": round(float(mean), 5),
                                          "rel_quantiles_10_50_90_99": np.quantile(r[ok], [0.1, 0.5, 0.9, 0.99]).round(3).tolist(),
                                          "hard_threshold_rel": round(float(thr), 3)}
    rel[hold] = 1.0
    hard[hold] = False
    soft = np.clip(rel, 0.25, 4.0)
    for name, factor in (("P3HW", soft), ("P3HARD", 4.0 * hard)):
        out = np.lib.format.open_memmap(ROOT / "train" / f"{name}.npy", mode="w+", dtype=np.float16,
                                        shape=(train.n, T))
        tot_old = tot_new = 0.0
        for s in range(0, train.n, 512):
            sl = slice(s, min(s + 512, train.n))
            p3 = np.asarray(train.Pa.mm[sl], np.float32)
            f = np.ones_like(p3)
            for b in range(nb):
                f[:, EDGES[b]:EDGES[b + 1]] = factor[sl, b, None]
            f[np.isin(np.arange(sl.start, sl.stop), hold)] = 1.0
            tot_old += float((p3 + FLOOR)[:, WARMUP:].sum())
            tot_new += float(((p3 + FLOOR) * f)[:, WARMUP:].sum())
            out[sl] = ((p3 + FLOOR) * f - FLOOR).astype(np.float16)
        norm = tot_new / tot_old
        if name == "P3HW":
            # renormalize to the original total weight (applied in place, holdout rows untouched)
            for s in range(0, train.n, 512):
                sl = slice(s, min(s + 512, train.n))
                keep = np.isin(np.arange(sl.start, sl.stop), hold)
                v = out[sl].astype(np.float32)
                v[~keep] = (v[~keep] + FLOOR) / norm - FLOOR
                out[sl] = v.astype(np.float16)
        out.flush()
        del out
        link = ROOT / "valid" / f"{name}.npy"
        if not link.exists():
            link.symlink_to(ROOT / "valid" / "P3.npy")
        report[name] = {"total_weight_ratio_before_norm": round(norm, 4),
                        "share_of_blocks_upweighted": round(float((factor[~np.isin(np.arange(train.n), hold)] > 1).mean()), 4)}
    report["hard_share_by_class"] = {f"class{c}": round(float(hard[cls == c].mean()), 4) for c in range(4)}
    Path("runs/probes/hard_weights.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
