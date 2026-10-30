"""Inventory every causal student in runs/, classify what valid data it saw, and cache its predictions.

PYTHONPATH=. python scripts/pool_predict.py --cache DIR [--dry]
Writes DIR/inventory.json (per run: valid half seen through its own args or its init chain, holdout status,
exclusion reason), DIR/targets.npz (valid scored-row labels, B flags, train-holdout labels and P3) and
DIR/preds/<run>.npz (float16 predictions on every valid scored row, and on the 400 train-holdout sequences when
the run never trained on them). Runs that saw valid B, lookahead teachers, residual and smoke runs are excluded.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from connectome.data import WARMUP, Split, holdout_split
from connectome.metric import predict_split, weighted_pearson
from connectome.train import VALID_B
from scripts.student_anatomy import load

RUNS = Path("runs")
A_TEACHERS = {"LA16VA"}


def run_name(init):
    if not init:
        return None
    parts = Path(init).parts
    return parts[parts.index("runs") + 1] if "runs" in parts else "?" + init


def classify():
    metas = {}
    for d in sorted(RUNS.iterdir()):
        m = d / "meta.json"
        if d.is_dir() and m.exists() and (d / "last.pt").exists():
            j = json.loads(m.read_text())
            if "args" in j and "config" in j:
                metas[d.name] = j
    hold_ref = holdout_split(10607, 400, seed=0)[1][:10].tolist()  # meta keeps the first ten ids
    memo = {}

    def info(name):
        if name in memo:
            return memo[name]
        memo[name] = {"valid": "unknown", "holdout_clean": False, "why": "init cycle"}
        j = metas.get(name)
        if j is None:
            memo[name] = {"valid": "unknown", "holdout_clean": False, "why": f"init {name} not in runs"}
            return memo[name]
        a = j["args"]
        why = []
        tov = a.get("train_on_valid") or ""
        seen = {"": "none", "A": "A"}.get(tov, "B")
        if tov not in ("", "A"):
            why.append(f"train_on_valid {tov}")
        if a.get("distill") in A_TEACHERS and seen == "none":
            seen = "A"
        if a.get("p_name") == "PB":
            seen = "B"
            why.append("mask model fit on B")
        hc = a.get("holdout") == 400 and j.get("holdout") == hold_ref
        parent = run_name(a.get("init"))
        if parent and parent != name:
            p = info(parent)
            order = {"none": 0, "A": 1, "B": 2, "unknown": 3}
            if order[p["valid"]] > order[seen]:
                seen = p["valid"]
                why.append(f"via {parent}")
            hc = hc and p["holdout_clean"]
        memo[name] = {"valid": seen, "holdout_clean": bool(hc), "why": "; ".join(why)}
        return memo[name]

    inv = {}
    for name, j in metas.items():
        a = j["args"]
        r = dict(info(name))
        r.update(rnn=a.get("rnn"), hidden=a.get("hidden"), layers=a.get("layers"), params=j.get("params"),
                 distill=a.get("distill"), init=run_name(a.get("init")))
        if a.get("lookahead") or a.get("center"):
            r["exclude"] = "lookahead teacher"
        elif name.startswith(("res_", "smoke_", "r12_input_pre")) or str(a.get("distill", "")).startswith("RES_"):
            r["exclude"] = "residual or smoke run"
        elif r["valid"] in ("B", "unknown"):
            r["exclude"] = "saw valid B" if r["valid"] == "B" else r["why"]
        inv[name] = r
    return inv


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--dry", action="store_true", help="write the inventory only")
    args = ap.parse_args()
    OUT = args.cache
    OUT.mkdir(parents=True, exist_ok=True)
    inv = classify()
    (OUT / "inventory.json").write_text(json.dumps(inv, indent=1))
    keep = [n for n, r in inv.items() if "exclude" not in r]
    print(f"{len(inv)} runs with last.pt; {len(keep)} eligible", flush=True)
    if args.dry:
        return
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    valid, train = Split("valid"), Split("train", "P3")
    M = np.array(valid.M)
    M[:, :WARMUP] = False
    hold = np.sort(holdout_split(train.n, 400, seed=0)[1])
    isB = np.zeros(valid.n, bool)
    isB[VALID_B] = True
    preds_dir = OUT / "preds"
    preds_dir.mkdir(exist_ok=True)
    rowB = np.repeat(isB, M.sum(1))
    np.savez(OUT / "targets.npz", yv=np.asarray(valid.Y)[M].astype(np.float32), isB=rowB,
             yh=np.asarray(train.Y[hold])[:, WARMUP:].astype(np.float32),
             p3=np.asarray(train.Pa.mm[hold], np.float32)[:, WARMUP:])
    yv = np.asarray(valid.Y)[M]
    for n in keep:
        f = preds_dir / f"{n}.npz"
        if f.exists():
            continue
        t0 = time.time()
        try:
            model = load(n, dev)
            pv, _, _ = predict_split(model, valid, np.arange(valid.n), dev, batch=64)
            out = {"pv": pv[M].astype(np.float16)}
            if inv[n]["holdout_clean"]:
                ph, _, _ = predict_split(model, train, hold, dev, batch=64)
                out["ph"] = ph[:, WARMUP:].astype(np.float16)
            if out["pv"].shape[-1] != 2:
                raise ValueError(f"output shape {out['pv'].shape}")
        except Exception as e:  # noqa: BLE001 - record and continue with the rest of the inventory
            print(json.dumps({"run": n, "error": repr(e)[:300]}), flush=True)
            continue
        np.savez(f, **out)
        pB = out["pv"][rowB].astype(np.float32)
        b = np.mean([weighted_pearson(yv[rowB][:, k], pB[:, k]) for k in range(2)])
        print(json.dumps({"run": n, "B": round(float(b), 5), "secs": round(time.time() - t0)}), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
