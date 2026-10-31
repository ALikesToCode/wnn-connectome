"""Frozen-checkpoint replay with per-sequence pooled-metric sufficient statistics."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from connectome import data
from connectome.data import Split, WARMUP, holdout_split
from audit_probes.evidence_core import moments, score_moments
from architecture.model import DeltaGRU, model_from_checkpoint, load_initializer
from architecture.provenance import verify_history


def identity(path):
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as stream:
        while block := stream.read(1024*1024):
            h.update(block)
    return {"path": str(p.resolve()), "sha256": h.hexdigest(), "bytes": p.stat().st_size}


def split_halves(n):
    perm = np.random.default_rng(123).permutation(n)
    return np.sort(perm[:n//2]), np.sort(perm[n//2:])


@torch.no_grad()
def replay(model, split, ids, device, batch=32, chunk=1000):
    """Reset at every sequence; labels, mask and P3 enter metrics only."""
    model.eval()
    ids = np.sort(np.asarray(ids, dtype=np.int64))
    if not len(ids):
        raise ValueError("nonempty evaluation cohort required")
    accum = {k: [] for k in ("all", "mask", "p3", "p3_plus_floor")}
    saturation, saturation_weight, total_weight, diagnostics = [], [], [], []
    for a in range(0, len(ids), batch):
        xb, yb, mb, *pb = split.batch(ids[a:a+batch], with_p=split.Pa is not None)
        x = torch.from_numpy(xb).to(device)
        outputs, state = [], None
        for s in range(0, x.shape[1], chunk):
            if isinstance(model, DeltaGRU):
                p, state = model(x[:, s:s+chunk], state, diagnostics=True)
                diagnostics.append(model.branch.last_diagnostics)
            else:
                p, state = model(x[:, s:s+chunk], state)
            outputs.append(p.cpu().numpy())
        preds = np.concatenate(outputs, axis=1)
        if not np.isfinite(preds).all():
            raise ValueError("nonfinite final-checkpoint prediction")
        for i in range(len(xb)):
            y, p, m = yb[i, WARMUP:], preds[i, WARMUP:], mb[i, WARMUP:]
            rw = pb[0][i, WARMUP:].astype(np.float64) if pb else np.ones(len(y))
            accum["all"].append(moments(y, p, np.ones(len(y))))
            accum["mask"].append(moments(y, p, m.astype(np.float64)))
            accum["p3"].append(moments(y, p, rw))
            accum["p3_plus_floor"].append(moments(y, p, rw+.05))
            weight = np.abs(np.clip(y, -2, 2))
            saturation.append((np.abs(p) >= 2).sum(0))
            saturation_weight.append((weight*(np.abs(p) >= 2)).sum(0))
            total_weight.append(weight.sum(0))
    out = {k: np.stack(v) for k, v in accum.items()}
    out.update(ids=ids, seq_ix=np.asarray(split.seq_ix[ids]),
               saturation=np.stack(saturation), saturation_weight=np.stack(saturation_weight),
               total_weight=np.stack(total_weight))
    diag = {"chunk_count": len(diagnostics)}
    if diagnostics:
        for k in diagnostics[0]:
            vals = np.asarray([d[k] for d in diagnostics])
            diag[k+"_mean"] = float(vals.mean())
            diag[k+"_max"] = float(vals.max())
        diag["aggregation"] = "descriptive chunk means, not row-weighted when final chunks differ"
    return out, diag


def summarize(result, sel=None):
    sel = np.ones(len(result["ids"]), dtype=bool) if sel is None else np.asarray(sel)
    if not sel.any():
        return {"status": "EMPTY"}
    out = {"sequences": int(sel.sum())}
    for name in ("all", "mask", "p3", "p3_plus_floor"):
        corr = score_moments(result[name][sel].sum(0))
        out[name] = {"t0": float(corr[0]), "t1": float(corr[1]), "mean": float(corr.mean())}
    w = result["total_weight"][sel].sum(0)
    out["saturated_metric_weight_fraction_all_rows"] = (result["saturation_weight"][sel].sum(0)/np.maximum(w, 1e-30)).tolist()
    return out


def evaluate_checkpoint(path, out, *, data_root=None, device="cuda", batch=32, chunk=1000,
                        holdout=400, chains=None, erase_cap=None):
    if data_root is not None:
        data.ROOT = Path(data_root).resolve()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    path, out = Path(path), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    history = verify_history(path, ckpt, allow_valid_a=True)
    model = (model_from_checkpoint(ckpt) if ckpt.get("architecture_format") else load_initializer(path, "base")[0]).to(device)
    if erase_cap is not None:
        if not isinstance(model, DeltaGRU) or model.branch.cfg.mode != "signed" or erase_cap != 1.:
            raise ValueError("erase cap=1 requires a signed-memory checkpoint")
        model.branch.evaluation_erase_cap = erase_cap
    train, valid = Split("train", p_name="P3"), Split("valid", p_name="P3")
    for split in (train, valid):
        if (split.X.ndim != 3 or split.X.shape[2] != 112 or split.Y.shape != (*split.X.shape[:2], 2)
                or split.M.shape != split.X.shape[:2] or split.seq_ix.shape != (split.n,)):
            raise ValueError("evaluation source shape/mapping mismatch")
        if split.Pa is None or split.Pa.shape != split.M.shape:
            raise ValueError("aligned P3 required; refusing to label an all-row fallback as P3")
    _, ho = holdout_split(train.n, holdout, seed=0)
    a, b = split_halves(valid.n)
    vr, vd = replay(model, valid, np.arange(valid.n), device, batch, chunk)
    hr, hd = replay(model, train, ho, device, batch, chunk)
    report = {"checkpoint": identity(path), "status": "CONDITIONAL RESEARCH COMPARISON; ancestors and B reuse remain",
              "frozen_checkpoint_replay": True, "cohorts": {}, "diagnostics": {"valid": vd, "train_holdout": hd},
              "warmup": WARMUP, "p3_metric_floor": .05,
              "initializer_history": history,
              "evaluation_erase_cap": erase_cap,
              "precision": {"FP32": True, "matmul_allow_tf32": False, "cudnn_allow_tf32": False},
              "unlinked_definition": "B sequences without a known chain shared with A; not universal ancestry independence",
              "train_holdout_independence": "NOT CERTIFIED: original fitting flags recorded, but upstream teacher exposure, historical reuse, and initializer chain exposure remain",
              "training_metadata": ckpt.get("metadata", {})}
    report["branch_config"] = ckpt.get("branch_config")
    for name, ids in {"valid_all": np.arange(valid.n), "A": a, "B": b}.items():
        report["cohorts"][name] = summarize(vr, np.isin(vr["ids"], ids))
    report["cohorts"]["train_holdout"] = summarize(hr)
    if chains is not None:
        full = np.load(chains, allow_pickle=False)
        if full.shape != (train.n+valid.n,) or full.dtype.kind not in "iu" or (full < 0).any():
            raise ValueError("chain map must cover train then validation rows of sequences")
        vc, hc = full[train.n:], full[ho]
        vr["chains"], hr["chains"] = vc, hc
        linked = np.isin(vc[b], vc[a])
        for name, ids in {"B_linked": b[linked], "B_unlinked": b[~linked]}.items():
            report["cohorts"][name] = summarize(vr, np.isin(vr["ids"], ids))
        report["chain_map"] = identity(chains)
    else:
        report["chain_map"] = {"status": "MISSING; no unlinked guard or chain interval available"}
    np.savez_compressed(out / "valid_moments.npz", **vr)
    np.savez_compressed(out / "train_holdout_moments.npz", **hr)
    (out / "report.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--chunk", type=int, default=1000)
    p.add_argument("--holdout", type=int, default=400)
    p.add_argument("--chains", type=Path)
    p.add_argument("--erase-cap", type=float, choices=(1.,))
    a = p.parse_args()
    r = evaluate_checkpoint(a.ckpt, a.out, data_root=a.data_root, device=a.device, batch=a.batch,
                            chunk=a.chunk, holdout=a.holdout, chains=a.chains, erase_cap=a.erase_cap)
    print(json.dumps(r["cohorts"], indent=2))


if __name__ == "__main__":
    main()
