"""Frozen-checkpoint gradient allocation and mask audit; never updates model weights.

Example: python -m scripts.gradient_audit --run gru128_ens6_e6 --cohort valid-B \
    --sequences 256 --batch 128 --windows 0 9000 19000 --out runs/probes/gradient_B.json

A replay uses the saved recipe's teacher/label blend and P3 floor. It is an instantaneous
objective diagnostic, NOT a reconstruction of historical training: optimizer states were
not saved, and prefixes are replayed with fixed checkpoint weights. Class labels and true
masks are diagnostic-only; no future-derived information reaches model inputs.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from connectome.data import ROOT, WARMUP, holdout_split
from connectome.mixup import LATTICE_Q
from connectome.model import ModelConfig, SeqModel
from connectome.train import RUNS, VALID_B, detach, weighted_corr_loss, weighted_mse


def activity(x, previous):
    """0: i0-price/trade quiet; 1: i0 trade change only; 2: any i0 price change.

    This is a mixture-coordinate event definition, not a physical mid-price. i1 and
    i0 volumes may still change on rows labelled quiet.
    """
    prev = torch.cat([previous[:, None], x[:, :-1]], 1)
    price = (x[..., :22] != prev[..., :22]).any(-1)
    trade = (x[..., 44:52] != prev[..., 44:52]).any(-1)
    return torch.where(price, 2, torch.where(trade, 1, 0))


def gradient_vectors(model, losses):
    """Independent VJPs from one graph, with no parameter .grad accumulation."""
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    blocks, pos = {}, 0
    for name, prm in params:
        parts = name.split(".")
        block = ".".join(parts[:2]) if parts[0] == "rnns" else parts[0]
        start = blocks.get(block, (pos, pos))[0]
        blocks[block] = (start, pos + prm.numel())
        pos += prm.numel()
    vectors = {}
    for i, (name, loss) in enumerate(losses.items()):
        grads = torch.autograd.grad(loss, [p for _, p in params],
                                    retain_graph=i + 1 < len(losses), allow_unused=True)
        vectors[name] = torch.cat([(torch.zeros_like(p) if g is None else g).detach().flatten()
                                   for (_, p), g in zip(params, grads)]).double()
    return vectors, blocks


def vector_summary(vector, blocks, clip=1.0):
    norm = float(vector.norm())
    out = {"all": {"norm": norm, "clip_factor": min(1.0, clip / (norm + 1e-6))}}
    out.update({name: {"norm": float(vector[a:b].norm())} for name, (a, b) in blocks.items()})
    return out


def cosine(a, b):
    denom = float(a.norm() * b.norm())
    return None if denom == 0 else float((torch.dot(a, b) / denom).clamp(-1, 1))


def reconstruction(parts, whole):
    return float((sum(parts) - whole).norm() / whole.norm().clamp_min(1e-30))


def audit(model, x, y, teacher, p3, classes, state=None, mask=None, alpha=1.0, floor=0.05, lo=0):
    """One full-batch chunk, retaining the SAME denominators in every partition."""
    if not 0 <= alpha <= 1 or floor < 0 or not 0 <= lo < x.shape[1]:
        raise ValueError("invalid alpha, floor or loss offset")
    if classes.shape != (len(x),) or not ((classes >= 0) & (classes <= 3)).all():
        raise ValueError("classes must contain one index 0..3 per sequence")
    if y.shape != teacher.shape or y.shape != (*x.shape[:2], 2) or p3.shape != x.shape[:2]:
        raise ValueError("incompatible input, label, teacher or probability shape")
    if mask is not None and mask.shape != p3.shape:
        raise ValueError("mask must match probabilities")
    previous = x[:, 0] if state is None else state[0][0]
    kind = activity(x, previous)[:, lo:]
    pred, next_state = model(x, state)
    p, yy = pred[:, lo:], y[:, lo:].clamp(-2, 2)
    target = alpha * teacher[:, lo:].clamp(-2, 2) + (1 - alpha) * yy
    pr = p3[:, lo:]
    rw = (pr + floor)[..., None]
    w = yy.abs() * rw
    denominator = w.sum((0, 1))
    losses = {"production": weighted_mse(p, yy, rw, target),
              "label_proxy": weighted_mse(p, yy, rw)}
    for k in range(4):
        losses[f"class{k}"] = weighted_mse(p, yy, rw * (classes == k)[:, None, None],
                                           target, normalizer=denominator)
    # Raw labels determine lattice tail membership, before metric clipping.
    q = torch.as_tensor(LATTICE_Q, device=y.device, dtype=y.dtype)[classes]
    tail = ((classes == 3)[:, None, None] & (kind == 0)[..., None]
            & (y[:, lo:].abs() / q[:, None, None] >= 2 - 1e-5))
    for name, selection in (("hard_tail_quiet", tail), ("other", ~tail)):
        losses[name] = weighted_mse(p, yy, rw * selection, target, normalizer=denominator)
    if mask is not None:
        m = mask[:, lo:, None].to(y.dtype)
        losses.update({"teacher_mask_floor": weighted_mse(p, yy, m + floor, target),
                       "label_mask_floor": weighted_mse(p, yy, m + floor),
                       "label_mask": weighted_mse(p, yy, m),
                       "corr_mask": weighted_corr_loss(p, yy, m)})
    values = {name: float(loss.detach()) for name, loss in losses.items()}
    vectors, blocks = gradient_vectors(model, losses)
    pairs = [("production", "label_proxy"), ("class3", "classes012"),
             ("hard_tail_quiet", "other")]
    vectors["classes012"] = sum(vectors[f"class{k}"] for k in range(3))
    if mask is not None:
        pairs += [("production", "teacher_mask_floor"), ("label_proxy", "label_mask_floor"),
                  ("label_proxy", "label_mask"), ("production", "label_mask"),
                  ("production", "corr_mask"), ("label_mask", "corr_mask")]
    alignments = {}
    for a, b in pairs:
        alignments[f"{a}__vs__{b}"] = {"all": cosine(vectors[a], vectors[b]),
            **{name: cosine(vectors[a][i:j], vectors[b][i:j]) for name, (i, j) in blocks.items()}}
    total = denominator.clamp_min(1e-30)
    class_mass = [(w * (classes == k)[:, None, None]).sum((0, 1)) for k in range(4)]
    report = {
        "rows": int(p.shape[0] * p.shape[1]),
        "scored_rows": None if mask is None else int(mask[:, lo:].sum()),
        "class_rows": [int((classes == k).sum()) * p.shape[1] for k in range(4)],
        "production_loss": values["production"], "losses": values,
        "weight_sums": denominator.detach().cpu().tolist(),
        "class_weight_share": torch.stack([v / total for v in class_mass]).detach().cpu().tolist(),
        "tail_quiet_weight_share": ((w * tail).sum((0, 1)) / total).detach().cpu().tolist(),
        "class_reconstruction_relative_error": reconstruction([vectors[f"class{k}"] for k in range(4)],
                                                               vectors["production"]),
        "tail_reconstruction_relative_error": reconstruction([vectors["hard_tail_quiet"], vectors["other"]],
                                                              vectors["production"]),
        "gradients": {name: vector_summary(v, blocks) for name, v in vectors.items()},
        "alignments": alignments,
        "output_clip_fraction": float((p.detach().abs() > 2).double().mean()),
    }
    if mask is not None:
        cal = []
        for k in range(4):
            wc = yy.abs() * (classes == k)[:, None, None]
            mass = wc.sum((0, 1)).clamp_min(1e-30)
            cal.append({"class": k, "magnitude_mass": wc.sum((0, 1)).cpu().tolist(),
                        "predicted_rate": (wc * pr[..., None]).sum((0, 1)).div(mass).cpu().tolist(),
                        "actual_rate": (wc * m).sum((0, 1)).div(mass).cpu().tolist(),
                        "brier": (wc * (pr[..., None] - m).square()).sum((0, 1)).div(mass).cpu().tolist()})
        report["mask_calibration"] = cal
    return report, detach(next_state, clone=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="gru128_ens6_e6")
    ap.add_argument("--cohort", choices=["valid-B", "train-holdout", "train-fit"], default="valid-B")
    ap.add_argument("--sequences", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--windows", type=int, nargs="+", default=[0, 9000, 19000])
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("output exists; choose a new report path")
    meta = json.loads((RUNS / args.run / "meta.json").read_text())
    recipe = meta["args"]
    if recipe["loss"] != "mse" or recipe["distill_weight"] != "label" or recipe["row_weight"] != 1:
        ap.error("audit supports label-weighted MSE with row-weight exponent 1")
    if not recipe["distill"] or recipe.get("distill_online") or recipe.get("distill_schedule"):
        ap.error("audit requires one cached scalar teacher")
    ck_path = RUNS / args.run / "last.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    cfg = ModelConfig.from_json(ck["config"])
    if cfg.extra or cfg.rnn != "gru":
        ap.error("first audit is restricted to plain GRU models without stochastic or auxiliary branches")
    split = "valid" if args.cohort == "valid-B" else "train"
    names = {k: ROOT / split / f"{v}.npy" for k, v in
             {"X": "X", "Y": "Y", "P": recipe["p_name"], "T": recipe["distill"], "M": "M"}.items()}
    arrays = {k: np.load(v, mmap_mode="r") for k, v in names.items()}
    n, length = arrays["X"].shape[:2]
    if args.cohort == "valid-B":
        pool = VALID_B
    else:
        fit, hold = holdout_split(n, recipe["holdout"], seed=0)
        pool = fit if args.cohort == "train-fit" else hold
    chunk = recipe["chunk"]
    windows = sorted(set(args.windows))
    if (args.batch < 1 or args.sequences < args.batch or args.sequences > len(pool)
            or args.sequences % args.batch or not windows
            or any(s < 0 or s % chunk or s + chunk > length for s in windows)):
        ap.error("use full batches and valid recipe-aligned chunk starts")
    tick_path = RUNS / "probes" / f"{split}_tick.npy"
    ticks = np.load(tick_path)
    if ticks.shape != (n,) or not np.isfinite(ticks).all():
        ap.error("invalid recorded tick metadata")
    cls = np.abs(ticks[:, None] - LATTICE_Q).argmin(1)
    if np.max(np.abs(ticks - LATTICE_Q[cls])) > 1e-5:
        ap.error("recorded lattice classes do not match known steps")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    model = SeqModel(cfg).to(device).train()  # cuDNN needs training-mode reserve space for backward
    model.load_state_dict(ck["state_dict"])
    sample = np.random.default_rng(args.seed).choice(pool, args.sequences, replace=False)
    report = {"run": args.run, "checkpoint_sha256": hashlib.sha256(ck_path.read_bytes()).hexdigest(),
              "cohort": args.cohort, "seed": args.seed, "batch": args.batch, "windows": windows,
              "recipe": recipe, "tick_metadata_sha256": hashlib.sha256(tick_path.read_bytes()).hexdigest(),
              "limitations": ["frozen-checkpoint objective replay, not historical optimizer replay",
                              "no Adam state saved; norms and angles are not actual Adam update allocations",
                              "valid B is a repeatedly used research set, not an independent new period",
                              "ground-truth lattice labels only stratify diagnostics",
                              "P3 and true mask comparisons use identical rows but are noisy finite samples"],
              "batches": []}
    t0 = time.monotonic()
    for bi in range(0, len(sample), args.batch):
        ids = np.sort(sample[bi:bi + args.batch])
        classes = torch.as_tensor(cls[ids], device=device)
        state = None
        for s in range(0, windows[-1] + chunk, chunk):
            x = torch.from_numpy(np.array(arrays["X"][ids, s:s + chunk], copy=True)).to(device)
            if s not in windows:
                with torch.no_grad():
                    _, state = model(x, state)
                state = detach(state, clone=True)
                continue
            tensors = {k: torch.from_numpy(np.array(arrays[k][ids, s:s + chunk], copy=True)).to(device)
                       for k in ("Y", "T", "P", "M")}
            row, state = audit(model, x, tensors["Y"], tensors["T"].float(), tensors["P"].float(), classes,
                               state=state, mask=tensors["M"] if split == "valid" else None,
                               alpha=recipe["distill_alpha"], floor=recipe["row_floor"], lo=max(0, WARMUP - s))
            row.update(sequence_ids=ids.tolist(), chunk_start=s, batch_index=bi // args.batch)
            report["batches"].append(row)
            print(json.dumps({"batch": bi // args.batch, "start": s,
                              "reconstruction": row["class_reconstruction_relative_error"],
                              "alignments": {k: v["all"] for k, v in row["alignments"].items()}}), flush=True)
    report["elapsed_seconds"] = time.monotonic() - t0
    if device.type == "cuda":
        report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=1, allow_nan=False)
    print(f"Saved {args.out}; {report['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
