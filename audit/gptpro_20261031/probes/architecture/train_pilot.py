"""Matched, full-sequence warm-start pilot using connectome's loaders and loss.

Only final weights are evaluated. A max-updates run is a cost/learning smoke test,
never a completed candidate. All controls reset optimizer and use the same schedule.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from connectome import data
from connectome.data import Prefetcher, Split, WARMUP, holdout_split
from connectome.moments import distillation_targets, validate_teacher_shape
from connectome.train import weighted_mse
from architecture.evaluation import evaluate_checkpoint, identity, split_halves
from architecture.model import BranchConfig, DeltaGRU, checkpoint_payload, detach_tree, load_initializer
from architecture.provenance import verify_history


def batch_iterator(split, batches, device, with_p, with_t):
    if device.type == "cuda":
        yield from Prefetcher(split, batches, depth=1, with_p=with_p, with_t=with_t, reuse=True)
    else:
        for idx in batches:
            yield tuple(torch.from_numpy(a) for a in split.batch(idx, with_p=with_p, with_t=with_t))


def file_header(path):
    path = Path(path)
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    st = path.stat()
    return {"path": str(path.resolve()), "shape": list(arr.shape), "dtype": str(arr.dtype),
            "bytes": st.st_size, "mtime_ns": st.st_mtime_ns,
            "identity_scope": "header/stat only; not a full cache alignment or content receipt"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=("base", "unsigned", "signed"), required=True)
    p.add_argument("--objective", choices=("direct", "mixed", "teacher"), required=True)
    p.add_argument("--training-split", choices=("train", "valid-a", "valid-all"), default="train")
    p.add_argument("--teacher", default="ENS6")
    p.add_argument("--data-root", type=Path)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--chunk", type=int, default=1000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup-frac", type=float, default=.03)
    p.add_argument("--row-floor", type=float, default=.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--holdout", type=int, default=400)
    p.add_argument("--max-train", type=int, default=0)
    p.add_argument("--max-updates", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cuda-memory-fraction", type=float, default=.58)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--eval-batch", type=int, default=32)
    p.add_argument("--chains", type=Path)
    p.add_argument("--no-final-eval", action="store_true")
    a = p.parse_args(argv)
    if min(a.epochs, a.batch, a.chunk, a.eval_batch, a.threads) < 1 or a.holdout < 1:
        p.error("positive dimensions, epochs and holdout required")
    if (not all(math.isfinite(v) for v in (a.lr, a.wd, a.warmup_frac, a.row_floor, a.cuda_memory_fraction))
            or a.lr <= 0 or a.wd < 0 or not 0 <= a.warmup_frac <= 1 or a.row_floor < 0
            or not 0 < a.cuda_memory_fraction <= 1 or a.max_updates < 0 or a.max_train < 0):
        p.error("invalid schedule/weight/memory settings")
    if a.training_split == "valid-all" and not a.no_final_eval:
        p.error("all-validation final training requires --no-final-eval; B is no longer held out")
    if a.chains is None and a.max_updates == 0:
        p.error("complete pilot requires --chains; a missing map is allowed only for a max-updates cost smoke")
    return a


def run(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.data_root:
        data.ROOT = a.data_root.resolve()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.cuda_memory_fraction, device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    model, ancestor = load_initializer(a.init, a.arm)
    history = verify_history(a.init, ancestor)
    model.to(device).train()
    alpha = {"direct": 0., "mixed": .5, "teacher": 1.}[a.objective]
    teacher = a.teacher if alpha else None
    name = "train" if a.training_split == "train" else "valid"
    split = Split(name, p_name="P3", t_name=teacher)
    if split.X.shape != (split.n, split.X.shape[1], 112) or split.Y.shape != (*split.X.shape[:2], 2) or split.M.shape != split.X.shape[:2]:
        raise ValueError("source shapes are not aligned (N,T,112)/(N,T,2)/(N,T)")
    if split.X.shape[1] <= WARMUP or len(split.seq_ix) != split.n:
        raise ValueError("invalid sequence length or sequence-id mapping")
    if len(np.unique(split.seq_ix)) != split.n:
        raise ValueError("duplicate source sequence identifiers")
    if teacher:
        validate_teacher_shape(split.Ta.shape, split.Y.shape)
    use_p = a.training_split == "train"
    if use_p and (split.Pa is None or split.Pa.shape != split.M.shape):
        raise ValueError("aligned P3 cache required on train")
    if name == "train":
        if a.holdout >= split.n:
            raise ValueError("holdout leaves no fitting sequences")
        fit, hold = holdout_split(split.n, a.holdout, seed=0)
        if a.chains is not None:
            full = np.load(a.chains, allow_pickle=False)
            vn = np.load(data.ROOT/"valid"/"X.npy", mmap_mode="r").shape[0]
            if full.shape != (split.n+vn,) or full.dtype.kind not in "iu" or (full < 0).any():
                raise ValueError("nonnegative train-then-validation chain map required")
            fit = fit[~np.isin(full[fit], full[hold])]
    else:
        fit = split_halves(split.n)[0] if a.training_split == "valid-a" else np.arange(split.n)
    if a.max_train:
        fit = np.sort(np.random.default_rng(314159).choice(fit, min(a.max_train, len(fit)), replace=False))
    if len(fit) < a.batch:
        raise ValueError("pilot has fewer sequences than one complete batch")
    length = split.X.shape[1]
    supervised_chunks = sum(s + min(a.chunk, length-s) > WARMUP for s in range(0, length, a.chunk))
    total = a.epochs * (len(fit)//a.batch) * supervised_chunks
    warm = max(1, int(total*a.warmup_frac))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(.9, .99), weight_decay=a.wd)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s+1)/warm)*.5*(1+math.cos(math.pi*min(1., s/total))))
    source_files = sorted(Path(data.__file__).parent.glob("*.py")) + sorted(Path(__file__).parent.glob("*.py"))
    meta = {"arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
            "initializer": identity(a.init), "initializer_config": ancestor["config"],
            "initializer_metadata": ancestor.get("metadata", ancestor.get("meta", {})),
            "initializer_history": history,
            "source_files": [identity(f) for f in source_files],
            "data": {f: file_header(split.dir/f) for f in ["X.npy", "Y.npy", "M.npy", "seq_ix.npy"]
                     + (["P3.npy"] if use_p else []) + ([teacher+".npy"] if teacher else [])},
            "cohort": fit.tolist(), "cohort_seq_ix": split.seq_ix[fit].tolist(),
            "chain_purge": "known holdout chains removed from train continuation only; inherited fitting is unchanged" if a.chains else "NOT APPLIED",
            "chain_map": identity(a.chains) if a.chains else None,
            "schedule_steps": total, "alpha": alpha, "optimizer_reset": True,
            "feature_statistics": "unchanged pretrained buffers; never refitted on validation",
            "state_contract": "reset each sequence; update all rows; detach after supervised chunk; no internal resets",
            "evaluation_status": "research comparison; inherited validation/holdout lineage is not erased",
            "parameters": sum(p.numel() for p in model.parameters()), "complete": False}
    meta["precision"] = {"parameters": "FP32", "state": "FP32", "autocast": False,
                         "matmul_allow_tf32": False, "cudnn_allow_tf32": False}
    a.out.mkdir(parents=True)
    # JSON normalization makes ancestry safe for weights_only checkpoint loading.
    meta = json.loads(json.dumps(meta, default=str))
    (a.out / "preregistration.json").write_text(json.dumps(meta, indent=2)+"\n")
    rng = np.random.default_rng(a.seed)
    steps, processed_rows, chunk_times, order_hash, epoch_logs = 0, 0, [], hashlib.sha256(), []
    started = time.perf_counter()
    stop = False
    for epoch in range(a.epochs):
        order = rng.permutation(fit)
        batches = [np.sort(order[b:b+a.batch]) for b in range(0, len(order)-a.batch+1, a.batch)]
        if a.max_updates:
            needed = max(1, math.ceil((a.max_updates-steps)/supervised_chunks))
            batches = batches[:needed]
        losses = []
        iterator = iter(batch_iterator(split, batches, device, use_p, bool(teacher)))
        for indices, item in zip(batches, iterator):
            order_hash.update(indices.astype("<i8").tobytes())
            x, y, mask, *extra = [v.to(device, non_blocking=device.type == "cuda") for v in item]
            row = extra.pop(0).float() if use_p else mask.float()
            if not torch.isfinite(row).all() or (row < 0).any() or (row > 1).any():
                raise ValueError("invalid P3/mask weights")
            row = row + a.row_floor
            target, _ = distillation_targets(extra[0], y, alpha) if teacher else (None, None)
            state = None
            for s in range(0, length, a.chunk):
                lo = max(0, WARMUP-s)
                xc, yc = x[:, s:s+a.chunk], y[:, s:s+a.chunk]
                if not torch.isfinite(xc).all() or not torch.isfinite(yc).all():
                    raise ValueError("nonfinite source features or labels")
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                tick = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                pred, state = model(xc, state)
                if lo >= xc.shape[1]:
                    state = detach_tree(state)
                    continue
                tgt = None if target is None else target[:, s+lo:s+xc.shape[1]]
                loss = weighted_mse(pred[:, lo:], yc[:, lo:], row[:, s+lo:s+xc.shape[1], None], tgt)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite training loss")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                scheduler.step()
                state = detach_tree(state)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                chunk_times.append(time.perf_counter()-tick)
                losses.append(float(loss.detach()))
                processed_rows += len(x)*xc.shape[1]
                steps += 1
                if a.max_updates and steps >= a.max_updates:
                    stop = True
                    break
            if stop:
                # At most one prefetched batch remains after jobs were truncated.
                for _ in iterator:
                    pass
                break
        rec = {"epoch": epoch, "steps": steps, "mean_loss": float(np.mean(losses)), "seconds": time.perf_counter()-started}
        epoch_logs.append(rec)
        print(json.dumps(rec), flush=True)
        if stop:
            break
    elapsed = time.perf_counter()-started
    completed = steps == total and a.max_updates == 0
    base = model.base if isinstance(model, DeltaGRU) else model
    eligible = (completed and a.max_train == 0 and length == 20000 and base.cfg.hidden == 128
                and base.cfg.d_in == 128 and base.cfg.layers == 2 and a.chains is not None
                and ((a.training_split == "train" and a.epochs == 6 and a.batch == 128)
                     or (a.training_split == "valid-a" and a.epochs == 4 and a.batch == 64))
                and a.chunk == 1000 and a.lr == .0003)
    if ancestor.get("architecture_format") and ancestor.get("metadata", {}).get("candidate_eligible") is not True:
        eligible = False
    if isinstance(model, DeltaGRU):
        expected = BranchConfig(mode=a.arm)
        cfg = model.branch.cfg
        if (cfg.heads != expected.heads or cfg.width != expected.width or cfg.chunk != expected.chunk
                or cfg.norm_eps != expected.norm_eps or cfg.erase_max != expected.erase_max
                or cfg.min_decay != expected.min_decay or tuple(cfg.timescales) != expected.timescales):
            eligible = False
    meta.update(complete=completed, candidate_eligible=eligible,
                eligibility_scope="necessary protocol dimensions only; data lineage and score/latency gates remain",
                optimizer_steps=steps, order_sha256=order_hash.hexdigest(),
                epoch_logs=epoch_logs, elapsed_seconds=elapsed, rows_processed=processed_rows,
                seconds_per_update_median_after_first5=float(np.median(chunk_times[5:] or chunk_times)),
                projected_training_hours=float(np.mean(chunk_times[5:] or chunk_times)*total/3600),
                projection_scope="compute only; excludes data/evaluation and extrapolation uncertainty",
                peak_allocated_gb=torch.cuda.max_memory_allocated(device)/1e9 if device.type == "cuda" else None,
                peak_reserved_gb=torch.cuda.max_memory_reserved(device)/1e9 if device.type == "cuda" else None)
    torch.save(checkpoint_payload(model, meta), a.out / "last.pt")
    (a.out / "training_summary.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(json.dumps({k: meta[k] for k in ("complete", "optimizer_steps", "order_sha256", "elapsed_seconds", "projected_training_hours", "peak_allocated_gb", "peak_reserved_gb")}), flush=True)
    if meta["complete"] and not a.no_final_eval:
        del model, opt, scheduler, state, pred, loss
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        evaluate_checkpoint(a.out/"last.pt", a.out/"evaluation", data_root=a.data_root, device=a.device,
                            batch=a.eval_batch, chunk=a.chunk, holdout=a.holdout, chains=a.chains)
    return meta


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
