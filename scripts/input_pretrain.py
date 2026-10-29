"""Pretrain a causal GRU on future-window input changes, retaining its target head."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from connectome.data import ROOT, WARMUP, Prefetcher
from connectome.input_prediction import (
    HORIZONS,
    InnovationStats,
    InputPredictionHead,
    eligible_bounds,
    innovation_targets,
    normalized_mse,
    normalized_mse_metrics,
)
from connectome.input_prediction_data import InputOnlySplit
from connectome.model import ModelConfig, SeqModel
from connectome.research_cohort import load_cohort_plan
from connectome.train import RUNS, detach, fit_feature_stats, git_sha


def batch_order(ids, batch_size, rng):
    """Match the target trainer's dropped remainder and batch permutation."""
    permutation = rng.permutation(ids)
    batches = [np.sort(permutation[s:s + batch_size])
               for s in range(0, len(ids) - batch_size + 1, batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


def loss_bounds(start, length, chunk, horizons=HORIZONS):
    first, stop = eligible_bounds(length, horizons, WARMUP)
    return max(start, first), min(start + chunk, stop)


@torch.no_grad()
def fit_statistics(model, split, ids, device, chunk):
    selected = np.asarray(ids[:48])
    fit_feature_stats(model, split, selected, device)
    accumulator = InnovationStats(112, HORIZONS)
    batches = [selected[s:s + 8] for s in range(0, len(selected), 8)]
    for (x,) in Prefetcher(split, batches, depth=1, reuse=True):
        x = x.to(device, non_blocking=True)
        for start in range(0, x.shape[1], chunk):
            lo, hi = loss_bounds(start, x.shape[1], chunk)
            if lo < hi:
                accumulator.update(innovation_targets(x, lo, hi))
    return accumulator.finalize(model.feat_std[:112].detach().cpu())


def train_epoch(model, head, split, batches, scale, optimizer, scheduler, device, chunk):
    model.train()
    head.train()
    total, count, steps = 0.0, 0, 0
    started = time.monotonic()
    for number, (x,) in enumerate(Prefetcher(split, batches, depth=1, reuse=True)):
        x = x.to(device, non_blocking=True)
        state = None
        for start in range(0, x.shape[1], chunk):
            _, state = model(x[:, start:start + chunk], state)
            lo, hi = loss_bounds(start, x.shape[1], chunk)
            if lo < hi:
                targets = innovation_targets(x, lo, hi)
                prediction = head.predict(lo - start, hi - start)
                loss = normalized_mse(prediction, targets, scale)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite input-prediction loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                parameters = [p for group in optimizer.param_groups for p in group["params"]]
                torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                rows = len(x) * (hi - lo)
                total += loss.item() * rows
                count += rows
                steps += 1
            state = detach(state)
            head.clear()
        if number % 20 == 0:
            print(json.dumps({"batch": number, "batches": len(batches),
                              "train_loss": total / count, "seconds": time.monotonic() - started}), flush=True)
    torch.cuda.synchronize(device)
    return {"train_loss": total / count, "rows": count, "steps": steps,
            "seconds": time.monotonic() - started}


@torch.no_grad()
def evaluate_inputs(model, head, split, ids, stats, device, chunk, batch_size=16):
    model.eval()
    head.eval()
    count, sums = 0, {name: torch.zeros(len(HORIZONS) * 112, dtype=torch.float64)
                      for name in ("prediction", "zero", "fit_mean")}
    scale = stats["scale"].to(device)
    mean = stats["mean"].to(device)
    batches = [ids[s:s + batch_size] for s in range(0, len(ids), batch_size)]
    for (x,) in Prefetcher(split, batches, depth=1, reuse=True):
        x, state = x.to(device, non_blocking=True), None
        for start in range(0, x.shape[1], chunk):
            _, state = model(x[:, start:start + chunk], state)
            lo, hi = loss_bounds(start, x.shape[1], chunk)
            if lo < hi:
                metrics = normalized_mse_metrics(head.predict(lo - start, hi - start),
                                                innovation_targets(x, lo, hi), scale, mean)
                count += metrics["count"]
                for name in sums:
                    sums[name] += metrics["per_component"][name] * metrics["count"]
            head.clear()
    components = {name: value / count for name, value in sums.items()}
    return {"count": count, "sequences": len(ids),
            **{name: float(value.mean()) for name, value in components.items()},
            "per_component": {name: value.tolist() for name, value in components.items()}}


def checkpoint(model, cohort, extra=None):
    return {"config": model.cfg.to_json(), "state_dict": model.state_dict(),
            "research_cohort": cohort.receipt, **(extra or {})}


def build_optimizer(model, head, steps, lr, wd, warmup):
    parameters = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=wd, betas=(0.9, 0.99))
    warm = max(1, int(steps * warmup))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warm)
        * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps))))
    return optimizer, scheduler


def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    split = InputOnlySplit(ROOT / "train")
    cohort = load_cohort_plan(args.cohort_plan, n_train=split.n,
                              seq_ix_path=ROOT / "train/seq_ix.npy",
                              chain_path=RUNS / "probes/chain_ids_m2.npy")
    if len(cohort.fit_ids) < args.batch or len(cohort.fit_ids) < 48:
        raise ValueError("cohort must contain a full batch and 48 statistics sequences")
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=False)
    model = SeqModel(ModelConfig(hidden=args.hidden, d_in=args.hidden, layers=2)).to(device)
    stats = fit_statistics(model, split, cohort.fit_ids, device, args.chunk)
    torch.save(checkpoint(model, cohort), out / "initial.pt")
    head = InputPredictionHead(args.hidden).to(device)
    head.attach(model)
    count_chunks = sum(lo < hi for lo, hi in
                       (loss_bounds(s, split.X.shape[1], args.chunk)
                        for s in range(0, split.X.shape[1], args.chunk)))
    steps = args.epochs * (len(cohort.fit_ids) // args.batch) * count_chunks
    optimizer, scheduler = build_optimizer(model, head, steps, args.lr, args.wd, args.warmup_frac)
    meta = {"args": vars(args), "config": json.loads(model.cfg.to_json()), "git": git_sha(),
            "research_cohort": cohort.receipt, "optimizer_steps": steps,
            "feature_statistics_ids": cohort.fit_ids[:48].tolist(),
            "innovation_statistics_ids": cohort.fit_ids[:48].tolist(),
            "horizons": list(HORIZONS), "target_count": stats["count"],
            "initial_sha256": hashlib.sha256((out / "initial.pt").read_bytes()).hexdigest()}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    execute_epochs(args, model, head, split, cohort, stats, optimizer, scheduler, device, out, steps)


def execute_epochs(args, model, head, split, cohort, stats, optimizer, scheduler, device, out, steps):
    rng = np.random.default_rng(args.seed)
    performed = 0
    scale = stats["scale"].to(device)
    try:
        with (out / "log.jsonl").open("x") as log:
            for epoch in range(args.epochs):
                batches = batch_order(cohort.fit_ids, args.batch, rng)
                result = train_epoch(model, head, split, batches, scale, optimizer,
                                     scheduler, device, args.chunk)
                performed += result["steps"]
                result["epoch"] = epoch
                log.write(json.dumps(result) + "\n")
                log.flush()
                print(json.dumps(result), flush=True)
        if performed != steps:
            raise ValueError("input-stage optimizer step count differs")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        metrics = evaluate_inputs(model, head, split, cohort.holdout_ids, stats, device, args.chunk)
        (out / "input_screen.json").write_text(json.dumps(metrics, indent=2) + "\n")
        torch.save(checkpoint(model, cohort, {"input_pretraining": {
            "head_state_dict": head.state_dict(), "stats": stats, "steps": performed}}), out / "last.pt")
        print(json.dumps({"input_screen": {k: v for k, v in metrics.items() if k != "per_component"}}), flush=True)
    finally:
        head.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--cohort-plan", required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--chunk", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--wd", type=float, default=0.0001)
    parser.add_argument("--warmup-frac", type=float, default=0.03)
    parser.add_argument("--mem-frac", type=float, default=0.30)
    args = parser.parse_args()
    if (Path(args.name).name != args.name or args.name in (".", "..")
            or min(args.epochs, args.hidden, args.batch, args.chunk) < 1
            or not 0 < args.mem_frac <= 1 or not 0 <= args.warmup_frac < 1
            or not args.lr > 0 or args.wd < 0
            or not all(math.isfinite(v) for v in
                       (args.lr, args.wd, args.mem_frac, args.warmup_frac))):
        parser.error("invalid output name, dimensions, optimizer or resource bounds")
    run(args)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    main()
