"""Fit one fixed R15 ordering arm; reference evaluation is a separate operation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from connectome import chunk_order_experiment as experiment
from connectome.chunk_order import (
    ARMS,
    epoch_batches,
    make_batch,
    make_optimizer,
    train_epoch,
)
from connectome.data import WARMUP, Prefetcher, Split, T
from connectome.model import ModelConfig, SeqModel
from connectome.train import git_sha, optimizer_step_count

RECIPE = {"epochs": 6, "batch": 128, "chunk": 1000, "lr": .002, "wd": .0001,
          "warmup_frac": .03, "clip": 1., "row_weight": 1., "row_floor": .05,
          "p_name": "P3", "distill": "LA16", "distill_alpha": 1., "distill_weight": "label",
          "amp": "none", "loss": "mse", "no_valid_eval": True, "prefix_chunk": 1000, "pool_size": 4}
INITIAL_FILES = {"initial.pt", "initialization.json"}


def require_fresh_output(directory):
    if not directory.is_dir() or {path.name for path in directory.iterdir()} != INITIAL_FILES:
        raise FileExistsError("run directory must contain only initial.pt and initialization.json")
    if any(not (directory / name).is_file() for name in INITIAL_FILES):
        raise ValueError("initial artifacts must be regular files")


def prepare(args):
    """Validate fixed role, cohort and exact initializer before allocating a GPU model."""
    if args.arm not in ARMS or type(args.seed) is not int or args.seed not in (0, 1, 2):
        raise ValueError("a prescribed arm and seed are required")
    if not math.isfinite(args.mem_frac) or not 0 < args.mem_frac <= experiment.TRAINING_MEMORY_FRACTION:
        raise ValueError("memory fraction must be positive and within the amended allocation")
    directory = experiment.role_directory(f"{args.arm}_s{args.seed}")
    initial_path = directory / "initial.pt"
    if args.name and args.name != directory.name:
        raise ValueError("name must match the prescribed arm/seed run directory")
    if args.init and Path(args.init).resolve() != initial_path.resolve():
        raise ValueError("initializer must be the prescribed run's initial.pt")
    require_fresh_output(directory)
    cohort = experiment.load_fixed_cohort(args.cohort_plan)
    sources = experiment.source_receipt()
    expected = experiment.make_initializers(experiment.source_state(cohort), args.seed, cohort, sources)[args.arm]
    initializer = experiment.validate_initial_artifacts(initial_path, expected)
    arguments = {**vars(args), **RECIPE, "name": directory.name, "init": str(initial_path.resolve()),
                 "cohort_plan": str(Path(args.cohort_plan).resolve()), "order_arm": args.arm,
                 "full_prefix_refresh": args.arm != "base",
                 "chunk_order": "round_robin4" if args.arm == "interleave" else "blocked"}
    total = optimizer_step_count([len(cohort.fit_ids)], RECIPE["batch"], RECIPE["chunk"],
                                 RECIPE["epochs"], T, WARMUP)
    if len(cohort.fit_ids) != 10051 or total != 9360:
        raise ValueError("fixed fit count or optimizer budget differs")
    metadata = {"args": arguments, "config": json.loads(ModelConfig().to_json()),
                "git": git_sha(), "n_train": len(cohort.fit_ids), "optimizer_steps": total,
                "research_cohort": cohort.receipt, "initializer": initializer, "sources": sources,
                "initial_state_sha256": experiment.state_digest(expected["state_dict"]),
                "numerics": {"dtype": "float32", "matmul_tf32": True, "cudnn_tf32": True,
                             "betas": [.9, .99]}}
    return directory, cohort, expected, metadata


def device_batches(split, jobs, device):
    """Own device copies before requesting another recyclable pinned host batch."""
    for x, y, _mask, p3, packet in Prefetcher(split, jobs, with_p=True, with_t=True, reuse=True):
        yield make_batch(x, y, p3, packet, device)


def validate_split(split, cohort):
    expected = (cohort.receipt["n_train"], T)
    if (split.X.shape != (*expected, 112) or split.Y.shape != (*expected, 2)
            or split.M.shape != expected or split.Pa is None or split.Pa.shape != expected
            or split.Ta is None or split.Ta.shape != (*expected, 2)
            or split.X.dtype != np.float32 or split.Y.dtype != np.float32):
        raise ValueError("fixed train X/Y/P3/LA16 array schema differs")


def order_digest(jobs):
    # Split.batch sorts IDs before reading; this binds the actual batch identities and row order.
    return hashlib.sha256(np.stack([np.sort(job) for job in jobs]).astype("<i8").tobytes()).hexdigest()


def fit(model, batch_loader, fit_ids, directory, metadata, *, length=T, warmup=WARMUP):
    """Internal synthetic fixtures may shorten the recipe; the CLI fixes every field."""
    require_fresh_output(directory)
    args = metadata["args"]
    total = optimizer_step_count([len(fit_ids)], args["batch"], args["chunk"], args["epochs"], length, warmup)
    if total != metadata["optimizer_steps"]:
        raise ValueError("metadata optimizer-step budget differs")
    initial_hash = experiment.state_digest(model.state_dict())
    if initial_hash != metadata["initial_state_sha256"]:
        raise ValueError("model does not preserve the verified initialization")
    optimizer, scheduler = make_optimizer(model, total, args["lr"], args["wd"], args["warmup_frac"])
    rng = np.random.default_rng(args["seed"])
    metadata = {**metadata, "params": sum(parameter.numel() for parameter in model.parameters())}
    with (directory / "meta.json").open("x") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
        stream.write("\n")
    steps = 0
    with (directory / "log.jsonl").open("x") as log:
        for epoch in range(args["epochs"]):
            jobs = epoch_batches(fit_ids, args["batch"], rng)
            started = time.monotonic()
            receipt = train_epoch(model, batch_loader(jobs), optimizer, scheduler, arm=args["arm"],
                                  chunk=args["chunk"], warmup=warmup, prefix_chunk=args["prefix_chunk"],
                                  pool_size=args["pool_size"], clip=args["clip"])
            steps += receipt["steps"]
            expected_rows = len(jobs) * args["batch"] * (length - warmup)
            if (receipt["steps"] != total // args["epochs"] or receipt["batches"] != len(jobs)
                    or receipt["supervised_rows"] != expected_rows
                    or receipt["target_elements"] != 2 * expected_rows):
                raise ValueError("completed epoch has incorrect update or supervised-row counts")
            record = {"epoch": epoch, **receipt, "optimizer_steps": steps,
                      "secs": time.monotonic() - started, "batch_order_sha256": order_digest(jobs),
                      "lr": scheduler.get_last_lr()[0]}
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            print(json.dumps(record, allow_nan=False), flush=True)
    if steps != total or scheduler.last_epoch != total or scheduler.get_last_lr() != [0.]:
        raise ValueError("training did not reach the exact optimizer schedule endpoint")
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("final checkpoint contains nonfinite tensors")
    checkpoint = {"config": model.cfg.to_json(), "state_dict": model.state_dict(),
                  "research_cohort": metadata["research_cohort"], "order_arm": args["arm"],
                  "optimizer_steps": steps, "training_meta_sha256": experiment.digest(directory / "meta.json")}
    with (directory / "last.pt").open("xb") as stream:
        torch.save(checkpoint, stream)
    return checkpoint


def run(args):
    torch.set_num_threads(2)
    directory, cohort, initial, metadata = prepare(args)
    train = Split("train", "P3", "LA16")
    validate_split(train, cohort)
    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    free, total = torch.cuda.mem_get_info()
    if free < int(total * args.mem_frac):
        raise RuntimeError("free GPU memory is below the prescribed allocation")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    model = SeqModel(ModelConfig())
    model.load_state_dict(initial["state_dict"], strict=True)
    model.to(device)
    fit(model, lambda jobs: device_batches(train, jobs, device), cohort.fit_ids, directory, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--cohort-plan", required=True)
    parser.add_argument("--mem-frac", type=float, default=experiment.TRAINING_MEMORY_FRACTION)
    parser.add_argument("--name", default="")
    parser.add_argument("--init", default="")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
