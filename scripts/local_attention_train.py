"""Run the fixed joint-attention synthetic check or complete matched fits."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from connectome import local_attention_experiment as experiment
from connectome.chunk_order import (
    TrainingBatch,
    epoch_batches,
    make_optimizer,
    train_epoch,
)
from connectome.data import WARMUP, Split, T
from connectome.train import git_sha, optimizer_step_count
from scripts.chunk_order_train import device_batches, order_digest, validate_split


def configure_cuda():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.45)
    free, total = torch.cuda.mem_get_info()
    if free < total * .45:
        raise RuntimeError("free GPU memory is below the fixed allocation")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return torch.device("cuda")


def runtime_barrier():
    path = experiment.DIRECTORY / "runtime/summary.json"
    receipt = json.loads(path.read_text())
    if receipt.get("passed") is not True or receipt.get("protocol_sha256") != experiment.PROTOCOL_SHA256:
        raise ValueError("passing CPU runtime and parity receipt is required before fitting")
    expected = {"connectome/local_attention.py", "connectome/local_attention_cpu.py",
                "scripts/local_attention_bench.py", "connectome/engine.py",
                "connectome/export.py", "connectome/model.py", "tools/utils.py"}
    recorded = receipt.get("source_sha256", {})
    if set(recorded) != expected or any(experiment.digest(experiment.REPO / name) != value
                                      for name, value in recorded.items()):
        raise ValueError("runtime receipt source bytes are missing or stale")
    timing = receipt.get("timing", {})
    base = np.asarray(timing.get("baseline_us"), dtype=float)
    attention = np.asarray(timing.get("attention_us"), dtype=float)
    if (base.shape != (3,) or attention.shape != (3,) or not np.isfinite(base).all()
            or not np.isfinite(attention).all() or (base <= 0).any() or (attention <= 0).any()):
        raise ValueError("runtime receipt lacks three finite positive paired measurements")
    projected = 172 + (1541 - 172) * float((attention / base).max())
    rss = timing.get("maximum_rss_bytes", float("inf"))
    if (projected > 3300 or 1.1 * projected >= 3600 or not 0 < rss < 12 * 1024**3
            or receipt.get("parity", {}).get("passed") is not True):
        raise ValueError("recorded runtime or parity does not reconstruct as a pass")
    return {"path": str(path), "sha256": experiment.digest(path)}


def feasibility(device, cohort, sources):
    path = experiment.DIRECTORY / "gpu_feasibility.json"
    if path.exists():
        raise FileExistsError("preserve the existing synthetic feasibility receipt")
    torch.manual_seed(2026103017)
    x = torch.randn(128, T, 112, device=device)
    y = x[..., :2].tanh().contiguous()
    batch = TrainingBatch(x, y, torch.ones_like(y[..., 0]), y.clone())
    initializers = experiment.make_initializers(cohort, 0, sources)
    records = {}
    for arm in experiment.ARMS:
        torch.cuda.reset_peak_memory_stats()
        model = experiment.load_model(initializers[arm]).to(device)
        optimizer, scheduler = make_optimizer(model, 20)
        started = time.monotonic()
        result = train_epoch(model, [batch], optimizer, scheduler, arm="base")
        torch.cuda.synchronize()
        if result["steps"] != 20 or not np.isfinite(result["train_loss"]):
            raise ValueError("synthetic full-batch training did not complete")
        records[arm] = {**result, "seconds": time.monotonic() - started,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        print(json.dumps({"synthetic": arm, **records[arm]}), flush=True)
        del model, optimizer, scheduler
        torch.cuda.empty_cache()
    if sources != experiment.sources():
        raise ValueError("source bytes changed during synthetic feasibility")
    experiment.write_json(path, {"passed": True, "sources": sources, "records": records})


def prepare_initializers(cohort, seeds, sources):
    paths = [experiment.role_directory(arm, seed) for seed in seeds for arm in experiment.ARMS]
    if any(path.exists() for path in paths):
        raise FileExistsError("all fitting directories must be new; preserve partial or completed runs")
    for seed in seeds:
        for arm, checkpoint in experiment.make_initializers(cohort, seed, sources).items():
            directory = experiment.role_directory(arm, seed)
            directory.mkdir(parents=True)
            with (directory / "initial.pt").open("xb") as stream:
                torch.save(checkpoint, stream)


def fit_one(arm, seed, split, cohort, sources, runtime, device):
    directory = experiment.role_directory(arm, seed)
    initial = torch.load(directory / "initial.pt", map_location="cpu", weights_only=False)
    model = experiment.load_model(initial).to(device)
    recipe = experiment.RECIPE
    steps = optimizer_step_count([len(cohort.fit_ids)], recipe["batch"], recipe["chunk"],
                                 recipe["epochs"], T, WARMUP)
    if steps != 9360:
        raise ValueError("fixed optimizer budget differs")
    metadata = {"experiment": experiment.EXPERIMENT, "arm": arm, "seed": seed,
                "recipe": recipe, "sources": sources, "research_cohort": cohort.receipt,
                "optimizer_steps": steps, "initial_sha256": experiment.digest(directory / "initial.pt"),
                "runtime_gate": runtime, "git": git_sha(),
                "parameters": sum(p.numel() for p in model.parameters()),
                "numerics": {"dtype": "float32", "matmul_tf32": True, "cudnn_tf32": True}}
    experiment.write_json(directory / "meta.json", metadata)
    optimizer, scheduler = make_optimizer(model, steps, recipe["lr"], recipe["wd"], recipe["warmup_frac"])
    torch.manual_seed(seed)
    rng, completed = np.random.default_rng(seed), 0
    torch.cuda.reset_peak_memory_stats()
    with (directory / "log.jsonl").open("x") as log:
        for epoch in range(recipe["epochs"]):
            jobs = epoch_batches(cohort.fit_ids, recipe["batch"], rng)
            started = time.monotonic()
            result = train_epoch(model, device_batches(split, jobs, device), optimizer, scheduler, arm="base",
                                 chunk=recipe["chunk"], warmup=WARMUP, clip=recipe["clip"])
            completed += result["steps"]
            if (result["steps"] != 1560 or result["batches"] != 78
                    or result["supervised_rows"] != 9984 * (T - WARMUP)):
                raise ValueError("epoch updates or supervised rows differ from the fixed design")
            record = {"epoch": epoch, **result, "optimizer_steps": completed,
                      "seconds": time.monotonic() - started, "batch_order_sha256": order_digest(jobs),
                      "lr": scheduler.get_last_lr()[0], "peak_gpu_bytes": torch.cuda.max_memory_allocated()}
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            print(json.dumps({"arm": arm, "seed": seed, **record}), flush=True)
    if completed != steps or scheduler.last_epoch != steps or scheduler.get_last_lr() != [0.]:
        raise ValueError("fit did not reach the fixed schedule endpoint")
    if sources != experiment.sources():
        raise ValueError("source bytes changed during fitting")
    checkpoint = {**initial, "state_dict": model.state_dict(), "optimizer_steps": completed,
                  "meta_sha256": experiment.digest(directory / "meta.json")}
    experiment.load_model(checkpoint)
    with (directory / "last.pt").open("xb") as stream:
        torch.save(checkpoint, stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("feasibility", "screen", "confirm"))
    args = parser.parse_args()
    experiment.DIRECTORY.mkdir(parents=True, exist_ok=True)
    cohort = experiment.load_fixed_cohort(experiment.COHORT_PATH)
    sources = experiment.sources()
    if args.action == "feasibility":
        feasibility(configure_cuda(), cohort, sources)
        return
    runtime = runtime_barrier()
    synthetic = json.loads((experiment.DIRECTORY / "gpu_feasibility.json").read_text())
    if synthetic.get("passed") is not True or synthetic.get("sources") != sources:
        raise ValueError("current-source synthetic GPU feasibility must pass first")
    if args.action == "confirm":
        from scripts.local_attention_eval import verify_screen
        verify_screen(cohort, sources)
    seeds = [0] if args.action == "screen" else [1, 2]
    prepare_initializers(cohort, seeds, sources)
    device = configure_cuda()
    split = Split("train", "P3", "LA16")
    validate_split(split, cohort)
    for seed in seeds:
        for arm in experiment.ARMS:
            fit_one(arm, seed, split, cohort, sources, runtime, device)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
