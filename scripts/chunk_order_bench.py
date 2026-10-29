"""One fixed synthetic GPU feasibility pilot for full-prefix chunk-order training."""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import gc
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from connectome.chunk_order import (
    ARMS,
    make_batch,
    make_optimizer,
    train_epoch,
)
from connectome.chunk_order_experiment import (
    RESOURCE_AMENDMENT,
    RESOURCE_SHA256,
    TRAINING_MEMORY_FRACTION,
)
from connectome.model import ModelConfig, SeqModel

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "RESEARCH_20261029_CHUNK_ORDER.md"
SOURCES = ("connectome/chunk_order.py", "connectome/model.py", "connectome/train.py",
           "connectome/moments.py", "connectome/chunk_order_experiment.py", "scripts/chunk_order_bench.py")
SEED, REPEATS, FIT_STEPS, MEMORY_FRACTION = 2026102915, 2, 9360, TRAINING_MEMORY_FRACTION


@dataclass(frozen=True)
class Shape:
    batch: int = 128
    length: int = 20_000
    chunk: int = 1000
    pool: int = 4
    warmup: int = 99

    @property
    def updates(self):
        return self.pool * math.ceil(self.length / self.chunk)


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_digest(values):
    digest = hashlib.sha256()
    for value in values:
        if value.device.type != "cpu" or not value.is_contiguous():
            raise ValueError("hashing requires contiguous host tensors without a copy")
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(memoryview(value.numpy()).cast("B"))
    return digest.hexdigest()


def synthetic_batches(shape, seed=SEED, *, pin_memory=False):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    result = []
    for _ in range(shape.pool):
        dimensions = (shape.batch, shape.length)
        x = torch.empty((*dimensions, 112), dtype=torch.float32, pin_memory=pin_memory).normal_(generator=generator)
        y = torch.empty((*dimensions, 2), dtype=torch.float32, pin_memory=pin_memory).normal_(generator=generator)
        p3 = torch.empty(dimensions, dtype=torch.float32, pin_memory=pin_memory).uniform_(generator=generator)
        teacher = torch.empty((*dimensions, 2), dtype=torch.float32, pin_memory=pin_memory)
        teacher.normal_(std=.25, generator=generator)
        result.append((x, y, p3, teacher))
    return result


def initial_checkpoint(config=None):
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator(device="cpu").manual_seed(SEED).get_state())
        model = SeqModel(config or ModelConfig())
    return {"config": model.cfg.to_json(), "state_dict": model.state_dict()}


@contextlib.contextmanager
def training_settings():
    """Match ordinary FP32/TF32 training and restore every changed process setting."""
    old_precision = torch.get_float32_matmul_precision()
    old = (torch.get_num_threads(), torch.backends.cudnn.allow_tf32,
           torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    environment = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ[name] = "2"
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        yield
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.set_num_threads(old[0])
        torch.backends.cudnn.allow_tf32 = old[1]
        torch.backends.cudnn.benchmark = old[2]
        torch.backends.cudnn.deterministic = old[3]
        for name, value in environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def verify_trace(arm, shape, trace, totals, total_steps=FIT_STEPS):
    starts = range(0, shape.length, shape.chunk)
    if arm == "interleave":
        expected = [(batch, start, min(start + shape.chunk, shape.length))
                    for start in starts for batch in range(shape.pool)]
    else:
        expected = [(batch, start, min(start + shape.chunk, shape.length))
                    for batch in range(shape.pool) for start in starts]
    expected = [(batch, start, stop) for batch, start, stop in expected if stop > shape.warmup]
    actual = [(entry["batch"], entry["start"], entry["stop"]) for entry in trace]
    warm = max(1, int(total_steps * .03))
    rates = [.002 * min(1., (step + 1) / warm)
             * .5 * (1 + math.cos(math.pi * min(1., step / total_steps))) for step in range(len(expected))]
    supervised = shape.pool * shape.batch * (shape.length - shape.warmup)
    prefix = (shape.batch * sum(start for _, start, _ in expected)) if arm != "base" else 0
    checks = {"order": actual == expected,
              "step_numbers": [entry["step"] for entry in trace] == list(range(1, len(expected) + 1)),
              "supervised_offsets": all(entry["supervised_start"] == max(entry["start"], shape.warmup)
                                        for entry in trace),
              "learning_rates": len(trace) == len(rates) and all(
                  math.isclose(entry["used_lr"], rate, rel_tol=1e-14, abs_tol=1e-16)
                  for entry, rate in zip(trace, rates)),
              "finite_losses": all(math.isfinite(entry["loss"]) for entry in trace)
                               and math.isfinite(totals["train_loss"]),
              "steps": totals["steps"] == len(expected), "batches": totals["batches"] == shape.pool,
              "chunks": totals["chunks"] == shape.updates,
              "supervised_rows": totals["supervised_rows"] == supervised,
              "target_elements": totals["target_elements"] == supervised * 2,
              "prefix_rows": totals["prefix_rows"] == prefix}
    if not all(checks.values()):
        raise ValueError(f"pilot training contract failed: {[key for key, value in checks.items() if not value]}")
    return checks


def device_batches(hosts, device):
    """Mirror Prefetcher's post-yield copy barrier without disk reads or recycling."""
    for host in hosts:
        yield make_batch(*host, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)


def run_trial(arm, checkpoint, hosts, shape, device, total_steps=FIT_STEPS):
    with torch.random.fork_rng(devices=[]):
        model = SeqModel(ModelConfig.from_json(checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    initial_hash = tensor_digest(model.state_dict().values())
    model = model.to(device)
    optimizer, scheduler = make_optimizer(model, total_steps)
    trace = []
    batches = device_batches(hosts, device)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    try:
        totals = train_epoch(model, batches, optimizer, scheduler, arm=arm, chunk=shape.chunk,
                             warmup=shape.warmup, prefix_chunk=shape.chunk, pool_size=shape.pool,
                             on_step=trace.append)
        if gpu:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        peaks = ({"allocated": torch.cuda.max_memory_allocated(device),
                  "reserved": torch.cuda.max_memory_reserved(device)} if gpu else None)
        checks = verify_trace(arm, shape, trace, totals, total_steps)
        checks["scheduler_steps"] = scheduler.last_epoch == totals["steps"]
        checks["optimizer_steps"] = all(int(state["step"]) == totals["steps"]
                                        for state in optimizer.state.values())
        checks["finite_final_parameters"] = all(bool(torch.isfinite(value).all())
                                                 for value in model.parameters())
        if not all(checks.values()):
            raise ValueError("pilot optimizer, scheduler or final parameters failed verification")
        return {"arm": arm, "seconds": elapsed, "peak_bytes": peaks, "checks": checks, "totals": totals,
                "initial_sha256": initial_hash, "trace": trace,
                "finite_gradients": True, "gradient_check": "train_epoch checks every pre-step gradient norm"}
    except Exception as error:
        error.pilot_progress = {"arm": arm, "seconds_until_failure": time.perf_counter() - start,
                                "completed_updates": len(trace), "trace": trace}
        raise
    finally:
        del batches, model, optimizer, scheduler
        gc.collect()
        if gpu:
            torch.cuda.empty_cache()


def timing_summary(trials, cap_bytes, fit_steps=FIT_STEPS):
    if set(trials) != set(ARMS) or type(cap_bytes) is not int or cap_bytes <= 0:
        raise ValueError("all three arms and a positive memory cap are required")
    arms = {}
    for arm in ARMS:
        records = trials[arm]
        if (len(records) != REPEATS or any(record["totals"]["steps"] != 80 or
                not math.isfinite(record["seconds"]) or record["seconds"] <= 0 for record in records)):
            raise ValueError("each arm requires two finite positive 80-update trials")
        if any(not isinstance(record.get("peak_bytes"), dict)
               or set(record["peak_bytes"]) != {"allocated", "reserved"}
               or any(type(value) is not int or value < 0 for value in record["peak_bytes"].values())
               for record in records):
            raise ValueError("each trial requires nonnegative integer allocated and reserved memory peaks")
        seconds = [record["seconds"] for record in records]
        projection = statistics.median(seconds) / 80 * fit_steps
        peak = max(max(record["peak_bytes"].values()) for record in records)
        checks = all(all(record["checks"].values()) and record["finite_gradients"] for record in records)
        arms[arm] = {"seconds": seconds, "median_seconds": statistics.median(seconds),
                     "projected_fit_seconds": projection, "peak_bytes": peak,
                     "checks_passed": checks, "memory_passed": peak <= cap_bytes,
                     "time_passed": projection <= 45 * 60}
    total = sum(record["projected_fit_seconds"] for record in arms.values())
    gates = {f"{arm}_{name}": value[f"{name}_passed"] for arm, value in arms.items()
             for name in ("checks", "memory", "time")}
    gates["three_fits_at_most_100min"] = total <= 100 * 60
    return {"passed": all(gates.values()), "gates": gates, "arms": arms, "projected_total_seconds": total}


def run(args):
    if args.out.exists() or not args.protocol.is_file():
        raise ValueError("the frozen protocol and a new receipt path are required")
    if file_digest(RESOURCE_AMENDMENT) != RESOURCE_SHA256:
        raise ValueError("the frozen resource amendment changed")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {"schema_version": 1, "experiment": "r15_chunk_order", "phase": "feasibility", "passed": False,
              "started_utc": dt.datetime.now(dt.UTC).isoformat(), "protocol_sha256": file_digest(args.protocol),
              "resource_amendment_sha256": RESOURCE_SHA256,
              "source_sha256": {name: file_digest(ROOT / name) for name in SOURCES},
              "shape": asdict(Shape()), "seed": SEED, "repeats": REPEATS, "fit_steps": FIT_STEPS,
              "memory_fraction": MEMORY_FRACTION, "warmups": {}, "trials": {arm: [] for arm in ARMS},
              "timing_order": [(arm, repeat) for repeat, order in enumerate((ARMS, ARMS[::-1])) for arm in order],
              "limitation": "Pinned float32 host inputs are immutable. Compute and host-to-device transfer "
                            "projection excludes disk loading, host-buffer recycling and evaluation; "
                            "torch allocator peaks exclude non-allocator CUDA context memory."}
    try:
        result["hardware"] = subprocess.check_output(["blade-agents", "hardware"], text=True)
        if not torch.cuda.is_available():
            raise RuntimeError("the fixed GPU pilot requires CUDA device zero")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, device)
        free, total = torch.cuda.mem_get_info(device)
        cap = int(total * MEMORY_FRACTION)
        result["device"] = {"name": torch.cuda.get_device_name(device), "physical_bytes": total,
                            "free_bytes_before": free, "allocator_cap_bytes": cap}
        if free < cap:
            raise RuntimeError("free GPU memory is below the amended allocation cap")
        with training_settings():
            checkpoint, hosts, shape = initial_checkpoint(), synthetic_batches(Shape(), pin_memory=True), Shape()
            result["initial_sha256"] = tensor_digest(checkpoint["state_dict"].values())
            result["input_sha256"] = [tensor_digest(host) for host in hosts]
            result["host_inputs_pinned"] = all(value.is_pinned() for host in hosts for value in host)
            result["config"] = json.loads(checkpoint["config"])
            result["precision"] = {"matmul": torch.get_float32_matmul_precision(),
                                   "cudnn_tf32": torch.backends.cudnn.allow_tf32,
                                   "cudnn_benchmark": torch.backends.cudnn.benchmark,
                                   "cudnn_deterministic": torch.backends.cudnn.deterministic,
                                   "torch_threads": torch.get_num_threads()}
            for arm, repeat in result["timing_order"]:
                if arm not in result["warmups"]:
                    warmup = run_trial(arm, checkpoint, hosts[:1], Shape(pool=1), device)
                    result["warmups"][arm] = warmup
                    if max(warmup["peak_bytes"].values()) > cap:
                        raise ValueError("warmup exceeds the fixed GPU memory cap")
                record = run_trial(arm, checkpoint, hosts, shape, device)
                record["repeat"] = repeat
                result["trials"][arm].append(record)
                print(json.dumps({"arm": arm, "repeat": repeat, "seconds": record["seconds"],
                                  "steps": record["totals"]["steps"], "peak_bytes": record["peak_bytes"]}), flush=True)
            if result["input_sha256"] != [tensor_digest(host) for host in hosts]:
                raise ValueError("synthetic host data were mutated during training")
            if any(record["initial_sha256"] != result["initial_sha256"]
                   for records in result["trials"].values() for record in records):
                raise ValueError("timed arms did not share the same initialization")
            summary = timing_summary(result["trials"], cap)
            result.update(summary)
    except (RuntimeError, ValueError, OSError, MemoryError, subprocess.SubprocessError) as error:
        result["failure"] = {"type": type(error).__name__, "message": str(error),
                              "progress": getattr(error, "pilot_progress", None)}
    result["finished_utc"] = dt.datetime.now(dt.UTC).isoformat()
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: result[key] for key in ("passed", "gates", "failure", "projected_total_seconds")
                      if key in result}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/r15_chunk_order/pilot.json")
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    raise SystemExit(0 if run(parser.parse_args())["passed"] else 2)


if __name__ == "__main__":
    main()
