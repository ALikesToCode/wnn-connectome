"""Synthetic parity and same-core, complete-wrapper timing for fixed fast memory."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import torch

from connectome.engine import MEAN, STD, PredictionModel
from connectome.fast_memory import FastMemory
from connectome.fast_memory_cpu import (
    PARAMETER_SIZE,
    STATE_SIZE,
    FastMemoryCPU,
    MemoryPredictionModel,
)
from tools.utils import DataPoint

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "RESEARCH_20261029_FAST_MEMORY.md"
SOURCES = ("connectome/fast_memory.py", "connectome/fast_memory_cpu.py",
           "scripts/fast_memory_bench.py", "connectome/engine.py")
REPEATS = 5
WARMUP_ROWS = 100_000
SYNTHETIC_SEED = 2026102913


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def baseline_information(directory):
    config = json.loads((directory / "config.json").read_text())
    required = {"rnn": "gru", "hidden": 128, "d_in": 128, "layers": 2,
                "feat_diff": True, "residual": False, "head_hidden": 0, "out_scale": 1.}
    if (len(config.get("models", [])) != 1 or config.get("weights_dtype", "fp32") != "fp32"
            or any(config["models"][0].get(key) != value for key, value in required.items())
            or config["models"][0].get("ema_alphas") or config["models"][0].get("extra")
            or config.get("readout")):
        raise ValueError("benchmark requires the ordinary single FP32 GRU128x2 export")
    descriptor = config["members"][0]
    with np.load(directory / "model.npz", allow_pickle=False) as archive:
        mean = archive[config["vectors"][descriptor[MEAN]]].copy()
        std = archive[config["vectors"][descriptor[STD]]].copy()
    return mean, std, {"directory": str(directory.resolve()),
                       "config_sha256": digest(directory / "config.json"),
                       "model_sha256": digest(directory / "model.npz"),
                       "config": config["models"][0]}


def diagnostic_memory(mode):
    torch.manual_seed(0)
    model = FastMemory(mode).eval()
    with torch.no_grad():
        model.head.weight.copy_(torch.linspace(-.5, .5, 16).reshape(2, 8))
        model.head.bias.copy_(torch.tensor([.05, -.03]))
    return model


def reference(model, rows, mean, std):
    differences = np.concatenate([np.zeros_like(rows[:1]), np.diff(rows, axis=0)])
    features = (np.concatenate([rows, differences], axis=1) - mean) / std
    with torch.no_grad():
        return torch.cat([model(torch.from_numpy(features[None, start:start + 512]))[0]
                          for start in range(0, len(rows), 512)]).numpy()


def parity_check(mode, model, rows, mean, std, directory):
    arrays = model.export_arrays()
    runtime = FastMemoryCPU(arrays, mean, std, mode)
    expected = reference(model, rows, mean, std)
    actual = np.stack([runtime.step(row, reset=index == 0) for index, row in enumerate(rows)])
    max_abs = float(np.max(np.abs(actual - expected)))
    changed = rows.copy()
    changed[257:] += 7
    altered = np.stack([runtime.step(row, reset=index == 0) for index, row in enumerate(changed)])
    prefix = bool(np.array_equal(actual[:257], altered[:257]))
    repeated = np.stack([runtime.step(row, reset=index == 0) for index, row in enumerate(rows)])
    reset = bool(np.array_equal(actual, repeated))
    base = PredictionModel(directory)
    combined = MemoryPredictionModel(PredictionModel(directory), FastMemoryCPU(arrays, mean, std, mode))
    wrapper_error = 0.
    for index, row in enumerate(rows):
        point = DataPoint(12, index, index >= 99, row)
        base.predict(point)
        combined.predict(point)
        wrapper_error = max(wrapper_error, float(np.max(np.abs(
            combined.engine.output - (base.engine.output + expected[index])))))
    finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all() and np.isfinite(wrapper_error))
    passed = bool(finite and max_abs <= 1e-5 and wrapper_error <= 1e-5 and prefix and reset)
    return {"passed": passed, "max_abs": max_abs, "wrapper_max_abs": wrapper_error,
            "tolerance": 1e-5, "causal_prefix": prefix, "sequence_reset": reset,
            "periodic_reset_parity": max_abs <= 1e-5, "finite_outputs": finite,
            "rows": len(rows), "window_rows": 512, "block_rows": 16}


def time_rows(model, rows, sequence):
    outputs = np.empty((len(rows), 2), np.float32)
    start = time.perf_counter_ns()
    for index, row in enumerate(rows):
        value = model.predict(DataPoint(sequence, index, index >= 99, row))
        outputs[index] = model.engine.output if value is None else value
    elapsed = (time.perf_counter_ns() - start) / len(rows) / 1000
    return elapsed, bool(np.isfinite(outputs).all())


def timing_summary(baseline, combined, finite=True):
    baseline, combined = np.asarray(baseline, float), np.asarray(combined, float)
    if (baseline.shape != (REPEATS,) or combined.shape != (REPEATS,)
            or not np.isfinite(baseline).all() or not np.isfinite(combined).all()
            or (baseline <= 0).any() or (combined <= 0).any()):
        raise ValueError("five finite, positive paired timings are required")
    extra = combined - baseline
    median_extra, median_base = float(np.median(extra)), float(np.median(baseline))
    relative = median_extra / median_base
    return {"baseline_us": baseline.tolist(), "combined_us": combined.tolist(),
            "paired_extra_us": extra.tolist(), "median_extra_us": median_extra,
            "median_baseline_us": median_base, "relative_overhead": relative,
            "finite_outputs": bool(finite),
            "passed": bool(finite and median_extra <= 2. and relative <= .10)}


def paired_timings(mode, model, rows, mean, std, directory):
    base = PredictionModel(directory)
    combined = MemoryPredictionModel(PredictionModel(directory),
                                     FastMemoryCPU(model.export_arrays(), mean, std, mode))
    time_rows(base, rows[:WARMUP_ROWS], -1)
    time_rows(combined, rows[:WARMUP_ROWS], -1)
    times, finite, orders = {"baseline": [], "combined": []}, True, []
    for repeat in range(REPEATS):
        order = ("baseline", "combined") if repeat % 2 == 0 else ("combined", "baseline")
        orders.append(order)
        for kind in order:
            value, ok = time_rows(base if kind == "baseline" else combined, rows, repeat)
            times[kind].append(value)
            finite = finite and ok
    return {**timing_summary(times["baseline"], times["combined"], finite),
            "orders": orders, "baseline_backend": base.engine.backend}


def run(args):
    if args.out.exists() or args.rows < WARMUP_ROWS:
        raise ValueError("receipt must be new and inputs must cover the fixed 100,000-row warmup")
    allowed = sorted(os.sched_getaffinity(0))
    core = args.core if args.core is not None else (4 if 4 in allowed else allowed[0])
    if core not in allowed:
        raise ValueError("requested core is outside the process affinity")
    hardware = subprocess.check_output(["blade-agents", "hardware"], text=True)
    torch.set_num_threads(1)
    os.sched_setaffinity(0, {core})
    mean, std, baseline = baseline_information(args.solution)
    rng = np.random.default_rng(SYNTHETIC_SEED)
    rows = rng.standard_normal((args.rows, 112), dtype=np.float32) * std[:112] + mean[:112]
    models = {mode: diagnostic_memory(mode) for mode in ("delta", "hebbian")}
    parity = {mode: parity_check(mode, model, rows[:1537], mean, std, args.solution)
              for mode, model in models.items()}
    if not all(record["passed"] for record in parity.values()):
        raise ValueError("synthetic parity failed before timing")
    timing = {mode: paired_timings(mode, model, rows, mean, std, args.solution)
              for mode, model in models.items()}
    gates = {f"{mode}_{gate}": value for mode in models for gate, value in (
        ("parity", parity[mode]["passed"]), ("finite_outputs", timing[mode]["finite_outputs"]),
        ("extra_at_most_2us", timing[mode]["median_extra_us"] <= 2.),
        ("relative_at_most_10pct", timing[mode]["relative_overhead"] <= .10))}
    result = {"schema_version": 1, "experiment": "r13_fast_memory", "phase": "feasibility",
              "passed": all(gates.values()), "gates": gates,
              "finished_utc": dt.datetime.now(dt.UTC).isoformat(),
              "protocol_sha256": digest(PROTOCOL),
              "source_sha256": {name: digest(ROOT / name) for name in SOURCES},
              "baseline": baseline, "parity": parity, "timing": timing,
              "rows_per_repeat": len(rows), "repeats": REPEATS, "warmup_rows_per_wrapper": WARMUP_ROWS,
              "synthetic_seed": SYNTHETIC_SEED, "synthetic_distribution": "independent standardized Gaussian rows",
              "adapter_head": "fixed nonzero diagnostic weights; no real-data training",
              "memory_bytes": {"adaptive_matrix_accumulators_and_key": 200 * 4,
                               "other_state_and_scratch": (STATE_SIZE - 200) * 4,
                               "total_streaming_state_and_scratch": STATE_SIZE * 4,
                               "parameter_packet_including_normalizer": PARAMETER_SIZE * 4},
              "affinity": sorted(os.sched_getaffinity(0)), "allowed_affinity_before": allowed,
              "threads": {name: os.environ.get(name) for name in
                          ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")},
              "hardware": hardware}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": result["passed"], "timing": timing, "parity": parity,
                      "out": str(args.out)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", type=Path, default=ROOT / "submissions/gru128_ens6e6")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/r13_fast_memory/bench.json")
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--core", type=int)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
