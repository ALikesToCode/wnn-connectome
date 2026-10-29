"""Synthetic parity and complete-wrapper CPU cost for GRU input normalization."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import torch

from connectome.export import export_submission
from connectome.model import ModelConfig, SeqModel
from tools.utils import DataPoint

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "RESEARCH_20261029_BOUNDARY_NORM.md"
SOURCES = ("connectome/boundary_norm.py", "connectome/model.py", "connectome/engine.py",
           "connectome/export.py", "scripts/boundary_norm_bench.py")
REPEATS, WARMUP_ROWS, TIMED_ROWS = 5, 100_000, 200_000
SYNTHETIC_SEED = 2026102914
TOLERANCE = 2e-5


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matched_models():
    torch.manual_seed(SYNTHETIC_SEED)
    base = SeqModel(ModelConfig()).eval()
    models = {"base": base}
    for mode in ("affine", "layer"):
        model = SeqModel(ModelConfig(extra={"boundary_norm": mode})).eval()
        missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
        expected = {f"boundary_norms.{i}.{name}" for i in range(2) for name in ("weight", "bias")}
        if set(missing) != expected or unexpected:
            raise ValueError("normalization arms do not share the ordinary model state")
        if any(not torch.equal(value, model.state_dict()[name]) for name, value in base.state_dict().items()):
            raise ValueError("shared model weights differ")
        models[mode] = model
    return models


def load_export(directory):
    spec = importlib.util.spec_from_file_location("boundary_bench_solution", directory / "solution.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PredictionModel()


def stream(wrapper, rows, sequence=0):
    outputs = np.empty((len(rows), 2), np.float32)
    for index, row in enumerate(rows):
        value = wrapper.predict(DataPoint(sequence, index, index >= 99, row))
        outputs[index] = wrapper.engine.output if value is None else value
    return outputs


def parity_check(model, directory, rows):
    with torch.no_grad():
        expected = model(torch.from_numpy(rows[None].copy()))[0][0].numpy()
        first, state = model(torch.from_numpy(rows[None, :1000].copy()))
        second, _ = model(torch.from_numpy(rows[None, 1000:].copy()), state)
        chunked = torch.cat((first, second), dim=1)[0].numpy()
    wrapper = load_export(directory)
    actual = stream(wrapper, rows)
    changed = rows.copy()
    changed[257:] += 7
    altered = stream(wrapper, changed, 1)
    repeated = stream(wrapper, rows, 2)
    error = float(np.max(np.abs(actual - expected)))
    chunk_error = float(np.max(np.abs(chunked - expected)))
    finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all() and np.isfinite(chunked).all())
    prefix, reset = bool(np.array_equal(actual[:257], altered[:257])), bool(np.array_equal(actual, repeated))
    return {"passed": finite and error <= TOLERANCE and chunk_error <= TOLERANCE and prefix and reset,
            "max_abs": error, "torch_chunk_max_abs": chunk_error, "tolerance": TOLERANCE,
            "finite_outputs": finite, "causal_prefix": prefix, "sequence_reset": reset, "rows": len(rows)}


def time_rows(wrapper, rows, first_sequence):
    outputs = np.empty((len(rows), 2), np.float32)
    start = time.perf_counter_ns()
    for index, row in enumerate(rows):
        sequence, step = first_sequence + index // 20_000, index % 20_000
        value = wrapper.predict(DataPoint(sequence, step, step >= 99, row))
        outputs[index] = wrapper.engine.output if value is None else value
    elapsed = (time.perf_counter_ns() - start) / len(rows) / 1000
    return elapsed, bool(np.isfinite(outputs).all())


def timing_summary(base, added, finite=True):
    base, added = np.asarray(base, float), np.asarray(added, float)
    if (base.shape != (REPEATS,) or added.shape != (REPEATS,) or not np.isfinite(base).all()
            or not np.isfinite(added).all() or (base <= 0).any() or (added <= 0).any()):
        raise ValueError("five finite positive paired timings are required")
    extra = added - base
    median_base, median_extra = float(np.median(base)), float(np.median(extra))
    relative = median_extra / median_base
    return {"base_us": base.tolist(), "added_us": added.tolist(), "paired_extra_us": extra.tolist(),
            "median_base_us": median_base, "median_extra_us": median_extra, "relative_overhead": relative,
            "finite_outputs": bool(finite), "passed": bool(finite and median_extra <= 2. and relative <= .10)}


def paired_timings(base_dir, added_dir, rows):
    wrappers = {"base": load_export(base_dir), "added": load_export(added_dir)}
    finite = True
    for wrapper in wrappers.values():
        _, ok = time_rows(wrapper, rows[:WARMUP_ROWS], -100)
        finite = finite and ok
    timings, orders = {"base": [], "added": []}, []
    for repeat in range(REPEATS):
        order = ("base", "added") if repeat % 2 == 0 else ("added", "base")
        orders.append(order)
        for arm in order:
            elapsed, ok = time_rows(wrappers[arm], rows, repeat * 100)
            timings[arm].append(elapsed)
            finite = finite and ok
    return {**timing_summary(timings["base"], timings["added"], finite), "orders": orders,
            "backends": {name: wrapper.engine.backend for name, wrapper in wrappers.items()}}


def choose_core(requested, allowed):
    frequencies = {}
    for core in allowed:
        path = Path(f"/sys/devices/system/cpu/cpu{core}/cpufreq/cpuinfo_max_freq")
        if path.is_file():
            frequencies[core] = int(path.read_text().strip())
    if not frequencies:
        raise ValueError("CPU maximum-frequency topology is unavailable; cannot identify a performance core")
    maximum = max(frequencies.values())
    performance = [core for core, frequency in frequencies.items() if frequency == maximum]
    core = requested if requested is not None else (4 if 4 in performance else min(performance))
    if core not in performance:
        raise ValueError("requested CPU is not an allowed maximum-frequency performance core")
    return core, frequencies


def run(args):
    if args.out.exists() or not args.protocol.is_file():
        raise ValueError("a new receipt path and existing frozen protocol are required")
    hardware = subprocess.check_output(["blade-agents", "hardware"], text=True)
    allowed = sorted(os.sched_getaffinity(0))
    core, frequencies = choose_core(args.core, allowed)
    torch.set_num_threads(1)
    os.sched_setaffinity(0, {core})
    rows = np.random.default_rng(SYNTHETIC_SEED).standard_normal((TIMED_ROWS, 112), dtype=np.float32)
    models = matched_models()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="boundary-bench-", dir=args.out.parent) as temporary:
        directories = {arm: export_submission([model], [1.], Path(temporary) / arm)
                       for arm, model in models.items()}
        exports = {arm: {"config": json.loads((directory / "config.json").read_text()),
                         "model_sha256": digest(directory / "model.npz"),
                         "runtime_sha256": digest(directory / "connectome_engine.py")}
                   for arm, directory in directories.items()}
        parity = {arm: parity_check(model, directories[arm], rows[:1537]) for arm, model in models.items()}
        if not all(value["passed"] for value in parity.values()):
            timing = {}
        else:
            timing = {arm: paired_timings(directories["base"], directories[arm], rows)
                      for arm in ("affine", "layer")}
    gates = {f"{arm}_parity": value["passed"] for arm, value in parity.items()}
    for arm in ("affine", "layer"):
        gates[f"{arm}_time"] = timing.get(arm, {}).get("passed", False)
    result = {"schema_version": 1, "experiment": "r14_boundary_norm", "phase": "feasibility",
              "passed": all(gates.values()), "gates": gates, "parity": parity, "timing": timing,
              "finished_utc": dt.datetime.now(dt.UTC).isoformat(), "protocol_sha256": digest(args.protocol),
              "source_sha256": {name: digest(ROOT / name) for name in SOURCES}, "exports": exports,
              "synthetic_seed": SYNTHETIC_SEED, "synthetic_distribution": "independent standard Gaussian rows",
              "normalizer_initialization": "gamma=1, beta=0; identical ordinary weights and feature statistics",
              "repeats": REPEATS, "warmup_rows_per_wrapper": WARMUP_ROWS, "rows_per_repeat": TIMED_ROWS,
              "sequence_rows": 20_000, "prediction_start": 99, "affinity": sorted(os.sched_getaffinity(0)),
              "allowed_affinity_before": allowed, "cpu_max_khz": frequencies, "hardware": hardware,
              "threads": {name: os.environ.get(name) for name in
                          ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")},
              "limitation": "Synthetic local wrapper cost, not scorer runtime or trained-checkpoint parity."}
    with args.out.open("x") as stream_out:
        json.dump(result, stream_out, indent=2, allow_nan=False)
        stream_out.write("\n")
    print(json.dumps({"passed": result["passed"], "parity": parity, "timing": timing,
                      "out": str(args.out)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/r14_boundary_norm/bench.json")
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--core", type=int)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
