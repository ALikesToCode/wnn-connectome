"""Frozen synthetic parity and fresh-process CPU gate for local attention."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _name in THREAD_VARIABLES:
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "RESEARCH_20261030_LOCAL_ATTENTION.md"
PROTOCOL_SHA256 = "58f8907c4458afe4495df7a4ce773b3b15d040bc94c7cb11045d587a82e6c3b6"
COHORT = ROOT / "runs/r12_input_pretraining/cohort.json"
COHORT_SHA256 = "9303d3ac3c62535ced248ba07cb256e8302847d55b2e09166dbb534d2f78c7b7"
STATISTICS = ROOT / "runs/r12_input_pre_s0/initial.pt"
TRAIN_INPUTS = ROOT / "data/train/X.npy"
SOURCES = ("connectome/local_attention.py", "connectome/local_attention_cpu.py",
           "scripts/local_attention_bench.py", "connectome/engine.py",
           "connectome/export.py", "connectome/model.py", "tools/utils.py")
REPEATS, SEQUENCES, ROWS, SYNTHETIC_SEED = 3, 20, 20_000, 2026103018


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            value.update(block)
    return value.hexdigest()


def save_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def timing_summary(baseline, attention, rss_bytes, finite=True):
    baseline, attention, rss = (np.asarray(values, float) for values in (baseline, attention, rss_bytes))
    if (baseline.shape != (REPEATS,) or attention.shape != (REPEATS,)
            or not np.isfinite(baseline).all() or not np.isfinite(attention).all()
            or (baseline <= 0).any() or (attention <= 0).any()
            or rss.ndim != 1 or not rss.size or not np.isfinite(rss).all() or (rss <= 0).any()):
        raise ValueError("three finite positive paired latencies and positive RSS measurements required")
    ratios = attention / baseline
    projected = 172 + (1541 - 172) * float(ratios.max())
    stressed = 1.1 * projected
    gates = {"projected_at_most_55_minutes": projected <= 55 * 60,
             "stress_below_60_minutes": stressed < 60 * 60,
             "rss_below_12_gib": bool(rss.max() < 12 * 1024**3),
             "finite_outputs": bool(finite)}
    return {"baseline_us": baseline.tolist(), "attention_us": attention.tolist(),
            "paired_ratios": ratios.tolist(), "max_paired_ratio": float(ratios.max()),
            "projected_seconds": projected, "stress_seconds": stressed,
            "maximum_rss_bytes": int(rss.max()), "gates": gates, "passed": all(gates.values())}


def _added_arrays(model):
    from connectome.local_attention_cpu import ADDED_SHAPES
    state = model.state_dict()
    return {name: state[name].detach().cpu().numpy().copy() for name, _ in ADDED_SHAPES}


def prepare_models(scratch):
    import torch

    from connectome.export import export_submission
    from connectome.local_attention import LocalAttentionModel
    from connectome.model import ModelConfig, SeqModel

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    model = LocalAttentionModel("attention", seed=0).eval()
    statistics = torch.load(STATISTICS, map_location="cpu", weights_only=False)["state_dict"]
    with torch.no_grad():
        for name in ("feat_mean", "feat_std"):
            value = statistics[name]
            if value.shape != (224,) or not torch.isfinite(value).all():
                raise ValueError("invalid fitting-only statistics")
            getattr(model, name).copy_(value)
        if not (model.feat_std > 0).all():
            raise ValueError("feature standard deviations must be positive")
        model.out_proj.weight.copy_(torch.linspace(-.5, .5, 64).reshape(2, 32))
        model.age_bias.copy_(torch.linspace(-.3, .3, 256).reshape(2, 128))
    checkpoint = scratch / "synthetic.pt"
    torch.save({"config": model.cfg.to_json(), "state_dict": model.state_dict(),
                "arm": "attention", "seed": 0, "synthetic_only": True}, checkpoint)
    base = SeqModel(ModelConfig()).eval()
    base.load_state_dict({name: model.state_dict()[name] for name in base.state_dict()}, strict=True)
    export = export_submission([base], [1.], scratch / "base", "fp32")
    branch = scratch / "branch.npz"
    np.savez(branch, **_added_arrays(model))
    return model, {"checkpoint": str(checkpoint), "export": str(export), "branch": str(branch),
                   "ordinary_parameter_count": sum(p.numel() for p in base.parameters()),
                   "attention_parameter_count": sum(p.numel() for p in model.parameters())}


def prepare_inputs(scratch):
    if digest(COHORT) != COHORT_SHA256:
        raise ValueError("fixed cohort digest changed")
    cohort = json.loads(COHORT.read_text())
    ids = cohort["fit_ids"][:REPEATS * SEQUENCES]
    if len(ids) != REPEATS * SEQUENCES or len(set(ids)) != len(ids):
        raise ValueError("the first sixty fitting sequences must be distinct")
    source = np.load(TRAIN_INPUTS, mmap_mode="r", allow_pickle=False)
    if source.shape != (cohort["n_train"], ROWS, 112) or source.dtype != np.float32:
        raise ValueError("training inputs must have the frozen sequence format")
    inputs = []
    for repeat in range(REPEATS):
        selected = ids[repeat * SEQUENCES:(repeat + 1) * SEQUENCES]
        path = scratch / f"inputs-{repeat}.npy"
        rows = source[selected]
        if not np.isfinite(rows).all():
            raise ValueError("nonfinite training inputs")
        np.save(path, rows)
        inputs.append({"path": str(path), "fit_ids": selected, "sha256": digest(path),
                       "row_bytes_sha256": hashlib.sha256(rows.tobytes()).hexdigest()})
    return inputs


def parity_check(model, prepared):
    import torch

    from connectome.engine import PredictionModel
    from connectome.local_attention_cpu import (
        LocalAttentionCPU,
        LocalAttentionPredictionModel,
    )
    from tools.utils import DataPoint

    wrapper = LocalAttentionPredictionModel(PredictionModel(prepared["export"]),
                                          LocalAttentionCPU(_added_arrays(model)))
    rng = np.random.default_rng(SYNTHETIC_SEED)
    mean, std = model.feat_mean[:112].numpy(), model.feat_std[:112].numpy()
    sequences = []
    for sequence in range(2):
        rows = rng.standard_normal((ROWS, 112), dtype=np.float32) * std + mean
        expected, state = [], None
        with torch.inference_mode():
            for start in range(0, ROWS, 1000):
                prediction, state = model(torch.from_numpy(rows[None, start:start + 1000]), state)
                expected.append(prediction[0].numpy())
        expected = np.concatenate(expected)
        actual = np.empty((ROWS, 2), np.float32)
        warmup = True
        for index, row in enumerate(rows):
            output = wrapper.predict(DataPoint(sequence, index, index >= 99, row))
            warmup = warmup and ((output is None) == (index < 99))
            actual[index] = wrapper.engine.output
        error = float(np.max(np.abs(expected - actual)))
        finite = bool(np.isfinite(expected).all() and np.isfinite(actual).all())
        sequences.append({"sequence": sequence, "rows": ROWS, "max_abs_error": error,
                          "finite": finite, "warmup_contract": warmup,
                          "input_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
                          "passed": finite and warmup and error <= 2e-5})
    return {"passed": all(record["passed"] for record in sequences), "sequences": sequences,
            "tolerance": 2e-5, "synthetic_seed": SYNTHETIC_SEED,
            "nonzero_output_weights": True, "nonzero_age_bias": True,
            "reference": "FP32 CPU PyTorch, 1000-row chunks with carried state"}


def _verify_files(manifest):
    for path, expected in manifest["file_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"frozen input changed: {path}")


def worker(args):
    manifest = json.loads(args.worker.read_text())
    if sorted(os.sched_getaffinity(0)) != [4]:
        raise ValueError("workers require exclusive process affinity to core 4")
    _verify_files(manifest)
    cache = Path(os.environ["NUMBA_CACHE_DIR"])
    cache_empty_before = not any(cache.iterdir())
    if args.empty_cache and not cache_empty_before:
        raise ValueError("the isolated initialization cache is not empty")
    prepared = manifest["prepared"]
    rows = np.load(manifest["inputs"][args.repeat]["path"], mmap_mode="r", allow_pickle=False)
    initialized = time.perf_counter()
    from connectome.engine import PredictionModel
    from connectome.local_attention_cpu import (
        LocalAttentionCPU,
        LocalAttentionPredictionModel,
    )
    from tools.utils import DataPoint
    model = PredictionModel(prepared["export"])
    if args.arm == "attention":
        with np.load(prepared["branch"], allow_pickle=False) as archive:
            branch = LocalAttentionCPU(dict(archive))
        model = LocalAttentionPredictionModel(model, branch)
    initialization = time.perf_counter() - initialized
    outputs = np.empty((SEQUENCES, ROWS, 2), np.float32)
    started = time.perf_counter()
    if not args.initialize_only:
        for sequence, values in enumerate(rows):
            for index, row in enumerate(values):
                prediction = model.predict(DataPoint(sequence, index, index >= 99, row))
                outputs[sequence, index] = model.engine.output if prediction is None else prediction
    wall = time.perf_counter() - started
    finite = True if args.initialize_only else bool(np.isfinite(outputs).all())
    result = {"arm": args.arm, "repeat": args.repeat, "pid": os.getpid(),
              "initialization_seconds": initialization, "wall_seconds": wall,
              "initialization_plus_stream_seconds": initialization + wall,
              "latency_us": None if args.initialize_only else wall * 1e6 / (SEQUENCES * ROWS),
              "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "finite_outputs": finite,
              "initialize_only": args.initialize_only, "empty_numba_cache": args.empty_cache,
              "cache_empty_before_initialization": cache_empty_before,
              "affinity": sorted(os.sched_getaffinity(0)), "backend": model.engine.backend,
              "threads": {name: os.environ[name] for name in THREAD_VARIABLES},
              "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
              "manifest_sha256": digest(args.worker), "input_sha256": digest(manifest["inputs"][args.repeat]["path"])}
    save_json(args.receipt, result)


def launch_worker(manifest, out, arm, repeat, cache, initialize_only=False):
    name = "empty-cache" if initialize_only else f"repeat-{repeat}-{arm}"
    receipt, log = out / f"{name}.json", out / f"{name}.log"
    command = [sys.executable, "-m", "scripts.local_attention_bench", "--worker", str(manifest),
               "--arm", arm, "--repeat", str(repeat), "--receipt", str(receipt)]
    if initialize_only:
        command += ["--initialize-only", "--empty-cache"]
    environment = {**os.environ, "NUMBA_CACHE_DIR": str(cache)}
    start = time.perf_counter()
    with log.open("x") as stream:
        result = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                timeout=900, check=False)
    if result.returncode:
        raise RuntimeError(f"worker {name} exited {result.returncode}; see {log}")
    record = json.loads(receipt.read_text())
    record["process_wall_seconds"] = time.perf_counter() - start
    record["receipt"] = str(receipt)
    return record


def execute_gate(args, out, scratch, hardware):
    if digest(PROTOCOL) != PROTOCOL_SHA256:
        raise ValueError("fixed protocol digest changed")
    os.sched_setaffinity(0, {4})
    model, prepared = prepare_models(scratch)
    inputs = prepare_inputs(scratch)
    files = [PROTOCOL, COHORT, STATISTICS, *[ROOT / name for name in SOURCES],
             Path(prepared["checkpoint"]), Path(prepared["branch"]),
             *Path(prepared["export"]).iterdir(), *[Path(item["path"]) for item in inputs]]
    manifest = {"protocol_sha256": digest(PROTOCOL), "cohort_sha256": digest(COHORT),
                "source_sha256": {name: digest(ROOT / name) for name in SOURCES},
                "prepared": prepared, "inputs": inputs, "file_sha256": {str(path): digest(path) for path in files},
                "training_input_source": str(TRAIN_INPUTS), "rows_per_sequence": ROWS,
                "sequences_per_repeat": SEQUENCES, "repeats": REPEATS,
                "model_recipe": "seed0 ordinary weights; fitting-only feature buffers; fixed nonzero diagnostic output/age weights",
                "hardware": hardware}
    manifest_path = out / "provenance.json"
    save_json(manifest_path, manifest)
    parity = parity_check(model, prepared)
    save_json(out / "parity.json", parity)
    if not parity["passed"]:
        return {"passed": False, "gates": {"synthetic_parity": False}, "parity": parity, **manifest}
    cache = scratch / "warm-numba-cache"
    empty_cache = scratch / "empty-numba-cache"
    cache.mkdir()
    empty_cache.mkdir()
    # This isolated cache starts empty and is never reused by the paired trials.
    cold = launch_worker(manifest_path, out, "attention", 0, empty_cache, initialize_only=True)
    # The first measured worker includes its own initialization; stream timing is separate.
    records, orders = [], []
    for repeat in range(REPEATS):
        order = ("base", "attention") if repeat % 2 == 0 else ("attention", "base")
        orders.append(order)
        for arm in order:
            records.append(launch_worker(manifest_path, out, arm, repeat, cache))
    baseline = [record["latency_us"] for record in records if record["arm"] == "base"]
    attention = [record["latency_us"] for record in records if record["arm"] == "attention"]
    timing = timing_summary(baseline, attention, [record["peak_rss_bytes"] for record in [*records, cold]],
                            finite=all(record["finite_outputs"] for record in records))
    _verify_files(manifest)
    gates = {"synthetic_parity": parity["passed"], **timing["gates"]}
    return {"passed": all(gates.values()), "gates": gates, "parity": parity, "timing": timing,
            "workers": records, "empty_cache_trial": cold, "orders": orders, **manifest}


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("summary.json", "provenance.json", "parity.json")):
        raise FileExistsError("runtime receipts already exist; preserve the first gate outcome")
    hardware = subprocess.check_output(["blade-agents", "hardware"], text=True)
    started = dt.datetime.now(dt.UTC).isoformat()
    try:
        with tempfile.TemporaryDirectory(prefix=".scratch-", dir=out) as temporary:
            result = execute_gate(args, out, Path(temporary), hardware)
    except Exception as error:
        result = {"passed": False, "gates": {"completed": False}, "error": f"{type(error).__name__}: {error}",
                  "protocol_sha256": digest(PROTOCOL), "hardware": hardware}
        save_json(out / "summary.json", {"started_utc": started, "finished_utc": dt.datetime.now(dt.UTC).isoformat(), **result})
        raise
    result.update(started_utc=started, finished_utc=dt.datetime.now(dt.UTC).isoformat(),
                  limitation="Intel-to-AMD scorer projection is an estimate; no accuracy or production eligibility claim")
    save_json(out / "summary.json", result)
    print(json.dumps({"passed": result["passed"], "gates": result["gates"], "receipt": str(out / "summary.json")}), flush=True)
    return 0 if result["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/r17_local_attention/runtime")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--arm", choices=("base", "attention"), default="attention", help=argparse.SUPPRESS)
    parser.add_argument("--repeat", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--receipt", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--initialize-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--empty-cache", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
