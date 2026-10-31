"""Synthetic full-20k parity, archive size, and paired local CPU latency.

This reports a host-specific ratio, not an EPYC/scorer certificate or model score.
"""
import argparse
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import sys
import subprocess
import tempfile
import time
from types import SimpleNamespace
import zipfile

import numpy as np
import torch

from connectome.model import ModelConfig, SeqModel
from connectome import data
from connectome.data import Split
from audit_probes.evidence_core import moments, score_moments
from architecture.export import export_model
from architecture.model import BranchConfig, DeltaGRU, model_from_checkpoint
from architecture.runtime import PredictionModel
from architecture.evaluation import identity


def time_rows(predictor, rows, seq):
    dp = SimpleNamespace(seq_ix=seq, step_in_seq=0, need_prediction=False, state=rows[0, 0])
    started = time.perf_counter_ns()
    for j, x in enumerate(rows):
        dp.seq_ix = seq*len(rows)+j
        for i, row in enumerate(x):
            dp.step_in_seq, dp.need_prediction, dp.state = i, i >= 99, row
            predictor.predict(dp)
    return (time.perf_counter_ns()-started)/(rows.shape[0]*rows.shape[1])/1000


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--split", choices=("train", "valid"), default="valid")
    p.add_argument("--indices", type=int, nargs="+", default=[0, 1])
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.repeats < 3:
        p.error("at least three paired repeats required")
    a.out.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(838)
    base = SeqModel(ModelConfig())
    model = DeltaGRU(base, BranchConfig(mode="signed")).eval()
    with torch.no_grad():
        base.feat_mean.normal_(0, .05)
        base.feat_std.uniform_(.6, 1.4)
        model.branch.head.weight.normal_(0, .03)
        model.branch.gates.weight.normal_(0, .003)
        model.branch.gates.bias[4:] = 3.
    source = {"kind": "synthetic", "seed": 838}
    yrows, masks = None, None
    if a.checkpoint:
        ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
        if ckpt.get("metadata", {}).get("complete") is not True:
            raise ValueError("actual-checkpoint benchmark requires completed training")
        model = model_from_checkpoint(ckpt).eval()
        if not isinstance(model, DeltaGRU):
            raise ValueError("paired branch benchmark requires a memory-branch checkpoint")
        base = model.base
        if a.data_root:
            data.ROOT = a.data_root.resolve()
        split = Split(a.split)
        ids = np.asarray(a.indices, dtype=np.int64)
        if not len(ids) or len(np.unique(ids)) != len(ids) or ids.min() < 0 or ids.max() >= split.n:
            raise ValueError("unique valid source indices required")
        rows, yrows, masks = split.batch(np.sort(ids))
        if rows.shape[1:] != (20000, 112):
            raise ValueError("trained candidate parity requires full 20k source sequences")
        source = {"kind": "trained checkpoint with supplied Split rows", "checkpoint": identity(a.checkpoint),
                  "split": a.split, "indices": np.sort(ids).tolist(), "seq_ix": split.seq_ix[np.sort(ids)].tolist()}
    else:
        rows = np.random.default_rng(838).normal(0, .2, (1, 20000, 112)).astype(np.float32)
    export_model(model, a.out/"cpu_export")
    solution = a.out/"cpu_export"/"solution.py"
    spec = importlib.util.spec_from_file_location("architecture_feasibility_solution", solution)
    public = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(public)
    cold_started = time.perf_counter()
    full = public.PredictionModel()
    current_init_seconds = time.perf_counter()-cold_started
    child_code = "import time,json; t=time.perf_counter(); from solution import PredictionModel; m=PredictionModel(); print(json.dumps({'seconds':time.perf_counter()-t}))"
    with tempfile.TemporaryDirectory(prefix="architecture_empty_numba_cache_") as cache:
        child_env = dict(os.environ, NUMBA_CACHE_DIR=cache)
        child = subprocess.run([sys.executable, "-c", child_code], cwd=a.out/"cpu_export", env=child_env,
                               capture_output=True, text=True, check=True)
        cold_seconds = float(json.loads(child.stdout.splitlines()[-1])["seconds"])
    base_runtime_cls = sys.modules[type(full.base).__module__].PredictionModel
    baseline = base_runtime_cls(a.out/"cpu_export"/"base")
    x = rows[0]
    x.flags.writeable = False
    # Training tensor is copied deliberately: readonly input arrays are streaming runtime stress only.
    error, parity_scores = 0., []
    for seq, xs in enumerate(rows):
        if not np.isfinite(xs).all():
            raise ValueError("nonfinite parity inputs")
        state, expected = None, []
        with torch.no_grad():
            for start in range(0, len(xs), 1000):
                pred, state = model(torch.from_numpy(xs[None, start:start+1000].copy()), state, diagnostics=True)
                expected.append(pred.numpy()[0])
        expected = np.concatenate(expected)
        actual = []
        for i, row in enumerate(xs):
            pred = full.predict(SimpleNamespace(seq_ix=-seq-1, step_in_seq=i, need_prediction=i>=99, state=row))
            if i >= 99:
                actual.append(pred)
            elif pred is not None:
                raise AssertionError("warmup returned a prediction")
        actual = np.stack(actual)
        if not np.isfinite(expected).all() or not np.isfinite(actual).all() or not np.isfinite(full.memory).all():
            raise ValueError("nonfinite predictions/state; refusing NaN parity")
        error = max(error, float(np.max(np.abs(expected[99:]-actual))))
        if yrows is not None:
            yy, mm = yrows[seq, 99:], masks[seq, 99:].astype(float)
            parity_scores.append([moments(yy, pp, mm) for pp in (expected[99:], actual)])
    if not math.isfinite(error) or error >= 2e-5:
        raise AssertionError(f"full-sequence streaming parity failed: {error}")
    score_error = None
    if parity_scores:
        pair = score_moments(np.asarray(parity_scores).sum(0))
        score_error = float(np.max(np.abs(pair[0]-pair[1])))
        if not math.isfinite(score_error) or score_error >= 1e-7:
            raise AssertionError(f"weighted-Pearson parity failed: {score_error}")
    original_affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    selected_cpu = min(original_affinity) if original_affinity else None
    if original_affinity:
        os.sched_setaffinity(0, {selected_cpu})
    try:
        time_rows(baseline, rows[:, :1000], -10)
        time_rows(full, rows[:, :1000], -10)
        b, s = [], []
        for r in range(a.repeats):
            times = {}
            for name, obj in (("base", baseline), ("signed", full)) if r%2 == 0 else (("signed", full), ("base", baseline)):
                times[name] = time_rows(obj, rows, r)
            b.append(times["base"])
            s.append(times["signed"])
            print(json.dumps({"repeat": r, "base_us_row": b[-1], "signed_us_row": s[-1]}), flush=True)
    finally:
        if original_affinity:
            os.sched_setaffinity(0, original_affinity)
    with zipfile.ZipFile(a.out/"synthetic_export.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted((a.out/"cpu_export").rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                z.write(path, path.relative_to(a.out/"cpu_export"))
    cpu_name = "unknown"
    if Path("/proc/cpuinfo").exists():
        cpu_name = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                         if line.startswith("model name")), "unknown")
    if not np.isfinite(b+s).all() or min(b+s) <= 0:
        raise ValueError("invalid measured timings")
    report = {"status": "HOST FEASIBILITY ONLY; requires independent calibrated EPYC/scorer qualification",
              "source": source, "cold_init_seconds": cold_seconds,
              "cold_init_scope": "fresh Python process; empty temporary NUMBA_CACHE_DIR; timer starts before importing exported solution",
              "initialization_seconds_in_current_process": current_init_seconds,
              "timing_sequence_count": len(rows), "timing_rows_per_repeat": int(rows.shape[0]*rows.shape[1]),
              "timing_indices": source.get("indices", ["synthetic0"]),
              "platform": platform.platform(), "cpu": cpu_name, "pinned_cpu": selected_cpu,
              "python": platform.python_version(), "torch": torch.__version__,
              "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
              "base_parameters": sum(p.numel() for p in base.parameters()),
              "branch_parameters": sum(p.numel() for p in model.branch.parameters()),
              "base_macs_rough": sum(v.numel() for name, v in base.named_parameters() if "weight" in name),
              "branch_macs_rough": sum(v.numel() for name, v in model.branch.named_parameters() if "weight" in name)
                                   +3*model.branch.cfg.heads*model.branch.cfg.width**2,
              "mac_scope": "matrix/vector multiply estimates only; excludes nonlinearities, normalization, memory and Python overhead",
              "full_20k_max_abs_error": error,
              "parity_sequence_count": len(rows), "max_target_metric_parity_error": score_error,
              "final_chunk_diagnostics": model.branch.last_diagnostics,
              "archive_bytes": (a.out/"synthetic_export.zip").stat().st_size,
              "base_us_row": b, "signed_us_row": s, "paired_ratios": (np.array(s)/b).tolist(),
              "median_base_us_row": float(np.median(b)), "median_signed_us_row": float(np.median(s)),
              "median_paired_ratio": float(np.median(np.array(s)/b)),
              "epyc_gate": "run same paired protocol on calibrated scorer/EPYC environment; total incl172s must be<=3300s, archive<=20MB"}
    (a.out/"receipt.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
