"""Deterministic single-core NumPy vs Numba parity and steady-state benchmark harness.

Uses pure-NumPy synthetic weights and input streams (never competition data or
trained checkpoints), pins execution to one performance core with single-thread
math libraries, checks NumPy vs Numba numerical parity against predeclared
tolerances, and separates cold JIT compile, warmup, and 5 steady-state repeats.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "CUDA_VISIBLE_DEVICES": "",
}
for _k, _v in THREAD_ENV.items():
    os.environ[_k] = _v

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from tools.bench_single_core_report import (  # noqa: E402
    DEFAULT_REPEATS,
    PARITY_REL_DENOM_FLOOR,
    PARITY_TOLERANCE_ATOL,
    PARITY_TOLERANCE_RTOL,
    QUIET_LOAD_1M_MAX,
    SEQUENCE_LENGTH,
    SYNTHETIC_SEED,
    WARMUP_STEPS,
    BenchmarkCase,
    build_cases,
    classify_host_load,
    evaluate_parity,
    render_markdown_report,
    sanitize_non_finite,
    summarize_samples,
)


def _read_proc_mem_bytes() -> tuple[int, int]:
    """Read current RSS (VmRSS) and peak RSS (VmHWM / ru_maxrss) in bytes."""
    rss = 0
    hwm = 0
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) * 1024
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1]) * 1024
    ru_max = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    peak = max(hwm, ru_max)
    return rss or peak, peak


def _detect_cpu_topology(requested_core: int | None) -> tuple[int, list[int], dict[int, int]]:
    allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [0]
    freqs: dict[int, int] = {}
    for core in allowed:
        path = Path(f"/sys/devices/system/cpu/cpu{core}/cpufreq/cpuinfo_max_freq")
        if path.is_file():
            freqs[core] = int(path.read_text().strip())
    if freqs:
        max_freq = max(freqs.values())
        pcores = [c for c, f in freqs.items() if f == max_freq]
    else:
        pcores = list(allowed)
    if requested_core is not None:
        if requested_core not in allowed:
            raise ValueError(f"requested core {requested_core} not in allowed affinity {allowed}")
        chosen = requested_core
    else:
        chosen = 4 if 4 in pcores else min(pcores)
    return chosen, pcores, freqs


def _capture_host_snapshot() -> dict:
    loadavg = [round(v, 3) for v in os.getloadavg()] if hasattr(os, "getloadavg") else []
    uptime_out = ""
    if shutil.which("uptime"):
        uptime_out = subprocess.check_output(["uptime"], text=True).strip()
    hw_out = ""
    if shutil.which("blade-agents"):
        proc = subprocess.run(["blade-agents", "hardware"], text=True, capture_output=True, check=False)
        if proc.returncode == 0:
            hw_out = proc.stdout.strip()
    return {
        "captured_utc": dt.datetime.now(dt.UTC).isoformat(),
        "loadavg": loadavg,
        "uptime": uptime_out,
        "blade_agents_hardware": hw_out,
    }


def _git_head() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=False
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in ("numpy", "numba", "llvmlite", "scipy", "psutil"):
        try:
            mod = __import__(name)
            versions[name] = str(getattr(mod, "__version__", "installed"))
        except Exception:  # noqa: BLE001
            versions[name] = "missing"
    return versions


def _load_exported_model(export_dir: Path, requested_backend: str):
    if requested_backend == "numpy":
        sys.modules["numba"] = None  # type: ignore[assignment]
        sys.modules["scipy"] = None  # type: ignore[assignment]
        sys.modules["scipy.linalg"] = None  # type: ignore[assignment]
    elif requested_backend == "numba-loops":
        sys.modules["scipy"] = None  # type: ignore[assignment]
        sys.modules["scipy.linalg"] = None  # type: ignore[assignment]

    t_imp0 = time.perf_counter_ns()
    spec = importlib.util.spec_from_file_location("exported_solution", export_dir / "solution.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {export_dir / 'solution.py'}")
    module = importlib.util.module_from_spec(spec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        spec.loader.exec_module(module)
    import_s = (time.perf_counter_ns() - t_imp0) / 1e9

    t_init0 = time.perf_counter_ns()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        model = module.PredictionModel()
    init_s = (time.perf_counter_ns() - t_init0) / 1e9
    return model, import_s, init_s


def _signatures(model) -> tuple:
    adv = model.engine.advance
    sigs = tuple(getattr(adv, "signatures", ()))
    readout_fn = getattr(model.engine, "apply_readout", None)
    rsigs = tuple(getattr(readout_fn, "signatures", ())) if readout_fn is not None else ()
    return (sigs, rsigs)


def _stream_rows(model, rows: np.ndarray, first_seq_ix: int) -> tuple[np.ndarray, float, bool, bool]:
    n = len(rows)
    out = np.empty((n, 2), dtype=np.float32)
    warmup_ok = True
    t0 = time.perf_counter_ns()
    for idx in range(n):
        seq = first_seq_ix + idx // SEQUENCE_LENGTH
        step = idx % SEQUENCE_LENGTH
        need = step >= WARMUP_STEPS
        val = model.predict(SimpleNamespace(seq_ix=seq, step_in_seq=step, need_prediction=need, state=rows[idx]))
        if not need:
            if val is not None:
                warmup_ok = False
            out[idx] = model.engine.output
        else:
            if val is None or val.shape != (2,) or val.dtype != np.float32:
                warmup_ok = False
            out[idx] = val
    wall_s = (time.perf_counter_ns() - t0) / 1e9
    finite_ok = bool(np.isfinite(out).all())
    return out, wall_s, warmup_ok, finite_ok


def _run_worker(args: argparse.Namespace) -> None:
    if hasattr(os, "sched_setaffinity") and args.core is not None:
        os.sched_setaffinity(0, {args.core})
    export_dir = Path(args.export_dir)
    rows = np.load(args.rows_npy, mmap_mode=None)

    model, import_s, init_s = _load_exported_model(export_dir, args.backend)
    actual_backend = model.engine.backend
    if actual_backend != args.backend:
        raise RuntimeError(f"expected backend {args.backend!r}, got {actual_backend!r}")
    if "torch" in sys.modules:
        raise RuntimeError("runtime unexpectedly imported torch")
    if actual_backend == "numpy" and (
        sys.modules.get("numba") is not None
        or "llvmlite" in sys.modules
        or sys.modules.get("scipy") is not None
    ):
        raise RuntimeError("numpy worker unexpectedly imported numba or scipy")
    if actual_backend == "numba-loops" and sys.modules.get("scipy") is not None:
        raise RuntimeError("numba-loops worker unexpectedly imported scipy")

    sigs_after_init = _signatures(model)
    rss_init, peak_init = _read_proc_mem_bytes()

    cache_dir = Path(os.environ.get("NUMBA_CACHE_DIR", ""))
    cache_files = sum(1 for p in cache_dir.rglob("*") if p.is_file()) if cache_dir.is_dir() else 0

    if args.init_only:
        payload = {
            "backend": actual_backend,
            "import_s": import_s,
            "init_s": init_s,
            "numba_cache_files": cache_files,
            "rss_after_init_mib": rss_init / (1024**2),
            "peak_rss_after_init_mib": peak_init / (1024**2),
        }
        Path(args.worker_out).write_text(json.dumps(payload, indent=2) + "\n")
        return

    # Stage 2: Warmup (strictly separated from init and steady-state repeats).
    warmup_slice = rows[: args.warmup_rows]
    _, warmup_wall_s, warmup_ok_stage, warmup_finite = _stream_rows(model, warmup_slice, first_seq_ix=-1000)
    sigs_after_warmup = _signatures(model)
    no_late_jit_warmup = sigs_after_warmup == sigs_after_init

    # Stage 3: Steady-state repetitions.
    timed_slice = rows[: args.timed_rows]
    wall_samples: list[float] = []
    rps_samples: list[float] = []
    us_samples: list[float] = []
    rss_samples: list[float] = []
    peak_samples: list[float] = []
    rep0_out: np.ndarray | None = None
    all_warmup_ok = warmup_ok_stage
    all_finite = warmup_finite
    no_late_jit_reps = True

    for rep in range(args.repeats):
        out, wall_s, w_ok, f_ok = _stream_rows(model, timed_slice, first_seq_ix=1000 + rep * 100)
        rss_b, peak_b = _read_proc_mem_bytes()
        if _signatures(model) != sigs_after_init:
            no_late_jit_reps = False
        all_warmup_ok = all_warmup_ok and w_ok
        all_finite = all_finite and f_ok
        wall_samples.append(wall_s)
        rps_samples.append(len(timed_slice) / wall_s)
        us_samples.append(wall_s * 1e6 / len(timed_slice))
        rss_samples.append(rss_b / (1024**2))
        peak_samples.append(peak_b / (1024**2))
        if rep == 0:
            rep0_out = out.copy()

    # Contract checks on a compact prefix (sequence reset determinism & causal prefix invariance).
    check_n = min(len(timed_slice), max(WARMUP_STEPS + 40, 150))
    check_rows = rows[:check_n]
    base_out, _, c_w_ok, c_f_ok = _stream_rows(model, check_rows, first_seq_ix=90001)
    repeat_out, _, _, _ = _stream_rows(model, check_rows, first_seq_ix=90002)
    mutated = check_rows.copy()
    split_at = min(check_n - 1, WARMUP_STEPS + 20)
    mutated[split_at:] = mutated[split_at:] * np.float32(-3.0) + np.float32(2.5)
    altered_out, _, _, _ = _stream_rows(model, mutated, first_seq_ix=90003)

    reset_bitwise_ok = base_out.tobytes() == repeat_out.tobytes()
    causal_prefix_ok = base_out[:split_at].tobytes() == altered_out[:split_at].tobytes()
    no_late_jit_all = no_late_jit_warmup and no_late_jit_reps and (_signatures(model) == sigs_after_init)

    if args.save_pred and rep0_out is not None:
        save_n = min(len(rep0_out), args.save_pred_rows) if args.save_pred_rows else len(rep0_out)
        np.save(args.save_pred, rep0_out[:save_n])

    payload = {
        "backend": actual_backend,
        "weight_layout": model.engine.weight_layout,
        "weights_dtype": model.engine.weights_dtype,
        "pinned_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [],
        "init": {
            "import_s": import_s,
            "cold_init_s": init_s,
            "numba_cache_files": cache_files,
            "rss_after_init_mib": rss_init / (1024**2),
            "peak_rss_after_init_mib": peak_init / (1024**2),
        },
        "warmup": {
            "rows": len(warmup_slice),
            "wall_s": warmup_wall_s,
            "no_late_jit": no_late_jit_warmup,
        },
        "steady_state": {
            "repeats": args.repeats,
            "timed_rows": len(timed_slice),
            "wall_s": summarize_samples(wall_samples),
            "rows_per_sec": summarize_samples(rps_samples),
            "us_per_row": summarize_samples(us_samples),
            "rss_mib": summarize_samples(rss_samples),
            "peak_rss_mib": summarize_samples(peak_samples),
        },
        "contract_checks": {
            "warmup_contract_ok": bool(all_warmup_ok and c_w_ok),
            "finite_outputs_ok": bool(all_finite and c_f_ok),
            "sequence_reset_bitwise_ok": bool(reset_bitwise_ok),
            "causal_prefix_bitwise_ok": bool(causal_prefix_ok),
            "no_late_jit_ok": bool(no_late_jit_all),
        },
    }
    Path(args.worker_out).write_text(json.dumps(payload, indent=2) + "\n")


def _invoke_worker(
    *,
    core: int,
    use_taskset: bool,
    export_dir: Path,
    rows_npy: Path,
    backend: str,
    warmup_rows: int,
    timed_rows: int,
    repeats: int,
    cache_dir: Path,
    worker_out: Path,
    save_pred: Path | None = None,
    save_pred_rows: int | None = None,
    init_only: bool = False,
) -> dict:
    cmd: list[str] = []
    if use_taskset:
        cmd.extend(["taskset", "-c", str(core)])
    cmd.extend(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--core",
            str(core),
            "--export-dir",
            str(export_dir),
            "--rows-npy",
            str(rows_npy),
            "--backend",
            backend,
            "--warmup-rows",
            str(warmup_rows),
            "--timed-rows",
            str(timed_rows),
            "--repeats",
            str(repeats),
            "--worker-out",
            str(worker_out),
        ]
    )
    if save_pred is not None:
        cmd.extend(["--save-pred", str(save_pred)])
    if save_pred_rows is not None:
        cmd.extend(["--save-pred-rows", str(save_pred_rows)])
    if init_only:
        cmd.append("--init-only")

    env = os.environ.copy()
    env.update(THREAD_ENV)
    env["NUMBA_CACHE_DIR"] = str(cache_dir)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True, timeout=600)
    return json.loads(worker_out.read_text())


def run_benchmark_suite(args: argparse.Namespace) -> dict:
    from connectome.synthetic_export import export_synthetic_submission, make_synthetic_rows

    core, pcores, freqs = _detect_cpu_topology(args.core)
    use_taskset = shutil.which("taskset") is not None
    cases = build_cases(smoke=args.smoke)

    host_before = _capture_host_snapshot()
    if args.require_quiet and host_before["loadavg"]:
        if host_before["loadavg"][0] > args.quiet_load_max:
            raise SystemExit(
                f"Host is busy (1m load {host_before['loadavg'][0]:.2f} > {args.quiet_load_max:.2f}); "
                "re-run in a quiet window or pass --allow-busy."
            )

    head_rows = args.head_to_head_rows
    full_rows = args.full_seq_rows
    head_warmup = min(args.head_to_head_warmup, head_rows)
    full_warmup = min(args.full_seq_warmup, full_rows)

    timings: list[dict] = []
    parity_entries: list[dict] = []
    speedups: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="f2-single-core-") as tmp:
        tmp_dir = Path(tmp)
        max_rows = max(head_rows, full_rows)
        rows = make_synthetic_rows(max_rows, seed=SYNTHETIC_SEED)
        rows_npy = tmp_dir / "synthetic_rows.npy"
        np.save(rows_npy, rows)

        for case in cases:
            export_dir = export_synthetic_submission(
                list(case.specs),
                list(case.weights),
                tmp_dir / "exports" / case.name,
                seed=case.seed,
                weights_dtype=case.weights_dtype,
                gate_layout=case.gate_layout,
                weight_layout=case.weight_layout,
                include_readout=case.include_readout,
            )
            is_full = case.suite == "full_sequence"
            timed_rows = full_rows if is_full else head_rows
            warmup_rows = full_warmup if is_full else head_warmup
            parity_rows = case.parity_rows_override if case.parity_rows_override else timed_rows
            parity_rows = min(parity_rows, timed_rows)

            pred_paths: dict[str, Path] = {}
            case_results: dict[str, dict] = {}

            for backend in case.timed_backends:
                cache_dir = tmp_dir / "numba_cache" / f"{case.name}_{backend}"
                cache_dir.mkdir(parents=True, exist_ok=True)
                worker_out = tmp_dir / f"{case.name}_{backend}.json"
                pred_path = tmp_dir / f"{case.name}_{backend}.npy"

                result = _invoke_worker(
                    core=core,
                    use_taskset=use_taskset,
                    export_dir=export_dir,
                    rows_npy=rows_npy,
                    backend=backend,
                    warmup_rows=warmup_rows,
                    timed_rows=timed_rows,
                    repeats=args.repeats,
                    cache_dir=cache_dir,
                    worker_out=worker_out,
                    save_pred=pred_path,
                    save_pred_rows=parity_rows,
                )

                cached_init_s: float | None = None
                cache_delta_s: float | None = None
                if backend != "numpy":
                    cached_out = tmp_dir / f"{case.name}_{backend}_cached.json"
                    cached = _invoke_worker(
                        core=core,
                        use_taskset=use_taskset,
                        export_dir=export_dir,
                        rows_npy=rows_npy,
                        backend=backend,
                        warmup_rows=1,
                        timed_rows=1,
                        repeats=1,
                        cache_dir=cache_dir,
                        worker_out=cached_out,
                        init_only=True,
                    )
                    cached_init_s = cached["init_s"]
                    cache_delta_s = result["init"]["cold_init_s"] - cached_init_s

                result["init"]["cached_init_s"] = cached_init_s
                result["init"]["cache_delta_s"] = cache_delta_s

                record = {
                    "suite": case.suite,
                    "case": case.name,
                    "backend": backend,
                    "weights_dtype": case.weights_dtype,
                    "gate_layout": case.gate_layout,
                    "weight_layout": result["weight_layout"],
                    "timed_rows": timed_rows,
                    "notes": case.notes,
                    **result,
                }
                timings.append(record)
                case_results[backend] = record
                pred_paths[backend] = pred_path

            # Ensure NumPy reference predictions exist for parity even on full-sequence cases.
            if "numpy" not in pred_paths:
                np_cache = tmp_dir / "numba_cache" / f"{case.name}_numpy_parity"
                np_cache.mkdir(parents=True, exist_ok=True)
                np_out = tmp_dir / f"{case.name}_numpy_parity.json"
                np_pred = tmp_dir / f"{case.name}_numpy_parity.npy"
                _invoke_worker(
                    core=core,
                    use_taskset=use_taskset,
                    export_dir=export_dir,
                    rows_npy=rows_npy,
                    backend="numpy",
                    warmup_rows=min(20, parity_rows),
                    timed_rows=parity_rows,
                    repeats=1,
                    cache_dir=np_cache,
                    worker_out=np_out,
                    save_pred=np_pred,
                    save_pred_rows=parity_rows,
                )
                pred_paths["numpy"] = np_pred

            ref_preds = np.load(pred_paths["numpy"])
            for cand_backend in case.parity_backends:
                cand_preds = np.load(pred_paths[cand_backend])
                parity = evaluate_parity(
                    ref_preds,
                    cand_preds,
                    atol=args.atol,
                    rtol=args.rtol,
                    rel_denom_floor=PARITY_REL_DENOM_FLOOR,
                )
                checks = case_results[cand_backend]["contract_checks"]
                all_checks_ok = all(checks.values())
                parity_record = {
                    "case": case.name,
                    "suite": case.suite,
                    "reference_backend": "numpy",
                    "candidate_backend": cand_backend,
                    "weights_dtype": case.weights_dtype,
                    "gate_layout": case.gate_layout,
                    **parity,
                    "contract_checks": checks,
                    "passed": bool(parity["passed"] and all_checks_ok),
                }
                parity_entries.append(parity_record)

                if "numpy" in case_results and cand_backend in case_results:
                    base_rps = case_results["numpy"]["steady_state"]["rows_per_sec"]["median"]
                    cand_rps = case_results[cand_backend]["steady_state"]["rows_per_sec"]["median"]
                    speedups.append(
                        {
                            "case": case.name,
                            "baseline_backend": "numpy",
                            "candidate_backend": cand_backend,
                            "speedup_median_rps": cand_rps / base_rps,
                            "max_abs_diff": parity["max_abs_diff"],
                        }
                    )

    host_after = _capture_host_snapshot()
    load_before = host_before["loadavg"][0] if host_before["loadavg"] else 0.0
    load_after = host_after["loadavg"][0] if host_after["loadavg"] else 0.0
    load_status = classify_host_load(load_before, load_after, quiet_threshold=args.quiet_load_max)

    all_passed = all(p["passed"] for p in parity_entries) and all(
        all(t["contract_checks"].values()) for t in timings
    )

    report = {
        "schema_version": 1,
        "synthetic_disclaimer": (
            "All benchmark inputs, model weights, normalization vectors, and readout heads are "
            "deterministic synthetic fixtures (is_synthetic=true). Do not attribute these numbers "
            "to historic competition accuracy or official scorer runtime."
        ),
        "is_synthetic": True,
        "synthetic_seed": SYNTHETIC_SEED,
        "finished_utc": dt.datetime.now(dt.UTC).isoformat(),
        "repeats": args.repeats,
        "all_passed": all_passed,
        "predeclared_tolerances": {
            "atol": args.atol,
            "rtol": args.rtol,
            "rel_denom_floor": PARITY_REL_DENOM_FLOOR,
        },
        "environment": {
            "git_head": _git_head(),
            "python_version": sys.version.split()[0],
            "python_executable": sys.executable,
            "packages": _package_versions(),
            "pinned_core": core,
            "pcores": pcores,
            "cpu_max_khz": {str(k): v for k, v in freqs.items()},
            "taskset_used": use_taskset,
            "thread_env": dict(THREAD_ENV),
        },
        "host_load": {
            "before": host_before,
            "after": host_after,
            **load_status,
        },
        "parity": parity_entries,
        "timings": timings,
        "speedups": speedups,
        "quiet_window_rerun_command": "./scripts/rerun_single_core_bench.sh",
    }

    report = sanitize_non_finite(report)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(render_markdown_report(report))

    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=int, default=None, help="CPU core ID to pin (default: P-core 4).")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--head-to-head-rows", type=int, default=2000)
    parser.add_argument("--head-to-head-warmup", type=int, default=200)
    parser.add_argument("--full-seq-rows", type=int, default=SEQUENCE_LENGTH)
    parser.add_argument("--full-seq-warmup", type=int, default=1000)
    parser.add_argument("--atol", type=float, default=PARITY_TOLERANCE_ATOL)
    parser.add_argument("--rtol", type=float, default=PARITY_TOLERANCE_RTOL)
    parser.add_argument("--quiet-load-max", type=float, default=QUIET_LOAD_1M_MAX)
    parser.add_argument("--require-quiet", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run compact 2-case smoke benchmark.")
    parser.add_argument("--json-out", type=Path, default=ROOT / "benchmarks/single_core_parity_bench.json")
    parser.add_argument("--md-out", type=Path, default=ROOT / "benchmarks/single_core_parity_bench.md")
    # Internal worker arguments.
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--export-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--rows-npy", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--backend", type=str, help=argparse.SUPPRESS)
    parser.add_argument("--warmup-rows", type=int, default=200, help=argparse.SUPPRESS)
    parser.add_argument("--timed-rows", type=int, default=2000, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--save-pred", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--save-pred-rows", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--init-only", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.worker:
        _run_worker(args)
        return 0
    if args.smoke:
        if args.head_to_head_rows == 2000:
            args.head_to_head_rows = 200
        if args.head_to_head_warmup == 200:
            args.head_to_head_warmup = 40
        if args.full_seq_rows == SEQUENCE_LENGTH:
            args.full_seq_rows = 400
        if args.full_seq_warmup == 1000:
            args.full_seq_warmup = 50
    report = run_benchmark_suite(args)
    summary = {
        "all_passed": report["all_passed"],
        "timing_cleanliness": report["host_load"]["timing_cleanliness"],
        "quiet_window_rerun_needed": report["host_load"]["quiet_window_rerun_needed"],
        "loadavg_before": report["host_load"]["before"]["loadavg"],
        "loadavg_after": report["host_load"]["after"]["loadavg"],
        "json_out": str(args.json_out) if args.json_out else None,
        "md_out": str(args.md_out) if args.md_out else None,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
