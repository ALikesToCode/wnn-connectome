"""Case definitions, aggregation helpers, and Markdown rendering for single-core benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from connectome.synthetic_export import SyntheticMemberSpec

SYNTHETIC_SEED = 20261221
PARITY_TOLERANCE_ATOL = 1e-4
PARITY_TOLERANCE_RTOL = 1e-3
PARITY_REL_DENOM_FLOOR = 1e-6
QUIET_LOAD_1M_MAX = 2.0
DEFAULT_REPEATS = 5
SEQUENCE_LENGTH = 20_000
WARMUP_STEPS = 99


@dataclass(frozen=True)
class BenchmarkCase:
    """Declarative specification for one deterministic synthetic parity/benchmark case."""

    name: str
    suite: str  # "head_to_head" | "full_sequence"
    specs: tuple[SyntheticMemberSpec, ...]
    weights: tuple[float, ...]
    seed: int
    weights_dtype: str = "fp32"
    gate_layout: str = "separate"
    weight_layout: str = "auto"
    include_readout: bool = False
    timed_backends: tuple[str, ...] = ("numpy", "numba-blas")
    parity_backends: tuple[str, ...] = ("numba-blas",)
    parity_rows_override: int | None = None
    notes: str = ""


def build_cases(smoke: bool = False) -> list[BenchmarkCase]:
    """Return the deterministic synthetic case catalog."""
    from connectome.synthetic_export import SyntheticMemberSpec

    gru128 = SyntheticMemberSpec(
        rnn="gru",
        feat_diff=True,
        ema_alphas=(0.1, 0.01),
        d_in=128,
        in_act="silu",
        hidden=128,
        layers=2,
        residual=False,
        head_hidden=0,
        out_scale=1.0,
    )
    lstm128 = SyntheticMemberSpec(
        rnn="lstm",
        feat_diff=True,
        ema_alphas=(0.1, 0.01),
        d_in=128,
        in_act="silu",
        hidden=128,
        layers=2,
        residual=True,
        head_hidden=32,
        head_act="tanh",
        out_scale=1.0,
    )
    gru128_ln = SyntheticMemberSpec(
        rnn="gru",
        feat_diff=True,
        ema_alphas=(0.1, 0.01),
        d_in=128,
        in_act="silu",
        hidden=128,
        layers=2,
        residual=True,
        boundary_norm="layer",
    )
    lstm64_aff = SyntheticMemberSpec(
        rnn="lstm",
        feat_diff=True,
        ema_alphas=(0.1,),
        d_in=64,
        in_act="relu",
        hidden=64,
        layers=2,
        residual=False,
        head_hidden=32,
        head_act="silu",
        boundary_norm="affine",
    )

    if smoke:
        return [
            BenchmarkCase(
                name="gru128_fp32_separate",
                suite="head_to_head",
                specs=(gru128,),
                weights=(1.0,),
                seed=SYNTHETIC_SEED + 1,
                weights_dtype="fp32",
                gate_layout="separate",
                weight_layout="in_out",
                timed_backends=("numpy", "numba-blas"),
                parity_backends=("numba-blas",),
                notes="Synthetic 2-layer GRU128 FP32 separate gates (smoke).",
            ),
            BenchmarkCase(
                name="gru128_bf16_fused_fullseq",
                suite="full_sequence",
                specs=(gru128,),
                weights=(1.0,),
                seed=SYNTHETIC_SEED + 2,
                weights_dtype="bf16",
                gate_layout="fused",
                weight_layout="out_in",
                timed_backends=("numba-bf16",),
                parity_backends=("numba-bf16",),
                parity_rows_override=120,
                notes="Synthetic 2-layer GRU128 BF16 fused gates (smoke).",
            ),
        ]

    return [
        BenchmarkCase(
            name="gru128_fp32_separate",
            suite="head_to_head",
            specs=(gru128,),
            weights=(1.0,),
            seed=SYNTHETIC_SEED + 1,
            weights_dtype="fp32",
            gate_layout="separate",
            weight_layout="in_out",
            timed_backends=("numpy", "numba-blas", "numba-loops"),
            parity_backends=("numba-blas", "numba-loops"),
            notes="Synthetic 2-layer GRU128 FP32 (in_out, separate gates): NumPy vs Numba-BLAS vs Numba-loops.",
        ),
        BenchmarkCase(
            name="lstm128_fp32_separate",
            suite="head_to_head",
            specs=(lstm128,),
            weights=(1.0,),
            seed=SYNTHETIC_SEED + 2,
            weights_dtype="fp32",
            gate_layout="separate",
            weight_layout="in_out",
            timed_backends=("numpy", "numba-blas"),
            parity_backends=("numba-blas",),
            notes="Synthetic 2-layer LSTM128 FP32 with residual + MLP head.",
        ),
        BenchmarkCase(
            name="gru128_bf16_separate",
            suite="head_to_head",
            specs=(gru128,),
            weights=(1.0,),
            seed=SYNTHETIC_SEED + 3,
            weights_dtype="bf16",
            gate_layout="separate",
            weight_layout="out_in",
            timed_backends=("numpy", "numba-bf16"),
            parity_backends=("numba-bf16",),
            notes="Synthetic 2-layer GRU128 BF16 (out_in, separate gates): NumPy dequantized vs Numba-BF16.",
        ),
        BenchmarkCase(
            name="gru128_int8_separate",
            suite="head_to_head",
            specs=(gru128,),
            weights=(1.0,),
            seed=SYNTHETIC_SEED + 4,
            weights_dtype="int8",
            gate_layout="separate",
            weight_layout="out_in",
            timed_backends=("numpy", "numba-int8"),
            parity_backends=("numba-int8",),
            notes="Synthetic 2-layer GRU128 INT8 (out_in, separate gates): NumPy dequantized vs Numba-INT8.",
        ),
        BenchmarkCase(
            name="gru128_fp32_fullseq",
            suite="full_sequence",
            specs=(gru128,),
            weights=(1.0,),
            seed=SYNTHETIC_SEED + 1,
            weights_dtype="fp32",
            gate_layout="separate",
            weight_layout="in_out",
            timed_backends=("numba-blas",),
            parity_backends=("numba-blas",),
            parity_rows_override=300,
            notes="Synthetic 2-layer GRU128 FP32 full 20,000-row sequence throughput (Numba-BLAS).",
        ),
        BenchmarkCase(
            name="gru128_bf16_fused_fullseq",
            suite="full_sequence",
            specs=(gru128,),
            weights=(1.0,),
            seed=SYNTHETIC_SEED + 5,
            weights_dtype="bf16",
            gate_layout="fused",
            weight_layout="out_in",
            timed_backends=("numba-bf16",),
            parity_backends=("numba-bf16",),
            parity_rows_override=150,
            notes="Synthetic 2-layer GRU128 BF16 fused gates; parity exercises pure-Python _matvec_fused_fp32.",
        ),
        BenchmarkCase(
            name="gru128_int8_fused_fullseq",
            suite="full_sequence",
            specs=(gru128,),
            weights=(1.0,),
            seed=SYNTHETIC_SEED + 6,
            weights_dtype="int8",
            gate_layout="fused",
            weight_layout="out_in",
            timed_backends=("numba-int8",),
            parity_backends=("numba-int8",),
            parity_rows_override=150,
            notes="Synthetic 2-layer GRU128 INT8 fused gates; parity exercises pure-Python _matvec_fused_fp32.",
        ),
        BenchmarkCase(
            name="ensemble2_boundary_readout_fp32_fullseq",
            suite="full_sequence",
            specs=(gru128_ln, lstm64_aff),
            weights=(0.6, 0.4),
            seed=SYNTHETIC_SEED + 7,
            weights_dtype="fp32",
            gate_layout="separate",
            weight_layout="out_in",
            include_readout=True,
            timed_backends=("numba-blas",),
            parity_backends=("numba-blas",),
            parity_rows_override=300,
            notes="Synthetic 2-member ensemble (GRU128 layer-norm + LSTM64 affine-norm) + conditional readout head.",
        ),
    ]


def summarize_samples(values: list[float]) -> dict:
    """Compute median, min, and max over positive finite samples."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("samples must be a nonempty sequence of finite numbers")
    return {
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "samples": [float(v) for v in arr],
    }


def evaluate_parity(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    atol: float = PARITY_TOLERANCE_ATOL,
    rtol: float = PARITY_TOLERANCE_RTOL,
    rel_denom_floor: float = PARITY_REL_DENOM_FLOOR,
    warmup_steps: int = WARMUP_STEPS,
) -> dict:
    """Compare Numba candidate outputs against NumPy reference with predeclared tolerances."""
    ref = np.asarray(reference, dtype=np.float32)
    cand = np.asarray(candidate, dtype=np.float32)
    if ref.shape != cand.shape or ref.ndim != 2 or ref.shape[1] != 2:
        raise ValueError(f"incompatible output shapes: {ref.shape} vs {cand.shape}")
    finite_ref = bool(np.isfinite(ref).all())
    finite_cand = bool(np.isfinite(cand).all())
    if not (finite_ref and finite_cand):
        return {
            "passed": False,
            "finite_reference": finite_ref,
            "finite_candidate": finite_cand,
            "rows": int(ref.shape[0]),
            "scored_rows": max(0, int(ref.shape[0]) - warmup_steps),
            "atol": float(atol),
            "rtol": float(rtol),
            "rel_denom_floor": float(rel_denom_floor),
            "max_abs_diff": float("inf"),
            "max_rel_diff": float("inf"),
            "max_allclose_ratio": float("inf"),
            "scored_max_abs_diff": float("inf"),
            "scored_max_rel_diff": float("inf"),
        }

    abs_diff = np.abs(cand.astype(np.float64) - ref.astype(np.float64))
    ref_abs = np.abs(ref.astype(np.float64))
    rel_diff = abs_diff / np.maximum(ref_abs, rel_denom_floor)
    allclose_ratio = abs_diff / (atol + rtol * ref_abs)

    scored_slice = slice(warmup_steps, None) if ref.shape[0] > warmup_steps else slice(0, ref.shape[0])
    passed = bool(np.allclose(cand, ref, rtol=rtol, atol=atol))
    return {
        "passed": passed,
        "finite_reference": True,
        "finite_candidate": True,
        "rows": int(ref.shape[0]),
        "scored_rows": max(0, int(ref.shape[0]) - warmup_steps),
        "atol": float(atol),
        "rtol": float(rtol),
        "rel_denom_floor": float(rel_denom_floor),
        "max_abs_diff": float(np.max(abs_diff)),
        "max_rel_diff": float(np.max(rel_diff)),
        "max_allclose_ratio": float(np.max(allclose_ratio)),
        "scored_max_abs_diff": float(np.max(abs_diff[scored_slice])),
        "scored_max_rel_diff": float(np.max(rel_diff[scored_slice])),
    }


def classify_host_load(
    load1_before: float,
    load1_after: float,
    *,
    quiet_threshold: float = QUIET_LOAD_1M_MAX,
) -> dict:
    """Classify timing cleanliness from pre- and post-run 1-minute host load averages."""
    peak_load1 = max(float(load1_before), float(load1_after))
    is_quiet = peak_load1 <= quiet_threshold
    return {
        "quiet_load_1m_threshold": float(quiet_threshold),
        "peak_load_1m": peak_load1,
        "timing_cleanliness": "quiet_window" if is_quiet else "busy_host_verification_only",
        "quiet_window_rerun_needed": not is_quiet,
    }


def sanitize_non_finite(value):
    """Replace non-finite floats recursively with None for strict JSON serialization."""
    if isinstance(value, dict):
        return {k: sanitize_non_finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_non_finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _fmt_sci(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "non-finite"
    return f"{value:.3e}"


def render_markdown_report(report: dict) -> str:
    """Render a concise, evidence-backed Markdown summary from the JSON artifact."""
    env = report["environment"]
    load = report["host_load"]
    tol = report["predeclared_tolerances"]
    lines = [
        "# Single-Core NumPy vs Numba Parity & Benchmark Summary (Synthetic Fixtures)",
        "",
        "> **Synthetic data notice:** All inputs, weights, normalization statistics, and readout",
        "> parameters are deterministic synthetic arrays (`is_synthetic: true`). Throughput and",
        "> parity metrics validate CPU runtime behavior only and **never** represent historic",
        "> competition accuracy or official scorer runtime.",
        "",
        "## Execution Environment & Timing Cleanliness",
        "",
        f"- **Timestamp (UTC):** `{report['finished_utc']}`",
        f"- **Git HEAD:** `{env['git_head']}`",
        f"- **Python / Packages:** Python `{env['python_version']}`, NumPy `{env['packages']['numpy']}`, "
        f"Numba `{env['packages']['numba']}`, SciPy `{env['packages']['scipy']}`",
        f"- **CPU Pinning:** core `{env['pinned_core']}` (P-cores: `{env['pcores']}`, `taskset`: `{env['taskset_used']}`)",
        f"- **Thread Controls:** `OMP={env['thread_env']['OMP_NUM_THREADS']}`, "
        f"`OPENBLAS={env['thread_env']['OPENBLAS_NUM_THREADS']}`, "
        f"`MKL={env['thread_env']['MKL_NUM_THREADS']}`, "
        f"`NUMBA={env['thread_env']['NUMBA_NUM_THREADS']}`, "
        f"`CUDA_VISIBLE_DEVICES=\"{env['thread_env']['CUDA_VISIBLE_DEVICES']}\"`",
        f"- **Host Load Average (1m / 5m / 15m):** before `{load['before']['loadavg']}`, after `{load['after']['loadavg']}`",
        f"- **Timing Cleanliness:** `{load['timing_cleanliness']}` "
        f"(quiet threshold: 1m load <= `{load['quiet_load_1m_threshold']}`; "
        f"quiet-window rerun needed: `{load['quiet_window_rerun_needed']}`)",
        f"- **Predeclared Parity Tolerances (Numba vs NumPy on identical export):** "
        f"`atol={tol['atol']:.1e}`, `rtol={tol['rtol']:.1e}`, `rel_denom_floor={tol['rel_denom_floor']:.1e}`",
        f"- **Overall Status:** `{'PASS' if report['all_passed'] else 'FAIL'}`",
        "",
        "## NumPy vs Numba Numerical Parity",
        "",
        "| Case | Backend | Rows | Max Abs Diff | Max Rel Diff | Allclose Ratio | Warmup/Reset/Causal/NoLateJIT | Status |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for entry in report["parity"]:
        checks = entry["contract_checks"]
        flags = (
            f"W={'ok' if checks['warmup_contract_ok'] else 'FAIL'}/"
            f"R={'ok' if checks['sequence_reset_bitwise_ok'] else 'FAIL'}/"
            f"C={'ok' if checks['causal_prefix_bitwise_ok'] else 'FAIL'}/"
            f"J={'ok' if checks['no_late_jit_ok'] else 'FAIL'}"
        )
        lines.append(
            f"| `{entry['case']}` | `{entry['candidate_backend']}` | {entry['rows']} | "
            f"{_fmt_sci(entry['max_abs_diff'])} | {_fmt_sci(entry['max_rel_diff'])} | "
            f"{_fmt_sci(entry['max_allclose_ratio'])} | `{flags}` | "
            f"{'PASS' if entry['passed'] else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            f"## Single-Core Steady-State Timing ({report['repeats']} Repetitions, Separated from Cold JIT & Warmup)",
            "",
            "| Suite | Case | Backend | Rows/Rep | Cold Init+JIT (s) | Cached Init (s) | Warmup (s) | Rows/sec median [min, max] | Wall s median [min, max] | Peak RSS MiB median [min, max] |",
            "|---|---|---|---:|---:|---:|---:|---|---|---|",
        ]
    )
    for row in report["timings"]:
        rps = row["steady_state"]["rows_per_sec"]
        ws = row["steady_state"]["wall_s"]
        mem = row["steady_state"]["peak_rss_mib"]
        cached_init = row["init"]["cached_init_s"]
        cached_str = f"{cached_init:.4f}" if cached_init is not None else "n/a"
        lines.append(
            f"| `{row['suite']}` | `{row['case']}` | `{row['backend']}` | {row['timed_rows']} | "
            f"{row['init']['cold_init_s']:.4f} | {cached_str} | {row['warmup']['wall_s']:.4f} | "
            f"{rps['median']:.1f} [{rps['min']:.1f}, {rps['max']:.1f}] | "
            f"{ws['median']:.4f} [{ws['min']:.4f}, {ws['max']:.4f}] | "
            f"{mem['median']:.1f} [{mem['min']:.1f}, {mem['max']:.1f}] |"
        )

    if report["speedups"]:
        lines.extend(
            [
                "",
                "## Head-to-Head Speedup (Identical Synthetic Inputs & Weights)",
                "",
                "| Case | Baseline | Candidate | Speedup (median rows/sec) | Max Abs Diff |",
                "|---|---|---|---:|---:|",
            ]
        )
        for sp in report["speedups"]:
            lines.append(
                f"| `{sp['case']}` | `{sp['baseline_backend']}` | `{sp['candidate_backend']}` | "
                f"{sp['speedup_median_rps']:.2f}x | {_fmt_sci(sp['max_abs_diff'])} |"
            )

    lines.extend(
        [
            "",
            "## Quiet-Window Rerun Command",
            "",
            "```bash",
            report["quiet_window_rerun_command"],
            "```",
            "",
        ]
    )
    return "\n".join(lines)
