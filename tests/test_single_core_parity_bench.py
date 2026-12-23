"""Deterministic single-core NumPy vs Numba parity and benchmark harness tests.

Runs entirely on synthetic weights and synthetic feature streams without
requiring private competition datasets or trained checkpoints.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pytest

from connectome.synthetic_export import (
    SyntheticMemberSpec,
    export_synthetic_submission,
    make_synthetic_rows,
)
from tools import bench_single_core as harness
from tools.bench_single_core_report import (
    PARITY_REL_DENOM_FLOOR,
    PARITY_TOLERANCE_ATOL,
    PARITY_TOLERANCE_RTOL,
    classify_host_load,
    evaluate_parity,
    summarize_samples,
)

ROOT = Path(__file__).resolve().parents[1]


def _run_backend_isolated(
    export_dir: Path,
    rows_npy: Path,
    backend: str,
    tmp_path: Path,
    *,
    timed_rows: int = 160,
    warmup_rows: int = 20,
) -> tuple[dict, np.ndarray]:
    cache_dir = tmp_path / f"cache_{backend}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    worker_out = tmp_path / f"worker_{backend}.json"
    pred_out = tmp_path / f"pred_{backend}.npy"
    result = harness._invoke_worker(
        core=sorted(os.sched_getaffinity(0))[0] if hasattr(os, "sched_getaffinity") else 0,
        use_taskset=False,
        export_dir=export_dir,
        rows_npy=rows_npy,
        backend=backend,
        warmup_rows=warmup_rows,
        timed_rows=timed_rows,
        repeats=1,
        cache_dir=cache_dir,
        worker_out=worker_out,
        save_pred=pred_out,
        save_pred_rows=timed_rows,
    )
    return result, np.load(pred_out)


@pytest.mark.parametrize(
    "spec,dtype,gate_layout,weight_layout,candidate_backend,include_readout",
    [
        (
            SyntheticMemberSpec(rnn="gru", d_in=64, hidden=64, layers=2, ema_alphas=(0.1, 0.01)),
            "fp32",
            "separate",
            "in_out",
            "numba-blas",
            False,
        ),
        (
            SyntheticMemberSpec(rnn="gru", d_in=64, hidden=64, layers=2, ema_alphas=(0.1, 0.01)),
            "fp32",
            "separate",
            "out_in",
            "numba-loops",
            False,
        ),
        (
            SyntheticMemberSpec(
                rnn="lstm",
                d_in=64,
                hidden=64,
                layers=2,
                residual=True,
                head_hidden=32,
                head_act="tanh",
                ema_alphas=(0.1,),
            ),
            "fp32",
            "separate",
            "in_out",
            "numba-blas",
            False,
        ),
        (
            SyntheticMemberSpec(rnn="gru", d_in=64, hidden=64, layers=2, ema_alphas=(0.1, 0.01)),
            "bf16",
            "separate",
            "out_in",
            "numba-bf16",
            False,
        ),
        (
            SyntheticMemberSpec(rnn="gru", d_in=64, hidden=64, layers=2, ema_alphas=(0.1, 0.01)),
            "int8",
            "separate",
            "out_in",
            "numba-int8",
            False,
        ),
        (
            SyntheticMemberSpec(rnn="gru", d_in=32, hidden=32, layers=2, ema_alphas=(0.1,)),
            "bf16",
            "fused",
            "out_in",
            "numba-bf16",
            False,
        ),
        (
            SyntheticMemberSpec(rnn="lstm", d_in=32, hidden=32, layers=2, ema_alphas=(0.1,)),
            "int8",
            "fused",
            "out_in",
            "numba-int8",
            False,
        ),
        (
            SyntheticMemberSpec(
                rnn="gru",
                d_in=64,
                hidden=64,
                layers=2,
                residual=True,
                boundary_norm="layer",
                ema_alphas=(0.1, 0.01),
            ),
            "fp32",
            "separate",
            "out_in",
            "numba-blas",
            True,
        ),
    ],
    ids=[
        "gru-fp32-in_out-blas",
        "gru-fp32-out_in-loops",
        "lstm-fp32-res-head-blas",
        "gru-bf16-separate",
        "gru-int8-separate",
        "gru-bf16-fused",
        "lstm-int8-fused",
        "gru-layernorm-readout-blas",
    ],
)
def test_numpy_vs_numba_exact_parity(
    tmp_path: Path,
    spec: SyntheticMemberSpec,
    dtype: str,
    gate_layout: str,
    weight_layout: str,
    candidate_backend: str,
    include_readout: bool,
) -> None:
    rows = make_synthetic_rows(160, seed=4242)
    rows_npy = tmp_path / "rows.npy"
    np.save(rows_npy, rows)
    export_dir = export_synthetic_submission(
        [spec],
        [1.0],
        tmp_path / "export",
        seed=5151,
        weights_dtype=dtype,
        gate_layout=gate_layout,
        weight_layout=weight_layout,
        include_readout=include_readout,
    )
    cfg = json.loads((export_dir / "config.json").read_text())
    assert cfg["synthetic_fixture"]["is_synthetic"] is True

    np_res, np_pred = _run_backend_isolated(export_dir, rows_npy, "numpy", tmp_path)
    nb_res, nb_pred = _run_backend_isolated(export_dir, rows_npy, candidate_backend, tmp_path)

    for res in (np_res, nb_res):
        checks = res["contract_checks"]
        assert checks["warmup_contract_ok"]
        assert checks["finite_outputs_ok"]
        assert checks["sequence_reset_bitwise_ok"]
        assert checks["causal_prefix_bitwise_ok"]
        assert checks["no_late_jit_ok"]

    parity = evaluate_parity(
        np_pred,
        nb_pred,
        atol=PARITY_TOLERANCE_ATOL,
        rtol=PARITY_TOLERANCE_RTOL,
        rel_denom_floor=PARITY_REL_DENOM_FLOOR,
    )
    assert parity["passed"], f"parity failed: {parity}"
    assert parity["max_abs_diff"] <= PARITY_TOLERANCE_ATOL


def test_torch_export_matches_numpy_and_numba(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from connectome.export import export_submission
    from connectome.model import ModelConfig, SeqModel

    torch.set_num_threads(1)
    torch.manual_seed(777)
    cfg = ModelConfig(
        rnn="gru",
        d_in=64,
        hidden=64,
        layers=2,
        residual=True,
        ema_alphas=(0.1, 0.01),
        head_hidden=32,
    )
    model = SeqModel(cfg).eval()
    rows = make_synthetic_rows(160, seed=888)
    rows_npy = tmp_path / "rows.npy"
    np.save(rows_npy, rows)
    export_dir = export_submission([model], [1.0], tmp_path / "torch_export", "fp32", "separate")

    with torch.no_grad():
        torch_ref = model(torch.from_numpy(rows).unsqueeze(0))[0][0].numpy()

    _, np_pred = _run_backend_isolated(export_dir, rows_npy, "numpy", tmp_path)
    _, nb_pred = _run_backend_isolated(export_dir, rows_npy, "numba-blas", tmp_path)

    assert evaluate_parity(np_pred, nb_pred)["passed"]
    np.testing.assert_allclose(np_pred, torch_ref, rtol=0, atol=2e-4)
    np.testing.assert_allclose(nb_pred, torch_ref, rtol=0, atol=2e-4)


def test_parity_tolerance_and_load_classification_helpers() -> None:
    ref = np.array([[1.0, -0.5], [0.0, 0.25]], dtype=np.float32)
    close = ref + np.float32(1e-5)
    bad = ref + np.float32(5e-3)
    nan_arr = ref.copy()
    nan_arr[0, 0] = np.nan

    assert evaluate_parity(ref, close, warmup_steps=0)["passed"] is True
    assert evaluate_parity(ref, bad, warmup_steps=0)["passed"] is False
    assert evaluate_parity(ref, nan_arr, warmup_steps=0)["passed"] is False

    stats = summarize_samples([10.0, 12.0, 14.0, 11.0, 13.0])
    assert stats["median"] == 12.0 and stats["min"] == 10.0 and stats["max"] == 14.0

    quiet = classify_host_load(0.8, 1.1, quiet_threshold=2.0)
    assert quiet["timing_cleanliness"] == "quiet_window"
    assert quiet["quiet_window_rerun_needed"] is False

    busy = classify_host_load(1.5, 4.2, quiet_threshold=2.0)
    assert busy["timing_cleanliness"] == "busy_host_verification_only"
    assert busy["quiet_window_rerun_needed"] is True


def test_smoke_benchmark_cli_writes_json_and_markdown(tmp_path: Path) -> None:
    json_out = tmp_path / "smoke.json"
    md_out = tmp_path / "smoke.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/bench_single_core.py"),
            "--smoke",
            "--repeats",
            "5",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
        timeout=300,
    )
    assert proc.returncode == 0
    report = json.loads(json_out.read_text())
    assert report["is_synthetic"] is True
    assert report["all_passed"] is True
    assert report["repeats"] == 5
    assert len(report["parity"]) == 2
    assert all(p["passed"] for p in report["parity"])
    assert len(report["timings"]) == 3
    for row in report["timings"]:
        assert len(row["steady_state"]["wall_s"]["samples"]) == 5
        assert len(row["steady_state"]["rows_per_sec"]["samples"]) == 5
        assert row["warmup"]["no_late_jit"] is True
        if row["backend"] != "numpy":
            assert row["init"]["cached_init_s"] is not None
            assert row["init"]["cache_delta_s"] is not None
    md_text = md_out.read_text()
    assert "Synthetic data notice" in md_text
    assert "./scripts/rerun_single_core_bench.sh" in md_text
