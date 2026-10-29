"""Population-mass arithmetic, signed screening and fitting-only CLI evidence."""
import json
import sys

import numpy as np
import pytest
import torch

from connectome.data import holdout_split
from connectome.model import ModelConfig, SeqModel
from scripts import gradient_horizon
from scripts import loss_normalizer as mod
from scripts.loss_normalizer_summary import (
    bootstrap_ranges,
    cohort_summaries,
    directional_summary,
    screening_decision,
)
from tests.train_harness import write_split


def test_population_denominator_includes_omitted_fitting_sequence_and_short_first_chunk():
    y = np.arange(1, 31, dtype=np.float32).reshape(5, 3, 2) / 10
    p = np.linspace(0, 1, 15, dtype=np.float16).reshape(5, 3)
    fixed, mass = mod.population_mass(y, p, np.arange(5), 3, 2, .05, warmup=1)
    w = np.abs(np.clip(y, -2, 2)) * (p.astype(np.float32)[..., None] + np.float32(.05))
    w[:, :1] = 0
    np.testing.assert_array_equal(mass[:, 0], w.sum(1, dtype=np.float64))
    np.testing.assert_allclose(fixed, 2 * w.sum((0, 1), dtype=np.float64) / 5)
    assert not np.allclose(fixed, 2 * w[:4].sum((0, 1), dtype=np.float64) / 4)


@pytest.mark.parametrize("invalid", ["nan", "negative_probability", "zero_mass"])
def test_invalid_population_weights_are_rejected(invalid):
    y, p = np.ones((4, 4, 2), np.float32), np.ones((4, 4), np.float32)
    if invalid == "nan":
        y[0, 0, 0] = np.nan
    elif invalid == "negative_probability":
        p[0, 0] = -.1
    else:
        y[:] = 0
    with pytest.raises(ValueError):
        mod.population_mass(y, p, np.arange(4), 2, 2, .05, warmup=1)


def test_epoch_jobs_match_both_trainer_permutations_and_drop_only_incomplete_batch():
    pool = np.arange(13) + 40
    rng = np.random.default_rng(9)
    groups = rng.permutation(pool)[:12].reshape(4, 3)
    expected = [np.sort(groups[i]) for i in rng.permutation(4)]
    actual = mod.epoch_batches(pool, 3, 9)
    np.testing.assert_array_equal(actual, expected)


def test_common_scaling_does_not_qualify_as_direction_change():
    local = np.array([[1., 2.], [2., 3.], [3., 1.], [4., 2.]])
    fixed = local / 3
    summary = cohort_summaries(local, fixed, {"inp": (0, 2)})
    assert summary["all"]["common_scale"] == pytest.approx(3)
    assert summary["all"]["blocks"]["all"]["adjusted_relative"] < 1e-15
    assert not screening_decision(summary, {"inp": 0})["screen_pass"]


def test_one_scale_is_shared_across_blocks_and_gate_requires_both_halves():
    local = np.array([[2., 1.]] * 4)
    fixed = np.array([[1., 1.]] * 4)
    blocks = {"inp": (0, 1), "rnns.0": (1, 2)}
    summary = cohort_summaries(local, fixed, blocks)
    assert summary["all"]["common_scale"] == pytest.approx(1.5)
    assert summary["all"]["blocks"]["inp"]["adjusted_relative"] == pytest.approx(.5)
    assert screening_decision(summary, {key: 0. for key in blocks})["screen_pass"]
    local[2:] = fixed[2:]
    assert not screening_decision(cohort_summaries(local, fixed, blocks), {key: 0. for key in blocks})["screen_pass"]


def test_batch_bootstrap_gram_arithmetic_matches_literal_resampling():
    rng = np.random.default_rng(72)
    local, fixed = rng.normal(size=(4, 6)), rng.normal(size=(4, 6))
    weights = np.random.default_rng(19).multinomial(4, np.full(4, .25), size=32) / 4
    expected = [directional_summary(w @ local, w @ fixed, {})["blocks"]["all"]["adjusted_relative"]
                for w in weights]
    actual = bootstrap_ranges(local, fixed, {}, draws=32, seed=19)
    np.testing.assert_allclose(actual["blocks"]["all"]["adjusted_relative_p025_p50_p975"],
                               np.percentile(expected, [2.5, 50, 97.5]), atol=1e-12)


def setup_cli(tmp_path, monkeypatch):
    root = tmp_path / "data"
    write_split(root, "train", 14, 731)
    np.save(root / "train/ENS6.npy", np.load(root / "train/Y.npy") * .5)
    model = SeqModel(ModelConfig(hidden=4, d_in=4))
    checkpoint, meta = tmp_path / "checkpoint.pt", tmp_path / "meta.json"
    torch.save({"config": model.cfg.to_json(), "state_dict": model.state_dict()}, checkpoint)
    recipe = {"loss": "mse", "distill_weight": "label", "row_weight": 1, "distill": "ENS6",
              "p_name": "P3", "chunk": 120, "distill_alpha": 1., "row_floor": .05,
              "holdout": 2, "batch": 2, "seed": 0}
    meta.write_text(json.dumps({"args": recipe, "config": json.loads(model.cfg.to_json())}))
    out = tmp_path / "report.json"
    monkeypatch.setattr(gradient_horizon, "ROOT", root)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", torch.backends.cuda.matmul.allow_tf32)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32)
    monkeypatch.setattr(sys, "argv", ["loss_normalizer", "--checkpoint", str(checkpoint), "--meta", str(meta),
                                      "--out", str(out), "--batches", "4", "--device", "cpu"])
    return checkpoint, out


def test_cli_reads_only_fitting_data_and_preserves_evidence(tmp_path, monkeypatch):
    checkpoint, out = setup_cli(tmp_path, monkeypatch)
    before = checkpoint.read_bytes()
    mod.main()
    report = json.loads(out.read_text())
    pool, hold = holdout_split(14, 2, seed=0)
    selected = set(np.array(report["batch_indices"]).ravel())
    assert selected <= set(pool) and not selected & set(hold)
    assert report["population_sequences"] == len(pool)
    assert report["status"] == "complete" and report["parameters_unchanged"]
    assert len(report["batches"]) == 8
    assert all("/train/" in value["path"] for value in report["data"].values())
    vectors = np.load(out.with_suffix(".vectors.npz"))
    assert vectors["local"].shape[0] == 4 and vectors["local"].dtype == np.float64
    assert checkpoint.read_bytes() == before
    saved = out.read_bytes()
    with pytest.raises(SystemExit):
        mod.main()
    assert out.read_bytes() == saved


def test_failed_controls_keep_reports_and_vectors(tmp_path, monkeypatch):
    _, out = setup_cli(tmp_path, monkeypatch)
    monkeypatch.setattr(mod, "check_controls", lambda report: False)
    with pytest.raises(RuntimeError, match="report and vectors retained"):
        mod.main()
    assert json.loads(out.read_text())["status"] == "parity_failed"
    assert out.with_suffix(".vectors.npz").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_default_cuda_cli_and_memory_cap(tmp_path, monkeypatch):
    _, out = setup_cli(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", sys.argv[:-2])
    previous = torch.cuda.get_per_process_memory_fraction(0)
    try:
        mod.main()
        report = json.loads(out.read_text())
        assert report["status"] == "complete" and report["peak_gpu_bytes"] > 0
        assert torch.cuda.get_per_process_memory_fraction(0) == pytest.approx(.3)
    finally:
        torch.cuda.set_per_process_memory_fraction(previous, 0)
