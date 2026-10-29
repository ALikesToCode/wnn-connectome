"""Fitting-only CLI, exact cohort selection, signed aggregation and evidence retention."""
import json
import sys

import numpy as np
import pytest
import torch

from connectome.data import holdout_split
from connectome.model import ModelConfig, SeqModel
from scripts import gradient_horizon as mod
from tests.train_harness import write_split


def setup_cli(tmp_path, monkeypatch):
    root = tmp_path / "data"
    write_split(root, "train", 8, 713)
    np.save(root / "train/ENS6.npy", np.load(root / "train/Y.npy") * .5)
    model = SeqModel(ModelConfig(hidden=4, d_in=4))
    checkpoint, meta = tmp_path / "checkpoint.pt", tmp_path / "meta.json"
    torch.save({"config": model.cfg.to_json(), "state_dict": model.state_dict()}, checkpoint)
    recipe = {"loss": "mse", "distill_weight": "label", "row_weight": 1, "distill": "ENS6",
              "p_name": "P3", "chunk": 120, "distill_alpha": 1., "row_floor": .05, "holdout": 2}
    meta.write_text(json.dumps({"args": recipe, "config": json.loads(model.cfg.to_json())}))
    out = tmp_path / "report.json"
    monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", torch.backends.cuda.matmul.allow_tf32)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32)
    monkeypatch.setattr(sys, "argv", ["gradient_horizon", "--checkpoint", str(checkpoint),
                                      "--meta", str(meta), "--out", str(out), "--sequences", "4",
                                      "--batch", "2", "--windows", "0", "120", "--horizons",
                                      "0", "16", "64", "120", "--device", "cpu"])
    return checkpoint, meta, out


def test_cli_uses_only_fitting_sequences_and_preserves_existing_evidence(tmp_path, monkeypatch):
    checkpoint, _, out = setup_cli(tmp_path, monkeypatch)
    before = checkpoint.read_bytes()
    mod.main()
    report = json.loads(out.read_text())
    fit, hold = holdout_split(8, 2, seed=0)
    assert set(report["sample_indices"]) <= set(fit)
    assert not set(report["sample_indices"]) & set(hold)
    assert report["cohort"] == "train-fit" and report["parameters_unchanged"]
    assert report["status"] == "complete" and len(report["batches"]) == 4
    assert all(row["parity_pass"] for row in report["batches"])
    assert report["aggregate"]["observations"] == 2
    assert all("/train/" in item["path"] for item in report["data"].values())
    vectors = np.load(out.with_suffix(".vectors.npz"))
    assert set(vectors) and vectors["h0_production"].dtype == np.float64
    assert checkpoint.read_bytes() == before
    saved = out.read_bytes()
    with pytest.raises(SystemExit) as error:
        mod.main()
    assert error.value.code == 2 and out.read_bytes() == saved


def test_failed_parity_retains_report_and_vectors(tmp_path, monkeypatch):
    _, _, out = setup_cli(tmp_path, monkeypatch)
    monkeypatch.setattr(mod, "check_parity", lambda report: False)
    with pytest.raises(RuntimeError, match="report retained"):
        mod.main()
    assert json.loads(out.read_text())["status"] == "parity_failed"
    assert out.with_suffix(".vectors.npz").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("device", [None, "cuda:0"])
def test_cli_cuda_memory_cap_with_default_and_explicit_device(tmp_path, monkeypatch, device):
    _, _, out = setup_cli(tmp_path, monkeypatch)
    arguments = sys.argv[:-2]
    if device is not None:
        arguments.extend(["--device", device])
    monkeypatch.setattr(sys, "argv", arguments)
    previous = torch.cuda.get_per_process_memory_fraction(0)
    try:
        mod.main()
        assert torch.cuda.get_per_process_memory_fraction(0) == pytest.approx(.3)
        report = json.loads(out.read_text())
        assert report["status"] == "complete" and report["peak_gpu_bytes"] > 0
        assert report["parameters_unchanged"]
    finally:
        torch.cuda.set_per_process_memory_fraction(previous, 0)


def test_signed_aggregate_keeps_cancellation_and_uses_mean_vectors():
    sums = {"0": {"production": torch.tensor([4., 0.], dtype=torch.float64)},
            "8": {"production": torch.tensor([0., 4.], dtype=torch.float64)}}
    report, mean = mod.summarize_aggregate(sums, {"block": (0, 2)}, 2)
    torch.testing.assert_close(mean["0"]["production"], torch.tensor([2., 0.], dtype=torch.float64))
    values = report["horizons"]["8"]["vs_zero"]["production"]["all"]
    assert values["norm_short"] == values["norm_long"] == 2
    assert values["cosine"] == 0
    assert values["relative_to_long"] == pytest.approx(2 ** .5)


@pytest.mark.parametrize("override", [{"bag_frac": .5}, {"folds": 3}, {"seq_weight": "weights"},
                                     {"train_on_valid": "A"}, {"no_train_data": True},
                                     {"holdout": 8}, {"max_train": -1}])
def test_unrepresented_training_cohorts_are_rejected(override):
    with pytest.raises(ValueError):
        mod.fitting_indices({"holdout": 2, **override}, 8)


def test_max_train_uses_the_trainers_sorted_fitting_pool():
    expected, _ = holdout_split(8, 2, seed=0)
    np.testing.assert_array_equal(mod.fitting_indices({"holdout": 2, "max_train": 3}, 8), expected[:3])


def test_mismatched_checkpoint_recipe_is_rejected_before_outputs(tmp_path, monkeypatch):
    _, meta, out = setup_cli(tmp_path, monkeypatch)
    value = json.loads(meta.read_text())
    value["config"]["hidden"] += 1
    meta.write_text(json.dumps(value))
    with pytest.raises(SystemExit) as error:
        mod.main()
    assert error.value.code == 2 and not out.exists() and not out.with_suffix(".vectors.npz").exists()
