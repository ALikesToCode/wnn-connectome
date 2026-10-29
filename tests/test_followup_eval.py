import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from connectome.data import WARMUP, holdout_split
from connectome.metric import weighted_pearson
from scripts import followup_eval
from scripts.followup_eval import moments, summary


def test_masked_moments_match_global_metric_with_clipping_and_uneven_sequences():
    rng = np.random.default_rng(51)
    labels = rng.normal(size=(35, 19, 2)).astype(np.float32) * 3
    pred = labels + rng.normal(size=labels.shape).astype(np.float32) * 2
    mask = rng.random(labels.shape[:2]) < .3
    mask[0] = False
    result = summary(moments(pred, labels, mask))
    expected = [weighted_pearson(labels[..., k][mask], pred[..., k][mask]) for k in range(2)]
    assert result == pytest.approx({"wp": np.mean(expected), "t0": expected[0], "t1": expected[1]})


def test_soft_weights_use_global_weighted_correlation_not_sequence_average():
    labels = np.array([[[.2, -.2], [1., -1.]], [[-1., .3], [-.4, .1]]], np.float32)
    pred = np.array([[[.5, .1], [.7, -.6]], [[-.2, -.1], [.3, .3]]], np.float32)
    proxy = np.array([[.1, .7], [0., .2]], np.float32)
    expected = []
    for k in range(2):
        y, p = labels[..., k].astype(np.float64), pred[..., k].astype(np.float64)
        w = np.abs(y) * proxy
        y, p = y - np.sum(w * y) / w.sum(), p - np.sum(w * p) / w.sum()
        expected.append(np.sum(w * y * p) / np.sqrt(np.sum(w * y * y) * np.sum(w * p * p)))
    assert summary(moments(pred, labels, proxy))["wp"] == pytest.approx(np.mean(expected))
    assert summary(moments(pred, labels, proxy * 0)) == {"wp": 0., "t0": 0., "t1": 0.}


@pytest.mark.parametrize("invalid", ["shape", "negative", "nan", "empty"])
def test_invalid_cohorts_are_rejected(invalid):
    y = np.ones((2, 3, 2), np.float32)
    p, w = y.copy(), np.ones((2, 3), np.float32)
    if invalid == "shape":
        p = p[:, :-1]
    elif invalid == "negative":
        w[0, 0] = -1
    elif invalid == "nan":
        p[0, 0, 0] = np.nan
    else:
        y, p, w = y[:0], p[:0], w[:0]
    with pytest.raises(ValueError):
        moments(p, y, w)


@pytest.mark.parametrize("args", [{"train_on_valid": "all", "holdout": 400},
                                  {"train_on_valid": "B", "holdout": 400},
                                  {"train_on_valid": "A", "holdout": 200}])
def test_checkpoint_cohort_mismatch_fails_before_loading_weights(tmp_path, monkeypatch, args):
    run = tmp_path / "candidate"
    run.mkdir()
    (run / "meta.json").write_text(json.dumps({"args": args}))
    monkeypatch.setattr(followup_eval, "RUNS", tmp_path)
    with pytest.raises(ValueError, match="trained on B|fixed 400-sequence"):
        followup_eval.load_run("candidate", "cpu")


def checkpoint(root, name, init="", split="A", holdout=400, filename="last.pt"):
    run = root / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    (run / "meta.json").write_text(json.dumps({"args": {
        "train_on_valid": split, "holdout": holdout, "init": init}}))
    path = run / filename
    path.write_bytes(b"synthetic checkpoint bytes")
    return path


def test_initializer_chain_records_exact_checkpoint_and_relative_paths(tmp_path):
    base = checkpoint(tmp_path, "base", split="", filename="best.pt")
    leaf = checkpoint(tmp_path, "leaf", init="runs/base/best.pt")
    lineage = followup_eval.checked_lineage(leaf, tmp_path)
    assert [entry["checkpoint"] for entry in lineage] == [str(leaf), str(base)]
    assert lineage[1]["current_sha256"] == followup_eval.sha256(base)


@pytest.mark.parametrize("split,holdout", [("all", 400), ("B", 400), ("", 0)])
def test_clean_leaf_cannot_hide_a_contaminated_ancestor(tmp_path, split, holdout):
    checkpoint(tmp_path, "base", split=split, holdout=holdout)
    leaf = checkpoint(tmp_path, "leaf", init="runs/base/last.pt")
    with pytest.raises(ValueError, match="trained on B|fixed 400-sequence"):
        followup_eval.checked_lineage(leaf, tmp_path)


def test_initializer_cycles_and_missing_metadata_fail_closed(tmp_path):
    leaf = checkpoint(tmp_path, "leaf", init="runs/leaf/../leaf/last.pt")
    with pytest.raises(ValueError, match="initializer cycle"):
        followup_eval.checked_lineage(leaf, tmp_path)
    leaf = checkpoint(tmp_path, "leaf", init="runs/missing/last.pt")
    with pytest.raises(FileNotFoundError):
        followup_eval.checked_lineage(leaf, tmp_path)


@pytest.mark.parametrize("half,trained", [("A", "B"), ("B", "A")])
def test_only_opposite_half_lineage_is_allowed(tmp_path, half, trained):
    base = checkpoint(tmp_path, "base", split="")
    leaf = checkpoint(tmp_path, "leaf", init="runs/base/last.pt", split=trained)
    lineage = followup_eval.checked_lineage(leaf, tmp_path, half=half)
    assert [entry["train_on_valid"] for entry in lineage] == [trained, ""]
    assert lineage[1]["checkpoint"] == str(base)
    with pytest.raises(ValueError, match=f"trained on {trained}"):
        followup_eval.checked_lineage(leaf, tmp_path, half=trained)


@pytest.mark.parametrize("half,ancestor", [("A", "A"), ("A", "all"), ("B", "B"), ("B", "all")])
def test_opposite_half_leaf_cannot_hide_evaluated_half_ancestor(tmp_path, monkeypatch, half, ancestor):
    checkpoint(tmp_path, "base", split=ancestor)
    checkpoint(tmp_path, "leaf", init="runs/base/last.pt", split="B" if half == "A" else "A")
    monkeypatch.setattr(followup_eval, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("weights loaded before lineage rejection"))
    with pytest.raises(ValueError, match=f"trained on {half}"):
        followup_eval.load_run("leaf", "cpu", half=half)


def test_invalid_half_is_rejected_before_lineage_file_access(tmp_path):
    with pytest.raises(ValueError, match="half must be A or B"):
        followup_eval.checked_lineage(tmp_path / "missing.pt", tmp_path, half="all")


@pytest.mark.parametrize("half,expected", [("A", [0, 2, 4]), ("B", [1, 3, 5])])
def test_half_cohorts_are_disjoint_and_remove_cross_half_chains(monkeypatch, half, expected):
    monkeypatch.setattr(followup_eval, "VALID_B", np.array([5, 1, 3]))
    chains = np.arange(506)
    chains[501] = chains[500]
    selected = followup_eval.select_cohorts(chains, 500, 6, half)
    np.testing.assert_array_equal(selected["evaluated_ids"], expected)
    np.testing.assert_array_equal(selected["unlinked_mask"], [False, True, True])
    assert not np.intersect1d(selected["evaluated_ids"], selected["opposite_ids"]).size
    np.testing.assert_array_equal(np.sort(np.r_[selected["evaluated_ids"], selected["opposite_ids"]]), np.arange(6))
    assert not np.intersect1d(selected["evaluated_chain_ids"][selected["unlinked_mask"]], selected["opposite_chain_ids"]).size
    _, holdout = holdout_split(500, 400, seed=0)
    np.testing.assert_array_equal(selected["holdout_ids"], np.sort(holdout))
    np.testing.assert_array_equal(selected["holdout_chain_ids"], chains[selected["holdout_ids"]])


@pytest.mark.parametrize("fault", ["length", "negative", "float", "duplicate", "out_of_range", "all_linked"])
def test_bad_chain_and_half_metadata_fail_closed(monkeypatch, fault):
    chains, b = np.arange(506), np.array([1, 3, 5])
    if fault == "length":
        chains = chains[:-1]
    elif fault == "negative":
        chains[0] = -1
    elif fault == "float":
        chains = chains.astype(float)
    elif fault == "duplicate":
        b = np.array([1, 1, 5])
    elif fault == "out_of_range":
        b[0] = 6
    else:
        chains[500:] = 1000
    monkeypatch.setattr(followup_eval, "VALID_B", b)
    with pytest.raises(ValueError):
        followup_eval.select_cohorts(chains, 500, 6)


@pytest.fixture
def synthetic_evaluator(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    (runs / "probes").mkdir(parents=True)
    chains = np.arange(506)
    chains[501] = chains[500]
    np.save(runs / "probes/chain_ids_m2.npy", chains)
    length = WARMUP + 7
    valid = SimpleNamespace(n=6)
    p3 = np.random.default_rng(11).uniform(0, 1, (500, length)).astype(np.float32)
    train = SimpleNamespace(n=500, Pa=SimpleNamespace(mm=p3))
    calls, loaded = [], []
    def predict(model, split, indices, device, batch):
        calls.append((split is valid, indices.copy()))
        labels = np.random.default_rng(31 + int(split is valid)).normal(size=(len(indices), length, 2)).astype(np.float32)
        pred = labels + np.random.default_rng(41).normal(0, .5 if model == "reference" else .2, labels.shape).astype(np.float32)
        mask = np.broadcast_to(np.arange(length) % 2 == 0, labels.shape[:2]).copy()
        labels[:, :WARMUP] = pred[:, :WARMUP] = np.nan
        return pred, labels, mask
    def load(name, device, half="B"):
        loaded.append((name, half))
        return name, {"checkpoint": name}
    monkeypatch.setattr(followup_eval, "RUNS", runs)
    monkeypatch.setattr(followup_eval, "VALID_B", np.array([1, 3, 5]))
    monkeypatch.setattr(followup_eval, "Split", lambda name, *a: valid if name == "valid" else train)
    monkeypatch.setattr(followup_eval, "load_run", load)
    monkeypatch.setattr(followup_eval, "predict_split", predict)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a: None)
    return valid, train, chains, calls, loaded


@pytest.mark.parametrize("half,save", [(None, False), ("B", True), ("A", True)])
def test_cli_preserves_default_keys_and_exports_consistent_aligned_moments(tmp_path, monkeypatch, synthetic_evaluator, half, save):
    _valid, _train, chains, calls, loaded = synthetic_evaluator
    out = tmp_path / "comparison.json"
    flags = (["--half", half] if half else []) + (["--save-moments"] if save else [])
    monkeypatch.setattr(sys, "argv", ["eval", "reference", "candidate", "--out", str(out), *flags])
    followup_eval.main()
    result = json.loads(out.read_text())
    half = half or "B"
    assert loaded == [("reference", half), ("candidate", half)]
    assert result["half"] == half and result[f"n_{half}"] == 3 and result[f"n_unlinked_{half}"] == 2
    assert f"masked_{half}_gain" in result["comparisons"][0]
    indices = np.array([0, 2, 4] if half == "A" else [1, 3, 5])
    for is_valid, selected in calls:
        if is_valid:
            np.testing.assert_array_equal(selected, indices)
        else:
            assert len(selected) == 400 and (selected < 500).all()
    if not save:
        assert "moments_artifact" not in result and not out.with_suffix(".npz").exists()
        assert set(result["models"]["candidate"]) == {"checkpoint", "B", "B_unlinked", "train_holdout_p3"}
        return
    artifact = result["moments_artifact"]
    assert artifact["schema_version"] == 1 and artifact["moment_axis"] == ["w", "wy", "wp", "wyy", "wpp", "wyp"]
    assert artifact["sha256"] == hashlib.sha256(out.with_suffix(".npz").read_bytes()).hexdigest()
    with np.load(out.with_suffix(".npz"), allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["evaluated_ids"], indices)
        np.testing.assert_array_equal(saved["evaluated_chain_ids"], chains[500:][indices])
        assert saved["unlinked_mask"].dtype == bool
        for key in saved.files:
            assert artifact["arrays"][key]["sha256"] == followup_eval.array_hash(saved[key])
            assert artifact["arrays"][key]["shape"] == list(saved[key].shape)
        for i, name in enumerate(("reference", "candidate")):
            keys = artifact["runs"][name]
            assert keys == {kind: f"run{i:03d}_{kind}" for kind in ("masked", "all_rows", "holdout_p3")}
            for kind in ("masked", "all_rows"):
                values = saved[keys[kind]]
                assert values.shape == (3, 6, 2) and values.dtype == np.float64
                assert summary(values) == pytest.approx(result["models"][name][half][kind])
                assert summary(values[saved["unlinked_mask"]]) == pytest.approx(result["models"][name][f"{half}_unlinked"][kind])
            assert saved[keys["holdout_p3"]].shape == (400, 6, 2)
            assert summary(saved[keys["holdout_p3"]]) == pytest.approx(result["models"][name]["train_holdout_p3"])


def test_evaluate_run_keeps_masked_array_return_by_default(synthetic_evaluator):
    valid, train, chains, _calls, _loaded = synthetic_evaluator
    cohort = followup_eval.select_cohorts(chains, 500, 6)
    indices, unlinked, holdout = (cohort[key] for key in ("evaluated_ids", "unlinked_mask", "holdout_ids"))
    arguments = ("reference", valid, train, indices, unlinked, holdout, train.Pa.mm[holdout], "cpu")
    ordinary, masked = followup_eval.evaluate_run(*arguments)
    exported, values = followup_eval.evaluate_run(*arguments, save_moments=True)
    assert ordinary == exported and isinstance(masked, np.ndarray)
    np.testing.assert_array_equal(masked, values["masked"])


@pytest.mark.parametrize("collision", ["json", "npz", "dangling_json", "dangling_npz"])
def test_output_collision_stops_before_cuda_or_inference(tmp_path, monkeypatch, collision):
    out = tmp_path / "comparison.json"
    target = out.with_suffix(".npz") if collision.endswith("npz") else out
    if collision.startswith("dangling"):
        target.symlink_to(tmp_path / "absent")
    else:
        target.write_bytes(b"keep existing output")
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a: pytest.fail("CUDA touched before output validation"))
    monkeypatch.setattr(followup_eval, "predict_split", lambda *a, **k: pytest.fail("inference before output validation"))
    monkeypatch.setattr(sys, "argv", ["eval", "reference", "candidate", "--out", str(out), "--save-moments"])
    with pytest.raises(SystemExit) as error:
        followup_eval.main()
    assert error.value.code == 2
    assert target.is_symlink() if collision.startswith("dangling") else target.read_bytes() == b"keep existing output"


def test_invalid_cli_half_stops_before_data(tmp_path, monkeypatch):
    monkeypatch.setattr(followup_eval, "Split", lambda *a: pytest.fail("data opened before argument validation"))
    monkeypatch.setattr(sys, "argv", ["eval", "reference", "candidate", "--out", str(tmp_path / "out.json"), "--half", "all"])
    with pytest.raises(SystemExit) as error:
        followup_eval.main()
    assert error.value.code == 2


def test_failed_artifact_write_removes_only_new_partial_outputs(tmp_path, monkeypatch):
    out = tmp_path / "comparison.json"
    neighbor = tmp_path / "keep.txt"
    neighbor.write_text("keep")
    def fail(*args, **kwargs):
        raise OSError("synthetic archive failure")
    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError, match="synthetic archive failure"):
        followup_eval.write_report(out, {"moments_artifact": {"runs": {}}}, {"evaluated_ids": np.arange(3)})
    assert not out.exists() and not out.with_suffix(".npz").exists() and neighbor.read_text() == "keep"
