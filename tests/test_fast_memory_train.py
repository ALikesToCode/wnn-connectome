"""CPU-only controls for fixed adapter fitting, provenance and sequence scores."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from connectome import fast_memory_evaluation as evaluation
from connectome.fast_memory import FastMemory
from connectome.input_prediction_metrics import scores_from_moments, sequence_moments
from scripts import fast_memory_data as data
from scripts import fast_memory_train as training


class FreePrediction(torch.nn.Module):
    def __init__(self, prediction):
        super().__init__()
        self.prediction = torch.nn.Parameter(prediction)

    def forward(self, features):
        return self.prediction


def test_target_loss_clips_labels_and_excludes_padding_and_warmup():
    generator = torch.Generator().manual_seed(96)
    values = {"features": torch.zeros(2, 512, 224), "base": torch.randn(2, 512, 2, generator=generator),
              "y": torch.randn(2, 512, 2, generator=generator) * 3,
              "p3": torch.rand(2, 512, generator=generator), "mask": torch.ones(2, 512, dtype=torch.bool)}
    values["mask"][0, :99] = False
    values["mask"][1, 32:] = False
    adapter = FreePrediction(torch.randn(2, 512, 2, generator=generator))
    actual = training.target_loss(adapter, values)
    y = values["y"].clamp(-2, 2)
    weight = y.abs() * ((values["p3"] + .05) * values["mask"])[..., None]
    error = values["base"] + adapter.prediction - y
    expected = ((weight * error.square()).sum((0, 1)) / weight.sum((0, 1))).mean()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual.backward()
    assert not adapter.prediction.grad[~values["mask"]].any()
    assert adapter.prediction.grad[values["mask"]].norm() > 0
    changed = {**values, "base": values["base"].clone(), "y": values["y"].clone()}
    changed["base"][~values["mask"]] = 1000
    changed["y"][~values["mask"]] = -1000
    torch.testing.assert_close(training.target_loss(adapter, changed), actual, atol=0, rtol=0)


def test_window_moments_are_summed_by_sequence_before_chains_are_resampled():
    generator = torch.Generator().manual_seed(31)
    y = torch.randn(6, 21, 2, generator=generator)
    p3 = torch.rand(6, 21, generator=generator)
    blocks = np.stack([np.stack([sequence_moments(y, .3 * y + torch.randn(y.shape, generator=generator), weight)
                                 for weight in (p3, torch.ones_like(p3))]) for _ in range(3)])
    window_ids, ids, chains = np.array([7, 7, 12, 21, 7, 21]), np.array([7, 12, 21]), np.array([3, 3, 9])
    moments = evaluation.aggregate_windows(blocks, window_ids, ids)
    for index, seq in enumerate(ids):
        np.testing.assert_array_equal(moments[:, :, index], blocks[:, :, window_ids == seq].sum(2))
    summary = evaluation.summarize(moments, chains, repeats=17, seed=55)
    draws = np.random.default_rng(55).integers(0, 2, (17, 2))
    differences = {"memory": [], "base": []}
    for draw in draws:
        selected = np.concatenate([np.flatnonzero(chains == np.unique(chains)[index]) for index in draw])
        scores = scores_from_moments(moments[:, :, selected].sum(2))
        for index, control in ((1, "memory"), (2, "base")):
            differences[control].append(scores[0] - scores[index])
    for control, sampled in differences.items():
        for mode, name in enumerate(evaluation.MODES):
            manual = np.quantile(np.asarray(sampled)[:, mode].mean(-1), [.025, .975])
            np.testing.assert_allclose(summary["comparisons"][control]["ci95"][name]["mean"], manual, atol=2e-15)
    assert set(summary["scores"]) == {"delta", "memory", "base"}
    assert summary["bootstrap"]["chains"] == 2


def test_collection_preserves_mask_inclusion_weight_and_uneven_sequence_batches():
    rng = np.random.default_rng(91)
    arrays = {"features": rng.normal(size=(5, 512, 224)).astype(np.float32),
              "y": rng.normal(size=(5, 512, 2)).astype(np.float32) * 3,
              "base": rng.normal(size=(5, 512, 2)).astype(np.float32),
              "p3": rng.uniform(size=(5, 512)).astype(np.float32),
              "mask": np.ones((5, 512), bool), "ids": np.array([7, 7, 8, 8, 8])}
    arrays["mask"][0, :99] = False
    arrays["mask"][4, 32:] = False
    models = {name: FastMemory(mode) for name, mode in training.FIT_MODES.items()}
    actual = evaluation.collect_moments(arrays, models, [7, 8], 2.5, torch.device("cpu"), batch=3)
    y, base = torch.from_numpy(arrays["y"]), torch.from_numpy(arrays["base"])
    for mode, row_weights in enumerate((arrays["p3"] * arrays["mask"] * 2.5, arrays["mask"] * 2.5)):
        windows = sequence_moments(y, base, torch.from_numpy(row_weights)).numpy()
        expected = np.stack([windows[arrays["ids"] == seq].sum(0) for seq in (7, 8)])
        for arm in range(3):
            np.testing.assert_allclose(actual[arm, mode], expected, rtol=1e-14, atol=2e-12)


def passing_summary():
    return {"nondegenerate": True, "comparisons": {
        control: {"difference": {"p3": {"mean": gain, "targets": [gain, gain]},
                                  "all": {"mean": .001, "targets": [.001, .001]}},
                  "ci95": {"p3": {"mean": [.0001, .01]}}}
        for control, gain in (("base", .002), ("memory", .001))}}


@pytest.mark.parametrize("control", ["base", "memory"])
@pytest.mark.parametrize("fault", ["none", "mean", "lower", "target", "all", "nonfinite"])
def test_every_frozen_gate_is_required_in_each_cohort(control, fault):
    summary = passing_summary()
    comparison = summary["comparisons"][control]
    if fault == "mean":
        comparison["difference"]["p3"]["mean"] -= 1e-10
    elif fault == "lower":
        comparison["ci95"]["p3"]["mean"][0] = 0
    elif fault == "target":
        comparison["difference"]["p3"]["targets"][0] = -.00050001
    elif fault == "all":
        comparison["difference"]["all"]["mean"] = -1e-10
    elif fault == "nonfinite":
        summary["nondegenerate"] = False
    result = evaluation.joint_decision({"eval0": passing_summary(), "eval1": summary})
    assert result["passed"] == (fault == "none")
    with pytest.raises(ValueError, match="both"):
        evaluation.joint_decision({"eval0": summary})


def cache_fixture(tmp_path, monkeypatch):
    protocol, baseline, benchmark, plan_path = [tmp_path / name for name in ("protocol", "baseline", "bench.json", "plan.json")]
    for path in (protocol, baseline, benchmark):
        path.write_text("synthetic")
    monkeypatch.setattr(data, "PROTOCOL", protocol)
    monkeypatch.setattr(data, "BASE", baseline)
    monkeypatch.setattr(data, "source_hashes", lambda: {"cache.py": "cache_source"})
    monkeypatch.setattr(training, "source_hashes", lambda: {"training.py": "training_source"})
    monkeypatch.setattr(data, "require_benchmark", lambda path: {"path": str(Path(path).resolve()), "sha256": data.digest(path)})
    plan = {"roles": {role: {"ids": [10 + index], "chains": [20 + index], "starts": [[0, 19968]],
                             "inclusion_weight": 2.5 if role.startswith("eval") else 10.}
                       for index, role in enumerate(data.ROLES)}}
    plan_path.write_text(json.dumps(plan))
    monkeypatch.setattr(data, "load_plan", lambda path: json.loads(Path(path).read_text()))
    provenance = {"schema_version": 1, "experiment": "r13_fast_memory",
                  "plan": {"path": str(plan_path.resolve()), "sha256": data.digest(plan_path)},
                  "benchmark": data.require_benchmark(benchmark), "protocol_sha256": data.digest(protocol),
                  "source_sha256": data.source_hashes(),
                  "checkpoint": {"path": str(baseline), "sha256": data.digest(baseline)}}
    root = tmp_path / "cache"
    root.mkdir()
    rng = np.random.default_rng(26)
    roles = {}
    for role, entry in plan["roles"].items():
        arrays = data.allocate_arrays(root / role, entry)
        for name in ("features", "base", "y"):
            arrays[name][:] = rng.normal(size=arrays[name].shape)
            arrays[name][1, 32:] = 0
        arrays["p3"][:] = .3
        arrays["p3"][1, 32:] = 0
        arrays["ids"][:] = entry["ids"][0]
        arrays["starts"][:] = [0, 19968]
        positions = arrays["starts"][:, None] + np.arange(512)
        arrays["mask"][:] = (positions >= 99) & (positions < 20_000)
        meta = {**provenance, "complete": True, "role": role, "sequence_ids": entry["ids"],
                "sequence_chains": entry["chains"], "windows": 2,
                "scored_rows": int(arrays["mask"].sum()), "inclusion_weight": entry["inclusion_weight"],
                "arrays": data.finish_arrays(root / role, arrays)}
        (root / role / "meta.json").write_text(json.dumps(meta))
        roles[role] = data.digest(root / role / "meta.json")
    (root / "meta.json").write_text(json.dumps({**provenance, "complete": True, "roles": roles}))
    return plan_path, benchmark, root


@pytest.mark.parametrize("fault", ["none", "checkpoint", "source", "role", "ids", "starts", "mask", "scored_rows", "inclusion"])
def test_cache_validation_binds_metadata_and_actual_window_identities(tmp_path, monkeypatch, fault):
    plan, benchmark, root = cache_fixture(tmp_path, monkeypatch)
    root_meta = json.loads((root / "meta.json").read_text())
    path = root / "eval1/meta.json"
    meta = json.loads(path.read_text())
    if fault in ("checkpoint", "source"):
        root_meta[{"checkpoint": "checkpoint", "source": "source_sha256"}[fault]] = {}
    elif fault in ("role", "scored_rows", "inclusion"):
        key, value = {"role": ("role", "fit0"), "scored_rows": ("scored_rows", 999),
                      "inclusion": ("inclusion_weight", 1.)}[fault]
        meta[key] = value
    elif fault in ("ids", "starts", "mask"):
        array = np.load(root / "eval1" / f"{fault}.npy", mmap_mode="r+")
        array.flat[0] = {"ids": 999, "starts": 512, "mask": True}[fault]
        array.flush()
        meta["arrays"][fault]["sha256"] = data.digest(root / "eval1" / f"{fault}.npy")
    path.write_text(json.dumps(meta))
    root_meta["roles"]["eval1"] = data.digest(path)
    (root / "meta.json").write_text(json.dumps(root_meta))
    if fault == "none":
        result = training.prepare(plan, benchmark, root)
        assert set(result["roles"]) == set(data.ROLES)
        assert training.load_verified_role(result, "fit0")["ids"].tolist() == [10, 10]
    else:
        with pytest.raises(ValueError):
            training.prepare(plan, benchmark, root)


def test_fitting_round_trip_preserves_initialization_order_and_final_metadata(tmp_path, monkeypatch):
    plan, benchmark, root = cache_fixture(tmp_path, monkeypatch)
    prepared = training.prepare(plan, benchmark, root)
    arrays = training.load_verified_role(prepared, "fit0")
    torch.manual_seed(0)
    initial = FastMemory().state_dict()
    initial_hash = training.state_digest(initial)
    results = {}
    for mode in training.FIT_MODES:
        directory = tmp_path / mode
        results[mode] = training.train_arm(arrays, initial, directory, mode, {"synthetic": True},
                                          torch.device("cpu"), epochs=2, batch=1)
        saved = torch.load(directory / "last.pt", map_location="cpu", weights_only=True)
        model = FastMemory(training.FIT_MODES[mode])
        model.load_state_dict(saved["state_dict"], strict=True)
        assert results[mode]["state_sha256"] == training.state_digest(model.state_dict())
        assert saved["optimizer_steps"] == 4 and saved["initial_state_sha256"] == initial_hash
        assert not torch.equal(initial["head.weight"], model.head.weight)
        assert training.state_digest(initial) == initial_hash
        with pytest.raises(FileExistsError):
            training.train_arm(arrays, initial, directory, mode, {}, torch.device("cpu"), epochs=2, batch=1)
        with pytest.raises(ValueError, match="fixed run"):
            training.load_final(directory, mode, {"synthetic": True}, initial_hash)
    assert results["delta"]["batch_order_sha256"] == results["memory"]["batch_order_sha256"]
    monkeypatch.setattr(training, "source_hashes", lambda: {"changed": "source"})
    with pytest.raises(ValueError, match="sources"):
        training.load_verified_role(prepared, "fit0")


def test_failed_benchmark_stops_before_cache_access_or_gpu(tmp_path, monkeypatch):
    def reject(path):
        raise ValueError("benchmark failed")
    monkeypatch.setattr(data, "require_benchmark", reject)
    monkeypatch.setattr(data, "load_plan", lambda *args: pytest.fail("opened cache planning"))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *args: pytest.fail("opened GPU"))
    out = tmp_path / "out"
    args = SimpleNamespace(plan="none", benchmark="bad", cache="none", out=out)
    with pytest.raises(ValueError, match="benchmark"):
        training.run(args)
    assert not out.exists()
    out.mkdir()
    with pytest.raises(FileExistsError):
        training.run(args)


@pytest.mark.parametrize("fault", ["none", "mode", "initial", "steps", "log", "weights"])
def test_final_loader_requires_the_completed_fixed_run(tmp_path, fault):
    model = FastMemory("delta")
    state = model.state_dict()
    initial_hash, provenance = training.state_digest(state), {"synthetic": True}
    checkpoint = {"state_dict": state, "mode": "delta", "rank": 8, "recipe": training.RECIPE,
                  "optimizer_steps": 96, "initial_state_sha256": initial_hash, "provenance": provenance}
    records = [{"epoch": epoch, "steps": 16 * (epoch + 1), "mean_batch_loss": 1.0} for epoch in range(6)]
    if fault == "mode":
        checkpoint["mode"] = "hebbian"
    elif fault == "initial":
        checkpoint["initial_state_sha256"] = "different"
    elif fault == "steps":
        checkpoint["optimizer_steps"] = 95
    elif fault == "log":
        records = records[:-1]
    elif fault == "weights":
        state["head.weight"][0, 0] = float("nan")
    torch.save(checkpoint, tmp_path / "last.pt")
    (tmp_path / "log.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    meta = {**checkpoint, "state_dict": None, "state_sha256": training.state_digest(state),
            "checkpoint_sha256": data.digest(tmp_path / "last.pt"),
            "log_sha256": data.digest(tmp_path / "log.jsonl")}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    if fault == "none":
        actual = training.load_final(tmp_path, "delta", provenance, initial_hash)
        assert training.state_digest(actual.state_dict()) == initial_hash
    else:
        with pytest.raises(ValueError):
            training.load_final(tmp_path, "delta", provenance, initial_hash)


def test_all_four_final_models_are_loaded_before_any_evaluation_tensor(tmp_path, monkeypatch):
    events = []
    prepared = {"roles": {role: {} for role in data.ROLES}, "training_source_sha256": {},
                "plan": {"roles": {role: {"ids": [10, 11, 12], "chains": [1, 1, 2], "inclusion_weight": 2.5}
                                   for role in data.ROLES}}}
    def load_role(prepared, role):
        events.append(("cache", role))
        if role.startswith("eval"):
            assert len([event for event in events if event[0] == "final"]) == 4
        return {"ids": np.arange(1024)}
    def train_arm(arrays, initial, directory, mode, provenance, device):
        events.append(("train", directory.name))
        return {"optimizer_steps": 96, "initial_state_sha256": training.state_digest(initial),
                "batch_order_sha256": ["same"] * 6}
    def load_final(directory, *args):
        events.append(("final", directory.name))
        return object()
    monkeypatch.setattr(training, "load_verified_role", load_role)
    monkeypatch.setattr(training, "train_arm", train_arm)
    monkeypatch.setattr(training, "load_final", load_final)
    monkeypatch.setattr(training, "collect_moments", lambda *args: np.ones((3, 2, 3, 6, 2)))
    monkeypatch.setattr(training, "summarize", lambda *args: passing_summary())
    result = training.execute(prepared, tmp_path / "out", torch.device("cpu"))
    assert result["passed"] and (tmp_path / "out/evaluation.json").exists()
    assert [event for event in events if event[0] == "cache"] == [
        ("cache", "fit0"), ("cache", "fit1"), ("cache", "eval0"), ("cache", "eval1")]
