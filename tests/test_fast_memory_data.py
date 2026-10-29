"""Synthetic CPU evidence for frozen R13 selections and guarded cache construction."""
import copy
import json

import numpy as np
import pytest
import torch

from connectome.model import ModelConfig, SeqModel
from scripts import fast_memory_data as data


def topology(tmp_path, monkeypatch):
    root, runs = tmp_path / "data", tmp_path / "runs"
    (root / "train").mkdir(parents=True)
    (runs / "probes").mkdir(parents=True)
    seq_path, chain_path = root / "train/seq_ix.npy", runs / "probes/chain_ids_m2.npy"
    np.save(seq_path, np.arange(1032) + 10000)
    chains = np.arange(1034)
    chains[1] = 0
    np.save(chain_path, chains)
    protocol = tmp_path / "protocol.md"
    protocol.write_text("fixed synthetic protocol")
    monkeypatch.setattr(data, "ROOT", root)
    monkeypatch.setattr(data, "RUNS", runs)
    monkeypatch.setattr(data, "PROTOCOL", protocol)
    monkeypatch.setattr(data, "source_hashes", lambda: {"synthetic.py": "s" * 64})
    parent = {"schema_version": 1, "n_train": 1032, "train_seq_ix_sha256": data.digest(seq_path),
              "chain_ids_sha256": data.digest(chain_path), "n_chain_ids": len(chains),
              "fit_ids": list(range(1024)), "holdout_ids": list(range(1024, 1028)),
              "reserved_ids": list(range(1028, 1032)), "exclude_valid_chains": True}
    path = tmp_path / "parent.json"
    path.write_text(json.dumps(parent))
    return path, parent, chains


def test_manifest_is_deterministic_disjoint_and_never_opens_rows(tmp_path, monkeypatch):
    parent, _, chains = topology(tmp_path, monkeypatch)
    monkeypatch.setattr(data, "Split", lambda *args: pytest.fail("opened rows"))
    path = tmp_path / "plan.json"
    plan = data.write_plan(path, parent)
    assert data.load_plan(path) == plan == data.build_plan(parent)
    seen, seen_chains = set(), set()
    for role_index, role in enumerate(data.ROLES):
        entry = plan["roles"][role]
        ids, selected_chains = entry["ids"], set(entry["chains"])
        assert len(ids) == 256 and ids == sorted(set(ids))
        assert not seen.intersection(ids) and not seen_chains.intersection(selected_chains)
        assert entry["chains"] == chains[ids].tolist()
        assert set(ids) <= set(range(1024))
        for row_id, starts in zip(ids, entry["starts"], strict=True):
            assert starts == data.window_starts(role_index, row_id).tolist()
            assert starts == sorted(set(starts)) and len(starts) == (4 if role.startswith("fit") else 16)
        seen.update(ids)
        seen_chains.update(selected_chains)
    assert seen == set(range(1024)) and plan["roles"]["eval0"]["inclusion_weight"] == 2.5
    with pytest.raises(FileExistsError):
        data.write_plan(path, parent)


def test_skipped_whole_chain_is_retained_for_next_cohort(monkeypatch):
    class Ordered:
        def permutation(self, values):
            return np.asarray(values)
    monkeypatch.setattr(data.np.random, "default_rng", lambda seed: Ordered())
    # The size-two chain cannot fill fit0's one remaining place; it must survive for eval0.
    chains = np.repeat(np.arange(8), [3, 2, 1, 2, 4, 1, 1, 2])
    chosen = data.select_cohorts(np.arange(len(chains)), chains, size=4)
    np.testing.assert_array_equal(chosen["fit0"], [0, 1, 2, 5])
    np.testing.assert_array_equal(chosen["eval0"], [3, 4, 6, 7])
    assert len(set().union(*(set(ids) for ids in chosen.values()))) == 16


@pytest.mark.parametrize("fault", ["windows", "chains", "parent", "protocol", "source"])
def test_changed_planning_inputs_or_selections_are_rejected(tmp_path, monkeypatch, fault):
    parent_path, parent, _ = topology(tmp_path, monkeypatch)
    path = tmp_path / "plan.json"
    plan = data.write_plan(path, parent_path)
    if fault == "windows":
        plan["roles"]["fit0"]["starts"][0][0] += 512
    elif fault == "chains":
        plan["roles"]["eval0"]["chains"][0] = 99999
    elif fault == "parent":
        parent["exclude_valid_chains"] = False
        parent_path.write_text(json.dumps(parent))
    elif fault == "protocol":
        data.PROTOCOL.write_text("changed")
    else:
        monkeypatch.setattr(data, "source_hashes", lambda: {"synthetic.py": "changed"})
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        data.load_plan(path)


def test_normalization_and_predictions_preserve_full_prefix_across_windows(tmp_path):
    torch.manual_seed(215)
    model = SeqModel(ModelConfig(hidden=4, d_in=4)).eval()
    model.feat_mean.copy_(torch.randn(224) * .1)
    model.feat_std.copy_(torch.rand(224) + .5)
    x = torch.randn(2, 544, 112)
    features, predictions = data.full_prefix_arrays(model, x, chunk=129)
    with torch.no_grad():
        raw, _ = model.features(x, model.init_feat_state(x[:, 0]))
        expected_features = ((raw - model.feat_mean) / model.feat_std).numpy()
        expected_predictions = model(x)[0].numpy()
    np.testing.assert_array_equal(features, expected_features)
    np.testing.assert_allclose(predictions, expected_predictions, atol=1e-6, rtol=1e-6)
    y = np.broadcast_to(np.arange(544, dtype=np.float32)[None, :, None], (2, 544, 2))
    role = {"ids": [7, 19], "starts": [[0, 512], [0, 512]]}
    directory = tmp_path / "cache"
    arrays = data.allocate_arrays(directory, role)
    assert data.write_windows(arrays, 0, role["ids"], role["starts"], features, predictions, y,
                              np.full((2, 544), .3, np.float32)) == 4
    np.testing.assert_array_equal(arrays["ids"], [7, 7, 19, 19])
    np.testing.assert_array_equal(arrays["starts"], [0, 512, 0, 512])
    np.testing.assert_array_equal(arrays["features"][1, :32], expected_features[0, 512:])
    assert not arrays["features"][1, 32:].any()
    assert not arrays["mask"][0, :99].any() and arrays["mask"][0, 99:].all()
    assert arrays["mask"][1, :32].all() and not arrays["mask"][1, 32:].any()
    np.testing.assert_array_equal(arrays["y"][1, :32, 0], np.arange(512, 544))
    assert not arrays["y"][1, 32:].any() and not arrays["p3"][1, 32:].any()


def benchmark_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "REPO", tmp_path)
    source_names = ("connectome/fast_memory.py", "connectome/fast_memory_cpu.py",
                    "scripts/fast_memory_bench.py", "connectome/engine.py")
    for name in source_names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    protocol = tmp_path / "protocol.md"
    protocol.write_text("frozen")
    monkeypatch.setattr(data, "PROTOCOL", protocol)
    parity = {"passed": True, "max_abs": 1e-7, "wrapper_max_abs": 1e-7, "tolerance": 1e-5,
              "causal_prefix": True, "sequence_reset": True, "periodic_reset_parity": True}
    timing = {"baseline_us": [20.] * 5, "combined_us": [21.] * 5, "paired_extra_us": [1.] * 5,
              "median_extra_us": 1., "median_baseline_us": 20., "relative_overhead": .05,
              "passed": True, "finite_outputs": True}
    receipt = {"schema_version": 1, "experiment": "r13_fast_memory", "phase": "feasibility",
               "passed": True, "protocol_sha256": data.digest(protocol),
               "source_sha256": {name: data.digest(tmp_path / name) for name in source_names},
               "repeats": 5, "rows_per_repeat": 20_000, "gates": {"all_modes": True},
               "parity": {name: copy.deepcopy(parity) for name in ("delta", "hebbian")},
               "timing": {name: copy.deepcopy(timing) for name in ("delta", "hebbian")}}
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(receipt))
    return path, receipt


@pytest.mark.parametrize("fault", ["none", "schema", "phase", "failed", "protocol", "source", "gate", "repeats",
                                  "rows", "parity", "wrapper", "reset", "time", "relative", "summary", "nan"])
def test_benchmark_guard_recomputes_limits_and_stops_before_model_rows_or_gpu(tmp_path, monkeypatch, fault):
    path, receipt = benchmark_fixture(tmp_path, monkeypatch)
    if fault in ("schema", "phase", "failed", "protocol", "source", "gate", "repeats", "rows"):
        key, value = {"schema": ("schema_version", 2), "phase": ("phase", "unknown"), "failed": ("passed", False),
                      "protocol": ("protocol_sha256", "wrong"), "source": ("source_sha256", {}),
                      "gate": ("gates", {"bad": False}), "repeats": ("repeats", 4),
                      "rows": ("rows_per_repeat", 19999)}[fault]
        receipt[key] = value
    elif fault in ("parity", "wrapper", "reset"):
        key, value = {"parity": ("max_abs", .01), "wrapper": ("wrapper_max_abs", .01),
                      "reset": ("periodic_reset_parity", False)}[fault]
        receipt["parity"]["delta"][key] = value
    elif fault != "none":
        key, value = {"time": ("combined_us", [23.] * 5), "relative": ("relative_overhead", .11),
                      "summary": ("median_extra_us", 0.), "nan": ("paired_extra_us", [float("nan")] * 5)}[fault]
        receipt["timing"]["hebbian"][key] = value
    path.write_text(json.dumps(receipt))
    monkeypatch.setattr(data, "load_plan", lambda path: {})
    monkeypatch.setattr(data, "load_base", lambda *args: pytest.fail("opened model"))
    monkeypatch.setattr(data, "Split", lambda *args: pytest.fail("opened rows"))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *args: pytest.fail("opened GPU"))
    if fault == "none":
        assert data.require_benchmark(path)["sha256"] == data.digest(path)
    else:
        with pytest.raises(ValueError):
            data.cache("plan.json", path, tmp_path / "cache")
        assert not (tmp_path / "cache").exists()


def test_cache_hashes_shapes_and_completion_marker_are_verified(tmp_path):
    role = {"ids": [7], "starts": [[0]]}
    arrays = data.allocate_arrays(tmp_path / "cache", role)
    arrays["ids"][:] = 7
    for name in ("features", "base", "y", "p3", "mask", "starts"):
        arrays[name][:] = 0
    metadata = {"schema_version": 1, "experiment": "r13_fast_memory", "complete": True,
                "windows": 1, "arrays": data.finish_arrays(tmp_path / "cache", arrays)}
    path = tmp_path / "cache/meta.json"
    path.write_text(json.dumps(metadata))
    loaded, checked = data.load_cache(path.parent)
    assert checked == metadata and not loaded["features"].flags.writeable
    arrays["features"][0, 0, 0] = 1
    arrays["features"].flush()
    with pytest.raises(ValueError, match="hash"):
        data.load_cache(path.parent)
    metadata["complete"] = False
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="incomplete"):
        data.load_cache(path.parent)


def test_complete_role_cache_preserves_batch_identity_and_verifiable_files(tmp_path, monkeypatch):
    torch.manual_seed(17)
    model = SeqModel(ModelConfig(hidden=4, d_in=4)).eval()
    x, y, p3 = torch.randn(2, 544, 112), torch.randn(2, 544, 2), torch.rand(2, 544)
    role = {"ids": [7, 19], "chains": [2, 5], "starts": [[0, 512], [0, 512]], "inclusion_weight": 10.}
    seen = []
    def prefetch(_split, batches, **kwargs):
        assert kwargs == {"depth": 1, "with_p": True, "reuse": True}
        for ids in batches:
            seen.extend(ids.tolist())
            selected = [role["ids"].index(int(row)) for row in ids]
            yield x[selected], y[selected], torch.zeros(len(ids), 544, dtype=torch.bool), p3[selected]
    monkeypatch.setattr(data, "Prefetcher", prefetch)
    provenance = {"schema_version": 1, "experiment": "r13_fast_memory", "source_sha256": {"synthetic": "hash"}}
    directory = tmp_path / "fit0"
    written = data.cache_role(directory, role, object(), model, torch.device("cpu"), provenance, batch=1)
    arrays, loaded = data.load_cache(directory)
    assert seen == role["ids"] and loaded == written
    assert loaded["scored_rows"] == 890 and loaded["windows"] == 4
    assert loaded["sequence_ids"] == role["ids"] and loaded["sequence_chains"] == role["chains"]
    np.testing.assert_array_equal(arrays["y"][3, :32], y[1, 512:].numpy())
    np.testing.assert_array_equal(arrays["p3"][2], p3[1, :512].numpy())
    with pytest.raises(FileExistsError):
        data.allocate_arrays(directory, role)


@pytest.mark.parametrize("config", [ModelConfig(hidden=64), ModelConfig(rnn="lstm"),
                                  ModelConfig(extra={"events": True}), ModelConfig(feat_diff=False)])
def test_base_config_rejects_other_feature_or_recurrent_models(config):
    with pytest.raises(ValueError, match="ordinary"):
        data.ordinary_config(config.to_json())


def test_existing_cache_is_preserved_before_reading_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "load_plan", lambda *args: pytest.fail("opened plan"))
    with pytest.raises(FileExistsError):
        data.cache("missing", "missing", tmp_path)
