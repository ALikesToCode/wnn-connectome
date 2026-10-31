"""Synthetic CPU checks for explicit cohorts and validation-free target fits."""
import copy
import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from connectome import data, train
from connectome.model import ModelConfig, SeqModel
from connectome.research_cohort import load_cohort_plan, validate_initializer


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_plan(tmp_path):
    seq_path, chain_path = tmp_path / "seq_ix.npy", tmp_path / "chains.npy"
    np.save(seq_path, np.arange(100, 112, dtype=np.int64))
    np.save(chain_path, np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 9, 9], np.int64))
    plan = {"schema_version": 1, "n_train": 12, "train_seq_ix_sha256": digest(seq_path),
            "chain_ids_sha256": digest(chain_path), "n_chain_ids": 14,
            "fit_ids": [0, 1, 2, 3], "holdout_ids": [4, 5], "reserved_ids": [6, 7],
            "exclude_valid_chains": True}
    return plan, seq_path, chain_path


def load_fixture(tmp_path, plan, seq_path, chain_path):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return load_cohort_plan(path, n_train=12, seq_ix_path=seq_path, chain_path=chain_path)


def test_valid_plan_keeps_exact_ids_unused_rows_and_complete_receipt(tmp_path):
    plan, seq_path, chain_path = fixture_plan(tmp_path)
    cohort = load_fixture(tmp_path, plan, seq_path, chain_path)
    for name in ("fit_ids", "holdout_ids", "reserved_ids"):
        np.testing.assert_array_equal(getattr(cohort, name), plan[name])
        assert not getattr(cohort, name).flags.writeable
        assert cohort.receipt[name] == plan[name]
    assert cohort.receipt["unassigned_count"] == 4
    assert cohort.receipt["chain_counts"] == {"fit_ids": 2, "holdout_ids": 1, "reserved_ids": 1}
    assert cohort.receipt["plan_sha256"] == digest(tmp_path / "plan.json")
    assert cohort.receipt["train_seq_ix_sha256"] == digest(seq_path)
    assert cohort.receipt["chain_ids_sha256"] == digest(chain_path)
    json.dumps(cohort.receipt, allow_nan=False)


@pytest.mark.parametrize(("key", "value"), [
    ("fit_ids", []), ("holdout_ids", []), ("fit_ids", [1, 0]), ("holdout_ids", [4, 4]),
    ("fit_ids", [-1, 1]), ("reserved_ids", [12]), ("fit_ids", [0., 1.]),
    ("reserved_ids", [True]), ("fit_ids", [0, True]), ("holdout_ids", [[4], [5]]), ("fit_ids", "0,1"),
    ("schema_version", True), ("schema_version", 2), ("n_train", 13),
    ("n_chain_ids", 13), ("exclude_valid_chains", "true"),
    ("train_seq_ix_sha256", "0" * 64), ("chain_ids_sha256", "0" * 64),
])
def test_invalid_ids_schema_and_hashes_are_rejected(tmp_path, key, value):
    plan, seq_path, chain_path = fixture_plan(tmp_path)
    plan[key] = value
    with pytest.raises(ValueError):
        load_fixture(tmp_path, plan, seq_path, chain_path)


@pytest.mark.parametrize(("left", "right"), [("fit_ids", "holdout_ids"), ("fit_ids", "reserved_ids"),
                                             ("holdout_ids", "reserved_ids")])
@pytest.mark.parametrize("overlap", ["sequence", "chain"])
def test_every_partition_pair_rejects_sequence_and_chain_overlap(tmp_path, left, right, overlap):
    plan, seq_path, chain_path = fixture_plan(tmp_path)
    anchor = plan[left][0]
    plan[left] = [anchor]
    plan[right] = [anchor if overlap == "sequence" else anchor + 1]
    with pytest.raises(ValueError, match=f"{'sequence' if overlap == 'sequence' else 'known-chain'} overlap"):
        load_fixture(tmp_path, plan, seq_path, chain_path)


@pytest.mark.parametrize("partition", ["fit_ids", "holdout_ids", "reserved_ids"])
def test_valid_chain_exclusion_covers_all_selected_partitions(tmp_path, partition):
    plan, seq_path, chain_path = fixture_plan(tmp_path)
    chains = np.load(chain_path)
    chains[-1] = chains[plan[partition][0]]
    np.save(chain_path, chains)
    plan["chain_ids_sha256"] = digest(chain_path)
    with pytest.raises(ValueError, match=f"{partition} overlaps a valid"):
        load_fixture(tmp_path, plan, seq_path, chain_path)
    plan["exclude_valid_chains"] = False
    load_fixture(tmp_path, plan, seq_path, chain_path)


def test_optional_reserved_and_chain_exclusion_defaults(tmp_path):
    plan, seq_path, chain_path = fixture_plan(tmp_path)
    del plan["reserved_ids"], plan["exclude_valid_chains"]
    cohort = load_fixture(tmp_path, plan, seq_path, chain_path)
    assert cohort.reserved_ids.shape == (0,) and cohort.reserved_ids.dtype == np.int64
    assert not cohort.receipt["exclude_valid_chains"] and cohort.receipt["unassigned_count"] == 6


@pytest.mark.parametrize("fault", ["none", "receipt_missing", "receipt_hash", "in_act", "out_scale", "extra", "config_missing", "config_invalid"])
def test_initializer_requires_matching_plan_and_effective_config(tmp_path, fault):
    plan, seq_path, chain_path = fixture_plan(tmp_path)
    cohort = load_fixture(tmp_path, plan, seq_path, chain_path)
    config = ModelConfig(hidden=4, d_in=4)
    source = json.loads(config.to_json())
    checkpoint = {"research_cohort": copy.deepcopy(cohort.receipt), "config": source}
    if fault == "receipt_missing":
        del checkpoint["research_cohort"]
    elif fault == "receipt_hash":
        checkpoint["research_cohort"]["plan_sha256"] = "0" * 64
    elif fault == "in_act":
        source["in_act"] = "tanh"
    elif fault == "out_scale":
        source["out_scale"] = 2
    elif fault == "extra":
        source["extra"]["dropout"] = .1
    elif fault == "config_missing":
        del checkpoint["config"]
    elif fault == "config_invalid":
        checkpoint["config"] = "[]"
    else:
        source["head_act"] = "unused_with_linear_head"
        source["extra"]["dropout"] = 0.
    if fault == "none":
        validate_initializer(checkpoint, cohort=cohort, config=config)
    else:
        with pytest.raises(ValueError, match="initializer"):
            validate_initializer(checkpoint, cohort=cohort, config=config)


@pytest.mark.parametrize("fault", ["seq_dtype", "seq_duplicate", "seq_length", "chain_negative", "chain_float", "chain_rank", "missing"])
def test_malformed_local_mappings_fail_even_with_matching_hashes(tmp_path, fault):
    plan, seq_path, chain_path = fixture_plan(tmp_path)
    if fault == "missing":
        del plan["fit_ids"]
    elif fault.startswith("seq_"):
        values = np.arange(100, 112)
        if fault == "seq_dtype":
            values = values.astype(np.float64)
        elif fault == "seq_duplicate":
            values[1] = values[0]
        else:
            values = values[:-1]
        np.save(seq_path, values)
        plan["train_seq_ix_sha256"] = digest(seq_path)
    else:
        values = np.load(chain_path)
        if fault == "chain_negative":
            values[0] = -1
        elif fault == "chain_float":
            values = values.astype(np.float64)
        else:
            values = values[:, None]
        np.save(chain_path, values)
        plan["chain_ids_sha256"] = digest(chain_path)
    with pytest.raises(ValueError):
        load_fixture(tmp_path, plan, seq_path, chain_path)


@pytest.mark.parametrize("flags", [["--train-on-valid", "A"], ["--max-train", "8"],
                                   ["--bag-frac", ".5"], ["--folds", "4"], ["--no-train-data"]])
def test_conflicting_cli_selection_fails_before_data_or_gpu(monkeypatch, flags):
    monkeypatch.setattr(train, "Split", lambda *a, **k: pytest.fail("opened row data"))
    monkeypatch.setattr(train, "SeqModel", lambda *a, **k: pytest.fail("constructed model"))
    monkeypatch.setattr(sys, "argv", ["train", "--name", "synthetic", "--cohort-plan", "absent.json", *flags])
    with pytest.raises(SystemExit) as error:
        train.main()
    assert error.value.code == 2


def synthetic_training(tmp_path, monkeypatch):
    root, runs = tmp_path / "data", tmp_path / "runs"
    rng = np.random.default_rng(17)
    length, n_train, n_valid = 120, 10, 3
    for name, n in (("train", n_train), ("valid", n_valid)):
        directory = root / name
        directory.mkdir(parents=True)
        np.save(directory / "X.npy", rng.normal(size=(n, length, 112)).astype(np.float32))
        np.save(directory / "Y.npy", rng.normal(0, .5, (n, length, 2)).astype(np.float32))
        np.save(directory / "M.npy", np.ones((n, length), bool))
        np.save(directory / "seq_ix.npy", np.arange(100, 100 + n, dtype=np.int64))
    chain_path = runs / "probes/chain_ids_m2.npy"
    chain_path.parent.mkdir(parents=True)
    np.save(chain_path, np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 8, 9, 10], np.int64))
    plan = {"schema_version": 1, "n_train": n_train,
            "train_seq_ix_sha256": digest(root / "train/seq_ix.npy"), "chain_ids_sha256": digest(chain_path),
            "n_chain_ids": n_train + n_valid, "fit_ids": [0, 1, 2, 3], "holdout_ids": [4, 5],
            "reserved_ids": [6, 7], "exclude_valid_chains": True}
    plan_path = tmp_path / "cohort.json"
    plan_path.write_text(json.dumps(plan))
    for module in (data, train):
        monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(train, "RUNS", runs)
    monkeypatch.setattr(train, "T", length)
    monkeypatch.setattr(train, "VALID_B", np.array([1, 2]))
    # Redirect only the trainer's device factory; all tensor operations stay on CPU.
    cpu_torch = SimpleNamespace(**torch.__dict__)
    cpu_torch.device = lambda *a, **k: torch.device("cpu")
    cpu_torch.backends = SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
                                         cudnn=SimpleNamespace(allow_tf32=False))
    cpu_torch.cuda = SimpleNamespace(set_per_process_memory_fraction=lambda *a, **k: pytest.fail("CUDA used"))
    monkeypatch.setattr(train, "torch", cpu_torch)
    observed = {"fit": [], "stats": [], "eval": []}
    def prefetch(split, batches, **kwargs):
        for ids in batches:
            observed["fit"].append((split.dir.name, np.sort(ids).tolist()))
            yield tuple(torch.from_numpy(value) for value in split.batch(ids))
    monkeypatch.setattr(train, "Prefetcher", prefetch)
    fit_stats = train.fit_feature_stats
    def stats(model, split, ids, device):
        observed["stats"].append((split.dir.name, ids.tolist()))
        fit_stats(model, split, ids, device)
    monkeypatch.setattr(train, "fit_feature_stats", stats)
    def evaluate(model, split, ids, device, subsets=None, batch=128):
        observed["eval"].append((split.dir.name, ids.tolist(), subsets))
        return {"wp_all": 0., "wp_mask": .3, "wp_mask_B": .2,
                "wp_all_B": .1, "t0_mask": .25, "t1_mask": .35}
    monkeypatch.setattr(train, "evaluate", evaluate)
    return runs, plan, plan_path, observed


def run_training(monkeypatch, name, *flags):
    monkeypatch.setattr(sys, "argv", ["train", "--name", name, "--hidden", "4", "--d-in", "4",
                                     "--layers", "2", "--epochs", "2", "--batch", "2", "--chunk", "80",
                                     "--holdout", "2", *flags])
    train.main()


@pytest.mark.parametrize("eval_every", [1, 50])
def test_cohort_training_and_stats_use_only_fit_ids_and_never_score_valid_or_reserved(tmp_path, monkeypatch, eval_every):
    runs, plan, path, observed = synthetic_training(tmp_path, monkeypatch)
    run_training(monkeypatch, "planned", "--cohort-plan", str(path), "--no-valid-eval", "--eval-every", str(eval_every))
    assert observed["stats"] == [("train", plan["fit_ids"])]
    assert len(observed["fit"]) == 4
    assert all(split == "train" and set(ids) <= set(plan["fit_ids"]) for split, ids in observed["fit"])
    assert len(observed["eval"]) == (2 if eval_every == 1 else 1)
    assert all(split == "train" and ids == plan["holdout_ids"] for split, ids, _ in observed["eval"])
    meta = json.loads((runs / "planned/meta.json").read_text())
    assert meta["research_cohort"]["plan_sha256"] == digest(path)
    assert meta["research_cohort"]["reserved_ids"] == plan["reserved_ids"]
    for filename in ("last.pt", "best.pt"):
        saved = torch.load(runs / "planned" / filename, map_location="cpu", weights_only=True)
        assert saved["research_cohort"] == meta["research_cohort"]
    log = [json.loads(line) for line in (runs / "planned/log.jsonl").read_text().splitlines()]
    assert all(not any("valid" in key for key in row) for row in log)
    assert log[-1]["hold_all"] == 0.  # Zero holdout correlation still writes best.pt.


def test_existing_default_split_and_valid_evaluation_remain_unchanged(tmp_path, monkeypatch):
    _, _, _, observed = synthetic_training(tmp_path, monkeypatch)
    run_training(monkeypatch, "default", "--eval-every", "50")
    fit, held = data.holdout_split(10, 2, seed=0)
    assert observed["stats"] == [("train", fit.tolist())]
    assert [(split, ids) for split, ids, _ in observed["eval"]] == [("valid", [0, 1, 2]), ("train", held.tolist())]
    assert observed["eval"][0][2]["B"].tolist() == [1, 2]


def test_reserved_cohort_requires_no_valid_eval_before_model_construction(tmp_path, monkeypatch):
    _, _, path, _ = synthetic_training(tmp_path, monkeypatch)
    monkeypatch.setattr(train, "SeqModel", lambda *a, **k: pytest.fail("model constructed before isolation check"))
    with pytest.raises(SystemExit) as error:
        run_training(monkeypatch, "invalid", "--cohort-plan", str(path))
    assert error.value.code == 2


def test_changed_cohort_hash_fails_before_model_construction(tmp_path, monkeypatch):
    _, plan, path, _ = synthetic_training(tmp_path, monkeypatch)
    changed = copy.deepcopy(plan)
    changed["chain_ids_sha256"] = "0" * 64
    path.write_text(json.dumps(changed))
    monkeypatch.setattr(train, "SeqModel", lambda *a, **k: pytest.fail("model constructed before plan validation"))
    with pytest.raises(SystemExit) as error:
        run_training(monkeypatch, "invalid", "--cohort-plan", str(path), "--no-valid-eval")
    assert error.value.code == 2


@pytest.mark.parametrize("cohort_mode", [False, True])
def test_initializer_roundtrip_preserves_legacy_loading_and_cohort_receipt(tmp_path, monkeypatch, cohort_mode):
    runs, _, path, observed = synthetic_training(tmp_path, monkeypatch)
    model = SeqModel(ModelConfig(hidden=4, d_in=4, layers=2))
    checkpoint = {"config": model.cfg.to_json(), "state_dict": model.state_dict()}
    flags = []
    if cohort_mode:
        cohort = load_cohort_plan(path, n_train=10, seq_ix_path=tmp_path / "data/train/seq_ix.npy",
                                  chain_path=runs / "probes/chain_ids_m2.npy")
        checkpoint["research_cohort"] = cohort.receipt
        flags = ["--cohort-plan", str(path)]
    initial = tmp_path / "initial.pt"
    torch.save(checkpoint, initial)
    run_training(monkeypatch, "initialized", "--init", str(initial), "--no-valid-eval", *flags)
    assert not observed["stats"]
    saved = torch.load(runs / "initialized/last.pt", map_location="cpu", weights_only=True)
    assert ("research_cohort" in saved) is cohort_mode
    if cohort_mode:
        assert saved["research_cohort"] == checkpoint["research_cohort"]


def test_bad_initializer_fails_before_loading_weights_or_fitting(tmp_path, monkeypatch):
    _, _, path, observed = synthetic_training(tmp_path, monkeypatch)
    initial = tmp_path / "missing_lineage.pt"
    model = SeqModel(ModelConfig(hidden=4, d_in=4, layers=2))
    torch.save({"config": model.cfg.to_json(), "state_dict": model.state_dict()}, initial)
    monkeypatch.setattr(SeqModel, "load_state_dict", lambda *a, **k: pytest.fail("weights mutated before lineage validation"))
    with pytest.raises(ValueError, match="initializer cohort-plan hash"):
        run_training(monkeypatch, "invalid_init", "--init", str(initial), "--cohort-plan", str(path), "--no-valid-eval")
    assert observed == {"fit": [], "stats": [], "eval": []}


def test_no_valid_eval_selects_zero_base_score_over_negative_ema(tmp_path, monkeypatch):
    runs, _, path, _ = synthetic_training(tmp_path, monkeypatch)
    monkeypatch.setattr(train, "evaluate", lambda model, *a, **k: {"wp_all": 0. if model.training else -.2})
    run_training(monkeypatch, "ema", "--cohort-plan", str(path), "--no-valid-eval", "--weight-ema", ".9", "--eval-every", "50")
    best = torch.load(runs / "ema/best.pt", map_location="cpu", weights_only=True)
    last = torch.load(runs / "ema/last.pt", map_location="cpu", weights_only=True)
    assert best["rec"]["hold_all"] == 0. and best["rec"]["ema_hold_all"] == -.2
    for key in last["state_dict"]:
        torch.testing.assert_close(best["state_dict"][key], last["state_dict"][key], rtol=0, atol=0)
