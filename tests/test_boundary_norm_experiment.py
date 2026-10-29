"""Synthetic CPU checks for matched initialization and fixed research gates."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from connectome import boundary_norm_experiment as experiment
from connectome.boundary_norm_metrics import ARMS, MODES, decision_gates, paired_summary
from connectome.model import SeqModel
from scripts import boundary_norm_eval as evaluation
from scripts import boundary_norm_prepare as preparation

torch.set_num_threads(2)


def cohort_fixture(tmp_path):
    holdout = np.sort(np.random.default_rng(0).permutation(500)[:400])[:5]
    return SimpleNamespace(fit_ids=np.arange(48, 304), holdout_ids=holdout,
                           reserved_ids=np.array([10, 11]),
                           receipt={"plan_sha256": "a" * 64, "plan_path": str(tmp_path / "cohort.json"),
                                    "n_train": 500})


def ordinary_state():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = SeqModel(experiment.fixed_config("base"))
    state = model.state_dict()
    state["feat_mean"] = torch.linspace(-.3, .3, 224)
    state["feat_std"] = torch.linspace(.2, 2., 224)
    return state


def correlation_moments(correlations, scales=None):
    correlations = np.asarray(correlations, float)
    values = np.zeros((*correlations.shape, 2, 5, 6, 2))
    scales = np.ones(correlations.shape[0]) if scales is None else np.asarray(scales)
    values[..., 0, :] = 1
    values[..., 3, :] = 1
    values[..., 4, :] = scales[:, None, None, None, None] ** 2
    values[..., 5, :] = correlations[:, :, None, None, None] * scales[:, None, None, None, None]
    return values


def passing_summary(phase="screen"):
    count = 1 if phase == "screen" else 3
    return paired_summary(correlation_moments(np.tile([.61, .6, .59], (count, 1))),
                          np.array([1, 1, 2, 3, 4]), list(range(count)), repeats=17)


def test_seed_pairing_averages_score_changes_and_shares_draws():
    correlations = np.array([[.3, .2, .1], [.8, .3, .2], [.5, .4, .3]])
    moments = correlation_moments(correlations, scales=[1, 7, 100])
    summary = paired_summary(moments, np.array([1, 1, 2, 3, 4]), [0, 1, 2], repeats=19)
    expected = np.mean(correlations[:, 0] - correlations[:, 1])
    assert summary["comparisons"]["affine"]["mean"]["p3"]["mean"] == pytest.approx(expected)
    np.testing.assert_allclose(summary["comparisons"]["affine"]["ci95"]["p3"]["mean"], expected)
    assert summary["bootstrap"]["seed"] == 2026102914
    assert summary["bootstrap"]["chains"] == 4


@pytest.mark.parametrize("control", ["affine", "base"])
@pytest.mark.parametrize("fault", ["gain", "target", "all", "unlinked"])
def test_screen_requires_both_controls_and_unlinked_guard(control, fault):
    summary, unlinked = passing_summary(), passing_summary()
    assert decision_gates(summary, "screen", unlinked)["passed"]
    compared = summary["comparisons"][control]
    if fault == "gain":
        compared["mean"]["p3"]["mean"] = .000499999
    elif fault == "target":
        compared["mean"]["p3"]["targets"][1] = -1e-12
    elif fault == "all":
        compared["per_seed"][0]["all"]["mean"] = -.000300001
    else:
        unlinked["comparisons"][control]["mean"]["p3"]["mean"] = -1e-12
    assert not decision_gates(summary, "screen", unlinked)["passed"]


def test_screen_accepts_exact_boundaries_and_does_not_gate_interval():
    summary, unlinked = passing_summary(), passing_summary()
    for control in ("affine", "base"):
        compared = summary["comparisons"][control]
        compared["mean"]["p3"] = {"mean": .0005, "targets": [0., .001]}
        compared["per_seed"][0]["all"]["mean"] = -.0003
        compared["ci95"]["p3"]["mean"][0] = -.1
        unlinked["comparisons"][control]["mean"]["p3"]["mean"] = 0.
    assert decision_gates(summary, "screen", unlinked)["passed"]


@pytest.mark.parametrize("fault", ["gain", "seed", "target", "all", "lower", "seeds", "nonfinite"])
def test_confirmation_adds_seed_and_interval_guards(fault):
    summary, unlinked = passing_summary("confirm"), passing_summary("confirm")
    assert decision_gates(summary, "confirm", unlinked)["passed"]
    compared = summary["comparisons"]["affine"]
    if fault == "gain":
        compared["mean"]["p3"]["mean"] = .000999999
    elif fault == "seed":
        compared["per_seed"][1]["p3"]["mean"] = 0.
    elif fault == "target":
        compared["mean"]["p3"]["targets"][1] = -1e-12
    elif fault == "all":
        compared["per_seed"][2]["all"]["mean"] = -.000300001
    elif fault == "lower":
        compared["ci95"]["p3"]["mean"][0] = 0.
    elif fault == "seeds":
        summary["seeds"] = [0, 1, 3]
    else:
        unlinked["nondegenerate"] = False
    assert not decision_gates(summary, "confirm", unlinked)["passed"]


def test_undefined_moments_fail_and_invalid_shapes_raise():
    moments = correlation_moments([[.6, .5, .4]])
    moments[..., 4, :] = 0
    summary = paired_summary(moments, np.arange(5), [0], repeats=7)
    assert not decision_gates(summary, "screen", summary)["passed"]
    assert not summary["nondegenerate"]
    with pytest.raises(ValueError):
        paired_summary(moments[:, :, :1], np.arange(5), [0], repeats=7)
    with pytest.raises(ValueError):
        paired_summary(moments, np.arange(5), [0, 0], repeats=7)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_initializers_share_every_original_tensor_and_exact_added_parameters(tmp_path, seed):
    source, cohort = ordinary_state(), cohort_fixture(tmp_path)
    checkpoints = preparation.make_initializers(source, seed, cohort, {"protocol": "test"})
    shared = preparation.shared_state(source, seed)
    for arm, checkpoint in checkpoints.items():
        experiment.validate_checkpoint(checkpoint, cohort, arm)
        state = checkpoint["state_dict"]
        assert all(torch.equal(state[name], value) for name, value in shared.items())
        assert checkpoint["boundary_initialization"]["parameters"] == 227202 + (512 if arm != "base" else 0)
        for name in set(state) - set(shared):
            assert torch.all(state[name] == (1 if name.endswith("weight") else 0))
    if seed:
        assert not torch.equal(shared["inp.weight"], source["inp.weight"])
    assert torch.equal(shared["feat_mean"], source["feat_mean"])
    assert torch.equal(shared["feat_std"], source["feat_std"])


def test_shared_state_rejects_changed_seed_zero_source():
    source = ordinary_state()
    source["inp.weight"] = source["inp.weight"] + .001
    with pytest.raises(ValueError, match="seed-zero"):
        preparation.shared_state(source, 0)
    with pytest.raises(ValueError, match="seeds"):
        preparation.shared_state(source, 3)


def test_teacher_linked_selection_uses_chains_not_just_rows(tmp_path):
    cohort = cohort_fixture(tmp_path)
    chains = np.arange(500)
    fit = np.sort(np.random.default_rng(0).permutation(500)[400:])
    chains[cohort.holdout_ids[0]] = chains[fit[0]]
    meta = {"args": {"lookahead": 16, "seed": 0, "epochs": 2}}
    selected = experiment.unlinked_selection(cohort.holdout_ids, chains, 500, meta)
    np.testing.assert_array_equal(selected, [False, True, True, True, True])
    with pytest.raises(ValueError, match="fitting rows"):
        experiment.unlinked_selection(fit[:3], chains, 500, meta)
    meta["args"]["seed"] = 1
    with pytest.raises(ValueError, match="teacher recipe"):
        experiment.unlinked_selection(cohort.holdout_ids, chains, 500, meta)


def metadata(role, cohort):
    arm, seed = experiment.role_parts(role)
    return {"args": {"name": f"r14_boundary_{role}", "epochs": 6, "seed": seed, "batch": 128, "chunk": 1000,
                     "lr": .002, "wd": .0001, "warmup_frac": .03, "clip": 1., "amp": "none", "loss": "mse",
                     "row_weight": 1., "row_floor": .05, "p_name": "P3", "no_valid_eval": True,
                     "eval_every": 99, "distill": "LA16", "distill_alpha": 1., "distill_weight": "label",
                     "boundary_norm": experiment.MODES[arm], "cohort_plan": cohort.receipt["plan_path"],
                     "init": str(experiment.role_directory(role) / "initial.pt")},
            "research_cohort": cohort.receipt, "n_train": len(cohort.fit_ids),
            "optimizer_steps": (len(cohort.fit_ids) // 128) * 120}


@pytest.mark.parametrize("field,value", [("epochs", 5), ("distill", "LA64"), ("distill_alpha", .5),
                                        ("freeze", "rnns"), ("state_replay", 1), ("seq_mixup", True),
                                        ("no_valid_eval", False), ("cohort_plan", "different.json")])
def test_recipe_rejects_training_changes(tmp_path, monkeypatch, field, value):
    monkeypatch.setattr(experiment, "RUNS", tmp_path)
    cohort = cohort_fixture(tmp_path)
    meta = metadata("layer_s0", cohort)
    assert evaluation.validate_target_recipe("layer_s0", meta, cohort).name == "initial.pt"
    meta["args"][field] = value
    with pytest.raises(ValueError, match="fixed six-epoch"):
        evaluation.validate_target_recipe("layer_s0", meta, cohort)


def write_synthetic_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "RUNS", tmp_path)
    cohort, source, sources = cohort_fixture(tmp_path), ordinary_state(), {"protocol": "test"}
    monkeypatch.setattr(evaluation, "source_state", lambda selected: source)
    checkpoints = preparation.make_initializers(source, 0, cohort, sources)
    for arm, checkpoint in checkpoints.items():
        role = f"{arm}_s0"
        directory = experiment.role_directory(role)
        directory.mkdir()
        initial = directory / "initial.pt"
        torch.save(checkpoint, initial)
        receipt = {**checkpoint["boundary_initialization"], "initial_sha256": experiment.digest(initial),
                   "cohort_sha256": cohort.receipt["plan_sha256"]}
        (directory / "initialization.json").write_text(json.dumps(receipt))
        torch.save(checkpoint, directory / "last.pt")
        (directory / "meta.json").write_text(json.dumps(metadata(role, cohort)))
        (directory / "log.jsonl").write_text("".join(json.dumps({"epoch": epoch, "train_loss": .1}) + "\n"
                                                    for epoch in range(6)))
    return cohort, sources


def test_final_checkpoint_binding_and_initializer_tampering(tmp_path, monkeypatch):
    cohort, sources = write_synthetic_runs(tmp_path, monkeypatch)
    loaded, receipts = evaluation.load_checkpoints(cohort, [0], sources)
    assert set(loaded) == set(receipts) == {f"{arm}_s0" for arm in ARMS}
    initial = experiment.role_directory("layer_s0") / "initial.pt"
    changed = torch.load(initial, weights_only=False)
    changed["state_dict"]["inp.weight"][0, 0] += .1
    torch.save(changed, initial)
    with pytest.raises(ValueError, match="initializer weights"):
        evaluation.load_checkpoints(cohort, [0], sources)


@pytest.mark.parametrize("fault", ["five_epochs", "duplicate", "nonfinite", "valid"])
def test_final_log_must_be_complete_finite_and_without_validation(tmp_path, monkeypatch, fault):
    cohort, sources = write_synthetic_runs(tmp_path, monkeypatch)
    path = experiment.role_directory("base_s0") / "log.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if fault == "five_epochs":
        records = records[:-1]
    elif fault == "duplicate":
        records.append(records[-1])
    elif fault == "nonfinite":
        records[-1]["train_loss"] = float("nan")
    else:
        records[-1]["valid_wp"] = .6
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError, match="six finite epochs"):
        evaluation.load_checkpoints(cohort, [0], sources)


def screen_receipt(tmp_path, monkeypatch):
    cohort, sources = write_synthetic_runs(tmp_path, monkeypatch)
    _, receipts = evaluation.load_checkpoints(cohort, [0], sources)
    chains = np.arange(500)
    teacher = {"args": {"lookahead": 16, "seed": 0, "epochs": 2}}
    teacher_path = tmp_path / "teacher.json"
    teacher_path.write_text(json.dumps(teacher))
    monkeypatch.setattr(experiment, "TEACHER_META", teacher_path)
    moments = correlation_moments([[.61, .6, .59]])
    full, unlinked, mask = evaluation.summarize(moments, cohort.holdout_ids, chains, [0], teacher, 500)
    artifact = tmp_path / "screen.npz"
    np.savez_compressed(artifact, moments=moments, ids=cohort.holdout_ids, chains=chains[cohort.holdout_ids],
                        seeds=[0], arms=ARMS, modes=MODES, unlinked_ids=cohort.holdout_ids[mask])
    result = {"schema_version": 1, "experiment": experiment.EXPERIMENT, "phase": "screen", "passed": True,
              "cohort_sha256": cohort.receipt["plan_sha256"], "sources": sources, "checkpoints": receipts,
              "statistics": full, "unlinked_statistics": unlinked,
              "gates": decision_gates(full, "screen", unlinked),
              "moments": {"path": str(artifact), "sha256": experiment.digest(artifact)}}
    path = tmp_path / "screen.json"
    path.write_text(json.dumps(result))
    return cohort, sources, receipts, chains, path, result


@pytest.mark.parametrize("fault", ["claimed_pass", "statistics", "artifact", "sources", "unlinked"])
def test_confirmation_reconstructs_screen_before_reserved_access(tmp_path, monkeypatch, fault):
    cohort, sources, receipts, chains, path, result = screen_receipt(tmp_path, monkeypatch)
    assert evaluation.verify_screen_receipt(path, cohort, receipts, sources, chains)["path"] == str(path)
    changed = copy.deepcopy(result)
    if fault == "claimed_pass":
        changed["passed"] = False
    elif fault == "statistics":
        changed["statistics"]["comparisons"]["base"]["mean"]["p3"]["mean"] += .1
    elif fault == "artifact":
        changed["moments"]["sha256"] = "0" * 64
    elif fault == "sources":
        changed["sources"]["protocol"] = "new"
    else:
        changed["unlinked_statistics"]["comparisons"]["base"]["mean"]["p3"]["mean"] = -1.
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError):
        evaluation.verify_screen_receipt(path, cohort, receipts, sources, chains)


def test_missing_confirmation_receipt_never_constructs_data_reader(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "Split", lambda *args: pytest.fail("row data opened"))
    args = SimpleNamespace(phase="confirm", screen_result=None, out=str(tmp_path / "result.json"))
    with pytest.raises(ValueError, match="before opening row data"):
        evaluation.run(args)


def test_preparation_refuses_existing_directories_before_reading_source(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "RUNS", tmp_path)
    cohort = cohort_fixture(tmp_path)
    monkeypatch.setattr(experiment, "load_fixed_cohort", lambda path: cohort)
    monkeypatch.setattr(experiment, "source_receipt", dict)
    monkeypatch.setattr(preparation, "source_state", lambda selected: pytest.fail("source was opened"))
    experiment.role_directory("base_s0").mkdir()
    with pytest.raises(FileExistsError):
        preparation.run(SimpleNamespace(seed=0, screen_result=None, cohort_plan="ignored"))


def test_source_provenance_requires_fitting_statistics_and_fresh_parameters(tmp_path, monkeypatch):
    cohort, state = cohort_fixture(tmp_path), ordinary_state()
    initial, metadata_path = tmp_path / "initial.pt", tmp_path / "meta.json"
    monkeypatch.setattr(experiment, "SOURCE", initial)
    monkeypatch.setattr(experiment, "SOURCE_META", metadata_path)
    checkpoint = {"config": experiment.fixed_config("base").to_json(), "state_dict": state,
                  "research_cohort": cohort.receipt}
    torch.save(checkpoint, initial)
    metadata = {"initial_sha256": experiment.digest(initial), "args": {"seed": 0},
                "feature_statistics_ids": cohort.fit_ids[:48].tolist(), "research_cohort": cohort.receipt}
    metadata_path.write_text(json.dumps(metadata))
    restored = preparation.source_state(cohort)
    assert all(torch.equal(value, restored[name]) for name, value in state.items())
    metadata["feature_statistics_ids"][0] = 0
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="fitting-only"):
        preparation.source_state(cohort)
    metadata["feature_statistics_ids"] = cohort.fit_ids[:48].tolist()
    checkpoint["state_dict"]["head.weight"] += .1
    torch.save(checkpoint, initial)
    metadata["initial_sha256"] = experiment.digest(initial)
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="fresh seed-zero"):
        preparation.source_state(cohort)


def test_fixed_cohort_rejects_changed_manifest_before_other_files(tmp_path):
    path = tmp_path / "cohort.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="cohort-plan hash"):
        experiment.load_fixed_cohort(path)


def test_checkpoint_rejects_wrong_dtype_even_when_values_match(tmp_path):
    cohort = cohort_fixture(tmp_path)
    state = ordinary_state()
    state["head.weight"] = state["head.weight"].double()
    checkpoint = {"config": experiment.fixed_config("base").to_json(), "state_dict": state,
                  "research_cohort": cohort.receipt}
    with pytest.raises(ValueError, match="FP32 dtype"):
        experiment.validate_checkpoint(checkpoint, cohort, "base")
