"""Synthetic identities, comparison decisions and confirmation access guards."""
import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from connectome import chunk_order_experiment as experiment
from connectome.chunk_order_metrics import ARMS, MODES, decision_gates, paired_summary
from connectome.model import ModelConfig, SeqModel
from scripts import chunk_order_eval as evaluation
from scripts import chunk_order_prepare as preparation

torch.set_num_threads(2)


def cohort_fixture(tmp_path):
    ids = np.sort(np.random.default_rng(0).permutation(500)[:400])
    return SimpleNamespace(fit_ids=np.arange(48, 304), holdout_ids=ids[:5], reserved_ids=ids[5:10],
                           receipt={"plan_sha256": "a" * 64, "plan_path": str(tmp_path / "cohort.json"),
                                    "n_train": 500})


def source_fixture():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        state = SeqModel(ModelConfig()).state_dict()
    state["feat_mean"] = torch.linspace(-.3, .3, 224)
    state["feat_std"] = torch.linspace(.2, 2., 224)
    return state


def correlation_moments(correlations, scales=None):
    correlations = np.asarray(correlations, float)
    result = np.zeros((*correlations.shape, 2, 5, 6, 2))
    scales = np.ones(len(correlations)) if scales is None else np.asarray(scales)
    result[..., 0, :] = result[..., 3, :] = 1
    result[..., 4, :] = scales[:, None, None, None, None] ** 2
    result[..., 5, :] = correlations[:, :, None, None, None] * scales[:, None, None, None, None]
    return result


def passing_summary(phase="screen"):
    count = 1 if phase == "screen" else 3
    return paired_summary(correlation_moments(np.tile([.61, .60, .59], (count, 1))),
                          np.array([0, 0, 1, 2, 3]), list(range(count)), repeats=17)


def test_all_three_comparisons_share_chain_draws_and_average_seed_scores():
    correlations = np.array([[.3, .2, .1], [.8, .3, .2], [.5, .4, .3]])
    moments = correlation_moments(correlations, scales=[1, 7, 100])
    summary = paired_summary(moments, np.array([0, 0, 1, 2, 3]), [0, 1, 2], repeats=19)
    assert summary["comparisons"]["refresh"]["mean"]["p3"]["mean"] == pytest.approx(
        np.mean(correlations[:, 0] - correlations[:, 1]))
    assert summary["refresh_minus_base"]["mean"]["p3"]["mean"] == pytest.approx(.1)
    np.testing.assert_allclose(summary["refresh_minus_base"]["ci95"]["p3"]["mean"], .1)
    assert summary["bootstrap"]["seed"] == 2026102915
    assert summary["bootstrap"]["chains"] == 4


@pytest.mark.parametrize("control", ["refresh", "base"])
@pytest.mark.parametrize("fault", ["gain", "target", "all", "unlinked"])
def test_screen_requires_both_controls_and_unlinked_guard(control, fault):
    full, unlinked = passing_summary(), passing_summary()
    assert decision_gates(full, "screen", unlinked)["passed"]
    comparison = full["comparisons"][control]
    if fault == "gain":
        comparison["mean"]["p3"]["mean"] = .000499999
    elif fault == "target":
        comparison["mean"]["p3"]["targets"][1] = -1e-12
    elif fault == "all":
        comparison["per_seed"][0]["all"]["mean"] = -.000300001
    else:
        unlinked["comparisons"][control]["mean"]["p3"]["mean"] = -1e-12
    assert not decision_gates(full, "screen", unlinked)["passed"]


def test_screen_boundary_and_refresh_diagnostic_cannot_select_a_control():
    full, unlinked = passing_summary(), passing_summary()
    for control in ARMS[1:]:
        comparison = full["comparisons"][control]
        comparison["mean"]["p3"] = {"mean": .0005, "targets": [0., .001]}
        comparison["per_seed"][0]["all"]["mean"] = -.0003
        comparison["ci95"]["p3"]["mean"][0] = -.1
        unlinked["comparisons"][control]["mean"]["p3"]["mean"] = 0.
    assert decision_gates(full, "screen", unlinked)["passed"]
    full["comparisons"]["base"]["mean"]["p3"]["mean"] = -.01
    full["refresh_minus_base"]["mean"]["p3"]["mean"] = .2
    assert not decision_gates(full, "screen", unlinked)["passed"]


@pytest.mark.parametrize("fault", ["gain", "seed", "target", "all", "lower", "seeds", "nonfinite"])
def test_confirmation_gates(fault):
    full, unlinked = passing_summary("confirm"), passing_summary("confirm")
    assert decision_gates(full, "confirm", unlinked)["passed"]
    comparison = full["comparisons"]["refresh"]
    if fault == "gain":
        comparison["mean"]["p3"]["mean"] = .000999999
    elif fault == "seed":
        comparison["per_seed"][1]["p3"]["mean"] = 0.
    elif fault == "target":
        comparison["mean"]["p3"]["targets"][1] = -1e-12
    elif fault == "all":
        comparison["per_seed"][2]["all"]["mean"] = -.000300001
    elif fault == "lower":
        comparison["ci95"]["p3"]["mean"][0] = 0.
    elif fault == "seeds":
        full["seeds"] = [0, 1, 3]
    else:
        unlinked["nondegenerate"] = False
    assert not decision_gates(full, "confirm", unlinked)["passed"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_three_initial_states_are_exactly_matched_and_independent_copies(tmp_path, seed):
    source, cohort = source_fixture(), cohort_fixture(tmp_path)
    initialized = experiment.make_initializers(source, seed, cohort, {"protocol": "test"})
    reference = initialized["base"]["state_dict"]
    for arm in ARMS:
        checkpoint = initialized[arm]
        assert checkpoint["config"] == ModelConfig().to_json()
        assert checkpoint["chunk_order_initialization"]["seed"] == seed
        assert all(torch.equal(reference[name], value) for name, value in checkpoint["state_dict"].items())
        assert torch.equal(checkpoint["state_dict"]["feat_mean"], source["feat_mean"])
    initialized["interleave"]["state_dict"]["head.bias"][0] += .1
    assert not torch.equal(initialized["interleave"]["state_dict"]["head.bias"], reference["head.bias"])


def metadata(role, cohort, sources):
    arm, seed = experiment.role_parts(role)
    return {"args": {"name": f"r15_order_{role}", "arm": arm, "order_arm": arm, "epochs": 6, "seed": seed,
                     "batch": 128, "chunk": 1000, "lr": .002, "wd": .0001, "warmup_frac": .03,
                     "clip": 1., "amp": "none", "loss": "mse", "row_weight": 1., "row_floor": .05,
                     "p_name": "P3", "no_valid_eval": True, "distill": "LA16", "distill_alpha": 1.,
                     "distill_weight": "label", "full_prefix_refresh": arm != "base",
                     "prefix_chunk": 1000, "pool_size": 4, "mem_frac": .40,
                     "chunk_order": "round_robin4" if arm == "interleave" else "blocked",
                     "cohort_plan": cohort.receipt["plan_path"],
                     "init": str(experiment.role_directory(role) / "initial.pt")},
            "n_train": len(cohort.fit_ids), "optimizer_steps": (len(cohort.fit_ids) // 128) * 120,
            "research_cohort": cohort.receipt, "sources": sources,
            "config": json.loads(ModelConfig().to_json()),
            "numerics": {"dtype": "float32", "matmul_tf32": True, "cudnn_tf32": True, "betas": [.9, .99]}}


@pytest.mark.parametrize("field,value", [("full_prefix_refresh", False), ("chunk_order", "blocked"),
                                        ("epochs", 5), ("distill_alpha", .5), ("max_train", 256),
                                        ("freeze", "rnns"), ("boundary_norm", "layer"),
                                        ("prefix_chunk", 2000), ("pool_size", 2), ("mem_frac", .30)])
def test_recipe_rejects_algorithm_or_training_changes(tmp_path, monkeypatch, field, value):
    monkeypatch.setattr(experiment, "RUNS", tmp_path)
    cohort, sources = cohort_fixture(tmp_path), {"protocol": "test"}
    meta = metadata("interleave_s0", cohort, sources)
    evaluation.validate_target_recipe("interleave_s0", meta, cohort, sources)
    meta["args"][field] = value
    with pytest.raises(ValueError, match="chunk-order recipe"):
        evaluation.validate_target_recipe("interleave_s0", meta, cohort, sources)


def write_synthetic_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "RUNS", tmp_path)
    cohort, source, sources = cohort_fixture(tmp_path), source_fixture(), {"protocol": "test"}
    monkeypatch.setattr(experiment, "source_state", lambda selected: source)
    for arm, checkpoint in experiment.make_initializers(source, 0, cohort, sources).items():
        role = f"{arm}_s0"
        directory = experiment.role_directory(role)
        directory.mkdir()
        initial = directory / "initial.pt"
        torch.save(checkpoint, initial)
        receipt = {**checkpoint["chunk_order_initialization"], "initial_sha256": experiment.digest(initial),
                   "cohort_sha256": cohort.receipt["plan_sha256"]}
        (directory / "initialization.json").write_text(json.dumps(receipt))
        meta = metadata(role, cohort, sources)
        meta["initializer"] = experiment.validate_initial_artifacts(initial, checkpoint)
        (directory / "meta.json").write_text(json.dumps(meta))
        torch.save({**checkpoint, "order_arm": arm, "optimizer_steps": meta["optimizer_steps"],
                    "training_meta_sha256": experiment.digest(directory / "meta.json")}, directory / "last.pt")
        (directory / "log.jsonl").write_text("".join(
            json.dumps({"epoch": epoch, "train_loss": .1, "steps": 40, "optimizer_steps": 40 * (epoch + 1),
                        "batches": 2, "chunks": 40, "supervised_rows": 256 * 19901,
                        "target_elements": 512 * 19901, "prefix_rows": 0 if arm == "base" else 256 * 190000,
                        "batch_order_sha256": evaluation.expected_batch_order(cohort, 0)[epoch]}) + "\n"
            for epoch in range(6)))
    return cohort, sources


@pytest.mark.parametrize("fault", ["initial_weights", "initial_receipt", "source", "steps", "missing_epoch",
                                   "holdout", "batch_order", "prefix_rows", "cumulative", "common_wrong_order"])
def test_final_artifact_binding_rejects_tampering(tmp_path, monkeypatch, fault):
    cohort, sources = write_synthetic_runs(tmp_path, monkeypatch)
    loaded, receipts = evaluation.load_checkpoints(cohort, [0], sources)
    assert set(loaded) == set(receipts) == {f"{arm}_s0" for arm in ARMS}
    directory = experiment.role_directory("interleave_s0")
    if fault == "common_wrong_order":
        for arm in ARMS:
            path = experiment.role_directory(f"{arm}_s0") / "log.jsonl"
            records = [json.loads(line) for line in path.read_text().splitlines()]
            for record in records:
                record["batch_order_sha256"] = "0" * 64
            path.write_text("".join(json.dumps(record) + "\n" for record in records))
    elif fault == "initial_weights":
        initial = torch.load(directory / "initial.pt", weights_only=False)
        initial["state_dict"]["head.bias"] += .1
        torch.save(initial, directory / "initial.pt")
    elif fault in ("initial_receipt", "source"):
        path = directory / "meta.json"
        meta = json.loads(path.read_text())
        if fault == "initial_receipt":
            meta["initializer"]["sha256"] = "0" * 64
        else:
            meta["sources"]["protocol"] = "changed"
        path.write_text(json.dumps(meta))
    else:
        path = directory / "log.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        if fault == "steps":
            records[-1]["steps"] -= 1
        elif fault == "missing_epoch":
            records.pop()
        elif fault == "batch_order":
            records[-1]["batch_order_sha256"] = "0" * 64
        elif fault == "prefix_rows":
            records[-1]["prefix_rows"] -= 1000
        elif fault == "cumulative":
            records[-1]["optimizer_steps"] -= 1
        else:
            records[-1]["hold_all"] = .7
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError):
        evaluation.load_checkpoints(cohort, [0], sources)


def screen_receipt(tmp_path, monkeypatch):
    cohort, sources = write_synthetic_runs(tmp_path, monkeypatch)
    _, receipts = evaluation.load_checkpoints(cohort, [0], sources)
    chains = np.arange(500)
    teacher = tmp_path / "teacher.json"
    teacher.write_text(json.dumps({"args": {"lookahead": 16, "seed": 0, "epochs": 2}}))
    monkeypatch.setattr(experiment, "TEACHER_META", teacher)
    moments = correlation_moments([[.61, .60, .59]])
    full, unlinked, mask = evaluation.summarize(moments, cohort.holdout_ids, chains, [0], 500)
    artifact = tmp_path / "screen.npz"
    np.savez_compressed(artifact, moments=moments, ids=cohort.holdout_ids, chains=chains[cohort.holdout_ids],
                        seeds=[0], arms=ARMS, modes=MODES, unlinked_ids=cohort.holdout_ids[mask])
    receipt = {"schema_version": 1, "experiment": experiment.EXPERIMENT, "phase": "screen", "passed": True,
               "cohort_sha256": cohort.receipt["plan_sha256"], "sources": sources, "checkpoints": receipts,
               "statistics": full, "unlinked_statistics": unlinked,
               "gates": decision_gates(full, "screen", unlinked),
               "moments": {"path": str(artifact), "sha256": experiment.digest(artifact)}}
    path = tmp_path / "screen.json"
    path.write_text(json.dumps(receipt))
    return cohort, sources, receipts, chains, path, receipt


@pytest.mark.parametrize("fault", ["experiment", "claimed_pass", "statistics", "unlinked", "artifact"])
def test_confirmation_reconstructs_the_correct_screen(tmp_path, monkeypatch, fault):
    cohort, sources, receipts, chains, path, receipt = screen_receipt(tmp_path, monkeypatch)
    assert evaluation.verify_screen_receipt(path, cohort, receipts, sources, chains)["path"] == str(path)
    changed = copy.deepcopy(receipt)
    if fault == "experiment":
        changed["experiment"] = "r14_boundary_norm"
    elif fault == "claimed_pass":
        changed["passed"] = False
    elif fault == "artifact":
        changed["moments"]["sha256"] = "0" * 64
    else:
        key = "statistics" if fault == "statistics" else "unlinked_statistics"
        changed[key]["comparisons"]["base"]["mean"]["p3"]["mean"] += .1
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError):
        evaluation.verify_screen_receipt(path, cohort, receipts, sources, chains)


def test_missing_confirmation_receipt_prevents_any_row_reader(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "Split", lambda *args: pytest.fail("row data opened"))
    args = SimpleNamespace(phase="confirm", screen_result=None, out=str(tmp_path / "result.json"))
    with pytest.raises(ValueError, match="before opening row data"):
        evaluation.run(args)


def test_preparation_never_overwrites_existing_run(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "RUNS", tmp_path)
    monkeypatch.setattr(experiment, "load_fixed_cohort", lambda path: cohort_fixture(tmp_path))
    monkeypatch.setattr(experiment, "source_receipt", dict)
    monkeypatch.setattr(experiment, "source_state", lambda selected: pytest.fail("source opened"))
    experiment.role_directory("base_s0").mkdir()
    with pytest.raises(FileExistsError):
        preparation.run(SimpleNamespace(seed=0, screen_result=None, cohort_plan="ignored"))


def test_changed_protocol_is_rejected_before_other_source_reads(tmp_path, monkeypatch):
    path = tmp_path / "protocol.md"
    path.write_text("changed protocol")
    monkeypatch.setattr(experiment, "PROTOCOL", path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() != experiment.PROTOCOL_SHA256
    with pytest.raises(ValueError, match="protocol hash"):
        experiment.source_receipt()


def test_changed_resource_amendment_is_rejected_before_source_reads(tmp_path, monkeypatch):
    path = tmp_path / "resource.md"
    path.write_text("changed resource allocation")
    monkeypatch.setattr(experiment, "RESOURCE_AMENDMENT", path)
    with pytest.raises(ValueError, match="resource amendment hash"):
        experiment.source_receipt()
