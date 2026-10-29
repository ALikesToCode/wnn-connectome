"""Synthetic CPU evidence for paired scores, fixed gates and reserved-cohort access."""
import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from connectome.input_prediction_metrics import (
    ARMS,
    decision_gates,
    input_skill_gate,
    paired_summary,
    scores_from_moments,
    sequence_moments,
    shared_chain_scores,
)
from connectome.model import ModelConfig, SeqModel
from scripts import input_pretrain_eval as evaluation


def direct_wp(y, prediction, weight):
    y, prediction = np.clip(y, -2, 2).astype(np.float64), np.clip(prediction, -2, 2).astype(np.float64)
    weight = np.abs(y) * weight[..., None]
    my, mp = (weight * y).sum((0, 1)) / weight.sum((0, 1)), (weight * prediction).sum((0, 1)) / weight.sum((0, 1))
    yc, pc = y - my, prediction - mp
    return (weight * yc * pc).sum((0, 1)) / np.sqrt((weight * yc * yc).sum((0, 1)) * (weight * pc * pc).sum((0, 1)))


def synthetic_moments(seeds=3, n=5):
    generator = torch.Generator().manual_seed(170)
    y = torch.randn(n, 37, 2, generator=generator) * 2
    weights = torch.rand(n, 37, generator=generator)
    result = np.empty((seeds, 3, 2, n, 6, 2))
    for seed in range(seeds):
        for arm in range(3):
            prediction = y * .2 + torch.randn(y.shape, generator=generator) * (arm + 1)
            result[seed, arm, 0] = sequence_moments(y, prediction, weights).numpy()
            result[seed, arm, 1] = sequence_moments(y, prediction).numpy()
    return result


def correlation_moments(correlations, scales=None):
    correlations = np.asarray(correlations, float)
    result = np.zeros((*correlations.shape, 2, 5, 6, 2))
    scales = np.ones(correlations.shape[0]) if scales is None else np.asarray(scales)
    result[..., 0, :] = 1
    result[..., 3, :] = 1
    result[..., 4, :] = scales[:, None, None, None, None] ** 2
    result[..., 5, :] = correlations[:, :, None, None, None] * scales[:, None, None, None, None]
    return result


def passing_summary(phase="screen"):
    count = 1 if phase == "screen" else 3
    moments = correlation_moments(np.tile([.6, .59, .58], (count, 1)))
    return paired_summary(moments, [1, 1, 2, 3, 4], list(range(count)), repeats=23, seed=55)


def input_metrics():
    return {"prediction": .8, "zero": 1., "fit_mean": .95}


def test_global_moments_match_direct_clipped_weighted_pearson():
    rng = np.random.default_rng(43)
    y, prediction = rng.normal(size=(7, 43, 2)).astype(np.float32) * 3, rng.normal(size=(7, 43, 2)).astype(np.float32) * 3
    weights = rng.uniform(size=(7, 43)).astype(np.float32)
    for w in (weights, np.ones_like(weights)):
        moments = sequence_moments(torch.from_numpy(y), torch.from_numpy(prediction), torch.from_numpy(w)).numpy()
        np.testing.assert_allclose(scores_from_moments(moments.sum(0)), direct_wp(y, prediction, w), atol=2e-15, rtol=2e-14)
        chunks = [sequence_moments(torch.from_numpy(y[:, s]), torch.from_numpy(prediction[:, s]),
                                   torch.from_numpy(w[:, s])).numpy() for s in (slice(0, 3), slice(3, 29), slice(29, None))]
        np.testing.assert_allclose(sum(chunks), moments, rtol=2e-14, atol=2e-14)


def test_unequal_chain_lengths_share_the_exact_draws_across_every_axis():
    moments = synthetic_moments()
    chains = np.array([7, 7, 7, 12, 19])
    observed, draws, provenance = shared_chain_scores(moments, chains, repeats=13, seed=73)
    unique = np.unique(chains)
    sampled = np.random.default_rng(73).integers(0, 3, (13, 3))
    for b, group_indices in enumerate(sampled):
        selected = np.concatenate([np.flatnonzero(chains == unique[group]) for group in group_indices])
        manual = scores_from_moments(moments[:, :, :, selected].sum(3))
        np.testing.assert_allclose(draws[..., b, :], manual, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(observed, scores_from_moments(moments.sum(3)), atol=0, rtol=0)
    assert provenance["draws_sha256"] == hashlib.sha256(sampled.astype("<i8").tobytes()).hexdigest()
    clones = np.broadcast_to(moments[:1, :1, :1], moments.shape).copy()
    _, repeated, _ = shared_chain_scores(clones, chains, repeats=13, seed=73)
    np.testing.assert_array_equal(repeated, np.broadcast_to(repeated[:1, :1, :1], repeated.shape))


def test_seed_aggregation_averages_score_differences_not_pooled_moments_or_predictions():
    correlations = np.array([[.3, .2, .1], [.8, .3, .2], [.5, .4, .3]])
    moments = correlation_moments(correlations, scales=[1, 7, 100])
    summary = paired_summary(moments, [1, 1, 2, 3, 4], [0, 1, 2], repeats=19, seed=11)
    gain = summary["comparisons"]["extra"]["mean"]["p3"]["mean"]
    assert gain == pytest.approx(np.mean(correlations[:, 0] - correlations[:, 1]))
    pooled = scores_from_moments(moments.sum((0, 3)))
    assert abs(gain - (pooled[0, 0] - pooled[1, 0]).mean()) > .05
    intervals = summary["comparisons"]["extra"]["ci95"]["p3"]["mean"]
    np.testing.assert_allclose(intervals, [gain, gain], atol=1e-14)


@pytest.mark.parametrize("fault", ["weight", "target_variance", "prediction_variance", "nonfinite"])
def test_undefined_statistics_fail_instead_of_becoming_zero(fault):
    moments = correlation_moments([[.6, .5, .4]])
    if fault == "nonfinite":
        moments[..., 2, :] = np.nan
        with pytest.raises(ValueError, match="moments"):
            paired_summary(moments, np.arange(5), [0], repeats=3)
        return
    index = {"weight": 0, "target_variance": 3, "prediction_variance": 4}[fault]
    moments[..., index, :] = 0
    summary = paired_summary(moments, np.arange(5), [0], repeats=3)
    assert not summary["nondegenerate"] and summary["bootstrap"]["invalid_target_scores"] > 0
    assert not decision_gates(summary, "screen", input_metrics())["passed"]
    assert evaluation.finite_json(summary)["scores"]["0"]["ssl"]["p3"]["mean"] is None


@pytest.mark.parametrize("fault", ["zero", "negative", "nan", "bool", "missing"])
def test_input_skill_requires_finite_positive_denominators(fault):
    metrics = input_metrics()
    metrics["zero"] = {"zero": 0., "negative": -1., "nan": float("nan"), "bool": True, "missing": None}[fault]
    assert not all(input_skill_gate(metrics).values())


def test_screen_requires_both_controls_targets_all_rows_and_input_skill():
    summary = passing_summary()
    assert decision_gates(summary, "screen", input_metrics())["passed"]
    for control in ("extra", "base"):
        for fault in ("gain", "target", "all"):
            changed = copy.deepcopy(summary)
            comparison = changed["comparisons"][control]
            if fault == "gain":
                comparison["mean"]["p3"]["mean"] = .000999
            elif fault == "target":
                comparison["mean"]["p3"]["targets"][0] = -1e-9
            else:
                comparison["per_seed"][0]["all"]["mean"] = -1e-9
            assert not decision_gates(changed, "screen", input_metrics())["passed"]
    assert not decision_gates(summary, "screen", {"prediction": .991, "zero": 1., "fit_mean": 2.})["passed"]
    assert not decision_gates(summary, "screen", {"prediction": .991, "zero": 2., "fit_mean": 1.})["passed"]
    assert decision_gates(summary, "screen", {"prediction": .99, "zero": 1., "fit_mean": 1.})["passed"]
    # Stage one reports intervals without imposing the confirmation lower-bound gate.
    summary["comparisons"]["extra"]["ci95"]["p3"]["mean"][0] = -.01
    assert decision_gates(summary, "screen", input_metrics())["passed"]


@pytest.mark.parametrize("fault", ["gain", "seed", "target", "all", "lower", "seeds", "degenerate"])
def test_confirmation_fixed_gates(fault):
    summary = passing_summary("confirm")
    assert decision_gates(summary, "confirm")["passed"]
    comparison = summary["comparisons"]["extra"]
    if fault == "gain":
        comparison["mean"]["p3"]["mean"] = .001499
    elif fault == "seed":
        comparison["per_seed"][1]["p3"]["mean"] = 0.
    elif fault == "target":
        comparison["mean"]["p3"]["targets"][1] = -1e-9
    elif fault == "all":
        comparison["per_seed"][2]["all"]["mean"] = -1e-9
    elif fault == "lower":
        comparison["ci95"]["p3"]["mean"][0] = 0.
    elif fault == "seeds":
        summary["seeds"] = [0, 2, 3]
    else:
        summary["nondegenerate"] = False
    assert not decision_gates(summary, "confirm")["passed"]


def cohort_fixture():
    return SimpleNamespace(holdout_ids=np.array([3, 4, 7, 8, 9]), reserved_ids=np.array([10, 11]),
                           fit_ids=np.arange(256),
                           receipt={"plan_sha256": "a" * 64})


def test_phase_selection_and_hardcoded_final_run_paths(monkeypatch, tmp_path):
    cohort = cohort_fixture()
    np.testing.assert_array_equal(evaluation.phase_selection(cohort, "screen")[0], cohort.holdout_ids)
    assert evaluation.phase_selection(cohort, "screen")[1] == [0]
    np.testing.assert_array_equal(evaluation.phase_selection(cohort, "confirm")[0], cohort.reserved_ids)
    assert evaluation.phase_selection(cohort, "confirm")[1] == [0, 1, 2]
    monkeypatch.setattr(evaluation, "RUNS", tmp_path)
    paths = evaluation.role_paths([0])
    assert set(paths) == {"ssl_s0", "extra_s0", "base_s0"}
    assert paths["ssl_s0"] == tmp_path / "r12_input_ssl_s0/last.pt"
    with pytest.raises(ValueError):
        evaluation.phase_selection(cohort, "other")


def test_checkpoint_requires_ordinary_gru128_json_config_and_same_cohort():
    cohort = cohort_fixture()
    model = SeqModel(ModelConfig())
    checkpoint = {"config": model.cfg.to_json(), "research_cohort": cohort.receipt, "state_dict": model.state_dict()}
    assert evaluation.validate_checkpoint(checkpoint, cohort).hidden == 128
    for key, replacement in (("config", json.loads(model.cfg.to_json())),
                             ("config", ModelConfig(hidden=64).to_json()),
                             ("research_cohort", {"plan_sha256": "b" * 64})):
        changed = {**checkpoint, key: replacement}
        with pytest.raises((TypeError, ValueError)):
            evaluation.validate_checkpoint(changed, cohort)


def target_metadata(role, cohort):
    arm, seed = role.rsplit("_s", 1)
    initializers = {"ssl": f"r12_input_pre_s{seed}/last.pt",
                    "extra": f"r12_input_extra_pre_s{seed}/last.pt",
                    "base": f"r12_input_pre_s{seed}/initial.pt"}
    return {"args": {"name": f"r12_input_{role}", "seed": int(seed), "epochs": 4,
                     "batch": 128, "chunk": 1000, "lr": .002, "wd": .0001,
                     "warmup_frac": .03, "clip": 1., "amp": "none", "loss": "mse",
                     "row_weight": 1., "row_floor": .05, "p_name": "P3",
                     "no_valid_eval": True, "eval_every": 99,
                     "init": str(evaluation.RUNS / initializers[arm])},
            "research_cohort": cohort.receipt, "n_train": len(cohort.fit_ids),
            "optimizer_steps": (len(cohort.fit_ids) // 128) * 20 * 4}


def test_final_checkpoint_receipts_bind_run_seed_fourth_epoch_and_metadata(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluation, "RUNS", tmp_path)
    cohort, model = cohort_fixture(), SeqModel(ModelConfig())
    checkpoint = {"config": model.cfg.to_json(), "state_dict": model.state_dict(), "research_cohort": cohort.receipt}
    for role, path in evaluation.role_paths([0]).items():
        path.parent.mkdir()
        torch.save(checkpoint, path)
        meta = target_metadata(role, cohort)
        initial = evaluation.Path(meta["args"]["init"])
        initial.parent.mkdir(exist_ok=True)
        torch.save(checkpoint, initial)
        (path.parent / "meta.json").write_text(json.dumps(meta))
        (path.parent / "log.jsonl").write_text('{"epoch":3}\n')
    loaded, receipts = evaluation.load_checkpoints(cohort, [0])
    assert set(loaded) == set(receipts) == {"ssl_s0", "extra_s0", "base_s0"}
    path = evaluation.role_paths([0])["ssl_s0"]
    assert receipts["ssl_s0"]["checkpoint_sha256"] == evaluation.digest(path)
    (path.parent / "log.jsonl").write_text('{"epoch":2}\n')
    with pytest.raises(ValueError, match="fourth-epoch"):
        evaluation.load_checkpoints(cohort, [0])


@pytest.mark.parametrize("fault", ["initializer", "teacher", "valid_fit", "valid_eval", "steps",
                                  "batch", "loss", "augmentation"])
def test_target_role_rejects_a_different_training_recipe(monkeypatch, tmp_path, fault):
    monkeypatch.setattr(evaluation, "RUNS", tmp_path)
    cohort = cohort_fixture()
    meta = target_metadata("ssl_s0", cohort)
    if fault == "steps":
        meta["optimizer_steps"] += 1
    else:
        key, value = {"initializer": ("init", str(tmp_path / "r12_input_pre_s0/initial.pt")),
                      "teacher": ("distill", "ENS6"), "valid_fit": ("train_on_valid", "A"),
                      "valid_eval": ("no_valid_eval", False), "batch": ("batch", 64),
                      "loss": ("loss", "corr"), "augmentation": ("seq_mixup", True)}[fault]
        meta["args"][key] = value
    with pytest.raises(ValueError, match="recipe and initializer"):
        evaluation.validate_target_recipe("ssl_s0", meta, cohort)


def test_input_screen_binds_metrics_final_checkpoint_cohort_and_metadata(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluation, "RUNS", tmp_path)
    directory = tmp_path / "r12_input_pre_s0"
    directory.mkdir()
    cohort, model = cohort_fixture(), SeqModel(ModelConfig())
    checkpoint = {"config": model.cfg.to_json(), "state_dict": model.state_dict(),
                  "research_cohort": cohort.receipt, "input_pretraining": {"steps": 80}}
    torch.save(checkpoint, directory / "last.pt")
    meta = {"args": {"name": directory.name, "seed": 0, "epochs": 2},
            "research_cohort": cohort.receipt, "optimizer_steps": 80}
    (directory / "meta.json").write_text(json.dumps(meta))
    (directory / "log.jsonl").write_text('{"epoch":1}\n')
    metrics = {**input_metrics(), "count": 100, "sequences": len(cohort.holdout_ids),
               "per_component": {key: [value] * 336 for key, value in input_metrics().items()}}
    (directory / "input_screen.json").write_text(json.dumps(metrics))
    receipt = evaluation.input_screen_receipt(cohort)
    assert receipt["sha256"] == evaluation.digest(directory / "input_screen.json")
    assert receipt["checkpoint_sha256"] == evaluation.digest(directory / "last.pt")
    assert receipt["meta_sha256"] == evaluation.digest(directory / "meta.json")
    assert receipt["descriptive_skill"]["256"]["i1_prices"]["skill_vs_zero"] == pytest.approx(.2)
    metrics["prediction"] += .1
    (directory / "input_screen.json").write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="aggregate"):
        evaluation.input_screen_receipt(cohort)


def screen_receipt_fixture(tmp_path):
    cohort = cohort_fixture()
    chains = np.array([1, 1, 2, 3, 4])
    values = correlation_moments([[.6, .59, .58]])
    statistics = paired_summary(values, chains, [0])
    sources = {"protocol_sha256": "b" * 64, "code_sha256": {"synthetic.py": "c" * 64}}
    checkpoints = {f"{arm}_s0": {"checkpoint_sha256": f"hash_{arm}", "run": f"r12_input_{arm}_s0"} for arm in ARMS}
    inputs = {"sha256": "input_hash", "metrics": input_metrics()}
    moments = tmp_path / "screen.npz"
    np.savez_compressed(moments, ids=cohort.holdout_ids, seeds=[0], arms=ARMS,
                        modes=["p3", "all"], chains=chains, moments=values)
    receipt = {"schema_version": 1, "experiment": evaluation.EXPERIMENT, "phase": "screen", "passed": True,
               "cohort_sha256": cohort.receipt["plan_sha256"], "sources": sources, "input_screen": inputs,
               "checkpoints": checkpoints, "statistics": statistics,
               "gates": decision_gates(statistics, "screen", inputs["metrics"]),
               "moments": {"path": str(moments), "sha256": evaluation.digest(moments)}}
    path = tmp_path / "screen.json"
    path.write_text(json.dumps(receipt))
    return path, receipt, cohort, checkpoints, sources, inputs, chains


@pytest.mark.parametrize("fault", ["none", "missing", "failed", "cohort", "source", "checkpoint", "gate",
                                  "artifact", "ids", "chains", "modes", "missing_moments", "failing_moments",
                                  "stale_statistics"])
def test_confirmation_requires_an_unchanged_recorded_passed_screen(tmp_path, fault):
    path, receipt, cohort, checkpoints, sources, inputs, chains = screen_receipt_fixture(tmp_path)
    if fault == "missing":
        path = None
    elif fault == "failed":
        receipt["passed"] = False
    elif fault == "cohort":
        receipt["cohort_sha256"] = "wrong"
    elif fault == "source":
        receipt["sources"] = {}
    elif fault == "checkpoint":
        receipt["checkpoints"]["ssl_s0"] = {"checkpoint_sha256": "changed"}
        checkpoints = {**checkpoints, "ssl_s0": {"checkpoint_sha256": "original"}}
    elif fault == "gate":
        receipt["statistics"]["comparisons"]["base"]["mean"]["p3"]["mean"] = .0001
    elif fault == "artifact":
        receipt["moments"]["sha256"] = "wrong"
    elif fault in ("ids", "chains", "modes", "missing_moments", "failing_moments"):
        with np.load(receipt["moments"]["path"]) as original:
            saved = {key: original[key] for key in original.files}
        if fault == "missing_moments":
            del saved["moments"]
        elif fault == "failing_moments":
            saved["moments"] = correlation_moments([[.55, .59, .58]])
        else:
            saved[fault] = {"ids": [99], "chains": [1, 2, 2, 3, 4], "modes": ["all", "p3"]}[fault]
        np.savez_compressed(receipt["moments"]["path"], **saved)
        receipt["moments"]["sha256"] = evaluation.digest(receipt["moments"]["path"])
    elif fault == "stale_statistics":
        receipt["statistics"]["scores"]["0"]["ssl"]["p3"]["mean"] += .01
    if path is not None:
        path.write_text(json.dumps(receipt))
    if fault == "none":
        result = evaluation.verify_screen_receipt(path, cohort, checkpoints, sources, inputs, chains)
        assert result["sha256"] == evaluation.digest(path)
    else:
        with pytest.raises(ValueError):
            evaluation.verify_screen_receipt(path, cohort, checkpoints, sources, inputs, chains)


def test_missing_screen_receipt_stops_before_metadata_rows_or_gpu(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluation, "prepare", lambda *a: pytest.fail("opened metadata"))
    monkeypatch.setattr(evaluation, "Split", lambda *a: pytest.fail("opened row data"))
    args = SimpleNamespace(phase="confirm", screen_result=None, out=str(tmp_path / "new.json"))
    with pytest.raises(ValueError, match="screen-result"):
        evaluation.run(args)
    assert not (tmp_path / "new.json").exists()


def test_existing_outputs_are_never_overwritten(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluation, "prepare", lambda *a: pytest.fail("opened metadata"))
    path = tmp_path / "existing.json"
    path.write_text("preserve")
    with pytest.raises(ValueError, match="new"):
        evaluation.run(SimpleNamespace(out=str(path)))
    assert path.read_text() == "preserve"


def test_cpu_collection_uses_common_warmup_both_modes_and_sorted_sequence_identity(monkeypatch):
    torch.manual_seed(51)
    model = SeqModel(ModelConfig(hidden=4, d_in=4)).eval()
    checkpoint = {"config": model.cfg.to_json(), "state_dict": model.state_dict()}
    x, y, p3 = torch.randn(5, 121, 112), torch.randn(5, 121, 2), torch.rand(5, 121)
    ids = np.array([1, 3, 4])
    seen = []
    def prefetch(split, batches, **kwargs):
        assert kwargs["with_p"]
        for selected in batches:
            seen.extend(selected.tolist())
            yield x[selected], y[selected], torch.zeros(len(selected), 121, dtype=torch.bool), p3[selected]
    monkeypatch.setattr(evaluation, "Prefetcher", prefetch)
    actual = evaluation.collect_moments(checkpoint, object(), ids, torch.device("cpu"), batch=2, chunk=50)
    assert seen == ids.tolist() and actual.shape == (2, 3, 6, 2)
    with torch.no_grad():
        prediction, _ = model(x[ids])
    for mode, weight in ((0, p3[ids, 99:]), (1, torch.ones_like(p3[ids, 99:]))):
        expected = sequence_moments(y[ids, 99:], prediction[:, 99:], weight).numpy()
        np.testing.assert_allclose(actual[mode], expected, rtol=1e-6, atol=2e-6)
