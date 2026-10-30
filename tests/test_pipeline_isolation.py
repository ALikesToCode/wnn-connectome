"""Synthetic corruption tests for declared full-pipeline isolation."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from connectome.data import WARMUP
from connectome.metric import weighted_pearson
from connectome.pipeline_isolation import (
    FIT_ROLES,
    Artifact,
    FoldPlan,
    FrozenRecipe,
    InnerFold,
    MetricMoments,
    PipelineRun,
    make_nested_plans,
)


@pytest.fixture
def plan():
    return make_nested_plans(np.repeat(np.arange(8), 2))[0]


def recipe(*roles):
    return FrozenRecipe.create({"stages": {r: "fit" if r in roles else "disabled" for r in FIT_ROLES},
                                "checkpoint_policy": "fixed_final", "student_epochs": 6})


def artifact(tmp_path, plan, frozen, name="student", role="student", **kwargs):
    path = tmp_path / f"{name}.bin"
    path.write_bytes(name.encode())
    kwargs.setdefault("fit_ids", plan.fit_ids)
    return Artifact.create(name, role, path, plan=plan, recipe=frozen, **kwargs)


def populated_run(tmp_path, plan):
    frozen = recipe(*FIT_ROLES)
    run = PipelineRun(plan, frozen)
    teacher = artifact(tmp_path, plan, frozen, "teacher", "teacher")
    run.register(teacher)
    targets = artifact(tmp_path, plan, frozen, "targets", "teacher_targets", fit_ids=(),
                       input_ids=plan.fit_ids, parents=((teacher.name, teacher.sha256),))
    run.register(targets)
    run.register(artifact(tmp_path, plan, frozen, parents=((targets.name, targets.sha256),)))
    for role in FIT_ROLES:
        if role not in ("student", "teacher"):
            run.register(artifact(tmp_path, plan, frozen, role, role))
    return run


def test_nested_chain_plan_is_complete_reproducible_and_disjoint():
    chains = np.repeat(np.arange(10), [1, 3, 2, 1, 4, 2, 1, 2, 3, 2])
    plans = make_nested_plans(chains)
    assert plans == make_nested_plans(chains)
    assert plans != make_nested_plans(chains, seed=5)
    assert set(plans[0].outer_ids).isdisjoint(plans[1].outer_ids)
    assert set(plans[0].outer_ids) | set(plans[1].outer_ids) == set(range(len(chains)))
    for p in plans:
        outer_chains = set(chains[list(p.outer_ids)])
        assert outer_chains.isdisjoint(chains[list(p.fit_ids)])
        for inner in p.inner_folds:
            assert set(chains[list(inner.fit_ids)]).isdisjoint(chains[list(inner.selection_ids)])
            assert outer_chains.isdisjoint(chains[list(inner.selection_ids)])


@pytest.mark.parametrize("values", [[], [-1, 0, 1, 2], [0.0, 1.0], [[0, 1], [2, 3]]])
def test_invalid_chain_mapping_fails(values):
    with pytest.raises(ValueError):
        make_nested_plans(values)


@pytest.mark.parametrize("outer,inner", [(1, 2), (2, 1), (8, 2), (2, 8)])
def test_fold_count_requires_nonempty_2x2(outer, inner):
    with pytest.raises(ValueError):
        make_nested_plans(np.arange(4), outer_folds=outer, inner_folds=inner)


def test_manually_split_outer_chain_fails(plan):
    with pytest.raises(ValueError, match="splits a recording chain"):
        replace(plan, outer_ids=plan.outer_ids[1:])


def test_manually_split_inner_chain_fails():
    with pytest.raises(ValueError, match="splits a recording chain"):
        FoldPlan((0, 0, 1, 1, 2, 2), (4, 5),
                 (InnerFold((0, 2), (1, 3)), InnerFold((1, 3), (0, 2))))


def test_inner_cannot_include_outer_or_repeat_selection(plan):
    with pytest.raises(ValueError, match="development only"):
        replace(plan, inner_folds=(InnerFold(plan.outer_ids, plan.fit_ids), *plan.inner_folds[1:]))
    with pytest.raises(ValueError, match="overlap"):
        replace(plan, inner_folds=(plan.inner_folds[0], plan.inner_folds[0]))


def test_recipe_is_canonical_immutable_copy():
    source = {"stages": {r: "fit" for r in FIT_ROLES}, "checkpoint_policy": "fixed_final", "epochs": [6]}
    frozen = FrozenRecipe.create(source)
    original = frozen.sha256
    source["epochs"].append(7)
    source["stages"]["teacher"] = "disabled"
    assert frozen.sha256 == original
    assert "teacher" in frozen.required_roles


@pytest.mark.parametrize("change", [{"stages": {}}, {"checkpoint_policy": "outer_best"},
                                   {"stages": {r: "disabled" for r in FIT_ROLES}}])
def test_incomplete_or_outer_selected_recipe_fails(change):
    source = {"stages": {r: "fit" for r in FIT_ROLES}, "checkpoint_policy": "fixed_final"}
    source.update(change)
    with pytest.raises(ValueError):
        FrozenRecipe.create(source)


@pytest.mark.parametrize("role", FIT_ROLES)
def test_every_fitting_role_rejects_outer_chains(tmp_path, plan, role):
    frozen = recipe(*FIT_ROLES)
    run = PipelineRun(plan, frozen)
    bad = artifact(tmp_path, plan, frozen, name=role, role=role, fit_ids=plan.outer_ids)
    with pytest.raises(ValueError, match="outer or inner-selection"):
        run.register(bad)


def test_inner_run_cannot_fit_selection_or_outer(tmp_path, plan):
    frozen = recipe("student")
    run = PipelineRun(plan, frozen, inner_fold=0)
    for ids in (plan.outer_ids, plan.inner_folds[0].selection_ids):
        with pytest.raises(ValueError, match="outer or inner-selection"):
            run.register(artifact(tmp_path, plan, frozen, fit_ids=ids))
    good = artifact(tmp_path, plan, frozen, fit_ids=run.fit_ids, selection="inner",
                    selection_ids=plan.inner_folds[0].selection_ids)
    run.register(good)
    run.lock()
    with pytest.raises(ValueError, match="outer scores are closed"):
        run.evaluate_outer([], lambda ids: pytest.fail("opened outer data from inner run"))


@pytest.mark.parametrize("field,value,match", [
    ("recipe_sha256", "0" * 64, "recipe hash differs"),
    ("fold_sha256", "0" * 64, "fold hash differs"),
    ("sha256", "0" * 64, "content hash differs"),
    ("parents", (("missing_teacher", "0" * 64),), "stale artifact ancestor"),
    ("selection", "outer", "outer checkpoint selection"),
])
def test_corrupt_receipts_fail(tmp_path, plan, field, value, match):
    frozen = recipe("student")
    run = PipelineRun(plan, frozen)
    with pytest.raises(ValueError, match=match):
        run.register(replace(artifact(tmp_path, plan, frozen), **{field: value}))


def test_teacher_targets_require_exact_registered_teacher(tmp_path, plan):
    frozen = recipe("teacher", "student")
    run = PipelineRun(plan, frozen)
    teacher = artifact(tmp_path, plan, frozen, "teacher", "teacher")
    run.register(teacher)
    targets = artifact(tmp_path, plan, frozen, "targets", "teacher_targets", fit_ids=(),
                       input_ids=plan.fit_ids, parents=(("teacher", "0" * 64),))
    with pytest.raises(ValueError, match="stale artifact ancestor"):
        run.register(targets)
    with pytest.raises(ValueError, match="teacher ancestry"):
        run.register(replace(targets, parents=()))
    targets = replace(targets, parents=(("teacher", teacher.sha256),))
    run.register(targets)
    with pytest.raises(ValueError, match="teacher-target ancestry"):
        run.register(artifact(tmp_path, plan, frozen, parents=(("teacher", teacher.sha256),)))
    run.register(artifact(tmp_path, plan, frozen, parents=((targets.name, targets.sha256),)))
    assert run.lock()


def test_teacher_targets_and_stats_must_be_fold_local(tmp_path, plan):
    frozen = recipe(*FIT_ROLES)
    run = PipelineRun(plan, frozen)
    teacher = artifact(tmp_path, plan, frozen, "teacher", "teacher")
    run.register(teacher)
    bad = artifact(tmp_path, plan, frozen, "targets", "teacher_targets", fit_ids=(),
                   input_ids=plan.outer_ids, parents=(("teacher", teacher.sha256),))
    with pytest.raises(ValueError, match="artifact inputs use outer"):
        run.register(bad)
    bad = artifact(tmp_path, plan, frozen, "norm", "normalization", input_ids=tuple(range(len(plan.chain_ids))))
    with pytest.raises(ValueError, match="artifact inputs use outer"):
        run.register(bad)


def test_cannot_select_final_checkpoint_on_outer_or_inner(tmp_path, plan):
    frozen = recipe("student")
    run = PipelineRun(plan, frozen)
    for selection in ("fixed_final", "inner"):
        bad = artifact(tmp_path, plan, frozen, selection=selection, selection_ids=plan.outer_ids)
        with pytest.raises(ValueError, match="selection rows|final refit"):
            run.register(bad)
    best = tmp_path / "best.pt"
    best.write_bytes(b"checkpoint selected by validation")
    with pytest.raises(ValueError, match="cannot be best.pt"):
        run.register(Artifact.create("student", "student", best, plan=plan, recipe=frozen, fit_ids=plan.fit_ids))


def test_missing_stages_and_disabled_roles_fail(tmp_path, plan):
    run = PipelineRun(plan, recipe(*FIT_ROLES))
    with pytest.raises(ValueError, match="missing fitted roles"):
        run.lock()
    frozen = recipe("student")
    run = PipelineRun(plan, frozen)
    with pytest.raises(ValueError, match="disabled"):
        run.register(artifact(tmp_path, plan, frozen, "norm", "normalization"))


def test_artifact_modification_detected_at_lock_and_outer_open(tmp_path, plan):
    frozen = recipe("student")
    run = PipelineRun(plan, frozen)
    student = artifact(tmp_path, plan, frozen)
    run.register(student)
    Path(student.path).write_bytes(b"replacement")
    with pytest.raises(ValueError, match="after registration"):
        run.lock()
    Path(student.path).write_bytes(b"student")
    run.lock()
    Path(student.path).write_bytes(b"later replacement")
    with pytest.raises(ValueError, match="after registration"):
        run.evaluate_outer(np.zeros((len(plan.outer_ids), WARMUP + 2, 2)),
                           lambda ids: pytest.fail("opened targets after artifact replacement"))


def test_outer_labels_closed_until_all_stages_are_locked(tmp_path, plan):
    run = populated_run(tmp_path, plan)
    prediction = np.ones((len(plan.outer_ids), WARMUP + 2, 2))
    calls = []

    def loader(ids):
        calls.append(ids)
        return prediction, np.ones(prediction.shape[:2], bool)

    with pytest.raises(ValueError, match="closed"):
        run.evaluate_outer(prediction, loader)
    assert calls == []
    digest = run.lock()
    assert len(digest) == 64
    assert run.receipt()["locked_sha256"] == digest
    with pytest.raises(ValueError, match="locked"):
        run.guard_fit("student", plan.fit_ids)
    with pytest.raises(ValueError, match="locked"):
        run.register(artifact(tmp_path, plan, run.recipe, "new"))
    moments = run.evaluate_outer(prediction, loader)
    assert moments.rows == 2 * len(plan.outer_ids)
    assert calls == [plan.outer_ids]
    with pytest.raises(ValueError, match="already opened"):
        run.evaluate_outer(prediction, loader)


def test_pooling_is_global_metric_not_mean_fold_correlation():
    rng = np.random.default_rng(342)
    y = rng.normal(size=(4, WARMUP + 20, 2))
    prediction = rng.normal(size=y.shape)
    prediction[:2] = -y[:2]
    prediction[2:] = y[2:]
    mask = rng.random(y.shape[:2]) > 0.4
    mask[0, WARMUP:] = False
    first = MetricMoments.from_predictions(y[:2], prediction[:2], mask[:2])
    second = MetricMoments.from_predictions(y[2:], prediction[2:], mask[2:])
    pooled = MetricMoments.pool([first, second])
    whole = MetricMoments.from_predictions(y, prediction, mask)
    assert np.allclose(pooled.sums, whole.sums, atol=1e-10, rtol=1e-12)
    selected = mask.copy()
    selected[:, :WARMUP] = False
    expected = np.mean([weighted_pearson(y[..., k][selected], prediction[..., k][selected]) for k in range(2)])
    assert pooled.scores()["wp_mask"] == pytest.approx(expected, abs=1e-12)
    fold_mean = np.mean([f.scores()["wp_mask"] for f in (first, second)])
    assert abs(fold_mean - expected) > 0.1


def test_warmup_and_true_mask_are_required_and_applied():
    y = np.ones((1, WARMUP + 3, 2))
    p = -y
    mask = np.ones(y.shape[:2], bool)
    mask[:, -1] = False
    moments = MetricMoments.from_predictions(y, p, mask)
    assert moments.rows == 2
    assert np.asarray(moments.sums)[0].tolist() == [2, 2]
    with pytest.raises(ValueError, match="boolean true scored mask"):
        MetricMoments.from_predictions(y, p, np.ones(mask.shape, float))
    assert MetricMoments.from_predictions(y, p, np.zeros(mask.shape, bool)).scores()["wp_mask"] == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_scored_values_fail(bad):
    y = np.ones((1, WARMUP + 2, 2))
    p = y.copy()
    p[:, -1] = bad
    with pytest.raises(ValueError, match="nonfinite"):
        MetricMoments.from_predictions(y, p, np.ones(y.shape[:2], bool))


def test_partial_teacher_targets_cannot_cover_full_student_fit(tmp_path, plan):
    frozen = recipe("teacher", "student")
    run = PipelineRun(plan, frozen)
    teacher = artifact(tmp_path, plan, frozen, "teacher", "teacher")
    run.register(teacher)
    targets = artifact(tmp_path, plan, frozen, "targets", "teacher_targets", fit_ids=(),
                       input_ids=plan.fit_ids[:-1], parents=((teacher.name, teacher.sha256),))
    run.register(targets)
    with pytest.raises(ValueError, match="do not cover student"):
        run.register(artifact(tmp_path, plan, frozen, parents=((targets.name, targets.sha256),)))


def test_guard_identity_cannot_be_replaced_and_receipt_copies_are_detached(plan):
    run = PipelineRun(plan, recipe("student"))
    with pytest.raises(AttributeError):
        run.recipe = recipe("student", "teacher")
    with pytest.raises(AttributeError):
        run.plan = make_nested_plans(np.repeat(np.arange(8), 2), seed=22)[0]
    with pytest.raises(AttributeError):
        run.inner_fold = 0
    receipt = run.receipt()
    receipt["artifacts"].append({"name": "tampered"})
    assert run.receipt()["artifacts"] == []


def test_direct_recipe_constructor_validates_semantics():
    with pytest.raises(ValueError, match="every fitting role"):
        FrozenRecipe('{"stages":{}}')


def test_synthetic_preflight_exercises_all_roles_and_reports_scope(tmp_path):
    from scripts.pipeline_preflight import run_preflight

    report = run_preflight(tmp_path)
    assert report["status"] == "PASS"
    assert report["expected_rejections"] == 2 * 2 * len(FIT_ROLES) + 2
    assert len(report["fold_receipts"]) == 2
    assert report["pooled_rows"] > 0
    assert "synthetic only" in report["scope"]
    assert all(receipt["evaluated"] for receipt in report["fold_receipts"])
