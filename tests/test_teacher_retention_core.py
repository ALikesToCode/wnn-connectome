import copy
import json

import numpy as np
import pytest

from scripts.teacher_retention_core import COLUMNS, bootstrap, evaluate_gate, summarize


def moments(values, weights):
    return (weights.sum(1), np.einsum("ntd,ntdi->ndi", weights, values),
            np.einsum("ntd,ntdi,ntdj->ndij", weights, values, values))


def fixture(seed=9, n=6, rows=37):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(n, rows, 2, 8))
    values[..., 1] = .3 + 1.2 * values[..., 0] + .7 * values[..., 1]
    delta = values[..., 1] - values[..., 0]
    for k in range(3):
        j = 2 + 2 * k
        values[..., j] = values[..., 0] + .1 * values[..., j]
        values[..., j + 1] = values[..., j] + (.2 + .1 * k) * delta + .2 * values[..., j + 1]
    weights = rng.uniform(.01, 2, size=(n, rows, 2))
    weights[0] *= 20  # A pooled fit must not average normalized sequence statistics.
    return values, weights


def controlled(retention=(0., 0., 0.), seed_offsets=(0., 0., 0.)):
    values, weights = fixture()
    delta = values[..., 1] - values[..., 0]
    for k, (r, offset) in enumerate(zip(retention, seed_offsets)):
        values[..., 2 + 2 * k] = values[..., 0] + offset * delta
        values[..., 3 + 2 * k] = values[..., 2 + 2 * k] + r * delta
    return values, weights


def literal(values, weight):
    values, weight = values.reshape(-1, 8), weight.reshape(-1)
    design = np.column_stack([np.ones(len(values)), values[:, 0]])
    coef = np.linalg.lstsq(design * np.sqrt(weight[:, None]), values * np.sqrt(weight[:, None]), rcond=None)[0]
    residual = values - design @ coef
    inner = lambda a, b: np.sum(weight * a * b) / weight.sum()
    delta = residual[:, 1] - residual[:, 0]
    d2 = inner(delta, delta)
    result = []
    for k in range(3):
        j = 2 + 2 * k
        u, e0, e1 = residual[:, j + 1] - residual[:, j], residual[:, j] - residual[:, 0], residual[:, j + 1] - residual[:, 1]
        beta, a0, a1 = (inner(v, delta) / d2 for v in (u, e0, e1))
        raw0, raw1 = values[:, j] - values[:, 0], values[:, j + 1] - values[:, 1]
        result.append({"beta": beta, "a0": a0, "a1": a1,
                       "refreshed_error_explained_fraction": a1 * a1 * d2 / inner(e1, e1),
                       "orthogonal_change_rms": np.sqrt(inner(u - beta * delta, u - beta * delta)),
                       "imitation_rms": {"ordinary": np.sqrt(inner(raw0, raw0)),
                                         "refreshed": np.sqrt(inner(raw1, raw1)),
                                         "ordinary_nonaffine": np.sqrt(inner(e0, e0)),
                                         "refreshed_nonaffine": np.sqrt(inner(e1, e1))}})
    raw_delta = values[:, 1] - values[:, 0]
    return np.sqrt(inner(raw_delta, raw_delta)), np.sqrt(d2), result


def test_joint_moments_match_literal_weighted_residualization_and_preserve_inputs():
    values, weights = fixture()
    arrays = moments(values, weights)
    before = [a.copy() for a in arrays]
    result = summarize(*arrays)
    assert result["columns"] == list(COLUMNS) and result["sequences"] == len(values)
    for d, target in enumerate(result["targets"]):
        raw, nonaffine, expected = literal(values[:, :, d], weights[:, :, d])
        assert target["teacher_increment_rms"] == pytest.approx(raw, abs=2e-12)
        assert target["nonaffine_teacher_increment_rms"] == pytest.approx(nonaffine, abs=2e-12)
        for got, want in zip(target["seeds"], expected):
            for key, value in want.items():
                assert got[key] == pytest.approx(value, abs=2e-12)
            assert got["identity_error"] < 2e-12
        for key in target["mean"]:
            assert target["mean"][key] == pytest.approx(np.mean([s[key] for s in expected]))
    for a, b in zip(arrays, before):
        np.testing.assert_array_equal(a, b)
    json.dumps(result, allow_nan=False)


def test_pooled_result_is_invariant_to_sequence_order_and_weight_scale():
    arrays = moments(*fixture())
    expected = summarize(*arrays)
    for transformed in ([a[::-1] for a in arrays], [a * 17 for a in arrays]):
        actual = summarize(*transformed)
        for got, want in zip(actual["targets"], expected["targets"]):
            assert got["mean"] == pytest.approx(want["mean"], abs=2e-12)
            assert got["nonaffine_teacher_increment_rms"] == pytest.approx(want["nonaffine_teacher_increment_rms"])


@pytest.mark.parametrize("retention", [0., 1.])
def test_no_change_and_retained_increment_controls(retention):
    result = summarize(*moments(*controlled((retention,) * 3)))
    for target in result["targets"]:
        assert target["within_teacher_seed_projection_noise"]["max_abs"] == 0
        for seed in target["seeds"]:
            assert seed["beta"] == pytest.approx(retention, abs=2e-12)
            assert seed["a0"] == pytest.approx(0, abs=2e-12)
            assert seed["a1"] == pytest.approx(retention - 1, abs=2e-12)
            assert seed["orthogonal_change_rms"] < 1e-7
            assert seed["identity_error"] < 2e-12
            if retention == 1:
                assert seed["refreshed_error_explained_fraction"] is None
    assert evaluate_gate([result, result], [0., 0.])["passed"] is (retention == 0)


@pytest.mark.parametrize("affine", [False, True])
def test_zero_or_affine_only_teacher_increment_has_null_ratios(affine):
    values, weights = fixture()
    values[..., 1] = 2 * values[..., 0] + .3 if affine else values[..., 0]
    result = summarize(*moments(values, weights))
    for target in result["targets"]:
        assert target["nonaffine_teacher_increment_rms"] == 0
        if affine:
            assert target["teacher_increment_rms"] > 0
        for seed in target["seeds"]:
            assert seed["beta"] is None and seed["a1"] is None
            assert seed["refreshed_error_explained_fraction"] is None
        assert target["within_teacher_seed_projection_noise"]["max_abs"] is None
    assert not evaluate_gate([result, result], [0., 0.])["passed"]
    json.dumps(result, allow_nan=False)


def test_constant_t0_uses_intercept_only_residualization():
    values, weights = fixture()
    values[..., 0] = .5
    result = summarize(*moments(values, weights))
    for d, target in enumerate(result["targets"]):
        _, rms, expected = literal(values[:, :, d], weights[:, :, d])
        assert target["nonaffine_teacher_increment_rms"] == pytest.approx(rms)
        for got, want in zip(target["seeds"], expected):
            assert got["beta"] == pytest.approx(want["beta"])


def test_zero_mass_is_json_safe_and_fails_gate():
    values, weights = fixture()
    weights[..., 0] = 0
    result = summarize(*moments(values, weights))
    assert result["targets"][0]["mass"] == 0
    assert result["targets"][0]["teacher_increment_rms"] is None
    assert result["targets"][0]["seeds"][0]["imitation_rms"]["ordinary"] is None
    assert not evaluate_gate([result, result], [0, 0])["passed"]
    json.dumps(result, allow_nan=False)


def test_gate_requires_each_cohort_each_target_and_material_increment():
    passing = summarize(*moments(*controlled()))
    failing = summarize(*moments(*controlled((.6,) * 3)))
    assert evaluate_gate([passing, passing], [0, 0])["passed"]
    mixed = copy.deepcopy(passing)
    mixed["targets"][1] = failing["targets"][1]
    gate = evaluate_gate([passing, mixed], [0, 0])
    assert not gate["passed"] and sum(c["passed"] for c in gate["cells"]) == 3
    assert not evaluate_gate([passing, passing], [10, 0])["passed"]


def test_same_teacher_seed_noise_and_individual_seed_gate_block_promotion():
    noisy = summarize(*moments(*controlled(seed_offsets=(-.6, 0, .6))))
    noise = noisy["targets"][0]["within_teacher_seed_projection_noise"]
    assert noise["ordinary"] == pytest.approx([-.6, -1.2, -.6])
    assert noise["refreshed"] == pytest.approx([-.6, -1.2, -.6])
    assert noise["max_abs"] == pytest.approx(1.2)
    result = evaluate_gate([noisy, noisy], [0, 0])
    assert not result["passed"]
    assert any("twice seed noise" in failure for failure in result["failures"])
    assert result["cells"][0]["individual_passes"] == 2
    unreplicated = summarize(*moments(*controlled((-1., .6, .6))))
    result = evaluate_gate([unreplicated, unreplicated], [0, 0])
    assert not result["passed"]
    assert any("fewer than two seeds" in failure for failure in result["failures"])


def test_error_dominated_by_orthogonal_changes_fails_explained_fraction_gate():
    values, weights = controlled()
    rng = np.random.default_rng(90)
    for d in range(2):
        v, w = values[:, :, d].reshape(-1, 8), weights[:, :, d].reshape(-1)
        design = np.column_stack([np.ones(len(v)), v[:, 0], v[:, 1]])
        noise = rng.standard_normal(len(v))
        coef = np.linalg.lstsq(design * np.sqrt(w[:, None]), noise * np.sqrt(w), rcond=None)[0]
        orthogonal = (noise - design @ coef).reshape(values.shape[:2])
        for k in range(3):
            values[:, :, d, 3 + 2 * k] += 10 * orthogonal
    result = summarize(*moments(values, weights))
    for target in result["targets"]:
        assert target["mean"]["beta"] == pytest.approx(0, abs=2e-12)
        assert target["mean"]["a1"] == pytest.approx(-1, abs=2e-12)
        assert target["mean"]["refreshed_error_explained_fraction"] < .25
    gate = evaluate_gate([result, result], [0, 0])
    assert not gate["passed"]
    assert any("mean explained fraction" in failure for failure in gate["failures"])


@pytest.mark.parametrize("kind", ["shape", "empty", "negative", "nan", "inf", "asymmetric", "covariance", "zero_mass", "complex"])
def test_malformed_or_inconsistent_moments_fail(kind):
    mass, sums, cross = moments(*fixture())
    if kind == "shape":
        sums = sums[..., :7]
    elif kind == "empty":
        mass, sums, cross = mass[:0], sums[:0], cross[:0]
    elif kind == "negative":
        mass[0, 0] = -1
    elif kind == "nan":
        mass[0, 0] = np.nan
    elif kind == "inf":
        cross[0, 0, 0, 0] = np.inf
    elif kind == "asymmetric":
        cross[0, 0, 0, 1] += 1
    elif kind == "covariance":
        sums[0, 0, 0] = 1e6
    elif kind == "zero_mass":
        mass[0, 0] = 0
    else:
        sums = sums.astype(complex) + 1j
    with pytest.raises(ValueError):
        summarize(mass, sums, cross)


def test_finite_moments_with_unrepresentable_projection_fail_without_invalid_json():
    vector = np.array([0., 1e-160, 1e154, 1e154, 1e154, 1e154, 1e154, 1e154])
    cross = np.broadcast_to(np.outer(vector, vector), (1, 2, 8, 8)).copy()
    with pytest.raises(ValueError, match="overflowed"):
        summarize(np.ones((1, 2)), np.zeros((1, 2, 8)), cross)


@pytest.mark.parametrize("kind", ["cohorts", "columns", "nan", "means", "noise", "error"])
def test_gate_rejects_malformed_summaries_and_numerical_error(kind):
    good = summarize(*moments(*controlled()))
    summaries, error = [copy.deepcopy(good), copy.deepcopy(good)], [0., 0.]
    if kind == "cohorts":
        summaries.pop()
    elif kind == "columns":
        summaries[0]["columns"] = []
    elif kind == "nan":
        summaries[0]["targets"][0]["seeds"][0]["beta"] = np.nan
    elif kind == "means":
        summaries[0]["targets"][0]["mean"]["beta"] = 9
    elif kind == "noise":
        summaries[0]["targets"][0]["within_teacher_seed_projection_noise"]["max_abs"] = 9
    else:
        error[0] = -1
    with pytest.raises(ValueError):
        evaluate_gate(summaries, error)


def test_unrepresentable_numerical_error_threshold_is_rejected():
    good = summarize(*moments(*controlled()))
    with pytest.raises(ValueError, match="material threshold"):
        evaluate_gate([good, good], [1e308, 0.])


def test_chain_bootstrap_reproduces_explicit_whole_group_resampling_and_preserves_rng():
    arrays = moments(*fixture(n=6))
    chains, repeats, seed = np.array([0, 0, 1, 2, 2, 2]), 30, 71
    before = np.random.get_state()
    actual = bootstrap(*arrays, chains, replicates=repeats, seed=seed)
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[0] == after[0] and before[2:] == after[2:]
    rng, expected = np.random.default_rng(seed), []
    for _ in range(repeats):
        ids = np.concatenate([np.flatnonzero(chains == g) for g in rng.integers(3, size=3)])
        expected.append(summarize(*(a[ids] for a in arrays)))
    for d in range(2):
        for key, interval in actual["targets"][d].items():
            want = [r["targets"][d]["mean"][key] for r in expected]
            assert interval["ci95"] == pytest.approx(np.quantile(want, [.025, .975]), abs=2e-12)
            assert interval["valid"] == repeats
    assert actual["chains"] == 3 and actual["conditional_on_fixed_checkpoints"]
    json.dumps(actual, allow_nan=False)


def test_bootstrap_degenerate_intervals_remain_null_and_bad_groups_fail():
    values, weights = fixture()
    values[..., 1] = values[..., 0]
    arrays = moments(values, weights)
    result = bootstrap(*arrays, np.arange(len(values)), replicates=3)
    assert result["targets"][0]["beta"] == {"valid": 0, "ci95": None}
    for groups, repeats in (([0], 3), (np.arange(len(values), dtype=float), 3), (np.arange(len(values)), 1)):
        with pytest.raises(ValueError):
            bootstrap(*arrays, groups, replicates=repeats)
