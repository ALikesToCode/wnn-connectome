"""Probe losses preserve row weights, chain pairing and the preregistered gate."""
import hashlib

import numpy as np
import pytest

from connectome.next_event_statistics import ARMS, decision, loss_sums, summarize


def test_stable_extreme_logits_and_censoring():
    targets = np.array([[1., 2.], [0., -1.], [np.nan, np.nan]])
    pred = np.array([[1e4, 1.], [-1e4, 1.], [np.nan, np.nan]])
    predictions = {arm: pred for arm in ARMS}
    counts, sums = loss_sums(targets, predictions,
                             {"all": np.array([True, True, False]), "empty": np.zeros(3, bool)})
    np.testing.assert_array_equal(counts, [2, 0])
    np.testing.assert_array_equal(sums[0], [[0., 5.]] * 4)
    np.testing.assert_array_equal(sums[1], 0)
    predictions["F"] = -pred
    _, sums = loss_sums(targets, predictions, {"all": np.array([True, True, False])})
    assert sums[0, 1, 0] == pytest.approx(2e4)


@pytest.mark.parametrize("bad", ["target", "arm", "mask", "direction"])
def test_rejects_misalignment_or_invalid_observed_values(bad):
    targets = np.zeros((4, 2))
    predictions = {arm: np.zeros((4, 2)) for arm in ARMS}
    masks = {"all": np.ones(4, bool)}
    if bad == "target":
        targets[1, 1] = np.nan
    elif bad == "arm":
        predictions["S"] = np.zeros((3, 2))
    elif bad == "mask":
        masks["all"] = np.ones(4)
    else:
        targets[0, 0] = .3
    with pytest.raises(ValueError):
        loss_sums(targets, predictions, masks)


def chain_arrays():
    count = np.array([[1, 1], [9, 9], [3, 3]])
    losses = np.array([[[4., 8.], [6., 9.], [1., 2.], [3., 4.]],
                       [[2., 3.], [5., 8.], [1., 1.], [2., 2.]],
                       [[5., 7.], [8., 9.], [2., 3.], [4., 6.]]])
    return count, count[:, :, None, None] * losses[:, None]


def test_bootstrap_uses_paired_chain_sums_and_row_count_ratios():
    count, sums = chain_arrays()
    report = summarize(count, sums, ("all", "quiet_class3"), seed=4, repeats=1000)
    np.testing.assert_allclose(report["strata"]["all"]["losses"]["S"], [37 / 13, 56 / 13])
    delta = sums[:, 1, 0] - sums[:, 1, 2]
    expected_gain = delta.sum(0) / count[:, 1].sum()
    np.testing.assert_allclose(report["primary"]["S_minus_S+F"]["gain"], expected_gain)
    draw = np.random.default_rng(4).integers(0, 3, (1000, 3), dtype=np.int64)
    boot = delta[draw].sum(1) / count[draw, 1].sum(1)[:, None]
    np.testing.assert_allclose(report["primary"]["S_minus_S+F"]["interval"],
                               np.quantile(boot, [.0125, .9875], axis=0).T)
    assert report["bootstrap"]["draws_sha256"] == hashlib.sha256(draw.astype("<i8").tobytes()).hexdigest()
    # A mean of chain means would be a different estimand.
    assert expected_gain[0] != pytest.approx((delta / count[:, 1, None]).mean(0)[0])


def test_common_loss_offsets_cancel_in_all_paired_intervals():
    count, sums = chain_arrays()
    first = summarize(count, sums, ("all", "quiet_class3"), repeats=100)
    offset = np.array([2., 20., 200.])[:, None, None, None] * count[:, :, None, None]
    second = summarize(count, sums + offset, ("all", "quiet_class3"), repeats=100)
    assert first["primary"] == second["primary"]
    assert first["bootstrap"] == second["bootstrap"]


@pytest.mark.parametrize("kind", ["empty", "single", "missing", "empty_resample"])
def test_primary_missing_or_degenerate_fails_closed(kind):
    count, sums = chain_arrays()
    strata = ("all", "quiet_class3")
    if kind == "empty":
        count[:, 1] = 0
        sums[:, 1] = 0
    elif kind == "single":
        count[1:, 1] = 0
        sums[1:, 1] = 0
    elif kind == "missing":
        strata = ("all", "other")
    else:
        count = np.r_[count, np.zeros((12, 2), dtype=np.int64)]
        sums = np.r_[sums, np.zeros((12, 2, 4, 2))]
    report = summarize(count, sums, strata, repeats=1000)
    assert report["bootstrap"]["valid"] is False
    assert decision({"B": report, "holdout": report})["passed"] is False


def test_gate_requires_both_cohorts_overall_guard_and_placebo_guard():
    count, sums = chain_arrays()
    report = summarize(count, sums, ("all", "quiet_class3"), repeats=100)
    assert decision({"B": report, "holdout": report})["passed"] is True
    assert decision({"B": report})["passed"] is False
    candidate = sums.copy()
    candidate[:, 0, 2] = candidate[:, 0, 0] + 1
    bad = summarize(count, candidate, ("all", "quiet_class3"), repeats=100)
    assert decision({"B": bad, "holdout": report})["passed"] is False
    candidate = sums.copy()
    candidate[:, 1, 3] = candidate[:, 1, 2]
    bad = summarize(count, candidate, ("all", "quiet_class3"), repeats=100)
    assert decision({"B": report, "holdout": bad})["passed"] is False


def test_either_endpoint_can_pass_but_negative_gain_cannot():
    count, sums = chain_arrays()
    sums[:, :, 2, 1] = sums[:, :, 0, 1] + 1
    report = summarize(count, sums, ("all", "quiet_class3"), repeats=100)
    gate = decision({"B": report, "holdout": report})
    assert gate["passed"]
    assert gate["endpoints"]["direction_log_loss"]["passed"]
    assert not gate["endpoints"]["standardized_size_mse"]["passed"]
    sums[:, :, 2, 0] = sums[:, :, 0, 0] + 1
    report = summarize(count, sums, ("all", "quiet_class3"), repeats=100)
    assert decision({"B": report, "holdout": report})["passed"] is False


@pytest.mark.parametrize("bad", ["count_dtype", "negative_count", "nonfinite", "negative_loss", "zero_mass"])
def test_rejects_invalid_chain_statistics(bad):
    count, sums = chain_arrays()
    if bad == "count_dtype":
        count = count.astype(float)
    elif bad == "negative_count":
        count[0, 0] = -1
    elif bad == "nonfinite":
        sums[0, 0, 0, 0] = np.inf
    elif bad == "negative_loss":
        sums[0, 0, 0, 0] = -1
    else:
        count[0, 0] = 0
    with pytest.raises(ValueError):
        summarize(count, sums, ("all", "quiet_class3"), repeats=10)
