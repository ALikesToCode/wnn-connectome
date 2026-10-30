import copy

import numpy as np
import pytest

from connectome.metric import weighted_pearson
from scripts.followup_eval import moments, summary
from scripts.r16_pair_eval import equal_raw_pair, qualification


def test_raw_pair_matches_export_order_and_global_metric():
    first = np.array([[[4., -4.], [-3., 3.], [1., -1.]]], np.float32)
    second = np.array([[[0., 0.], [1., -1.], [-1., 1.]]], np.float32)
    expected = np.array([[[2., -2.], [-1., 1.], [0., 0.]]], np.float32)
    mixed = equal_raw_pair(first, second)
    np.testing.assert_array_equal(mixed, expected)
    assert mixed.dtype == np.float32
    assert not np.array_equal(mixed, .5 * np.clip(first, -2, 2) + .5 * np.clip(second, -2, 2))
    labels = np.array([[[.3, -.4], [-.5, .6], [.7, -.8]]], np.float32)
    result = summary(moments(mixed, labels, np.ones((1, 3), bool)))
    per_target = [weighted_pearson(labels[..., k], expected[..., k]) for k in range(2)]
    assert result["wp"] == pytest.approx(np.mean(per_target))


@pytest.mark.parametrize("bad", [np.ones((1, 2, 2)), np.ones((1, 3, 1)), np.zeros((0, 3, 2)),
                                  np.full((1, 3, 2), np.nan), np.full((1, 3, 2), np.inf)])
def test_raw_pair_rejects_mismatched_empty_or_nonfinite_predictions(bad):
    with pytest.raises(ValueError):
        equal_raw_pair(np.ones((1, 3, 2)), bad)


def passing_scores():
    single = {key: {"wp": .68, "t0": .67, "t1": .69}
              for key in ("masked", "all_rows", "unlinked", "holdout_p3")}
    scores = {name: copy.deepcopy(single) for name in ("ens6", "la16", "reference", "pair")}
    scores["reference"]["masked"]["wp"] = .6801
    for values in scores["pair"].values():
        for key in values:
            values[key] += .0004
    return scores


def test_gate_uses_stronger_single_and_all_requirements():
    result = qualification(passing_scores(), [.0001, .0008])
    assert result["passed"] and all(result["checks"].values())
    assert result["best_single"] == "reference"
    assert result["gains"]["masked_vs_best"] == pytest.approx(.0003)


@pytest.mark.parametrize("kind,target,value", [("masked", "wp", .68025), ("masked", "t0", .6699),
                                               ("masked", "t1", .6899), ("all_rows", "wp", .6799),
                                               ("unlinked", "wp", .6799), ("holdout_p3", "wp", .6796)])
def test_each_quality_failure_blocks_the_pair(kind, target, value):
    scores = passing_scores()
    scores["pair"][kind][target] = value
    assert not qualification(scores, [.0001, .0008])["passed"]


def test_nonpositive_confidence_bound_blocks_even_positive_point_gain():
    assert not qualification(passing_scores(), [0., .0008])["passed"]


@pytest.mark.parametrize("interval", [[np.nan, .001], [.002, .001], [.001]])
def test_invalid_intervals_cannot_qualify(interval):
    with pytest.raises(ValueError):
        qualification(passing_scores(), interval)
