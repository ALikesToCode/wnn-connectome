import numpy as np

from connectome import metric
from connectome.data import WARMUP
from connectome.metric import score, weighted_pearson


def reference(preds, Y, M):
    need = np.zeros(Y.shape[1], bool)
    need[WARMUP:] = True
    res = {}
    for tag, mask in [("all", np.broadcast_to(need, Y.shape[:2])), ("mask", None if M is None else M & need)]:
        if mask is None or not mask.any():
            continue
        ks = [weighted_pearson(Y[..., k][mask], preds[..., k][mask]) for k in range(2)]
        res[f"t0_{tag}"], res[f"t1_{tag}"] = ks
        res[f"wp_{tag}"] = float(np.mean(ks))
    return res


def test_streamed_score_matches_reference():
    rng = np.random.default_rng(0)
    Y = (rng.standard_normal((7, WARMUP + 400, 2)) * 1.5).astype(np.float32)
    preds = (0.4 * Y + rng.standard_normal(Y.shape)).astype(np.float32)
    M = rng.random(Y.shape[:2]) < 0.3
    for m in (M, None, np.zeros_like(M)):
        got, want = score(preds, Y, m, block=3), reference(preds, Y, m)
        assert got.keys() == want.keys()
        for k in want:
            assert abs(got[k] - want[k]) < 1e-9, (k, got[k], want[k])
    # float16 predictions, as cached by tools/ensemble.py
    p16 = preds.astype(np.float16)
    assert abs(score(p16, Y, M)["wp_mask"] - reference(p16, Y, M)["wp_mask"]) < 1e-9


def test_subset_all_rows_reveals_b_regression_hidden_by_a_improvement(monkeypatch):
    y = np.zeros((3, WARMUP + 4, 2), np.float32)
    y[:, WARMUP:] = np.array([-1., -.5, .5, 1.])[None, :, None]
    mask = np.zeros(y.shape[:2], bool)
    mask[:, WARMUP:WARMUP + 2] = True
    before = -y.copy()
    before[2] = y[2]
    after = y.copy()
    after[2, WARMUP + 2:, 0] *= -1  # B changes only on unscored rows of target 0.
    results = []
    for prediction in (before, after):
        monkeypatch.setattr(metric, "predict_split", lambda *args, p=prediction, **kwargs: (p, y, mask))
        results.append(metric.evaluate(None, None, np.arange(3), "cpu", {"A": [0, 1], "B": [2]}))
    old, new = results
    assert new["wp_all"] > old["wp_all"]
    assert new["wp_mask_B"] == old["wp_mask_B"] == 1.
    assert new["wp_all_B"] < old["wp_all_B"]
    for result, prediction in zip(results, (before, after)):
        expected = reference(prediction[2:], y[2:], mask[2:])
        for key, value in expected.items():
            assert abs(result[f"{key}_B"] - value) < 1e-9
    assert abs(new["t0_all_B"]) < 1e-9
    assert new["t1_all_B"] == 1.


def test_subset_without_scored_rows_keeps_all_row_metrics_and_legacy_nan(monkeypatch):
    rng = np.random.default_rng(8)
    y = rng.standard_normal((2, WARMUP + 8, 2)).astype(np.float32)
    prediction = .5 * y + rng.standard_normal(y.shape).astype(np.float32)
    mask = np.zeros(y.shape[:2], bool)
    mask[1, WARMUP:] = True
    monkeypatch.setattr(metric, "predict_split", lambda *args, **kwargs: (prediction, y, mask))
    result = metric.evaluate(None, None, np.array([9, 3]), "cpu", {"B": [3], "empty": [7]})
    assert np.isnan(result["wp_mask_B"])
    for key, value in reference(prediction[:1], y[:1], None).items():
        assert abs(result[f"{key}_B"] - value) < 1e-9
    assert "t0_mask_B" not in result
    assert not any(key.endswith("_empty") for key in result)
