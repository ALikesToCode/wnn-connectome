import numpy as np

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
