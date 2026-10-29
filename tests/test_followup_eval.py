import json

import numpy as np
import pytest

from connectome.metric import weighted_pearson
from scripts import followup_eval
from scripts.followup_eval import moments, summary


def test_masked_moments_match_global_metric_with_clipping_and_uneven_sequences():
    rng = np.random.default_rng(51)
    labels = rng.normal(size=(35, 19, 2)).astype(np.float32) * 3
    pred = labels + rng.normal(size=labels.shape).astype(np.float32) * 2
    mask = rng.random(labels.shape[:2]) < .3
    mask[0] = False
    result = summary(moments(pred, labels, mask))
    expected = [weighted_pearson(labels[..., k][mask], pred[..., k][mask]) for k in range(2)]
    assert result == pytest.approx({"wp": np.mean(expected), "t0": expected[0], "t1": expected[1]})


def test_soft_weights_use_global_weighted_correlation_not_sequence_average():
    labels = np.array([[[.2, -.2], [1., -1.]], [[-1., .3], [-.4, .1]]], np.float32)
    pred = np.array([[[.5, .1], [.7, -.6]], [[-.2, -.1], [.3, .3]]], np.float32)
    proxy = np.array([[.1, .7], [0., .2]], np.float32)
    expected = []
    for k in range(2):
        y, p = labels[..., k].astype(np.float64), pred[..., k].astype(np.float64)
        w = np.abs(y) * proxy
        y, p = y - np.sum(w * y) / w.sum(), p - np.sum(w * p) / w.sum()
        expected.append(np.sum(w * y * p) / np.sqrt(np.sum(w * y * y) * np.sum(w * p * p)))
    assert summary(moments(pred, labels, proxy))["wp"] == pytest.approx(np.mean(expected))
    assert summary(moments(pred, labels, proxy * 0)) == {"wp": 0., "t0": 0., "t1": 0.}


@pytest.mark.parametrize("invalid", ["shape", "negative", "nan", "empty"])
def test_invalid_cohorts_are_rejected(invalid):
    y = np.ones((2, 3, 2), np.float32)
    p, w = y.copy(), np.ones((2, 3), np.float32)
    if invalid == "shape":
        p = p[:, :-1]
    elif invalid == "negative":
        w[0, 0] = -1
    elif invalid == "nan":
        p[0, 0, 0] = np.nan
    else:
        y, p, w = y[:0], p[:0], w[:0]
    with pytest.raises(ValueError):
        moments(p, y, w)


@pytest.mark.parametrize("args", [{"train_on_valid": "all", "holdout": 400},
                                  {"train_on_valid": "B", "holdout": 400},
                                  {"train_on_valid": "A", "holdout": 200}])
def test_checkpoint_cohort_mismatch_fails_before_loading_weights(tmp_path, monkeypatch, args):
    run = tmp_path / "candidate"
    run.mkdir()
    (run / "meta.json").write_text(json.dumps({"args": args}))
    monkeypatch.setattr(followup_eval, "RUNS", tmp_path)
    with pytest.raises(ValueError, match="trained on B|fixed 400-sequence"):
        followup_eval.load_run("candidate", "cpu")


def checkpoint(root, name, init="", split="A", holdout=400, filename="last.pt"):
    run = root / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    (run / "meta.json").write_text(json.dumps({"args": {
        "train_on_valid": split, "holdout": holdout, "init": init}}))
    path = run / filename
    path.write_bytes(b"synthetic checkpoint bytes")
    return path


def test_initializer_chain_records_exact_checkpoint_and_relative_paths(tmp_path):
    base = checkpoint(tmp_path, "base", split="", filename="best.pt")
    leaf = checkpoint(tmp_path, "leaf", init="runs/base/best.pt")
    lineage = followup_eval.checked_lineage(leaf, tmp_path)
    assert [entry["checkpoint"] for entry in lineage] == [str(leaf), str(base)]
    assert lineage[1]["current_sha256"] == followup_eval.sha256(base)


@pytest.mark.parametrize("split,holdout", [("all", 400), ("B", 400), ("", 0)])
def test_clean_leaf_cannot_hide_a_contaminated_ancestor(tmp_path, split, holdout):
    checkpoint(tmp_path, "base", split=split, holdout=holdout)
    leaf = checkpoint(tmp_path, "leaf", init="runs/base/last.pt")
    with pytest.raises(ValueError, match="trained on B|fixed 400-sequence"):
        followup_eval.checked_lineage(leaf, tmp_path)


def test_initializer_cycles_and_missing_metadata_fail_closed(tmp_path):
    leaf = checkpoint(tmp_path, "leaf", init="runs/leaf/../leaf/last.pt")
    with pytest.raises(ValueError, match="initializer cycle"):
        followup_eval.checked_lineage(leaf, tmp_path)
    leaf = checkpoint(tmp_path, "leaf", init="runs/missing/last.pt")
    with pytest.raises(FileNotFoundError):
        followup_eval.checked_lineage(leaf, tmp_path)
