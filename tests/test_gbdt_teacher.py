"""Causality, sequence ownership, exact metric, and local G1 pipeline regressions."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from connectome.metric import weighted_pearson
from connectome.train import VALID_B
from scripts.gbdt_features import (
    causal_features,
    feature_names,
    sample_rows,
    sequence_folds,
    target_weights,
)
from scripts.gbdt_report import evaluate, valid_halves
from scripts.gbdt_teacher import predict_sequence, prepare_samples

ROOT = Path(__file__).resolve().parents[1]


def test_prefix_causality_and_sequence_reset():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 112)).astype(np.float32)
    f, anchors = causal_features(x)
    prefix, pa = causal_features(x[:137])
    np.testing.assert_array_equal(f[:137], prefix)
    np.testing.assert_array_equal(anchors[:137], pa)
    changed = x.copy()
    changed[137:] = 100
    np.testing.assert_array_equal(causal_features(changed)[0][:137], prefix)
    causal_features(x * 7)
    np.testing.assert_array_equal(causal_features(x)[0], f)
    assert f.shape == (200, len(feature_names())) == (200, 365)
    np.testing.assert_array_equal(f[0, 112:224], 0)


def test_events_include_current_row_and_warmup():
    x = np.zeros((200, 112), np.float32)
    x[50:, 0] = 2
    x[100:, 0] = 3
    x[112:, 48] = 4
    x[114:, 52] = 5
    f, anchors = causal_features(x)
    names = feature_names()
    assert anchors[99] == 50 and anchors[100] == 100 and anchors[199] == 100
    assert f[100, names.index("count_32_i0_price")] == 1
    assert f[131, names.index("count_32_i0_price")] == 1
    assert f[132, names.index("count_32_i0_price")] == 0
    assert f[100, names.index("count_128_i0_price")] == 2
    assert f[112, names.index("count_32_i0_trade_volume")] == 1
    assert f[114, names.index("log_age_i1_price")] == 0
    assert f[115, names.index("log_age_i1_price")] == pytest.approx(np.log(2))


def test_fold_ownership_sampling_weights_and_half_definition():
    folds = sequence_folds(19, 3, 9)
    np.testing.assert_array_equal(folds, sequence_folds(19, 3, 9))
    assert max(np.bincount(folds)) - min(np.bincount(folds)) <= 1
    seen = set()
    for fold in range(3):
        fit = set(np.flatnonzero(folds != fold))
        pred = set(np.flatnonzero(folds == fold))
        assert fit.isdisjoint(pred)
        seen |= pred
    assert seen == set(range(19))
    r = sample_rows(200, 80, 9, 2)
    assert len(set(r)) == 80 and r.min() >= 99 and r.max() < 200
    np.testing.assert_array_equal(r, sample_rows(200, 80, 9, 2))
    y = np.array([[-3, 0], [1, 4]], np.float32)
    np.testing.assert_allclose(target_weights(y, np.array([0, 1])), [[0.1, 0], [1.05, 2.1]])
    np.testing.assert_array_equal(valid_halves(1873)[1], VALID_B)
    with pytest.raises(ValueError):
        target_weights(y, np.array([-1, 0]))


class FeatureModel:
    def predict(self, x, num_threads):
        assert num_threads == 1
        return x[:, 104]


def test_rare_non_event_label_changes_are_audited_not_removed(tmp_path):
    x = np.zeros((2, 120, 112), np.float32)
    y = np.zeros((2, 120, 2), np.float32)
    y[0, 110, 0] = 0.2
    train = {"X": x, "Y": y, "P3": np.full((2, 120), 0.5, np.float16)}
    args = SimpleNamespace(rows_per_sequence=21, seed=3)
    _, labels, _, _, audit = prepare_samples(train, args, tmp_path, np.array([0, 1]))
    assert audit["rows"] == 2 and audit["post_warmup_rows"] == 2
    assert audit["max_abs_target_change"] == pytest.approx(0.2)
    assert np.count_nonzero(labels) == 1


def test_prediction_holds_between_price_events():
    x = np.zeros((150, 112), np.float32)
    x[:, 104] = np.arange(150) / 100
    x[60:, 0] = 1
    x[110:, 0] = 2
    pair = [FeatureModel(), FeatureModel()]
    p, events = predict_sequence(x, [pair], 1)
    assert events == 3 and p.dtype == np.float16 and p.shape == (150, 2)
    np.testing.assert_array_equal(p[:60], 0)
    np.testing.assert_array_equal(p[60:110], np.float16(0.6))
    np.testing.assert_array_equal(p[110:], np.float16(1.1))


@pytest.fixture
def repo_tmp(tmp_path_factory):
    """A scratch directory inside the repo: scripts/gbdt_teacher.py refuses paths outside it."""
    import shutil
    import tempfile
    root = Path(__file__).resolve().parents[1] / "runs"
    root.mkdir(exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="pytest-gbdt-", dir=root))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_end_to_end_oof_and_exact_report(repo_tmp):
    tmp_path = repo_tmp
    rng = np.random.default_rng(10)
    data = tmp_path / "data"
    original_y = None
    for split, n in (("train", 8), ("valid", 6)):
        d = data / split
        d.mkdir(parents=True)
        x = rng.normal(size=(n, 210, 112)).astype(np.float32)
        # Distinct per-sequence constants make fold ownership independently observable.
        y = np.broadcast_to(np.arange(n, dtype=np.float32)[:, None, None] / n - 0.5, (n, 210, 2)).copy()
        np.save(d / "X.npy", x)
        np.save(d / "Y.npy", y)
        if split == "train":
            np.save(d / "P3.npy", np.full((n, 210), 0.4, np.float16))
            original_y = y
        else:
            np.save(d / "M.npy", rng.random((n, 210)) > 0.4)
            np.save(d / "T12.npy", rng.normal(0, 0.1, y.shape).astype(np.float16))
    run = tmp_path / "run"
    cmd = [sys.executable, "scripts/gbdt_teacher.py", "--data-dir", str(data),
           "--run-dir", str(run), "--rows-per-sequence", "40", "--rounds", "3", "--threads", "1"]
    env = dict(os.environ, OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    subprocess.run(cmd, cwd=ROOT, env=env, check=True, capture_output=True, text=True)
    folds = np.load(run / "sequence_folds.npy")
    train_pred = np.load(data / "train/G1.npy")
    # With min leaf size 160 and only 160 fold rows, these are weighted constant models.
    fold_means = []
    for fold in range(2):
        y = original_y[folds != fold, 99:, 0].ravel()
        fold_means.append(np.sum(y * np.abs(y)) / np.sum(np.abs(y)))
    for i in range(8):
        fit = folds != folds[i]
        y = original_y[fit, 99:, 0].ravel()
        expected = np.sum(y * np.abs(y)) / np.sum(np.abs(y))
        np.testing.assert_allclose(train_pred[i], expected, atol=2e-4)
    valid_pred = np.load(data / "valid/G1.npy")
    np.testing.assert_allclose(valid_pred, np.mean(fold_means), atol=2e-4)
    assert train_pred.shape == (8, 210, 2) and train_pred.dtype == np.float16
    assert not (data / "train/G1.npy.tmp").exists()
    assert np.load(run / "train_written.npy").all()
    assert np.load(run / "valid_written.npy").all()
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics == evaluate(data / "valid")
    assert len(metrics["B"]["blends"]) == 11
    y = np.load(data / "valid/Y.npy")
    g = np.load(data / "valid/G1.npy")
    mask = np.load(data / "valid/M.npy")
    mask[:, :99] = False
    idx = valid_halves(6)[1]
    for k in range(2):
        expected = weighted_pearson(y[idx, :, k][mask[idx]], g[idx, :, k][mask[idx]])
        assert metrics["B"]["G1"][f"t{k}"] == expected
    assert (run / "report.md").is_file()
    # Refuse accidental overwrites of a completed run.
    repeated = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert repeated.returncode != 0 and "FileExistsError" in repeated.stderr
    # A fresh run with identical inputs and seed must write bitwise-identical outputs.
    fresh = cmd.copy()
    fresh[fresh.index("--run-dir") + 1] = str(tmp_path / "repeat")
    fresh += ["--output-name", "G1Repeat", "--report-path", str(tmp_path / "alternate/report.md")]
    subprocess.run(fresh, cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert (tmp_path / "alternate/report.md").is_file()
    for split in ("train", "valid"):
        np.testing.assert_array_equal(np.load(data / split / "G1.npy"),
                                      np.load(data / split / "G1Repeat.npy"))
