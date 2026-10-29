"""Packet rounding, fitting cohorts, streaming moments and causal replay checks."""
import sys

import numpy as np
import pytest
import torch

from connectome.data import holdout_split
from connectome.model import ModelConfig, SeqModel
from scripts import teacher_retention as mod


def test_teacher_packet_matches_two_clipped_fp16_writes_and_keeps_raw_students():
    rng = np.random.default_rng(72)
    raw = rng.normal(size=(3, 10, 2, 8)).astype(np.float32) * 3
    original = rng.normal(size=(3, 10, 2)).astype(np.float16) * 3
    large = np.zeros(original.shape, np.float32)
    large += .5 * raw[..., 0]
    large += .5 * raw[..., 1]
    large = large.astype(np.float16)
    mixed = np.zeros(original.shape, np.float32)
    mixed += .5 * original.astype(np.float32).clip(-2, 2)
    mixed += .5 * large.astype(np.float32).clip(-2, 2)
    columns = mod.teacher_columns(raw, original)
    np.testing.assert_array_equal(columns[..., 0], original.astype(np.float32).clip(-2, 2))
    np.testing.assert_array_equal(columns[..., 1], mixed.astype(np.float16).astype(np.float32).clip(-2, 2))
    np.testing.assert_array_equal(columns[..., 2:], raw[..., 2:])
    assert np.abs(columns[..., 2:]).max() > 2


def test_cohorts_exclude_holdout_and_shared_recording_groups():
    chains = np.repeat(np.arange(40), 3)
    fit, hold = holdout_split(120, 20, seed=0)
    a, b = mod.select_cohorts(fit, chains, size=12)
    assert not np.intersect1d(a, b).size
    assert not np.intersect1d(np.r_[a, b], hold).size
    assert not np.intersect1d(chains[a], chains[b]).size
    np.testing.assert_array_equal((a, b), mod.select_cohorts(fit, chains, size=12))


def test_joint_moments_match_literal_weighted_products_and_ignore_warmup():
    rng = np.random.default_rng(32)
    values = rng.normal(size=(3, 17, 2, 8)).astype(np.float32)
    labels = rng.normal(size=(3, 17, 2)).astype(np.float32)
    p = rng.random((3, 17)).astype(np.float16)
    mass, sums, cross = mod.joint_moments(values, labels, p, warmup=3)
    weights = (np.abs(labels.clip(-2, 2)) * (p.astype(np.float32)[..., None] + .05)).astype(np.float64)
    for seq in range(3):
        for target in range(2):
            v, w = values[seq, 3:, target].astype(np.float64), weights[seq, 3:, target]
            np.testing.assert_allclose(mass[seq, target], sum(w), rtol=1e-14)
            np.testing.assert_allclose(sums[seq, target], sum(row * weight for row, weight in zip(v, w)), atol=1e-13)
            np.testing.assert_allclose(cross[seq, target], sum(np.outer(row, row) * weight
                                      for row, weight in zip(v, w)), atol=1e-13)
    values[:, :3] += 999
    for actual, expected in zip(mod.joint_moments(values, labels, p, warmup=3), (mass, sums, cross)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("bad", ["shape", "nonfinite", "probability"])
def test_invalid_moment_inputs_are_rejected(bad):
    v, y, p = np.ones((2, 120, 2, 8)), np.ones((2, 120, 2)), np.ones((2, 120))
    if bad == "shape":
        y = y[:, :-1]
    elif bad == "nonfinite":
        v[0, -1, 0, 0] = np.inf
    else:
        p[0, -1] = -1
    with pytest.raises(ValueError):
        mod.joint_moments(v, y, p)


def test_frozen_chunked_prediction_preserves_full_causal_state():
    torch.manual_seed(17)
    model = SeqModel(ModelConfig(hidden=4, d_in=4)).eval()
    x = np.random.default_rng(11).normal(size=(2, 120, 112)).astype(np.float32)
    before = mod.fingerprint(model)
    split = mod.raw_predictions([model], x, torch.device("cpu"), chunk=30)
    full = mod.raw_predictions([model], x, torch.device("cpu"), chunk=120)
    np.testing.assert_allclose(split, full, atol=1e-7)
    assert mod.fingerprint(model) == before


def test_replay_controls_detect_corruption_without_averaging_away_one_model(monkeypatch):
    base = np.zeros((2, 120, 2, 8), np.float32)
    monkeypatch.setattr(mod, "raw_predictions", lambda models, x, device: base[:len(x)].copy())
    extracted = base.copy()
    extracted[..., 3] = .01
    result = mod.replay_controls([], np.zeros((2, 120, 112)), np.zeros((2, 120, 2)), extracted, "cpu")
    assert not result["pass"]
    np.testing.assert_allclose(result["numerical_error"], [.01, .01])
    assert result["comparisons"]["repeat"]["raw_max_abs"] == 0


@pytest.mark.parametrize("companion", [False, True])
def test_cli_refuses_existing_evidence_before_loading_models(tmp_path, monkeypatch, companion):
    output = tmp_path / "audit.json"
    existing = output.with_suffix(".moments.npz") if companion else output
    existing.write_bytes(b"preserve")
    monkeypatch.setattr(sys, "argv", ["teacher_retention", "--out", str(output)])
    monkeypatch.setattr(mod, "load_models", lambda *args: pytest.fail("must reject before loading models"))
    with pytest.raises(SystemExit):
        mod.main()
    assert existing.read_bytes() == b"preserve"
