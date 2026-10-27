"""Causal per-row extraction, sequence ownership, exact scoring and local tree fitting."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from connectome.data import WARMUP
from connectome.metric import weighted_pearson
from connectome.model import ModelConfig, SeqModel
from connectome.train import VALID_B
from scripts import tree_readout as tr
from scripts.readout_head import seq_moments


def collected(model, x, mask, chunk, constants=None):
    features, predictions = [[] for _ in x], [[] for _ in x]
    for start, selected, f, p, _ in tr.causal_scored_blocks(
            model, x, mask, chunk=chunk, constants=constants):
        assert not selected[:, :max(0, WARMUP - start)].any()
        pos = 0
        for seq in range(len(x)):
            count = int(selected[seq].sum())
            features[seq].append(f[pos:pos + count])
            predictions[seq].append(p[pos:pos + count])
            pos += count
    return [np.concatenate(rows) for rows in features], [np.concatenate(rows) for rows in predictions]


def test_frozen_causal_extraction_prefix_chunking_mask_and_sequence_reset():
    torch.manual_seed(3)
    torch.set_num_threads(1)
    model = SeqModel(ModelConfig(hidden=8, d_in=8, layers=2)).eval()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    rng = np.random.default_rng(4)
    x = rng.normal(size=(2, 181, 112)).astype(np.float32)
    all_rows = np.ones(x.shape[:2], bool)
    constants = (torch.zeros(112), torch.ones(112), torch.ones(112))
    full, p = collected(model, x, all_rows, 37, constants)
    prefix, pp = collected(model, x[:, :143], all_rows[:, :143], 61, constants)
    future = x.copy()
    future[:, 143:] = 123
    changed, _ = collected(model, future, all_rows, 29, constants)
    sparse = all_rows.copy()
    sparse[:, ::3] = False
    selected, sp = collected(model, x, sparse, 43, constants)
    isolated, _ = collected(model, x[1:], all_rows[1:], 37, constants)
    for seq in range(2):
        assert full[seq].shape == (181 - WARMUP, len(tr.feature_names(8)))
        np.testing.assert_allclose(full[seq][:143 - WARMUP], prefix[seq], atol=2e-6, rtol=2e-5)
        np.testing.assert_allclose(full[seq][:143 - WARMUP], changed[seq][:143 - WARMUP], atol=2e-6)
        np.testing.assert_allclose(p[seq][:143 - WARMUP], pp[seq], atol=2e-6)
        np.testing.assert_allclose(selected[seq], full[seq][sparse[seq, WARMUP:]], atol=2e-6)
        np.testing.assert_allclose(sp[seq], p[seq][sparse[seq, WARMUP:]], atol=2e-6)
        np.testing.assert_array_equal(full[seq][:, 10:122], x[seq, WARMUP:])
    np.testing.assert_allclose(full[1], isolated[0], atol=2e-6)
    assert not model.head._forward_pre_hooks
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_no_event_holding_and_hidden_is_the_current_head_input():
    torch.manual_seed(7)
    model = SeqModel(ModelConfig(hidden=8, d_in=8)).eval()
    x = np.zeros((1, 119, 112), np.float32)
    x[0, 103:, 44] = 1  # trades move while i0 prices remain unchanged
    x[0, 110:, 44] = 2
    f, p = collected(model, x, np.ones(x.shape[:2], bool), 17)
    assert not np.allclose(f[0][104 - WARMUP, 2:10], f[0][105 - WARMUP, 2:10])
    np.testing.assert_array_equal(f[0][:, 10 + 44], x[0, WARMUP:, 44])
    with torch.no_grad():
        from_hidden = model.head(torch.from_numpy(f[0][:, 2:10])).numpy()
    np.testing.assert_allclose(p[0], from_hidden, atol=2e-7)
    # A row-local tree sees raw changes on *every* row, not just price events.
    correction = f[0][:, 10 + 44]
    adjusted = tr.corrected_prediction(p[0][:, 0], correction, 0.5)
    assert adjusted[110 - WARMUP] != adjusted[109 - WARMUP]


def test_feature_options_and_summaries_are_row_local():
    torch.manual_seed(12)
    x, p = torch.randn(9, 112), torch.randn(9, 2) * 5
    constants = (torch.zeros(112), torch.ones(112), torch.ones(112))
    basic = tr.current_features(p, x)
    assert basic.shape == (9, len(tr.feature_names(0, False)))
    torch.testing.assert_close(basic[:, :2], p.clamp(-2, 2))
    with_summary = tr.current_features(p, x, constants=constants)
    for i in range(9):
        torch.testing.assert_close(with_summary[i:i + 1],
                                   tr.current_features(p[i:i + 1], x[i:i + 1], constants=constants))


def test_sequence_ownership_matches_exact_B_and_internal_split_is_A_only():
    ownership = tr.sequence_partition(1873)
    np.testing.assert_array_equal(ownership["B"], VALID_B)
    assert len(ownership["A"]) == 936 and len(ownership["B"]) == 937
    train, stop, b = (set(ownership[key]) for key in ("A_train", "A_stop", "B"))
    assert train.isdisjoint(stop) and train.isdisjoint(b) and stop.isdisjoint(b)
    assert train | stop == set(ownership["A"])
    assert train | stop | b == set(range(1873))
    for key in ownership:
        np.testing.assert_array_equal(ownership[key], tr.sequence_partition(1873)[key])
    counts = np.arange(1873) % 5
    offsets = np.r_[0, np.cumsum(counts)]
    row_owner = np.repeat(np.arange(1873), counts)
    for key, sequences in ownership.items():
        rows = tr.rows_for_sequences(offsets, sequences)
        assert np.isin(row_owner[rows], sequences).all()
        assert len(rows) == counts[sequences].sum()
    with pytest.raises(ValueError):
        tr.sequence_partition(8, [7, 7])
    with pytest.raises(ValueError):
        tr.rows_for_sequences(offsets, [1, 1])


def test_residual_clipping_weight_and_exact_per_sequence_moments():
    y = np.array([[-4, 0], [1, 4], [-0.5, 1.5]], np.float32)
    p = np.array([[4, -4], [0.5, 0.2], [0.5, -0.2]], np.float32)
    residual, weight = tr.residual_and_weight(y, p)
    np.testing.assert_array_equal(residual, np.clip(y, -2, 2) - np.clip(p, -2, 2))
    np.testing.assert_array_equal(weight, np.abs(np.clip(y, -2, 2)))
    # The correction is added to clip(p), not unbounded p, and then clipped again.
    adjusted = tr.corrected_prediction(p, np.array([[-1, 1], [8, -8], [0, 0]]), 1)
    np.testing.assert_array_equal(adjusted, np.array([[1, -1], [2, -2], [0.5, -0.2]], np.float32))
    moments = tr.row_moments(y, adjusted)
    padded_y = np.pad(y[None], ((0, 0), (WARMUP, 0), (0, 0)))
    padded_p = np.pad(adjusted[None], ((0, 0), (WARMUP, 0), (0, 0)))
    mask = np.ones(padded_y.shape[:2], bool)
    expected = seq_moments(padded_p, padded_y, mask, "cpu")[0]
    np.testing.assert_allclose(moments, expected, rtol=1e-15, atol=1e-15)
    score = tr.score_moments(moments[None])
    np.testing.assert_allclose(score["targets"],
                               [weighted_pearson(y[:, t], adjusted[:, t]) for t in range(2)], atol=1e-14)
    empty = tr.row_moments(np.zeros((3, 2)), np.ones((3, 2)))
    assert tr.score_moments(empty[None])["mean"] == 0
    bootstrap = tr.paired_bootstrap(np.stack([moments, empty]), np.stack([moments, empty]), samples=20)
    np.testing.assert_array_equal(bootstrap["mean_ci95"], [0, 0])


def test_streamed_memmaps_keep_sequence_and_current_row_alignment(tmp_path, monkeypatch):
    torch.manual_seed(41)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(6, 139, 112)).astype(np.float32)
    y = rng.normal(size=(6, 139, 2)).astype(np.float32)
    mask = rng.random(size=(6, 139)) < 0.4
    mask[0] = False
    model = SeqModel(ModelConfig(hidden=8, d_in=8)).eval()

    class TinySplit:
        n, M, seq_ix = len(x), mask, np.arange(len(x)) + 700

        def batch(self, indices):
            return x[indices], y[indices], mask[indices]

    class TinyRidge:
        def __init__(self):
            self.t = {"xmean": torch.zeros(112), "xstd": torch.ones(112), "signs": torch.ones(112)}

        def __call__(self, p, raw):
            return (p + raw[:, :2] * 0.01).clamp(-2, 2)

    monkeypatch.setattr(tr, "Split", lambda name: TinySplit())
    monkeypatch.setattr(tr, "load", lambda path, device: model)
    monkeypatch.setattr(tr.Head, "load", lambda path, device: TinyRidge())
    original_partition = tr.sequence_partition
    monkeypatch.setattr(tr, "sequence_partition", lambda n: original_partition(n, [1, 4]))
    base, ridge = tmp_path / "base.pt", tmp_path / "ridge.npz"
    base.write_bytes(b"test checkpoint provenance")
    ridge.write_bytes(b"test train-only constants provenance")
    args = SimpleNamespace(device="cpu", base=base, ridge=ridge, hidden=True,
                           summaries=True, batch=2, chunk=27)
    manifest = tr.extract(args, tmp_path)
    features, labels, p, rp, offsets = [np.load(tmp_path / f"{name}.npy")
                                       for name in ("features", "labels", "base", "ridge", "offsets")]
    expected_f, expected_p = collected(model, x, mask, 61, tuple(TinyRidge().t.values()))
    for seq in range(len(x)):
        sl = slice(offsets[seq], offsets[seq + 1])
        np.testing.assert_allclose(features[sl], expected_f[seq], atol=2e-6)
        np.testing.assert_allclose(p[sl], expected_p[seq], atol=2e-6)
        np.testing.assert_array_equal(labels[sl], np.clip(y[seq, WARMUP:][mask[seq, WARMUP:]], -2, 2))
        raw = x[seq, WARMUP:][mask[seq, WARMUP:]]
        np.testing.assert_allclose(rp[sl], np.clip(expected_p[seq] + raw[:, :2] * 0.01, -2, 2), atol=2e-6)
    assert manifest["scored_rows"] == mask[:, WARMUP:].sum()
    assert manifest["base_sha256"] == tr.sha256(base)
    assert not len(features[offsets[0]:offsets[1]])
    with pytest.raises(FileExistsError):
        tr.extract(args, tmp_path)


class AOnly:
    """Any access to even one B row during selection/refitting fails the test."""
    def __init__(self, values, b_rows):
        self.values, self.b_rows = values, b_rows

    def __getitem__(self, item):
        rows = np.arange(len(self.values))[item]
        assert not np.isin(rows, self.b_rows).any(), "B accessed before final scoring"
        return self.values[item]


def test_small_local_fit_serialization_and_B_is_not_used_for_selection(tmp_path, monkeypatch):
    lgb = pytest.importorskip("lightgbm")
    monkeypatch.setattr(tr, "CONFIGS", (
        {"name": "tiny4", "max_depth": 2, "num_leaves": 4, "min_data_in_leaf": 8},
        {"name": "tiny5", "max_depth": 3, "num_leaves": 6, "min_data_in_leaf": 12}))
    monkeypatch.setattr(tr, "ROUNDS", 6)
    monkeypatch.setattr(tr, "PATIENCE", 2)
    ownership = tr.sequence_partition(12, [2, 5, 9])
    offsets = np.arange(13) * 23
    rng = np.random.default_rng(33)
    x = rng.normal(size=(offsets[-1], 4)).astype(np.float32)
    p = (x[:, :2] * 0.2).astype(np.float32)
    y = (p + np.tanh(x[:, 2:]) * 0.1).astype(np.float32)
    b_rows = tr.rows_for_sequences(offsets, ownership["B"])
    guarded = [AOnly(value, b_rows) for value in (x, y, p)]
    args = SimpleNamespace(threads=1, bootstrap=20)
    names = [f"f{i}" for i in range(4)]
    selection = tr.choose_readouts(*guarded, offsets, ownership, args, tmp_path, names)
    assert (tmp_path / "selection.json").exists()
    assert len(selection["trials"]) == 4
    assert all(1 <= choice["iterations"] <= 6 for choice in selection["chosen"])
    models, sizes = tr.fit_final(*guarded, offsets, ownership, selection, args, tmp_path, names)
    assert sum(item["trees"] for item in sizes) <= 12
    assert all(item["nodes"] == 2 * item["leaves"] - item["trees"] for item in sizes)
    for target, model in enumerate(models):
        loaded = lgb.Booster(model_file=str(tmp_path / f"head_t{target}.txt"))
        np.testing.assert_array_equal(model.predict(x, num_threads=1), loaded.predict(x, num_threads=1))
    result = tr.evaluate_b(x, y, p, p, offsets, ownership, selection, models, args, tmp_path)
    assert result["rows"] == len(b_rows)
    assert result["sequences"] == 3
    b_prediction = np.load(tmp_path / "B_tree.npy")
    for target in range(2):
        assert result["scores"]["tree"]["targets"][target] == pytest.approx(
            weighted_pearson(y[b_rows, target], b_prediction[:, target]), abs=1e-12)
    assert json.loads((tmp_path / "selection.json").read_text())["seed"] == tr.SEED
