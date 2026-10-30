"""Synthetic integration of fold-local axes and every-row outer loss accounting."""
import numpy as np
import pytest

from connectome.next_event_data import fit_axis, next_events
from connectome.next_event_learning import fold_assignments
from scripts import next_event_probe as probe


def test_build_targets_refits_axis_without_any_held_chain_jumps():
    sequence = np.repeat(np.arange(100, 112), 5)
    chains = sequence // 2
    folds = fold_assignments(chains)
    grams = np.zeros((12, 22, 22))
    for i in range(12):
        grams[i, i, i] = 2**i
    jumps = np.random.default_rng(7).normal(size=(60, 22))
    data = {"sequence": sequence, "chains": chains, "jumps": jumps}
    target, inner, axes, receipts = probe.build_targets(data, grams, np.arange(100, 112))
    assert set(inner) == {0, 1, 2} and target.shape == (60, 2)
    for fold in range(3):
        allowed = np.flatnonzero(folds[::5] != fold)
        np.testing.assert_array_equal(axes[f"fold{fold}"], fit_axis(grams, allowed)[0])
        assert receipts[f"fold{fold}"]["fit_global_sequence_ids"] == (allowed + 100).tolist()
        np.testing.assert_allclose(inner[fold][:, 1], jumps @ axes[f"fold{fold}"], atol=2e-6)


def test_evaluation_predicts_before_censoring_and_uses_all_rows_and_true_mask(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data"
    (root / "valid").mkdir(parents=True)
    (tmp_path / "runs/probes").mkdir(parents=True)
    x = np.zeros((4, 160, 112), np.float32)
    for sid in range(4):
        for position in (50, 105, 130):
            x[sid, position:, 0] += sid + 1
    mask = np.zeros((4, 160), bool)
    mask[:, 110:120] = True
    np.save(root / "valid/X.npy", x)
    np.save(root / "valid/M.npy", mask)
    np.save(tmp_path / "runs/probes/valid_tick.npy", np.full(4, .656868))
    monkeypatch.setattr(probe, "ROOT", root)
    monkeypatch.setattr(probe, "frozen_states", lambda model, value, dev: np.zeros((len(value), 258)))
    calls = []

    def predict(bundle, state, features, sequence, **kwargs):
        assert len(state) == len(features) == len(sequence) == 160
        assert features.shape[1] == 365
        calls.append(int(sequence[0]))
        return {arm: np.zeros((160, 2)) for arm in ("S", "F", "S+F", "S+permuted-F")}

    monkeypatch.setattr(probe, "predict_probe", predict)
    bundle = {"size_mean": 0., "size_scale": 1.}
    axis = np.eye(22)[0]
    report, arrays = probe.evaluate_cohort(None, bundle, axis, "valid", np.arange(4), np.arange(14), 10, "cpu")
    assert calls == [10, 11, 12, 13]
    assert report["population"]["post_warmup"] == 4 * 61
    assert report["population"]["observed"] == 4 * 31
    assert report["population"]["right_censored"] == 4 * 30
    assert report["strata"]["scored"]["count"] == 40
    assert report["strata"]["all"]["losses"]["S"][0] == pytest.approx(np.log(2))
    assert report["strata"]["all"]["losses"]["S"][1] == pytest.approx(7.5)
    assert arrays["counts"].shape[0] == 4
    assert report["population"]["quiet_class3_observed"] == sum(
        (next_events(value).observed[99:] & next_events(value).quiet[99:]).sum() for value in x)
    assert all(item["unchanged_indices"] == 0 for item in report["permutation"])
