"""Alignment, censoring, causal prefixes and recording-chain partition boundaries."""
import numpy as np
import pytest
import torch

from connectome.data import holdout_split
from connectome.model import ModelConfig, SeqModel
from connectome.next_event_data import (
    evaluation_masks,
    event_targets,
    fit_axis,
    frozen_states,
    jump_gram,
    next_events,
    partitions,
)
from scripts.gbdt_features import causal_features


def test_strictly_subsequent_event_has_no_horizon_and_counts_right_censoring():
    x = np.zeros((400, 112), np.float32)
    x[4:, 0] = 3
    x[300:, 0] = -2
    x[7:, 52] = 99  # Another instrument is not an i0 event.
    result = next_events(x)
    assert result.indices[0] == 4 and result.indices[4] == 300
    assert result.indices[299] == 300 and result.indices[300] == 400
    assert result.jumps[0, 0] == 3 and result.jumps[4, 0] == -5
    assert result.observed.sum() == 300 and np.isnan(result.jumps[300:]).all()
    assert result.quiet[7] and not result.quiet[4]
    assert result.indices[99] - 99 == 201
    masks = evaluation_masks(result, 3, np.ones(400, bool))
    assert masks["all"].sum() == 201 and masks["quiet_class3"].sum() == 201
    assert sum(masks[key].sum() for key in masks if key.startswith("distance")) == 201


def test_no_events_and_sequence_reset_never_borrow_another_sequence_target():
    x = np.zeros((120, 112), np.float32)
    assert not next_events(x).observed.any()
    changed = x.copy()
    changed[100:, :22] = 2
    assert next_events(changed).observed.sum() == 100
    assert not next_events(x).observed.any()


def test_axis_and_targets_use_only_fitting_events_and_have_deterministic_orientation():
    x = np.zeros((120, 112), np.float32)
    x[100:, 0] = -4
    gram, count = jump_gram(x)
    assert count == 1
    grams = np.stack([gram, np.eye(22) * 999])
    axis, info = fit_axis(grams, [0])
    assert axis[0] == 1 and info["energy_share"] == 1
    grams[1, 1, 1] = 1e30
    np.testing.assert_array_equal(fit_axis(grams, [0])[0], axis)
    target = event_targets(next_events(x).jumps[:100], axis)
    np.testing.assert_array_equal(target[:, 0], 0)
    np.testing.assert_array_equal(target[:, 1], -4)
    with pytest.raises(ValueError, match="nonzero"):
        fit_axis(np.zeros((1, 22, 22)), [0])


def test_partitions_purge_all_outer_and_reserved_chains_before_reading_values():
    n_train, n_valid = 700, 80
    chains = np.arange(n_train + n_valid)
    full_hold = holdout_split(n_train, 400, seed=0)[1]
    reserved = full_hold[:30]
    chains[full_hold[50]] = chains[reserved[0]]
    b = np.arange(40, 80)
    chains[n_train + 2] = chains[n_train + 40]
    chains[n_train + 3] = chains[full_hold[100]]
    result = partitions(chains, n_train, n_valid, b, reserved)
    assert result["purged_A"] == [2, 3]
    assert full_hold[50] in result["excluded_holdout"]
    assert not np.intersect1d(result["holdout"], reserved).size
    assert len(result["holdout"]) == 369
    chains[n_train + 40] = chains[full_hold[200]]
    with pytest.raises(ValueError, match="overlap"):
        partitions(chains, n_train, n_valid, b, reserved)


def test_frozen_states_and_dictionary_are_prefix_causal_chunk_invariant_and_passive():
    torch.manual_seed(3)
    model = SeqModel(ModelConfig(hidden=4, d_in=4, layers=2)).eval()
    rng = np.random.default_rng(4)
    x = rng.normal(size=(130, 112)).astype(np.float32)
    original = {key: value.clone() for key, value in model.state_dict().items()}
    full = frozen_states(model, x, "cpu", chunk=30)
    prefix = frozen_states(model, x[:101], "cpu", chunk=17)
    np.testing.assert_allclose(full[:101], prefix, atol=2e-6)
    assert full.shape == (130, 10)
    np.testing.assert_array_equal(causal_features(x)[0][:101], causal_features(x[:101])[0])
    changed = x.copy()
    changed[101:] = -333
    np.testing.assert_allclose(frozen_states(model, changed, "cpu")[:101], prefix, atol=2e-6)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, original[key], rtol=0, atol=0)
    assert not model.rnns[0]._forward_hooks and not model.rnns[1]._forward_hooks


@pytest.mark.parametrize("x", [np.zeros((0, 112)), np.zeros((2, 111)), np.full((2, 112), np.nan)])
def test_bad_input_fails_closed(x):
    with pytest.raises(ValueError):
        next_events(x)
