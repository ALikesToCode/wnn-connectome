import numpy as np
import pytest
import torch

from connectome.event_residual_data import collect_samples
from connectome.event_residual_learning import fit_bundle
from connectome.model import ModelConfig, SeqModel
from connectome.next_event_learning import permute_features
from scripts.gbdt_features import causal_features
from scripts.residual_event_probe import evaluate_cohort, main, prepare_projection


def test_sampled_placebo_donors_come_from_full_sequences_before_censoring():
    torch.set_num_threads(1)
    rng = np.random.default_rng(44)
    x = rng.normal(size=(2, 180, 112)).astype(np.float32)
    x[:, 160:, :22] = x[:, 159:160, :22]
    model = SeqModel(ModelConfig(hidden=4, d_in=4, layers=2)).eval()
    data, _, receipt = collect_samples(model, x, np.arange(2), np.arange(2), 'cpu',
                                       rows=50, sequence_offset=100)
    assert receipt['sampled_censored'] > 0
    for sid in range(2):
        selected = data['sequence'] == sid + 100
        features = causal_features(x[sid])[0]
        full_ids = np.full(180, sid + 100, np.int64)
        for name, seed in (('permuted_fit', 20261031), ('permuted_eval', 20261032)):
            donor, _ = permute_features(features, full_ids, seed=seed)
            np.testing.assert_array_equal(data[name][selected], donor[data['rows'][selected]])


def test_existing_output_is_rejected_before_any_data_access(tmp_path):
    with pytest.raises(FileExistsError):
        main(['--out', str(tmp_path), '--device', 'cpu'])


def test_real_predictor_evaluation_accounts_for_full_sequences_and_whole_chains(tmp_path):
    torch.set_num_threads(1)
    root, ticks = tmp_path / 'data', tmp_path / 'ticks'
    (root / 'valid').mkdir(parents=True)
    ticks.mkdir()
    x = np.zeros((4, 160, 112), np.float32)
    for sid in range(4):
        for position in (50, 105, 130):
            x[sid, position:, 0] += sid + 1
    mask = np.zeros((4, 160), bool)
    mask[:, 110:120] = True
    mask[:, 150:155] = True  # Censored scored rows still belong in population accounting.
    np.save(root / 'valid/X.npy', x)
    np.save(root / 'valid/M.npy', mask)
    np.save(ticks / 'valid_tick.npy', np.full(4, .656868))
    model = SeqModel(ModelConfig(hidden=4, d_in=4, layers=2)).eval()
    rng = np.random.default_rng(9)
    y = rng.normal(size=(72, 4))
    y[:, 0] = y[:, 0] > 0
    seq = np.repeat(np.arange(12), 6)
    bundle = fit_bundle(rng.normal(size=(72, 10)), rng.normal(size=(72, 365)),
                        y, seq // 2, seq, epochs=1, batch_size=72)
    projection = {'energy_axis': np.eye(22)[0], 'aligned_axes': np.eye(22)[:, :2]}
    chains = np.array([0, 1, 2, 3, 20, 20, 21, 22])
    report, arrays = evaluate_cohort(model, bundle, projection, 'valid', np.arange(4),
                                     chains, 4, 'cpu', data_root=root, tick_root=ticks,
                                     repeats=30)
    assert report['chains'] == 3 and report['sequences'] == 4
    assert report['population']['post_warmup'] == 244
    assert report['population']['observed'] == 124
    assert report['population']['right_censored'] == 120
    assert report['strata']['scored']['count'] == 40
    assert report['strata']['scored']['eligible'] == 60
    assert report['strata']['scored']['right_censored'] == 20
    assert report['strata']['class3']['eligible'] == 244
    assert report['strata']['class3']['right_censored'] == 120
    assert report['strata']['quiet_class3']['count'] == 120
    np.testing.assert_array_equal(arrays['counts'][:, 0], [62, 31, 31])
    assert all(p['unchanged_indices'] == 0 for p in report['permutation'])
    assert np.isfinite(arrays['loss_sums']).all()


def test_projection_preparation_cannot_read_readout_labels_or_jump_grams():
    ids = np.arange(100, 110)
    sequence = np.repeat(ids, 4)
    rows = np.tile(np.arange(4), 10)
    a = np.tile([-1., 1., -1., 1.], 10)
    jumps = np.zeros((40, 22))
    jumps[:, 0] = a
    data = {'sequence': sequence, 'rows': rows, 'jumps': jumps,
            'state': np.zeros((40, 6)), 'chains': sequence.copy()}
    grams = np.zeros((10, 22, 22))
    grams[:, 0, 0] = 1
    labels = np.full((10, 4, 2), np.nan)
    labels[[0, 5], :, 0] = [.5, -.5, .5, -.5]
    labels[[0, 5], :, 1] = [-.25, .25, -.25, .25]
    masks = np.ones((10, 4), bool)
    first, readout = prepare_projection(data, grams, ids, np.array([100, 105]), labels, masks, offset=100)
    assert readout.sum() == 32
    np.testing.assert_array_equal(first['energy_axis'], np.eye(22)[0])
    other = np.array([1, 2, 3, 4, 6, 7, 8, 9])
    labels[other] = 1e6
    grams[other, 1, 1] = 1e15
    second, _ = prepare_projection(data, grams, ids, np.array([100, 105]), labels, masks, offset=100)
    np.testing.assert_array_equal(first['aligned_axes'], second['aligned_axes'])
    np.testing.assert_array_equal(first['energy_axis'], second['energy_axis'])
    assert first['receipt'] == second['receipt']
    data['chains'][sequence == 101] = 100
    with pytest.raises(ValueError, match='share a chain'):
        prepare_projection(data, grams, ids, np.array([100, 105]), labels, masks, offset=100)
