import numpy as np
import pytest
import torch

from connectome.event_residual_heads import fit_base, fit_correction
from connectome.event_target_learning import fit_calibration
from connectome.model import ModelConfig, SeqModel
from scripts.event_target_probe import evaluate_cohort, main


def test_target_runner_refuses_an_existing_output_before_reading_sources(tmp_path):
    with pytest.raises(FileExistsError):
        main(['--out', str(tmp_path), '--device', 'cpu'])


@pytest.mark.parametrize('split,offset', [('valid', 4), ('train', 0)])
def test_target_evaluation_includes_censored_rows_and_uses_correct_mask(tmp_path, split, offset):
    torch.set_num_threads(1)
    rng = np.random.default_rng(65)
    root, ticks = tmp_path / 'data', tmp_path / 'ticks'
    (root / split).mkdir(parents=True)
    ticks.mkdir()
    x = np.zeros((4, 160, 112), np.float32)
    for sid in range(4):
        x[sid, 105:, 0] = sid + 1
        x[sid, 130:, 0] = sid + 2
    y = rng.normal(size=(4, 160, 2)).astype(np.float32)
    mask = np.zeros((4, 160), bool)
    if split == 'valid':
        mask[:, 110:120] = True
        mask[:, 150:155] = True
    for name, array in [('X', x), ('Y', y), ('M', mask), ('P3', np.full((4, 160), .5, np.float32))]:
        np.save(root / split / f'{name}.npy', array)
    np.save(ticks / f'{split}_tick.npy', np.full(4, .656868))
    model = SeqModel(ModelConfig(hidden=4, d_in=4, layers=2)).eval()
    state = rng.normal(size=(72, 10))
    features = rng.normal(size=(72, 365))
    target = features[:, 0]
    base = fit_base(state, target, epochs=1)
    correction = fit_correction(np.column_stack((state, features)), target, np.zeros(72), base, epochs=1)
    stage = {'base': base, 'correction': correction}
    calibration = fit_calibration(state, rng.normal(size=(72, 3)), rng.normal(size=(72, 2)), np.ones(72, bool))
    chains = np.array([8, 8, 9, 10, 20, 20, 21, 22])
    report, archive = evaluate_cohort(model, stage, calibration, split, np.arange(4), chains, offset,
                                      'cpu', data_root=root, tick_root=ticks, repeats=30)
    assert report['rows']['all'] == 244
    assert report['rows']['primary'] == (60 if split == 'valid' else 244)
    assert report['weighting'] == ('true scored mask' if split == 'valid' else 'P3 proxy')
    if split == 'train':
        np.testing.assert_allclose(archive['moments'][:, 0], .5 * archive['moments'][:, 1], atol=1e-12)
    assert len(archive['chains']) == 3
