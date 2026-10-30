import copy

import numpy as np
import pytest

from connectome.event_residual_statistics import summarize
from scripts.verify_residual_event import verify_cohort


def fixture():
    seq_chains = np.array([5, 5, 6, 7])
    chains, group = np.unique(seq_chains, return_inverse=True)
    counts = np.array([[2, 2], [3, 3], [4, 4], [5, 5]])
    sums = np.zeros((4, 2, 4, 4))
    for i in range(4):
        sums[i] = counts[i, :, None, None] * (2 + i / 10)
        sums[i, :, 2] = counts[i, :, None]
    bounds = np.zeros((4, 2, 4, 2))
    bounds[..., 1] = 1
    chain_counts, chain_sums = np.zeros((3, 2), int), np.zeros((3, 2, 4, 4))
    np.add.at(chain_counts, group, counts)
    np.add.at(chain_sums, group, sums)
    chain_bounds = bounds[:3].copy()
    report = summarize(chain_counts, chain_sums, ('all', 'quiet_class3'),
                       bounds=chain_bounds, seed=10, repeats=97)
    archive = {'B_chains': chains, 'B_sequence_chains': seq_chains,
               'B_counts': chain_counts, 'B_loss_sums': chain_sums, 'B_target_bounds': chain_bounds,
               'B_sequence_counts': counts, 'B_sequence_loss_sums': sums,
               'B_sequence_target_bounds': bounds, 'B_strata': np.array(['all', 'quiet_class3']),
               'B_censoring_strata': np.array(['all', 'quiet_class3']),
               'B_eligible_counts': chain_counts, 'B_censored_counts': np.zeros_like(chain_counts),
               'B_sequence_eligible_counts': counts, 'B_sequence_censored_counts': np.zeros_like(counts)}
    for q, name in enumerate(('all', 'quiet_class3')):
        report['strata'][name].update(eligible=int(chain_counts[:, q].sum()), right_censored=0)
    return report, archive


def test_independent_frequency_bootstrap_reconstructs_saved_report():
    report, archive = fixture()
    result = verify_cohort(report, archive, 'B')
    assert result['verified']
    assert result['endpoint_passes'] == [True] * 4


@pytest.mark.parametrize('bad', ['chain_counts', 'sequence_loss', 'bounds', 'interval', 'censoring'])
def test_independent_verifier_rejects_corrupt_archive_or_report(bad):
    report, archive = fixture()
    report = copy.deepcopy(report)
    if bad == 'chain_counts':
        archive['B_counts'] = archive['B_counts'].copy()
        archive['B_counts'][0, 0] += 1
    elif bad == 'sequence_loss':
        archive['B_sequence_loss_sums'][0, 0, 0, 0] += 1
    elif bad == 'bounds':
        archive['B_target_bounds'][0, 0, 0, 1] = 20
    elif bad == 'interval':
        report['primary']['base_minus_feature']['interval'][0][0] += .1
    else:
        archive['B_sequence_censored_counts'][0, 0] = 1
    with pytest.raises((ValueError, AssertionError)):
        verify_cohort(report, archive, 'B')
