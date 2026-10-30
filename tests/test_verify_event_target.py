import copy

import numpy as np
import pytest

from connectome.event_target_statistics import moments, summarize
from scripts.verify_event_target import verify_cohort


def fixture():
    rng = np.random.default_rng(201)
    sequence_chains = np.array([1, 1, 2, 3])
    values, counts = [], []
    for i in range(4):
        n = 40 + i * 10
        y = rng.normal(size=(n, 2))
        control = y + rng.normal(size=y.shape) * (1 + i / 2)
        candidate = y + rng.normal(size=y.shape) * .05
        per_arm = np.stack([moments(y, p, np.ones(n)) for p in (control, control, candidate, control)])
        values.append(np.stack([per_arm] * 3))
        counts.append([n] * 3)
    chains, group = np.unique(sequence_chains, return_inverse=True)
    chain_values, chain_counts = np.zeros((3, 3, 4, 6, 2)), np.zeros((3, 3), int)
    np.add.at(chain_values, group, values)
    np.add.at(chain_counts, group, counts)
    report = summarize(chain_values, repeats=53)
    report['rows'] = dict(zip(('primary', 'all', 'quiet_class3'), chain_counts.sum(0).tolist()))
    archive = {'B_sequence_chains': sequence_chains, 'B_chains': chains,
               'B_sequence_moments': np.asarray(values), 'B_moments': chain_values,
               'B_sequence_counts': np.asarray(counts), 'B_counts': chain_counts,
               'B_modes': np.array(['primary', 'all', 'quiet_class3']),
               'B_arms': np.array(['backbone', 'state', 'feature', 'placebo'])}
    return report, archive


def test_independent_target_verifier_reproduces_moments_intervals_and_checks():
    report, archive = fixture()
    result = verify_cohort(report, archive, 'B')
    assert result['verified']
    assert all(result['checks'].values())


@pytest.mark.parametrize('bad', ['moments', 'score', 'interval', 'draws', 'rows'])
def test_target_verifier_rejects_corruption(bad):
    report, archive = fixture()
    report = copy.deepcopy(report)
    if bad == 'moments':
        archive['B_sequence_moments'][0, 0, 0, 1, 0] += 1
    elif bad == 'score':
        report['scores']['primary']['feature']['targets'][0] -= .1
    elif bad == 'interval':
        report['comparisons']['state']['interval'][0] -= .1
    elif bad == 'draws':
        report['bootstrap']['draws_sha256'] = 'changed'
    else:
        report['rows']['all'] += 1
    with pytest.raises((ValueError, AssertionError)):
        verify_cohort(report, archive, 'B')
