"""Independently reconstruct a saved residual screen without its statistics code."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ARMS = ('base', 'state_correction', 'feature_correction', 'permuted_correction')
COMPARISONS = ('base_minus_feature', 'state_minus_feature', 'placebo_minus_feature')
ENDPOINTS = ('energy_direction', 'energy_size', 'aligned_t0', 'aligned_t1')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_cohort(report, archive, label):
    """Pool sequences independently; use bootstrap multiplicities, not loss deltas."""
    def array(name):
        return np.asarray(archive[f'{label}_{name}'])

    chains, sequence_chains = array('chains'), array('sequence_chains')
    np.testing.assert_array_equal(chains, np.unique(sequence_chains))
    selected = [sequence_chains == chain for chain in chains]
    counts = np.stack([array('sequence_counts')[m].sum(0) for m in selected])
    sums = np.stack([array('sequence_loss_sums')[m].sum(0) for m in selected])
    np.testing.assert_array_equal(counts, array('counts'))
    np.testing.assert_allclose(sums, array('loss_sums'), rtol=0, atol=1e-10)
    bounds = np.zeros((*counts.shape, 4, 2))
    for c, mask in enumerate(selected):
        for q in range(counts.shape[1]):
            occupied = mask & (array('sequence_counts')[:, q] > 0)
            if occupied.any():
                values = array('sequence_target_bounds')[occupied, q]
                bounds[c, q, :, 0] = values[:, :, 0].min(0)
                bounds[c, q, :, 1] = values[:, :, 1].max(0)
    np.testing.assert_array_equal(bounds, array('target_bounds'))
    strata = array('strata').tolist()
    losses, ranges = {}, {}
    for q, name in enumerate(strata):
        total = int(counts[:, q].sum())
        if total:
            losses[name] = sums[:, q].sum(0) / total
            b = bounds[counts[:, q] > 0, q]
            ranges[name] = b[:, :, 1].max(0) - b[:, :, 0].min(0)
            for a, arm in enumerate(ARMS):
                np.testing.assert_allclose(losses[name][a], report['strata'][name]['losses'][arm],
                                           rtol=0, atol=1e-12)
            np.testing.assert_array_equal(ranges[name], report['strata'][name]['target_range'])
        else:
            if report['strata'][name]['target_range'] is not None:
                raise ValueError('empty stratum has a target range')
        if report['strata'][name]['count'] != total:
            raise ValueError('wrong stratum population')
    for name in ('eligible', 'censored'):
        values = np.stack([array(f'sequence_{name}_counts')[m].sum(0) for m in selected])
        np.testing.assert_array_equal(values, array(f'{name}_counts'))
    for q, name in enumerate(array('censoring_strata').tolist()):
        eligible = int(array('eligible_counts')[:, q].sum())
        censored = int(array('censored_counts')[:, q].sum())
        if (report['strata'][name]['eligible'] != eligible
                or report['strata'][name]['right_censored'] != censored
                or eligible - censored != int(counts[:, strata.index(name)].sum())):
            raise ValueError('inconsistent eligible/observed/censored accounting')
    q = strata.index('quiet_class3')
    bootstrap = report['bootstrap']
    n, repeats = len(chains), bootstrap['repeats']
    draw = np.random.default_rng(bootstrap['seed']).integers(0, n, size=(repeats, n), dtype=np.int64)
    if hashlib.sha256(draw.astype('<i8').tobytes()).hexdigest() != bootstrap['draws_sha256']:
        raise ValueError('bootstrap draw hash differs')
    frequencies = np.zeros((repeats, n), np.int64)
    np.add.at(frequencies, (np.arange(repeats)[:, None], draw), 1)
    denominators = frequencies @ counts[:, q]
    valid = bool(counts[:, q].sum() > 0 and np.count_nonzero(counts[:, q]) >= 2
                 and np.all(denominators > 0))
    if valid != bootstrap['valid']:
        raise ValueError('bootstrap population validity differs')
    point = sums[:, q].sum(0) / counts[:, q].sum() if counts[:, q].sum() else None
    passes = np.full(4, valid)
    if valid:
        pooled = (frequencies @ sums[:, q].reshape(n, 16) / denominators[:, None]).reshape(repeats, 4, 4)
        deltas = pooled[:, [0, 1, 3]] - pooled[:, 2:3]
        intervals = np.quantile(deltas, [.00625, .99375], axis=0).transpose(1, 2, 0)
        point_delta = point[[0, 1, 3]] - point[2]
        spread = np.ptp(deltas, axis=0)
        nondegenerate = (ranges['quiet_class3'][None, :] > 0) & (
            spread > 64 * np.finfo(float).eps * (1 + np.abs(point_delta)))
        for i, name in enumerate(COMPARISONS):
            actual = report['primary'][name]
            np.testing.assert_allclose(point_delta[i], actual['gain'], rtol=0, atol=1e-12)
            np.testing.assert_allclose(intervals[i], actual['interval'], rtol=0, atol=5e-11)
            np.testing.assert_array_equal(nondegenerate[i], actual['valid'])
            passes &= nondegenerate[i] & (point_delta[i] > 0) & (intervals[i, :, 0] > 0)
    else:
        if any(any(report['primary'][name]['valid']) for name in COMPARISONS):
            raise ValueError('invalid bootstrap supplied a valid contrast')
    if 'all' in losses:
        passes &= (losses['all'][2] <= losses['all'][0]) & (losses['all'][2] <= losses['all'][1])
    else:
        passes[:] = False
    return {'verified': True, 'chains': n, 'repeats': repeats,
            'endpoint_passes': passes.tolist(), 'draws_sha256': bootstrap['draws_sha256']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args(argv)
    directory = args.directory
    result = json.loads((directory / 'result.json').read_text())
    for key, name in (('fit_sha256', 'fit.pt'), ('losses_sha256', 'losses.npz'),
                      ('partitions_sha256', 'partitions.json')):
        if sha256(directory / name) != result[key]:
            raise ValueError(f'changed saved artifact: {name}')
    repository = Path(__file__).resolve().parents[1]
    for name, expected in result['sources'].items():
        if sha256(repository / name) != expected:
            raise ValueError(f'changed frozen source: {name}')
    with np.load(directory / 'losses.npz', allow_pickle=False) as archive:
        checks = {cohort: verify_cohort(result['reports'][cohort], archive, cohort)
                  for cohort in ('B', 'holdout')}
    passed = np.logical_and(checks['B']['endpoint_passes'], checks['holdout']['endpoint_passes'])
    for k, name in enumerate(ENDPOINTS):
        if bool(passed[k]) != result['decision']['endpoints'][name]['passed']:
            raise ValueError(f'endpoint gate differs: {name}')
    if bool(passed.any()) != result['decision']['passed']:
        raise ValueError('overall gate differs')
    receipt = {'verified': True, 'cohorts': checks, 'decision_passed': bool(passed.any()),
               'result_sha256': sha256(directory / 'result.json'), 'verifier_sha256': sha256(__file__),
               'method': 'independent sequence grouping and chain-frequency pooled-loss bootstrap'}
    with (directory / 'independent_check.json').open('x') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
