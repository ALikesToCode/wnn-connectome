"""Reconstruct downstream WP and bootstrap decisions without the production scorer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.verify_residual_event import sha256

ARMS = ('backbone', 'state', 'feature', 'placebo')
MODES = ('primary', 'all', 'quiet_class3')


def correlation(values):
    w, sy, sp, syy, spp, syp = np.moveaxis(values, -2, 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        yvar, pvar = w * syy - sy * sy, w * spp - sp * sp
        answer = (w * syp - sy * sp) / np.sqrt(yvar * pvar)
        valid = (w >= 1e-8) & (yvar / (w*w) > 1e-16) & (pvar / (w*w) > 1e-16) & np.isfinite(answer)
    return np.where(valid, np.clip(answer, -1, 1), np.nan)


def verify_cohort(report, archive, label):
    def array(name):
        return np.asarray(archive[f'{label}_{name}'])

    np.testing.assert_array_equal(array('arms'), ARMS)
    np.testing.assert_array_equal(array('modes'), MODES)
    chains, sequence_chains = array('chains'), array('sequence_chains')
    np.testing.assert_array_equal(chains, np.unique(sequence_chains))
    grouped = np.stack([array('sequence_moments')[sequence_chains == chain].sum(0) for chain in chains])
    counts = np.stack([array('sequence_counts')[sequence_chains == chain].sum(0) for chain in chains])
    np.testing.assert_allclose(grouped, array('moments'), rtol=0, atol=1e-9)
    np.testing.assert_array_equal(counts, array('counts'))
    point = correlation(grouped.sum(0))
    for q, mode in enumerate(MODES):
        if int(counts[:, q].sum()) != report['rows'][mode]:
            raise ValueError('reported required-row count differs')
        for a, arm in enumerate(ARMS):
            recorded = report['scores'][mode][arm]
            np.testing.assert_allclose(point[q, a], np.asarray(recorded['targets'], float),
                                       rtol=0, atol=1e-12, equal_nan=True)
            np.testing.assert_allclose(point[q, a].mean(), np.asarray(recorded['mean'], float),
                                       rtol=0, atol=1e-12, equal_nan=True)
    n, repeats, seed = len(chains), report['bootstrap']['repeats'], report['bootstrap']['seed']
    rng, digest = np.random.default_rng(seed), hashlib.sha256()
    sampled = np.empty((repeats, 4, 2))
    for lo in range(0, repeats, 128):
        hi = min(lo + 128, repeats)
        draw = rng.integers(0, n, (hi - lo, n), dtype=np.int64)
        digest.update(draw.astype('<i8').tobytes())
        sampled[lo:hi] = correlation(grouped[draw, 0].sum(1))
    if digest.hexdigest() != report['bootstrap']['draws_sha256']:
        raise ValueError('paired bootstrap draw digest differs')
    contributing = np.count_nonzero(grouped[:, 0, 0, 0] > 0, axis=0)
    valid = bool(np.all(contributing >= 2) and np.isfinite(point).all() and np.isfinite(sampled).all())
    if valid != report['bootstrap']['valid']:
        raise ValueError('bootstrap/metric degeneracy differs')
    checks = {f'{label}_bootstrap_valid': valid}
    for a, arm in ((0, 'backbone'), (1, 'state'), (3, 'placebo')):
        gain = float((point[0, 2] - point[0, a]).mean())
        deltas = (sampled[:, 2] - sampled[:, a]).mean(1)
        ci = np.quantile(deltas, [.025, .975]) if valid else np.array([np.nan, np.nan])
        usable = bool(valid and np.ptp(deltas) > 64 * np.finfo(float).eps * (1 + abs(gain)))
        recorded = report['comparisons'][arm]
        np.testing.assert_allclose(gain, np.asarray(recorded['gain'], float), rtol=0, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(ci, np.asarray(recorded['interval'], float), rtol=0, atol=5e-11, equal_nan=True)
        np.testing.assert_allclose(point[0, 2] - point[0, a], np.asarray(recorded['targets'], float),
                                   rtol=0, atol=1e-12, equal_nan=True)
        if usable != recorded['valid']:
            raise ValueError('paired-contrast degeneracy differs')
        checks[f'{label}_{arm}_nondegenerate'] = usable
        checks[f'{label}_{arm}_positive'] = bool(np.isfinite(gain) and gain > 0)
        checks[f'{label}_{arm}_lower_positive'] = bool(np.isfinite(ci[0]) and ci[0] > 0)
        if label == 'B' and arm == 'state':
            checks['B_practical_gain'] = bool(np.isfinite(gain) and gain >= .0005)
    for a, arm in ((0, 'backbone'), (1, 'state')):
        for q, mode in enumerate(MODES):
            difference = point[q, 2] - point[q, a]
            checks[f'{label}_{arm}_{mode}_guard'] = bool(np.isfinite(difference).all() and (
                np.all(difference >= 0) if mode == 'primary' else difference.mean() >= 0))
    return {'verified': True, 'checks': checks, 'draws_sha256': digest.hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args(argv)
    directory = args.directory
    result = json.loads((directory / 'result.json').read_text())
    for key, name in (('fit_sha256', 'fit.pt'), ('oof_sha256', 'oof.npz'),
                      ('moments_sha256', 'moments.npz'), ('partitions_sha256', 'partitions.json')):
        if sha256(directory / name) != result[key]:
            raise ValueError(f'changed target-screen artifact: {name}')
    repository = Path(__file__).resolve().parents[1]
    for path, expected in result['sources'].items():
        if sha256(repository / path) != expected:
            raise ValueError(f'changed frozen source: {path}')
    with np.load(directory / 'moments.npz', allow_pickle=False) as archive:
        checks = {cohort: verify_cohort(result['reports'][cohort], archive, cohort) for cohort in ('B', 'holdout')}
    combined = {key: value for check in checks.values() for key, value in check['checks'].items()}
    if combined != result['decision']['checks'] or all(combined.values()) != result['decision']['passed']:
        raise ValueError('independent target advancement decision differs')
    receipt = {'verified': True, 'decision_passed': all(combined.values()), 'cohorts': checks,
               'result_sha256': sha256(directory / 'result.json'), 'verifier_sha256': sha256(__file__),
               'method': 'independent sequence grouping, raw covariance formula and direct paired chain draws'}
    with (directory / 'independent_check.json').open('x') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
