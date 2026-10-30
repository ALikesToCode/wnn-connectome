"""Test the passed signed-event innovation against the actual target metric."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_info

from connectome.data import ROOT, WARMUP
from connectome.event_residual_data import collect_samples
from connectome.event_residual_heads import SEED
from connectome.event_target_learning import (
    ARMS,
    event_features,
    fit_calibration,
    oof_event_features,
    predict_calibration,
)
from connectome.event_target_statistics import MODES, decision, moments, summarize
from connectome.next_event_data import digest, frozen_states
from connectome.next_event_learning import permute_features
from scripts.gbdt_features import causal_features
from scripts.next_event_probe import CHAIN_PATH, RUN, save_json
from scripts.residual_event_probe import SOURCE_PATHS as PARENT_SOURCES
from scripts.student_anatomy import load

PARENT = Path('runs/residual_event_20261031')
RESULT_SHA = 'b1ef55603f0d1827e3df307e318f44869b8cf831f80b7cbf90cace6db558b71a'
FIT_SHA = '6b55dd62cb89cffb2fe49c196e6e9be6deef78688a9d1a36e91dc53562d4ee62'
PROTOCOL = Path('RESEARCH_20261031_EVENT_TARGET.md')
SOURCE_PATHS = (*PARENT_SOURCES, PROTOCOL, Path(__file__),
                Path('connectome/event_target_learning.py'), Path('connectome/event_target_statistics.py'),
                Path('connectome/input_prediction_metrics.py'), ROOT / 'train/P3.npy',
                *(PARENT / name for name in ('result.json', 'fit.pt', 'partitions.json', 'independent_check.json')))


def source_receipt():
    return {str(path): digest(path) for path in SOURCE_PATHS}


def load_prerequisite():
    if digest(PARENT / 'result.json') != RESULT_SHA or digest(PARENT / 'fit.pt') != FIT_SHA:
        raise ValueError('changed or unqualified signed-event prerequisite')
    result = json.loads((PARENT / 'result.json').read_text())
    certificate = json.loads((PARENT / 'independent_check.json').read_text())
    if (result['decision']['endpoints']['energy_size']['passed'] is not True
            or certificate['verified'] is not True or certificate['result_sha256'] != RESULT_SHA
            or digest(PARENT / 'partitions.json') != result['partitions_sha256']):
        raise ValueError('unverified prerequisite or changed partitions')
    for path, expected in result['sources'].items():
        if digest(path) != expected:
            raise ValueError(f'changed prerequisite source: {path}')
    saved = torch.load(PARENT / 'fit.pt', map_location='cpu', weights_only=False)
    if saved['bundle']['selection']['feature_correction']['alpha'][1] != .25:
        raise ValueError('signed-event shrinkage differs from the frozen recipe')
    stage = {'base': saved['bundle']['stage']['base'][1],
             'correction': saved['bundle']['stage']['corrections']['feature_correction'][1]}
    return stage, saved['projection']['energy_axis'], json.loads((PARENT / 'partitions.json').read_text())


def evaluate_cohort(model, stage, calibration, split, ids, chains, offset, device,
                    *, data_root=ROOT, tick_root=Path('runs/probes'), repeats=10000):
    x_array = np.load(data_root / split / 'X.npy', mmap_mode='r')
    y_array = np.load(data_root / split / 'Y.npy', mmap_mode='r')
    weights = np.load(data_root / split / ('M.npy' if split == 'valid' else 'P3.npy'), mmap_mode='r')
    ticks = np.load(tick_root / f'{split}_tick.npy', allow_pickle=False)
    qs = np.array([.125433, .241330, .468536, .656868])
    values, counts, permutations = [], [], []
    for i, sid in enumerate(ids):
        x = np.asarray(x_array[sid])
        state, features = frozen_states(model, x, device), causal_features(x)[0]
        sequence = np.full(len(x), sid + offset, np.int64)
        permuted, receipt = permute_features(features, sequence, seed=SEED + 1)
        event = event_features(stage, state, features, permuted, device=device)
        predictions = predict_calibration(calibration, state, event)
        permutations.append(receipt)
        y, primary = np.asarray(y_array[sid]), np.asarray(weights[sid], np.float64)
        if not np.isfinite(primary).all() or (primary < 0).any() or (primary > 1).any():
            raise ValueError('invalid true-mask/P3 evaluation weight')
        post = np.arange(len(x)) >= WARMUP
        quiet = np.r_[True, ~np.any(np.diff(x[:, :22], axis=0) != 0, axis=1)]
        cls = int(np.abs(qs - ticks[sid]).argmin())
        row_weights = (post * primary, post.astype(float), post * primary * quiet * (cls == 3))
        values.append(np.stack([[moments(y, predictions[arm], weight) for arm in ARMS]
                                for weight in row_weights]))
        counts.append([int(np.count_nonzero(weight)) for weight in row_weights])
        if (i + 1) % 40 == 0 or i + 1 == len(ids):
            print(f'{split} target evaluation {i + 1}/{len(ids)}', flush=True)
    unique, group = np.unique(chains[offset + ids], return_inverse=True)
    chain_moments = np.zeros((len(unique), 3, 4, 6, 2))
    chain_counts = np.zeros((len(unique), 3), np.int64)
    np.add.at(chain_moments, group, values)
    np.add.at(chain_counts, group, counts)
    report = summarize(chain_moments, repeats=repeats)
    report.update(sequences=len(ids), chains=len(unique),
                  rows=dict(zip(MODES, chain_counts.sum(0).tolist())), permutation=permutations,
                  weighting='true scored mask' if split == 'valid' else 'P3 proxy')
    archive = {'ids': ids, 'chains': unique, 'sequence_chains': chains[offset + ids],
               'moments': chain_moments, 'counts': chain_counts, 'sequence_moments': np.asarray(values),
               'sequence_counts': np.asarray(counts), 'modes': np.asarray(MODES), 'arms': np.asarray(ARMS)}
    return report, archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/event_target_20261031'))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(2)
    pools = threadpool_info()
    if any(pool['num_threads'] > 2 for pool in pools):
        raise RuntimeError('launch with two-thread BLAS/OpenMP limits')
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.15)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    stage, axis, partition = load_prerequisite()
    sources = source_receipt()
    chains = np.load(CHAIN_PATH, allow_pickle=False)
    n_train = len(np.load(ROOT / 'train/X.npy', mmap_mode='r'))
    ids = np.asarray(partition['readout_A'], np.int64)
    if np.intersect1d(chains[n_train + ids], chains[n_train + np.asarray(partition['projection_A'])]).size:
        raise ValueError('projection and target-fitting chains overlap')
    partition.update(target_screen_sources=sources,
                     target_screen_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
    save_json(args.out / 'partitions.json', partition)
    model = load(RUN, torch.device(args.device))
    data, _, collection = collect_samples(model, np.load(ROOT / 'valid/X.npy', mmap_mode='r'), ids,
                                          chains[n_train:], args.device, sequence_offset=n_train)
    del data['permuted_fit']
    oof, lineage = oof_event_features(data['state'], data['features'], data['jumps'] @ axis,
                                     data['chains'], data['permuted_eval'], device=args.device)
    y_array = np.load(ROOT / 'valid/Y.npy', mmap_mode='r')
    m_array = np.load(ROOT / 'valid/M.npy', mmap_mode='r')
    sid, row = data['sequence'] - n_train, data['rows']
    calibration = fit_calibration(data['state'], oof, np.asarray(y_array[sid, row]),
                                   np.asarray(m_array[sid, row], bool))
    with (args.out / 'oof.npz').open('xb') as stream:
        np.savez_compressed(stream, features=oof, sequence=data['sequence'], chains=data['chains'], rows=row)
    with (args.out / 'fit.pt').open('xb') as stream:
        torch.save({'stage': stage, 'calibration': calibration, 'sources': sources}, stream)
    save_json(args.out / 'fit.json', {'lineage': lineage, 'collection': collection,
                                     'calibration': {arm: [{key: value.tolist() if isinstance(value, np.ndarray) else value
                                                            for key, value in fit.items()} for fit in fits]
                                                     for arm, fits in calibration.items()},
                                     'fit_sha256': digest(args.out / 'fit.pt'),
                                     'oof_sha256': digest(args.out / 'oof.npz'),
                                     'prerequisite_result_sha256': RESULT_SHA, 'prerequisite_fit_sha256': FIT_SHA})
    del data, oof
    reports, archive = {}, {}
    for label, split, offset in (('B', 'valid', n_train), ('holdout', 'train', 0)):
        report, arrays = evaluate_cohort(model, stage, calibration, split,
                                         np.asarray(partition[label], np.int64), chains, offset, args.device)
        reports[label] = report
        archive.update({f'{label}_{key}': value for key, value in arrays.items()})
        save_json(args.out / f'{label}.json', report)
        print(json.dumps({'phase': label, 'scores': report['scores'], 'comparisons': report['comparisons']}), flush=True)
    if source_receipt() != sources:
        raise RuntimeError('frozen target-screen sources changed')
    with (args.out / 'moments.npz').open('xb') as stream:
        np.savez_compressed(stream, **archive)
    result = {'decision': decision(reports), 'reports': reports, 'sources': sources,
              'fit_sha256': digest(args.out / 'fit.pt'), 'oof_sha256': digest(args.out / 'oof.npz'),
              'moments_sha256': digest(args.out / 'moments.npz'),
              'partitions_sha256': digest(args.out / 'partitions.json'),
              'elapsed_seconds': time.monotonic() - started, 'thread_pools': pools,
              'limitations': ['Reused research cohorts, known chains only; no independent transfer estimate.',
                              'Holdout primary scoring uses a P3 proxy, not an organizer scored mask.',
                              'Fixed linear downstream recipe; cross-fit-to-refit feature shift.',
                              'Not a full-pipeline retraining or production-artifact comparison.']}
    save_json(args.out / 'result.json', result)
    print(json.dumps({'decision': result['decision'], 'elapsed_seconds': result['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
