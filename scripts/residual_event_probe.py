"""Run the frozen residual-readout and target-aligned event screen once."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from connectome.data import ROOT, WARMUP
from connectome.event_alignment import (
    fit_aligned_projection,
    project_targets,
    projection_pool,
)
from connectome.event_residual_data import (
    censoring_counts,
    collect_samples,
    group_bounds,
)
from connectome.event_residual_heads import SEED
from connectome.event_residual_learning import fit_bundle, predict_bundle
from connectome.event_residual_statistics import (
    decision,
    loss_sums,
    summarize,
    target_bounds,
)
from connectome.next_event_data import (
    digest,
    evaluation_masks,
    fit_axis,
    frozen_states,
    next_events,
    partitions,
)
from connectome.next_event_learning import permute_features
from connectome.train import VALID_B
from scripts.gbdt_features import causal_features, feature_names
from scripts.next_event_probe import CHAIN_PATH, COHORT_PATH, RUN, save_json
from scripts.next_event_probe import SOURCE_PATHS as PRIOR_SOURCES
from scripts.student_anatomy import load

PROTOCOL = Path('RESEARCH_20261031_RESIDUAL_EVENT.md')
SOURCE_PATHS = (*PRIOR_SOURCES, PROTOCOL, Path(__file__),
                *(Path(f'connectome/{name}.py') for name in ('event_alignment', 'event_residual_data', 'event_residual_heads',
                                                           'event_residual_learning', 'event_residual_statistics')))
POPULATION = ('post_warmup', 'observed', 'right_censored', 'quiet_class3',
              'quiet_class3_observed', 'quiet_class3_censored', 'exact_zero_energy_jump')


def source_receipt():
    return {str(path): digest(path) for path in SOURCE_PATHS}


def prepare_projection(data, grams, fit_ids, projection_ids, y_array, masks, *, offset):
    """Read competition labels only on the independently assigned projection pool."""
    fit_ids, projection_ids = np.asarray(fit_ids), np.asarray(projection_ids)
    if (fit_ids.ndim != 1 or projection_ids.ndim != 1 or not len(projection_ids)
            or not np.isin(projection_ids, fit_ids).all()):
        raise ValueError('invalid independent projection IDs')
    positions = np.flatnonzero(np.isin(fit_ids, projection_ids))
    anchor = np.isin(data['sequence'], projection_ids)
    if not anchor.any() or anchor.all():
        raise ValueError('need disjoint nonempty projection and readout pools')
    if np.intersect1d(data['chains'][anchor], data['chains'][~anchor]).size:
        raise ValueError('projection and readout pools share a chain')
    axis, energy_receipt = fit_axis(grams, positions)
    sid, rows = data['sequence'][anchor] - offset, data['rows'][anchor]
    labels, scored = np.asarray(y_array[sid, rows]), np.asarray(masks[sid, rows], bool)
    aligned = fit_aligned_projection(data['jumps'][anchor], labels, data['state'][anchor, -2:], scored)
    energy_receipt['fit_global_sequence_ids'] = fit_ids[np.asarray(energy_receipt['fit_sequence_positions'])].tolist()
    receipt = {"energy": energy_receipt, "aligned": aligned['receipts'],
               "projection_sequences": projection_ids.tolist(),
               "projection_chains": np.unique(data['chains'][anchor]).tolist(),
               "projection_rows": int(anchor.sum()), "readout_rows": int((~anchor).sum()),
               "labels_sha256": hashlib.sha256(labels.tobytes()).hexdigest(),
               "scored_sha256": hashlib.sha256(scored.tobytes()).hexdigest()}
    return {"energy_axis": axis, "aligned_axes": aligned['axes'], "receipt": receipt}, ~anchor


def evaluate_cohort(model, bundle, projection, split_name, ids, chains, offset, device,
                    *, data_root=ROOT, tick_root=Path('runs/probes'), repeats=10000):
    """Predict every row before making targets or applying retrospective strata."""
    ids = np.asarray(ids)
    if ids.ndim != 1 or not len(ids) or ids.dtype.kind not in 'iu' or len(np.unique(ids)) != len(ids):
        raise ValueError('need unique nonempty evaluation sequence IDs')
    x_array = np.load(data_root / split_name / 'X.npy', mmap_mode='r')
    mask_array = np.load(data_root / split_name / 'M.npy', mmap_mode='r')
    ticks = np.load(tick_root / f'{split_name}_tick.npy', allow_pickle=False)
    qs = np.array([.125433, .241330, .468536, .656868])
    counts, sums, population, permutation = [], [], [], []
    bounds, eligible, censored = [], [], []
    for i, sid in enumerate(ids):
        x = np.asarray(x_array[sid])
        state, features = frozen_states(model, x, device), causal_features(x)[0]
        sequence = np.full(len(x), sid + offset, np.int64)
        predicted = predict_bundle(bundle, state, features, sequence, device=device)
        _, shuffled = permute_features(features, sequence, seed=SEED + 1)
        permutation.append(shuffled)
        events = next_events(x)
        cls = int(np.abs(qs - ticks[sid]).argmin())
        masks = evaluation_masks(events, cls, mask_array[sid])
        strata = tuple(masks)
        targets = project_targets(events.jumps, projection['energy_axis'], projection['aligned_axes'])
        count, total = loss_sums(targets, predicted, masks, bundle['target_scale'])
        counts.append(count)
        sums.append(total)
        bounds.append(target_bounds(targets, masks))
        censoring_strata, eligible_count, censored_count = censoring_counts(events, cls, mask_array[sid])
        eligible.append(eligible_count)
        censored.append(censored_count)
        post = np.arange(len(x)) >= WARMUP
        primary = post & events.quiet & (cls == 3)
        population.append([int(post.sum()), int((post & events.observed).sum()),
                           int((post & ~events.observed).sum()), int(primary.sum()),
                           int((primary & events.observed).sum()),
                           int((primary & ~events.observed).sum()),
                           int((post & events.observed & (targets[:, 1] == 0)).sum())])
        if (i + 1) % 40 == 0 or i + 1 == len(ids):
            print(f'{split_name} residual evaluation {i + 1}/{len(ids)}', flush=True)
    unique, group = np.unique(chains[offset + ids], return_inverse=True)
    chain_counts = np.zeros((len(unique), len(strata)), np.int64)
    chain_sums = np.zeros((len(unique), len(strata), 4, 4), np.float64)
    np.add.at(chain_counts, group, counts)
    np.add.at(chain_sums, group, sums)
    chain_bounds = group_bounds(bounds, np.asarray(counts), group, len(unique))
    chain_eligible = np.zeros((len(unique), len(censoring_strata)), np.int64)
    chain_censored = np.zeros_like(chain_eligible)
    np.add.at(chain_eligible, group, eligible)
    np.add.at(chain_censored, group, censored)
    report = summarize(chain_counts, chain_sums, strata, bounds=chain_bounds, repeats=repeats)
    for q, name in enumerate(censoring_strata):
        report['strata'][name].update(eligible=int(chain_eligible[:, q].sum()),
                                      right_censored=int(chain_censored[:, q].sum()))
    report.update(sequences=len(ids), chains=len(unique), split=split_name,
                  population=dict(zip(POPULATION, np.sum(population, axis=0).tolist())),
                  permutation=permutation)
    arrays = {"ids": ids, "chains": unique, "counts": chain_counts, "loss_sums": chain_sums,
              "sequence_chains": chains[offset + ids], "sequence_counts": np.asarray(counts),
              "sequence_loss_sums": np.asarray(sums), "population_counts": np.asarray(population),
              "strata": np.asarray(strata), "target_bounds": chain_bounds,
              "sequence_target_bounds": np.asarray(bounds), "censoring_strata": np.asarray(censoring_strata),
              "eligible_counts": chain_eligible, "censored_counts": chain_censored,
              "sequence_eligible_counts": np.asarray(eligible), "sequence_censored_counts": np.asarray(censored)}
    return report, arrays


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/residual_event_20261031'))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    started, sources = time.monotonic(), source_receipt()
    torch.set_num_threads(2)
    from threadpoolctl import threadpool_info
    thread_limits = threadpool_info()
    if any(pool['num_threads'] > 2 for pool in thread_limits):
        raise RuntimeError('launch with OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2')
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.15)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    chains = np.load(CHAIN_PATH, allow_pickle=False)
    arrays = {name: np.load(ROOT / name / 'X.npy', mmap_mode='r') for name in ('train', 'valid')}
    n_train, n_valid = len(arrays['train']), len(arrays['valid'])
    reserved = json.loads(COHORT_PATH.read_text())['reserved_ids']
    partition = partitions(chains, n_train, n_valid, VALID_B, reserved)
    ids = np.asarray(partition['fit_A'], np.int64)
    anchor_sequences = projection_pool(chains[n_train + ids])
    projection_ids = ids[anchor_sequences] + n_train
    partition.update(projection_A=ids[anchor_sequences].tolist(), readout_A=ids[~anchor_sequences].tolist(),
                     source_sha256=sources,
                     git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                     seq_ix_sha256={name: digest(ROOT / name / 'seq_ix.npy') for name in arrays},
                     input_headers={name: {"shape": list(value.shape), "dtype": str(value.dtype),
                                           "bytes": value.nbytes} for name, value in arrays.items()})
    save_json(args.out / 'partitions.json', partition)
    print(json.dumps({"phase": "partition", "counts": {key: len(partition[key]) for key in
                                                       ('projection_A', 'readout_A', 'B', 'holdout')}}), flush=True)
    model = load(RUN, torch.device(args.device))
    data, grams, collection = collect_samples(model, arrays['valid'], ids, chains[n_train:],
                                              args.device, sequence_offset=n_train)
    projection, readout = prepare_projection(data, grams, ids + n_train, projection_ids,
                                             np.load(ROOT / 'valid/Y.npy', mmap_mode='r'),
                                             np.load(ROOT / 'valid/M.npy', mmap_mode='r'), offset=n_train)
    target = project_targets(data['jumps'], projection['energy_axis'], projection['aligned_axes'])
    bundle = fit_bundle(data['state'][readout], data['features'][readout], target[readout],
                        data['chains'][readout], data['sequence'][readout], device=args.device,
                        permuted_fit=data['permuted_fit'][readout], permuted_eval=data['permuted_eval'][readout])
    with (args.out / 'fit.pt').open('xb') as stream:
        torch.save({"bundle": bundle, "projection": projection, "sources": sources}, stream)
    save_json(args.out / 'fit.json', {"selection": bundle['selection'], "collection": collection,
                                     "projection": {**projection['receipt'],
                                                    "energy_axis": projection['energy_axis'].tolist(),
                                                    "aligned_axes": projection['aligned_axes'].tolist()},
                                     "inner_receipts": bundle['inner_receipts'],
                                     "final_receipt": bundle['stage']['receipt'],
                                     "target_mean": bundle['target_mean'], "target_scale": bundle['target_scale'],
                                     "features": feature_names(), "state_width": data['state'].shape[1],
                                     "fit_sha256": digest(args.out / 'fit.pt'),
                                     "folds_sha256": hashlib.sha256(bundle['folds'].astype('<i8').tobytes()).hexdigest()})
    del data, grams, target
    reports, archives = {}, {}
    for label, split, offset in (('B', 'valid', n_train), ('holdout', 'train', 0)):
        report, values = evaluate_cohort(model, bundle, projection, split,
                                         np.asarray(partition[label], np.int64), chains, offset, args.device)
        reports[label] = report
        archives.update({f'{label}_{key}': value for key, value in values.items()})
        save_json(args.out / f'{label}.json', report)
        print(json.dumps({"phase": label, "primary": report['primary'],
                          "population": report['population']}), flush=True)
    if source_receipt() != sources:
        raise RuntimeError('frozen sources changed during the experiment')
    with (args.out / 'losses.npz').open('xb') as stream:
        np.savez_compressed(stream, **archives)
    result = {"decision": decision(reports), "reports": reports, "sources": sources,
              "fit_sha256": digest(args.out / 'fit.pt'), "losses_sha256": digest(args.out / 'losses.npz'),
              "partitions_sha256": digest(args.out / 'partitions.json'),
              "elapsed_seconds": time.monotonic() - started,
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "torch": torch.__version__, "device": args.device,
                              "thread_pools": thread_limits, "torch_threads": torch.get_num_threads()},
              "limitations": ["Research-exposed cohorts and known chains only.",
                              "Sampled fitting rows and independently fitted projections.",
                              "Nuisance cross-fit to final-refit offset distribution can shift.",
                              "Learner-relative utility, not conditional independence or an energy-conditioned effect.",
                              "No competition-target, transfer, full nested training or upload claim."]}
    save_json(args.out / 'result.json', result)
    print(json.dumps({"decision": result['decision'], "elapsed_seconds": result['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
