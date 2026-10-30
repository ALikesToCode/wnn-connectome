"""Full-sequence placebo extraction and explicit censoring for residual probes."""
from __future__ import annotations

import numpy as np

from connectome.data import WARMUP
from connectome.event_residual_heads import SEED
from connectome.next_event_data import SEED as SAMPLE_SEED
from connectome.next_event_data import frozen_states, jump_gram, next_events
from connectome.next_event_learning import permute_features
from scripts.gbdt_features import causal_features, sample_rows


def collect_samples(model, x_array, ids, chains, device, *, rows=256, sequence_offset=0):
    names = ('state', 'features', 'jumps', 'sequence', 'chains', 'rows', 'permuted_fit', 'permuted_eval')
    packets = {name: [] for name in names}
    grams, event_counts, permutation = [], [], []
    observed = censored = total = 0
    for i, sid in enumerate(ids):
        x = np.asarray(x_array[sid])
        pos = sample_rows(len(x), rows, SAMPLE_SEED, int(sid))
        events = next_events(x)
        total += len(pos)
        available = events.observed[pos]
        observed += int(available.sum())
        censored += int((~available).sum())
        pos = pos[available]
        state, features = frozen_states(model, x, device), causal_features(x)[0]
        sequence = np.full(len(x), sid + sequence_offset, np.int64)
        local = {}
        for name, seed in (('permuted_fit', SEED), ('permuted_eval', SEED + 1)):
            shuffled, info = permute_features(features, sequence, seed=seed)
            packets[name].append(shuffled[pos])
            local[name] = info
        permutation.append(local)
        gram, n_events = jump_gram(x)
        grams.append(gram)
        event_counts.append(n_events)
        for key, value in (('state', state[pos]), ('features', features[pos]),
                           ('jumps', events.jumps[pos]), ('rows', pos),
                           ('sequence', sequence[pos]),
                           ('chains', np.full(len(pos), chains[sid], np.int64))):
            packets[key].append(value)
        if (i + 1) % 40 == 0 or i + 1 == len(ids):
            print(f'residual fit extraction {i + 1}/{len(ids)}', flush=True)
    return ({key: np.concatenate(value) for key, value in packets.items()}, np.stack(grams),
            {'sampled_observed': observed, 'sampled_censored': censored, 'sampled_total': total,
             'axis_sampled_event_counts': event_counts, 'full_sequence_placebos': permutation})


def censoring_counts(events, cls, scored):
    post = np.arange(len(events.indices)) >= WARMUP
    masks = {'all': post, 'quiet_class3': post & events.quiet & (cls == 3),
             'scored': post & np.asarray(scored, bool)}
    masks.update({f'class{k}': post & (cls == k) for k in range(4)})
    eligible = np.array([m.sum() for m in masks.values()], np.int64)
    censored = np.array([(m & ~events.observed).sum() for m in masks.values()], np.int64)
    return tuple(masks), eligible, censored


def group_bounds(bounds, counts, groups, n_groups):
    bounds, counts, groups = np.asarray(bounds), np.asarray(counts), np.asarray(groups)
    if bounds.shape != (*counts.shape, 4, 2) or groups.shape != (len(counts),):
        raise ValueError('misaligned sequence bounds or grouping')
    low = np.full((n_groups, counts.shape[1], 4), np.inf)
    high = np.full_like(low, -np.inf)
    np.minimum.at(low, groups, np.where(counts[:, :, None] > 0, bounds[..., 0], np.inf))
    np.maximum.at(high, groups, np.where(counts[:, :, None] > 0, bounds[..., 1], -np.inf))
    low[~np.isfinite(low)] = 0
    high[~np.isfinite(high)] = 0
    return np.stack((low, high), axis=-1)
