"""Float64 pooled metrics and read-only diagnostics; no fitting or inference state."""
from __future__ import annotations

import numpy as np


def _finite(*arrays):
    if any(not np.isfinite(a).all() for a in arrays):
        raise ValueError('nonfinite input; do not hide it by clipping or zero weights')


def moments(y, p, row_weight):
    y, p, rw = np.asarray(y), np.asarray(p), np.asarray(row_weight, dtype=np.float64)
    if y.ndim != 2 or y.shape != p.shape or y.shape[1] != 2 or rw.shape != y.shape[:1]:
        raise ValueError('expected matching (rows,2) predictions/labels and (rows,) weights')
    _finite(y, p, rw)
    if (rw < 0).any():
        raise ValueError('negative row weights')
    y = np.clip(y.astype(np.float32), -2, 2).astype(np.float64)
    p = np.clip(p.astype(np.float32), -2, 2).astype(np.float64)
    w = np.abs(y) * rw[:, None]
    return np.stack([w.sum(0), (w*y).sum(0), (w*p).sum(0),
                     (w*y*y).sum(0), (w*p*p).sum(0), (w*y*p).sum(0)])


def score_moments(s):
    s = np.asarray(s, dtype=np.float64)
    if s.shape[-2:] != (6, 2):
        raise ValueError('six pooled moments for two targets required')
    _finite(s)
    w, wy, wp, wyy, wpp, wyp = np.moveaxis(s, -2, 0)
    safe = np.maximum(w, 1e-300)
    my, mp = wy/safe, wp/safe
    vy, vp = np.maximum(wyy/safe-my*my, 0), np.maximum(wpp/safe-mp*mp, 0)
    denom = np.sqrt(vy*vp)
    valid = (w >= 1e-8) & (vy > 1e-16) & (vp > 1e-16)
    out = np.zeros_like(w)
    np.divide(wyp/safe-my*mp, denom, out=out, where=valid)
    return np.clip(out, -1, 1)


def cache_distortion(teacher, causal, y, row_weight):
    teacher, causal, y = [np.asarray(a, dtype=np.float32) for a in (teacher, causal, y)]
    rw = np.asarray(row_weight, dtype=np.float64)
    if teacher.shape != causal.shape or y.shape != teacher.shape or teacher.ndim != 2 or teacher.shape[1] != 2 or rw.shape != teacher.shape[:1]:
        raise ValueError('cache/label/weight shape mismatch')
    _finite(teacher, causal, y, rw)
    if (rw < 0).any():
        raise ValueError('negative row weights')
    residual = (np.clip(teacher, -2, 2)-np.clip(causal, -2, 2)).astype(np.float64)
    truncated = np.clip(residual, -2, 2)
    w = np.abs(np.clip(y, -2, 2)).astype(np.float64)*rw[:, None]
    return {'rows': len(y), 'clipped_elements': (np.abs(residual) > 2).sum(0).tolist(),
            'weight': w.sum(0).tolist(),
            'clipped_weight': (w*(np.abs(residual) > 2)).sum(0).tolist(),
            'clipping_squared_error': (w*(residual-truncated)**2).sum(0).tolist(),
            'residual_squared_energy': (w*residual**2).sum(0).tolist()}


def chain_partitions(a, b, chains):
    a, b, chains = [np.asarray(x) for x in (a, b, chains)]
    if any(x.ndim != 1 or x.dtype.kind not in 'iu' for x in (a, b, chains)):
        raise ValueError('integer one-dimensional partition and chain arrays required')
    if not len(a) or not len(b) or min(a.min(), b.min()) < 0 or max(a.max(), b.max()) >= len(chains):
        raise ValueError('invalid partitions or incomplete chain map')
    if np.intersect1d(a, b).size or len(np.unique(a)) != len(a) or len(np.unique(b)) != len(b) or (chains < 0).any():
        raise ValueError('partitions must be unique and disjoint; chain IDs nonnegative')
    linked_b = np.isin(chains[b], chains[a])
    return {'A': np.sort(a), 'B': np.sort(b), 'B_linked': np.sort(b[linked_b]),
            'B_unlinked': np.sort(b[~linked_b]), 'A_purged': np.sort(a[~np.isin(chains[a], chains[b])])}


def target_event_counts(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 2 or x.shape[1] != 112 or y.shape != (len(x), 2):
        raise ValueError('one sequence of 112 features and two targets required')
    _finite(x, y)
    event = np.any(x[1:, :22] != x[:-1, :22], axis=1)
    change = np.any(y[1:] != y[:-1], axis=1)
    return {'transitions': len(x)-1, 'price_events': int(event.sum()), 'label_changes': int(change.sum()),
            'label_changes_without_price_event': int((change & ~event).sum())}


def mask_bins(p, mask):
    p, mask = np.asarray(p, dtype=np.float64), np.asarray(mask, dtype=np.float64)
    if p.ndim != 1 or p.shape != mask.shape:
        raise ValueError('matching one-dimensional mask probabilities and flags required')
    _finite(p, mask)
    if (p < 0).any() or (p > 1).any() or not np.isin(mask, [0, 1]).all():
        raise ValueError('probabilities/flags outside legal range')
    group = np.minimum((p*10).astype(int), 9)
    safe = np.clip(p, 1e-7, 1-1e-7)
    ll = -mask*np.log(safe)-(1-mask)*np.log1p(-safe)
    return np.stack([np.bincount(group, weights=v, minlength=10)
                     for v in (np.ones(len(p)), p, mask, ll, (p-mask)**2)], axis=1)


def mask_auc_counts(p, mask):
    """Exact streaming tie counts for the repository's float16 P3 cache."""
    p, mask = np.asarray(p), np.asarray(mask)
    _finite(p, mask)
    if p.ndim != 1 or p.shape != mask.shape or (p < 0).any() or (p > 1).any() or not np.isin(mask, [0, 1]).all():
        raise ValueError('finite aligned probabilities and binary flags required')
    small = p.astype(np.float16)
    if not np.array_equal(small.astype(np.float64), p.astype(np.float64)):
        raise ValueError('exact float16 probabilities required; refusing additional AUC quantization')
    small[small == 0] = 0  # canonicalize signed zero before ordered positive bits
    bins = small.view(np.uint16)
    return np.stack([np.bincount(bins, weights=(mask == k), minlength=65536) for k in (0, 1)], axis=1)


def auc_from_counts(counts):
    counts = np.asarray(counts, dtype=np.float64)
    if counts.shape != (65536, 2) or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError('finite nonnegative negative/positive tie counts required')
    negative, positive = counts.T
    denom = negative.sum()*positive.sum()
    if denom == 0:
        return None
    below = np.cumsum(negative)-negative
    return float(np.sum(positive*(below+.5*negative))/denom)


def quiet_strata(x):
    """Historical two-column mid proxy and a stricter whole-i0-block definition."""
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != 112 or not len(x):
        raise ValueError('nonempty sequence of 112 features required')
    _finite(x)
    # Match error_anatomy.py's float32 arithmetic; no physical midpoint is asserted.
    mid = (x[:, 0] + x[:, 11])/2
    mid_change = np.r_[False, np.diff(mid) != 0]
    price_change = np.r_[False, np.any(x[1:, :22] != x[:-1, :22], axis=1)]
    trade_change = np.r_[False, np.any(x[1:, 44:52] != x[:-1, 44:52], axis=1)]
    return {'quiet_mid_proxy': ~mid_change & ~trade_change,
            'quiet_i0_block': ~price_change & ~trade_change}


def bootstrap_difference(candidate, control, chains, *, draws=10000, seed=20261031):
    candidate, control, chains = np.asarray(candidate), np.asarray(control), np.asarray(chains)
    if chains.ndim != 1 or chains.dtype.kind not in 'iu' or (chains < 0).any():
        raise ValueError('nonnegative integer known-chain IDs required')
    if candidate.shape != control.shape or candidate.shape != (len(chains), 6, 2) or not len(chains):
        raise ValueError('aligned sequence moments and chains required')
    if draws < 2:
        raise ValueError('at least two draws required')
    _finite(candidate, control, chains)
    unique, group = np.unique(chains, return_inverse=True)
    values = np.zeros((2, len(unique), 6, 2))
    np.add.at(values[0], group, candidate); np.add.at(values[1], group, control)
    rng = np.random.default_rng(seed)
    deltas = []
    for start in range(0, draws, 256):
        n = min(256, draws-start)
        counts = rng.multinomial(len(unique), np.full(len(unique), 1/len(unique)), size=n)
        a = (counts@values[0].reshape(len(unique), 12)).reshape(n, 6, 2)
        b = (counts@values[1].reshape(len(unique), 12)).reshape(n, 6, 2)
        deltas.extend((score_moments(a)-score_moments(b)).mean(-1).tolist())
    delta = float((score_moments(candidate.sum(0))-score_moments(control.sum(0))).mean())
    return {'delta': delta, 'ci95': np.quantile(deltas, [.025, .975]).tolist(),
            'chains': len(unique), 'draws': draws, 'seed': seed,
            'scope': 'Conditional on these fitted models and supplied known chains; excludes training-seed and temporal-transfer uncertainty.'}
