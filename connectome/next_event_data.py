"""Causal state extraction and strictly subsequent event targets for frozen probes."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch

from connectome.data import WARMUP, holdout_split
from scripts.gbdt_features import causal_features, sample_rows
from scripts.layer_probe import Capture

SEED = 20261030


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class NextEvents:
    indices: np.ndarray
    jumps: np.ndarray
    quiet: np.ndarray

    @property
    def observed(self):
        return self.indices < len(self.indices)


def next_events(x):
    """Return complete-sequence targets; censored rows have sentinel T and NaN jump.

    Features must be constructed independently: these arrays deliberately see
    the future and are used only as targets or evaluation population labels.
    """
    x = np.asarray(x)
    if (x.ndim != 2 or x.shape[1] != 112 or not len(x)
            or not np.isfinite(x).all()):
        raise ValueError("finite nonempty (T,112) sequence required")
    n = len(x)
    delta = np.diff(x[:, :22].astype(np.float64), axis=0, prepend=x[:1, :22])
    events = np.any(delta != 0, axis=1)
    rows = np.arange(n)
    inclusive = np.minimum.accumulate(np.where(events, rows, n)[::-1])[::-1]
    following = np.r_[inclusive[1:], n]
    jumps = delta[np.minimum(following, n - 1)].copy()
    jumps[following == n] = np.nan
    return NextEvents(following, jumps, ~events)


def jump_gram(x):
    """The preregistered stride-eight energy Gram for one fitting sequence."""
    delta = np.diff(np.asarray(x[:, :22], np.float64), axis=0)
    jumps = delta[np.any(delta != 0, axis=1)][::8]
    return jumps.T @ jumps, len(jumps)


def fit_axis(grams, indices, max_sequences=128):
    ids = np.unique(np.asarray(indices, dtype=np.int64))[:max_sequences]
    if not len(ids):
        raise ValueError("axis fitting requires sequences")
    gram = np.asarray(grams)[ids].sum(0, dtype=np.float64)
    if gram.shape != (22, 22) or not np.isfinite(gram).all():
        raise ValueError("finite i0 jump Gram required")
    values, vectors = np.linalg.eigh(gram)
    if values[-1] <= 0:
        raise ValueError("axis fitting needs nonzero fitting jumps")
    axis = vectors[:, -1]
    axis *= 1 if axis[np.abs(axis).argmax()] >= 0 else -1
    return axis, {"fit_sequence_positions": ids.tolist(),
                  "energy_share": float(values[-1] / values.sum()),
                  "event_stride": 8}


def event_targets(jumps, axis):
    jumps, axis = np.asarray(jumps), np.asarray(axis)
    if jumps.ndim != 2 or jumps.shape[1] != 22 or axis.shape != (22,):
        raise ValueError("jump/axis shapes differ")
    signed = jumps @ axis
    return np.column_stack((signed > 0, signed)).astype(np.float32)


def partitions(chains, n_train, n_valid, valid_b, reserved):
    """Resolve every partition from metadata only, preserving reserved chains."""
    chains, b, reserved = map(np.asarray, (chains, valid_b, reserved))
    if (chains.shape != (n_train + n_valid,) or chains.dtype.kind not in "iu"
            or (chains < 0).any() or b.ndim != 1 or b.dtype.kind not in "iu"
            or not len(b) or (b < 0).any() or (b >= n_valid).any()
            or len(np.unique(b)) != len(b) or reserved.ndim != 1
            or reserved.dtype.kind not in "iu" or (reserved < 0).any()
            or (reserved >= n_train).any()):
        raise ValueError("invalid chain/partition metadata")
    full_hold = holdout_split(n_train, 400, seed=0)[1]
    if not np.isin(reserved, full_hold).all():
        raise ValueError("reserved IDs must belong to standard holdout")
    hold = full_hold[~np.isin(chains[full_hold], chains[reserved])]
    a0 = np.setdiff1d(np.arange(n_valid), b)
    forbidden = np.r_[chains[n_train + b], chains[full_hold]]
    a = a0[~np.isin(chains[n_train + a0], forbidden)]
    pools = {"fit_A": chains[n_train + a], "B": chains[n_train + b], "holdout": chains[hold]}
    if any(not len(ids) for ids in pools.values()):
        raise ValueError("empty partition after known-chain purge")
    names = tuple(pools)
    # B and holdout can be evaluated together but must not share chains here.
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            if np.intersect1d(pools[left], pools[right]).size:
                raise ValueError(f"known-chain overlap between {left} and {right}")
    return {"fit_A": np.sort(a).tolist(), "B": np.sort(b).tolist(),
            "holdout": np.sort(hold).tolist(), "reserved": np.sort(reserved).tolist(),
            "purged_A": np.setdiff1d(a0, a).tolist(),
            "excluded_holdout": np.setdiff1d(full_hold, hold).tolist(),
            "chain_counts": {key: len(np.unique(value)) for key, value in pools.items()},
            "limitation": "Known chains only; all evaluation cohorts are research-exposed."}


@torch.no_grad()
def frozen_states(model, x, device, chunk=1000):
    """Causal FP32 S=[h1,h2,p], advancing every row from one sequence reset."""
    if model.training or len(model.rnns) != 2 or chunk < 1:
        raise ValueError("two-layer frozen eval model and positive chunk required")
    outputs, state = [], None
    with Capture(model) as capture:
        for start in range(0, len(x), chunk):
            inputs = torch.from_numpy(np.array(x[start:start + chunk], dtype=np.float32, copy=True))[None].to(device)
            prediction, state = model(inputs, state)
            outputs.append(torch.cat([capture.values["h1"], capture.values["h2"], prediction], -1)[0].cpu().numpy())
    values = np.concatenate(outputs)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite frozen state")
    return values


def fitting_samples(model, x_array, ids, chains, device, rows=256, sequence_offset=0):
    """Uniform fit rows, selected without labels, masks, classes or event outcomes."""
    packets = {name: [] for name in ("state", "features", "jumps", "sequence", "chains", "rows")}
    grams, counts = [], []
    observed_count = censored_count = 0
    for i, sid in enumerate(ids):
        x = np.asarray(x_array[sid])
        pos = sample_rows(len(x), rows, SEED, int(sid))
        events = next_events(x)
        available = events.observed[pos]
        censored_count += int((~available).sum())
        observed_count += int(available.sum())
        pos = pos[available]
        state = frozen_states(model, x, device)
        features = causal_features(x)[0]
        gram, count = jump_gram(x)
        grams.append(gram)
        counts.append(count)
        for key, value in (("state", state[pos]), ("features", features[pos]),
                           ("jumps", events.jumps[pos]), ("rows", pos),
                           ("sequence", np.full(len(pos), sid + sequence_offset, np.int64)),
                           ("chains", np.full(len(pos), chains[sid], np.int64))):
            packets[key].append(value)
        if (i + 1) % 40 == 0 or i + 1 == len(ids):
            print(f"fit extraction {i + 1}/{len(ids)}", flush=True)
    return ({key: np.concatenate(values) for key, values in packets.items()}, np.stack(grams),
            {"sampled_observed": observed_count, "sampled_censored": censored_count,
             "sampled_total": len(ids) * rows, "axis_sampled_event_counts": counts})


def evaluation_masks(events, cls, mask, warmup=WARMUP):
    """Strata are applied only after predictions, to identical observed populations."""
    rows = np.arange(len(events.indices))
    population = (rows >= warmup) & events.observed
    distance = events.indices - rows
    masks = {"all": population, "quiet_class3": population & events.quiet & (cls == 3),
             "scored": population & np.asarray(mask, dtype=bool)}
    masks.update({f"class{c}": population & (cls == c) for c in range(4)})
    for name, low, high in (("distance1", 1, 1), ("distance2_8", 2, 8),
                            ("distance9_32", 9, 32), ("distance33_128", 33, 128),
                            ("distance129plus", 129, len(rows))):
        masks[name] = population & (distance >= low) & (distance <= high)
    return masks
