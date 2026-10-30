"""Fixed nonlinear readouts for a frozen-state incremental next-event probe.

Every arm uses the same two-loss learner, epochs, minibatch ordering and inner
chain folds. Standardization and target scaling are fitted independently inside
each training fold. The shuffled arm is a placebo, not a deployable predictor:
it intentionally consumes misaligned rows from the same complete sequence.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional

ARMS = ("S", "F", "S+F", "S+permuted-F")
WEIGHT_DECAYS = (0.0, 0.01)
SEED = 20261030


def fold_assignments(chains, *, seed=SEED, n_folds=3):
    """Assign complete recording chains, independent of their number of rows."""
    chains = np.asarray(chains)
    if (chains.ndim != 1 or chains.dtype.kind not in "iu" or (chains < 0).any()
            or not 2 <= n_folds <= len(np.unique(chains))):
        raise ValueError("need nonnegative chain IDs and enough whole chains")
    unique, inverse = np.unique(chains, return_inverse=True)
    assignments = np.random.default_rng(seed).permutation(len(unique)) % n_folds
    return assignments[inverse]


def permute_features(features, sequence, *, seed=SEED):
    """Joint row derangement per sequence; complete-sequence batches are stable.

    Single-row sequences necessarily retain their feature vector and are counted
    explicitly. Row values can repeat even when every row index changes.
    """
    features, sequence = np.asarray(features), np.asarray(sequence)
    if (features.ndim != 2 or sequence.shape != (len(features),)
            or sequence.dtype.kind not in "iu" or (sequence < 0).any()):
        raise ValueError("need feature matrix and aligned nonnegative sequence IDs")
    permutation = np.arange(len(features))
    singleton_rows = 0
    digests = {}
    for sid in np.unique(sequence):
        rows = np.flatnonzero(sequence == sid)
        if len(rows) == 1:
            singleton_rows += 1
        else:
            rng = np.random.default_rng(np.random.SeedSequence([seed, int(sid), 9381]))
            order = rng.permutation(rows)
            permutation[order] = np.roll(order, int(rng.integers(1, len(rows))))
        local_indices = np.searchsorted(rows, permutation[rows]).astype('<i8')
        digests[str(int(sid))] = hashlib.sha256(local_indices.tobytes()).hexdigest()
    return features[permutation], {"singleton_rows": singleton_rows,
                                  "unchanged_indices": int((permutation == np.arange(len(features))).sum()),
                                  "sequence_digests": digests,
                                  "permutation_sha256": hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()}


def _matrix(value, name):
    value = np.asarray(value)
    if (value.ndim != 2 or not len(value) or not value.shape[1]
            or not np.isfinite(value).all()):
        raise ValueError(f"{name} needs a nonempty finite matrix")
    return value


def _targets(value, n):
    value = _matrix(value, "targets")
    if value.shape != (n, 2) or not np.isin(value[:, 0], (0, 1)).all():
        raise ValueError("targets need aligned [binary direction, signed jump]")
    return value


@dataclass
class FittedProbe:
    model: nn.Module
    mean: np.ndarray
    scale: np.ndarray
    size_mean: float
    size_scale: float
    training_rows: int
    weight_decay: float
    seed: int
    epochs: int


def joint_loss(prediction, targets):
    """Equal BCE and standardized signed-size MSE; no event weights or masks."""
    return (functional.binary_cross_entropy_with_logits(prediction[:, 0], targets[:, 0])
            + functional.mse_loss(prediction[:, 1], targets[:, 1]))


def _normalized(x, mean, scale):
    return np.asarray(np.clip((np.asarray(x, np.float64) - mean) / scale, -8, 8), np.float32)


def _scaled_targets(targets, size_mean, size_scale):
    result = np.array(targets, dtype=np.float32, copy=True)
    result[:, 1] = (targets[:, 1] - size_mean) / size_scale
    return result


def fit_one(x, targets, *, device="cpu", seed=SEED, epochs=20, batch_size=2048,
            weight_decay=0.0):
    """Fit once, with fixed final-epoch selection and fit-only statistics."""
    x = _matrix(x, "inputs")
    targets = _targets(targets, len(x))
    if (type(epochs) is not int or epochs < 1 or type(batch_size) is not int
            or batch_size < 1 or weight_decay not in WEIGHT_DECAYS):
        raise ValueError("invalid fixed training budget or weight decay")
    mean, scale = x.mean(0, dtype=np.float64), x.std(0, dtype=np.float64)
    scale = np.where(scale > 1e-8, scale, 1.0)
    size_mean = float(targets[:, 1].mean(dtype=np.float64))
    size_scale = float(targets[:, 1].std(dtype=np.float64))
    size_scale = size_scale if size_scale > 1e-8 else 1.0
    device = torch.device(device)
    tensor = torch.from_numpy(_normalized(x, mean, scale)).to(device)
    truth = torch.from_numpy(_scaled_targets(targets, size_mean, size_scale)).to(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Linear(64, 2)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=weight_decay)
        rng = np.random.default_rng(seed)
        model.train()
        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch_size):
                indices = torch.as_tensor(order[start:start + batch_size], device=device)
                optimizer.zero_grad(set_to_none=True)
                loss = joint_loss(model(tensor[indices]), truth[indices])
                if not bool(torch.isfinite(loss)):
                    raise ValueError("nonfinite next-event training loss")
                loss.backward()
                optimizer.step()
    model.eval().cpu()
    return FittedProbe(model, mean, scale, size_mean, size_scale, len(x),
                       weight_decay, seed, epochs)


@torch.no_grad()
def predict_one(fitted, x, *, device="cpu", batch_size=8192):
    """Return direction logits and signed-size predictions in fit-scale units."""
    x = _matrix(x, "inputs")
    if x.shape[1] != len(fitted.mean) or batch_size < 1:
        raise ValueError("input width differs or invalid batch size")
    model = fitted.model.to(device).eval()
    parts = []
    try:
        for start in range(0, len(x), batch_size):
            z = torch.from_numpy(_normalized(x[start:start + batch_size], fitted.mean, fitted.scale)).to(device)
            parts.append(model(z).cpu().numpy())
    finally:
        fitted.model.cpu()
    prediction = np.concatenate(parts)
    if not np.isfinite(prediction).all():
        raise ValueError("nonfinite next-event predictions")
    return prediction


def _designs(state, features, sequence, seed):
    state, features = _matrix(state, "state"), _matrix(features, "features")
    if len(state) != len(features):
        raise ValueError("state and features must have the same row population")
    permuted, receipt = permute_features(features, sequence, seed=seed)
    return {"S": state, "F": features, "S+F": np.column_stack((state, features)),
            "S+permuted-F": np.column_stack((state, permuted))}, receipt


def _combined_error(prediction, targets, fitted):
    truth = _scaled_targets(targets, fitted.size_mean, fitted.size_scale)
    direction = np.logaddexp(0, prediction[:, 0].astype(np.float64)) - truth[:, 0] * prediction[:, 0]
    size = (prediction[:, 1].astype(np.float64) - truth[:, 1]) ** 2
    return float((direction + size).sum())


def fit_probe(state, features, targets, chains, sequence, *, device="cpu", seed=SEED,
              epochs=20, batch_size=2048, fold_targets=None):
    """Three whole-chain folds select the same two weight-decay trials per arm.

    fold_targets[k] is an aligned (N,2) target matrix made with an axis fitted
    strictly outside inner fold k. Omitting it assumes externally fixed targets;
    receipts state which mode was used. Final fits use the supplied full-fit axis.
    """
    targets = _targets(targets, len(state))
    folds = fold_assignments(chains, seed=seed)
    if folds.shape != (len(state),):
        raise ValueError("chain IDs must align with fitting rows")
    sequence = np.asarray(sequence)
    if sequence.shape != (len(state),):
        raise ValueError("sequence IDs must align with fitting rows")
    for sid in np.unique(sequence):
        if len(np.unique(np.asarray(chains)[sequence == sid])) != 1:
            raise ValueError("a sequence cannot span recording chains")
    if fold_targets is not None:
        if set(fold_targets) != {0, 1, 2}:
            raise ValueError("fold_targets must supply all three inner-fold axes")
        fold_targets = {fold: _targets(value, len(state)) for fold, value in fold_targets.items()}
    designs, shuffle_receipt = _designs(state, features, sequence, seed)
    models, selection = {}, {}
    for arm in ARMS:
        errors = []
        for decay in WEIGHT_DECAYS:
            summed = 0.0
            for fold in range(3):
                fit, held = folds != fold, folds == fold
                truth = targets if fold_targets is None else fold_targets[fold]
                model = fit_one(designs[arm][fit], truth[fit], device=device, seed=seed,
                                epochs=epochs, batch_size=batch_size, weight_decay=decay)
                prediction = predict_one(model, designs[arm][held], device=device)
                summed += _combined_error(prediction, truth[held], model)
                print(f"next-event inner {arm}: decay={decay}, fold={fold}, rows={int(held.sum())}", flush=True)
            errors.append(summed / len(targets))
        chosen = WEIGHT_DECAYS[int(np.argmin(errors))]
        selection[arm] = {"weight_decay": chosen, "inner_combined_loss": errors,
                          "trials": len(WEIGHT_DECAYS), "inner_folds": 3}
        models[arm] = fit_one(designs[arm], targets, device=device, seed=seed,
                              epochs=epochs, batch_size=batch_size, weight_decay=chosen)
        print(f"next-event fit {arm}: weight_decay={chosen}, inner_loss={errors}", flush=True)
    reference = models["S"]
    return {"models": models, "selection": selection, "folds": folds,
            "size_mean": reference.size_mean, "size_scale": reference.size_scale,
            "seed": seed, "epochs": epochs, "batch_size": batch_size,
            "axis_mode": "inner_fit_only" if fold_targets is not None else "externally_fixed",
            "permutation": shuffle_receipt}


def predict_probe(bundle, state, features, sequence, *, device="cpu", batch_size=8192):
    """Pass complete sequences, with IDs globally distinct from fitting IDs."""
    designs, _ = _designs(state, features, sequence, bundle["seed"] + 1)
    return {arm: predict_one(bundle["models"][arm], designs[arm], device=device,
                             batch_size=batch_size) for arm in ARMS}
