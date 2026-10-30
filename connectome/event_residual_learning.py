"""Chain-nested shrinkage selection for independent frozen-offset event heads."""
from __future__ import annotations

import hashlib

import numpy as np

from connectome.event_residual_heads import (
    SEED,
    fit_base,
    fit_correction,
    matrix,
    predict_head,
    scalar_losses,
)
from connectome.next_event_learning import fold_assignments, permute_features

ARMS = ("base", "state_correction", "feature_correction", "permuted_correction")
ENDPOINTS = ("energy_direction", "energy_size", "aligned_t0", "aligned_t1")
SHRINKAGES = (0., .25, .5, 1.)


def _designs(state, features, sequence, *, seed, permuted=None):
    state, features, sequence = matrix(state), matrix(features), np.asarray(sequence)
    if len(features) != len(state) or sequence.shape != (len(state),):
        raise ValueError("features and sequence IDs must align with state rows")
    if permuted is None:
        permuted, receipt = permute_features(features, sequence, seed=seed)
    else:
        permuted = matrix(permuted)
        if permuted.shape != features.shape:
            raise ValueError('preselected full-sequence placebo must match feature shape')
        receipt = {"mode": "preselected_full_sequence", "seed": seed,
                   "features_sha256": hashlib.sha256(permuted.tobytes()).hexdigest()}
    return {"state_correction": np.column_stack((state, np.zeros_like(features))),
            "feature_correction": np.column_stack((state, features)),
            "permuted_correction": np.column_stack((state, permuted))}, receipt


def _validate(state, features, targets, chains, sequence):
    state, features, targets = map(matrix, (state, features, targets))
    chains, sequence = np.asarray(chains), np.asarray(sequence)
    if (len(state) != len(features) or targets.shape != (len(state), 4)
            or not np.isin(targets[:, 0], (0, 1)).all()
            or chains.shape != (len(state),) or sequence.shape != chains.shape
            or chains.dtype.kind not in 'iu' or sequence.dtype.kind not in 'iu'
            or (chains < 0).any() or (sequence < 0).any()):
        raise ValueError("invalid aligned residual probe inputs")
    for sid in np.unique(sequence):
        if len(np.unique(chains[sequence == sid])) != 1:
            raise ValueError("a sequence cannot span recording chains")
    return state, features, targets, chains, sequence


def _head_receipt(head):
    digest = hashlib.sha256()
    for value in head.model.state_dict().values():
        digest.update(value.detach().cpu().numpy().tobytes())
    return {"training_rows": head.training_rows, "target_mean": head.target_mean,
            "target_scale": head.target_scale, "binary": head.binary,
            "correction": head.correction, "initial_loss": head.initial_loss,
            "online_epoch_losses": head.losses, "weights_sha256": digest.hexdigest(),
            "input_mean_sha256": hashlib.sha256(head.mean.astype('<f8').tobytes()).hexdigest(),
            "input_scale_sha256": hashlib.sha256(head.scale.astype('<f8').tobytes()).hexdigest(),
            "parameters": sum(p.numel() for p in head.model.parameters())}


def fit_stage(state, features, targets, chains, sequence, *, device="cpu", epochs=20,
              batch_size=2048, permuted_fit=None):
    """Fit one allowed pool; every nuisance prediction excludes its own chain."""
    state, features, targets, chains, sequence = _validate(state, features, targets, chains, sequence)
    folds = fold_assignments(chains, seed=SEED, n_folds=2)
    kwargs = {"device": device, "epochs": epochs, "batch_size": batch_size, "seed": SEED}
    base = [fit_base(state, targets[:, k], binary=k == 0, **kwargs) for k in range(4)]
    offsets, nuisance = np.empty_like(targets, dtype=np.float64), []
    for fold in range(2):
        fit, held = folds != fold, folds == fold
        receipt = {"fit_chains": np.unique(chains[fit]).tolist(),
                   "held_chains": np.unique(chains[held]).tolist(), "heads": []}
        for k in range(4):
            model = fit_base(state[fit], targets[fit, k], binary=k == 0, **kwargs)
            offsets[held, k] = predict_head(model, state[held], device=device)
            receipt["heads"].append(_head_receipt(model))
        nuisance.append(receipt)
    designs, permutation = _designs(state, features, sequence, seed=SEED, permuted=permuted_fit)
    corrections = {}
    for arm in ARMS[1:]:
        corrections[arm] = [fit_correction(designs[arm], targets[:, k], offsets[:, k], base[k], **kwargs)
                            for k in range(4)]
    receipt = {"fit_chains": np.unique(chains).tolist(), "nuisance": nuisance,
               "fit_sequences": np.unique(sequence).tolist(), "permutation": permutation,
               "base": [_head_receipt(h) for h in base],
               "corrections": {arm: [_head_receipt(h) for h in heads]
                               for arm, heads in corrections.items()},
               "offsets_sha256": hashlib.sha256(offsets.astype('<f8').tobytes()).hexdigest(),
               "nuisance_folds_sha256": hashlib.sha256(folds.astype('<i8').tobytes()).hexdigest()}
    return {"base": base, "corrections": corrections, "receipt": receipt}


def predict_stage(stage, state, features, sequence, *, device="cpu", alpha=None, permuted=None):
    """Predict complete rows, or sampled rows with a full-sequence donor array."""
    designs, _ = _designs(state, features, sequence, seed=SEED + 1, permuted=permuted)
    base = np.column_stack([predict_head(head, state, device=device) for head in stage["base"]])
    results = {"base": base}
    for arm in ARMS[1:]:
        strengths = np.ones(4) if alpha is None else np.asarray(alpha[arm], np.float64)
        if strengths.shape != (4,) or not np.isin(strengths, SHRINKAGES).all():
            raise ValueError("invalid frozen shrinkage selection")
        result = base.copy()
        for k, strength in enumerate(strengths):
            if strength:
                result[:, k] += strength * predict_head(stage["corrections"][arm][k], designs[arm], device=device)
        results[arm] = result
    return results


def fit_bundle(state, features, targets, chains, sequence, *, device="cpu", epochs=20,
               batch_size=2048, permuted_fit=None, permuted_eval=None):
    """Three selection folds repeat the complete two-fold nuisance learner."""
    state, features, targets, chains, sequence = _validate(state, features, targets, chains, sequence)
    if (permuted_fit is None) != (permuted_eval is None):
        raise ValueError('supply both full-sequence placebo arrays or neither')
    if permuted_fit is not None:
        permuted_fit, permuted_eval = matrix(permuted_fit), matrix(permuted_eval)
        if permuted_fit.shape != features.shape or permuted_eval.shape != features.shape:
            raise ValueError('placebo arrays must match the sampled features')
    folds = fold_assignments(chains, seed=SEED)
    errors = {arm: np.zeros((4, len(SHRINKAGES))) for arm in ARMS[1:]}
    receipts = []
    kwargs = {"device": device, "epochs": epochs, "batch_size": batch_size}
    for fold in range(3):
        fit, held = folds != fold, folds == fold
        stage = fit_stage(state[fit], features[fit], targets[fit], chains[fit], sequence[fit],
                          permuted_fit=None if permuted_fit is None else permuted_fit[fit], **kwargs)
        predictions = predict_stage(stage, state[held], features[held], sequence[held], device=device,
                                    permuted=None if permuted_eval is None else permuted_eval[held])
        for arm in ARMS[1:]:
            delta = predictions[arm] - predictions['base']
            for k, head in enumerate(stage['base']):
                for j, strength in enumerate(SHRINKAGES):
                    candidate = predictions['base'][:, k] + strength * delta[:, k]
                    errors[arm][k, j] += scalar_losses(candidate, targets[held, k],
                                                      binary=k == 0, scale=head.target_scale).sum()
        receipt = stage['receipt']
        receipt.update(fold=fold, held_chains=np.unique(chains[held]).tolist())
        receipts.append(receipt)
        print(f"residual inner fold {fold}: fit={int(fit.sum())}, held={int(held.sum())}", flush=True)
    selection = {arm: {"alpha": [SHRINKAGES[i] for i in np.argmin(value, axis=1)],
                       "inner_mean_loss": (value / len(targets)).tolist()}
                 for arm, value in errors.items()}
    stage = fit_stage(state, features, targets, chains, sequence, permuted_fit=permuted_fit, **kwargs)
    print(f"residual final shrinkages: { {k: v['alpha'] for k, v in selection.items()} }", flush=True)
    return {"stage": stage, "selection": selection, "inner_receipts": receipts,
            "folds": folds, "seed": SEED, "epochs": epochs, "batch_size": batch_size,
            "target_mean": [h.target_mean for h in stage['base']],
            "target_scale": [h.target_scale for h in stage['base']]}


def predict_bundle(bundle, state, features, sequence, *, device="cpu"):
    alpha = {arm: bundle['selection'][arm]['alpha'] for arm in ARMS[1:]}
    return predict_stage(bundle['stage'], state, features, sequence, device=device, alpha=alpha)
