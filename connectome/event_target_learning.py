"""Fixed target-residual readouts of cross-fitted signed-event innovations."""
from __future__ import annotations

import hashlib

import numpy as np

from connectome.event_residual_heads import (
    SEED,
    fit_base,
    fit_correction,
    matrix,
    predict_head,
)
from connectome.next_event_learning import fold_assignments

ARMS = ('backbone', 'state', 'feature', 'placebo')


def event_features(stage, state, features, permuted, *, device='cpu'):
    state, features, permuted = map(matrix, (state, features, permuted))
    if features.shape != permuted.shape or len(state) != len(features):
        raise ValueError('event features must align with state and full-sequence placebo rows')
    mean = predict_head(stage['base'], state, device=device)
    innovation = .25 * predict_head(stage['correction'], np.column_stack((state, features)), device=device)
    placebo = .25 * predict_head(stage['correction'], np.column_stack((state, permuted)), device=device)
    return np.column_stack((mean, innovation, placebo))


def _signature(head):
    digest = hashlib.sha256()
    for value in head.model.state_dict().values():
        digest.update(value.detach().cpu().numpy().tobytes())
    return {'weights_sha256': digest.hexdigest(), 'target_mean': head.target_mean,
            'target_scale': head.target_scale, 'training_rows': head.training_rows,
            'mean_sha256': hashlib.sha256(head.mean.tobytes()).hexdigest(),
            'scale_sha256': hashlib.sha256(head.scale.tobytes()).hexdigest()}


def oof_event_features(state, features, target, chains, permuted, *, device='cpu', epochs=20,
                       batch_size=2048):
    state, features, permuted = map(matrix, (state, features, permuted))
    target, chains = np.asarray(target), np.asarray(chains)
    if (target.shape != (len(state),) or not np.isfinite(target).all()
            or chains.shape != target.shape or len(features) != len(state) or features.shape != permuted.shape):
        raise ValueError('invalid event cross-fitting inputs')
    folds = fold_assignments(chains, seed=SEED)
    output, receipts = np.empty((len(state), 3)), []
    kwargs = {'device': device, 'epochs': epochs, 'batch_size': batch_size, 'seed': SEED}
    for fold in range(3):
        fit, held = folds != fold, folds == fold
        x, y, inner_chains = state[fit], target[fit], chains[fit]
        base = fit_base(x, y, **kwargs)
        nuisance = fold_assignments(inner_chains, seed=SEED, n_folds=2)
        offsets, lineage = np.empty(len(y)), []
        for inner in range(2):
            train, check = nuisance != inner, nuisance == inner
            head = fit_base(x[train], y[train], **kwargs)
            offsets[check] = predict_head(head, x[check], device=device)
            lineage.append({'fit_chains': np.unique(inner_chains[train]).tolist(),
                            'held_chains': np.unique(inner_chains[check]).tolist(),
                            'head': _signature(head)})
        correction = fit_correction(np.column_stack((x, features[fit])), y, offsets, base, **kwargs)
        stage = {'base': base, 'correction': correction}
        output[held] = event_features(stage, state[held], features[held], permuted[held], device=device)
        receipts.append({'fold': fold, 'fit_chains': np.unique(chains[fit]).tolist(),
                         'held_chains': np.unique(chains[held]).tolist(), 'nuisance': lineage,
                         'base': _signature(base), 'correction': _signature(correction)})
        print(f'target-screen OOF event fold {fold}: fit={int(fit.sum())}, held={int(held.sum())}', flush=True)
    return output, receipts


def target_designs(state, event):
    state, event = matrix(state), matrix(event)
    if state.shape[1] < 2 or event.shape != (len(state), 3):
        raise ValueError('need state with two predictions and [mean, innovation, placebo]')
    return {arm: np.column_stack((state, event[:, 0], column)) for arm, column in
            (('state', np.zeros(len(state))), ('feature', event[:, 1]), ('placebo', event[:, 2]))}


def fit_calibration(state, event, labels, scored):
    """Fixed ridge 0.1; normalize and fit each target using only its scored weights."""
    designs = target_designs(state, event)
    labels = np.asarray(labels)
    scored = np.asarray(scored)
    if (labels.shape != (len(state), 2) or not np.isfinite(labels).all()
            or scored.shape != (len(state),) or scored.dtype != np.bool_):
        raise ValueError('invalid target calibration labels or scored mask')
    truth = np.clip(labels.astype(np.float32), -2, 2).astype(np.float64)
    backbone = np.clip(np.asarray(state[:, -2:], np.float32), -2, 2).astype(np.float64)
    models = {}
    for arm, design in designs.items():
        models[arm] = []
        for k in range(2):
            weights = np.abs(truth[:, k]) * scored
            take = weights > 0
            if take.sum() < 2:
                raise ValueError('target calibration needs positive fitting weight')
            w = weights[take] / weights.sum()
            x, residual = design[take], (truth - backbone)[take, k]
            mean = w @ x
            scale = np.sqrt(w @ np.square(x - mean))
            scale = np.where(scale > 1e-8, scale, 1.)
            z = np.column_stack((np.ones(len(x)), np.clip((x - mean) / scale, -8, 8)))
            penalty = np.diag(np.r_[0., np.full(x.shape[1], .1)])
            beta = np.linalg.solve(z.T @ (w[:, None] * z) + penalty, z.T @ (w * residual))
            if not np.isfinite(beta).all():
                raise ValueError('nonfinite target calibration')
            models[arm].append({'mean': mean, 'scale': scale, 'beta': beta,
                                'weighted_rows': int(take.sum()), 'weight_sum': float(weights.sum()),
                                'ridge': .1})
    return models


def predict_calibration(models, state, event):
    designs = target_designs(state, event)
    backbone = np.clip(np.asarray(state[:, -2:], np.float32), -2, 2).astype(np.float64)
    predictions = {'backbone': backbone}
    for arm, design in designs.items():
        output = backbone.copy()
        for k, fit in enumerate(models[arm]):
            if design.shape[1] != len(fit['mean']):
                raise ValueError('calibration input width changed')
            z = np.clip((design - fit['mean']) / fit['scale'], -8, 8)
            output[:, k] += fit['beta'][0] + z @ fit['beta'][1:]
        if not np.isfinite(output).all():
            raise ValueError('nonfinite calibrated predictions')
        predictions[arm] = output
    return predictions
