"""Paired global scores and shared-chain uncertainty for the fixed input experiment."""
from __future__ import annotations

import hashlib

import numpy as np
import torch

ARMS = ("ssl", "extra", "base")
MODES = ("p3", "all")
BOOTSTRAP_SEED = 2026102906
BOOTSTRAP_DRAWS = 10_000


@torch.no_grad()
def sequence_moments(y, prediction, row_weight=None):
    """Return (sequence, six moments, target), preserving rows' global weights."""
    if (y.shape != prediction.shape or y.ndim != 3 or y.shape[-1] != 2 or not y.numel()
            or not torch.isfinite(y).all() or not torch.isfinite(prediction).all()):
        raise ValueError("finite matching nonempty two-target predictions and labels are required")
    y, prediction = y.float().clamp(-2, 2).double(), prediction.float().clamp(-2, 2).double()
    weight = y.abs()
    if row_weight is not None:
        if (row_weight.shape != y.shape[:2] or not torch.isfinite(row_weight).all()
                or (row_weight < 0).any()):
            raise ValueError("row weights must be finite, nonnegative and match sequence rows")
        weight = weight * row_weight.double().unsqueeze(-1)
    wy, wp = weight * y, weight * prediction
    return torch.stack([weight.sum(1), wy.sum(1), wp.sum(1), (wy * y).sum(1),
                        (wp * prediction).sum(1), (wy * prediction).sum(1)], 1)


def scores_from_moments(moments):
    """Score final (...,6,2) totals; undefined Pearson statistics remain NaN."""
    values = np.asarray(moments, dtype=np.float64)
    if values.shape[-2:] != (6, 2):
        raise ValueError("score totals must end with six moments and two targets")
    weight, wy, wp, wyy, wpp, wyp = np.moveaxis(values, -2, 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        my, mp = wy / weight, wp / weight
        vy, vp = wyy / weight - my * my, wpp / weight - mp * mp
        correlation = (wyp / weight - my * mp) / np.sqrt(vy * vp)
    valid = (np.isfinite(values).all(axis=-2) & (weight >= 1e-8)
             & (vy > 1e-16) & (vp > 1e-16) & np.isfinite(correlation))
    return np.where(valid, np.clip(correlation, -1, 1), np.nan)


def shared_chain_scores(moments, chains, *, repeats=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """One resampling matrix applies to every arm, mode, target and model seed."""
    moments, chains = np.asarray(moments, np.float64), np.asarray(chains)
    if (moments.ndim != 6 or moments.shape[1:3] != (3, 2) or moments.shape[-2:] != (6, 2)
            or chains.shape != (moments.shape[3],) or chains.dtype.kind not in "iu"
            or not len(chains) or not np.isfinite(moments).all() or (chains < 0).any()
            or type(repeats) is not int or repeats < 1):
        raise ValueError("invalid (seed,arm,mode,sequence,moment,target) moments or chains")
    unique, inverse = np.unique(chains, return_inverse=True)
    groups = np.zeros((*moments.shape[:3], len(unique), 6, 2), np.float64)
    for index in np.ndindex(moments.shape[:3]):
        np.add.at(groups[index], inverse, moments[index])
    draws = np.random.default_rng(seed).integers(0, len(unique), (repeats, len(unique)))
    counts = np.zeros((repeats, len(unique)), np.float64)
    np.add.at(counts, (np.arange(repeats)[:, None], draws), 1)
    bootstrap = np.empty((*moments.shape[:3], repeats, 2), np.float64)
    for index in np.ndindex(moments.shape[:3]):
        totals = (counts @ groups[index].reshape(len(unique), 12)).reshape(repeats, 6, 2)
        bootstrap[index] = scores_from_moments(totals)
    provenance = {"draws": repeats, "seed": seed, "chains": len(unique),
                  "draws_sha256": hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest(),
                  "invalid_target_scores": int((~np.isfinite(bootstrap)).sum())}
    return scores_from_moments(moments.sum(3)), bootstrap, provenance


def _score_record(values):
    return {"mean": float(np.mean(values)), "targets": np.asarray(values).tolist()}


def paired_summary(moments, chains, seeds, *, repeats=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Average paired score differences across model seeds, never predictions."""
    if len(seeds) != len(moments) or len(set(seeds)) != len(seeds):
        raise ValueError("model seeds must be unique and match moments")
    observed, bootstrap, provenance = shared_chain_scores(moments, chains, repeats=repeats, seed=seed)
    scores = {str(s): {arm: {mode: _score_record(observed[i, a, m])
                            for m, mode in enumerate(MODES)} for a, arm in enumerate(ARMS)}
              for i, s in enumerate(seeds)}
    comparisons = {}
    for a, control in enumerate(ARMS[1:], 1):
        paired = observed[:, 0] - observed[:, a]
        sampled = bootstrap[:, 0] - bootstrap[:, a]
        mean_draw = sampled.mean(0)
        intervals = {}
        for m, mode in enumerate(MODES):
            intervals[mode] = {
                "mean": np.quantile(mean_draw[m].mean(-1), [.025, .975]).tolist(),
                "targets": np.quantile(mean_draw[m], [.025, .975], axis=0).T.tolist()}
        comparisons[control] = {
            "per_seed": [{"seed": s, **{mode: _score_record(paired[i, m])
                                         for m, mode in enumerate(MODES)}} for i, s in enumerate(seeds)],
            "mean": {mode: _score_record(paired.mean(0)[m]) for m, mode in enumerate(MODES)},
            "ci95": intervals}
    return {"seeds": list(seeds), "scores": scores, "comparisons": comparisons,
            "bootstrap": provenance,
            "nondegenerate": bool(np.isfinite(observed).all() and np.isfinite(bootstrap).all())}


def input_skill_gate(metrics):
    values = [metrics.get(name) for name in ("prediction", "zero", "fit_mean")]
    finite = all(type(v) in (int, float) and np.isfinite(v) for v in values)
    valid = bool(finite and values[0] >= 0 and values[1] > 0 and values[2] > 0)
    return {"finite_positive_baselines": valid,
            "beats_zero_by_one_percent": bool(valid and values[0] <= .99 * values[1]),
            "beats_fit_mean_by_one_percent": bool(valid and values[0] <= .99 * values[2])}


def decision_gates(summary, phase, input_metrics=None):
    if phase not in ("screen", "confirm"):
        raise ValueError("phase must be screen or confirm")
    expected = [0] if phase == "screen" else [0, 1, 2]
    checks = {"expected_seeds": summary.get("seeds") == expected,
              "finite_nondegenerate": summary.get("nondegenerate") is True}
    if phase == "screen":
        checks.update({f"input_{key}": value for key, value in input_skill_gate(input_metrics or {}).items()})
    for control in ARMS[1:]:
        comparison = summary["comparisons"][control]
        means, pairs = comparison["mean"], comparison["per_seed"]
        checks[f"{control}_p3_gain"] = bool(means["p3"]["mean"] >= (.001 if phase == "screen" else .0015))
        checks[f"{control}_targets_nonnegative"] = bool(np.all(np.asarray(means["p3"]["targets"]) >= 0))
        checks[f"{control}_all_rows_nonnegative"] = all(p["all"]["mean"] >= 0 for p in pairs)
        if phase == "confirm":
            checks[f"{control}_every_seed_positive"] = all(p["p3"]["mean"] > 0 for p in pairs)
            checks[f"{control}_positive_lower_ci"] = bool(comparison["ci95"]["p3"]["mean"][0] > 0)
    return {"passed": all(checks.values()), "checks": checks}
