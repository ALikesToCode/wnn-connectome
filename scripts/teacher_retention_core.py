"""Paired teacher-increment retention from pooled weighted prediction moments.

Moments include only the chosen post-warmup fitting rows and should be accumulated
in float64. No model, optimizer, dataset, or validation selection is involved.
"""
from itertools import combinations
from numbers import Integral, Real

import numpy as np

COLUMNS = ("T0", "T1", "S0_seed0", "S1_seed0", "S0_seed1", "S1_seed1", "S0_seed2", "S1_seed2")
_EYE = np.eye(8)
_DELTA = _EYE[1] - _EYE[0]
_EPS = 128 * np.finfo(np.float64).eps
_MEANS = ("beta", "a1", "refreshed_error_explained_fraction")


def _array(value, name):
    try:
        if np.iscomplexobj(value):
            raise ValueError(f"{name} must be real")
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a real numeric array") from error
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _covariance(mass, sums, cross):
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            mean, second = sums / mass[..., None], cross / mass[..., None, None]
            covariance = second - mean[..., :, None] * mean[..., None, :]
        except FloatingPointError as error:
            raise ValueError("moment normalization overflowed") from error
    covariance = covariance * .5 + covariance.swapaxes(-1, -2) * .5
    tolerance = 1e-10 * np.maximum(np.max(np.abs(second), axis=(-1, -2)), np.finfo(float).tiny)
    if (np.linalg.eigvalsh(covariance)[..., 0] < -tolerance).any():
        raise ValueError("moments imply a non-positive-semidefinite covariance")
    return second, covariance


def _validate(mass, sums, cross):
    mass, sums, cross = (_array(value, name) for value, name in
                         ((mass, "mass"), (sums, "sums"), (cross, "cross")))
    if mass.ndim != 2 or not len(mass) or mass.shape[1] != 2:
        raise ValueError("mass must have nonempty shape (N, 2)")
    if sums.shape != (*mass.shape, 8) or cross.shape != (*mass.shape, 8, 8):
        raise ValueError("sums/cross must have shapes (N, 2, 8)/(N, 2, 8, 8)")
    if (mass < 0).any():
        raise ValueError("mass must be nonnegative")
    if not np.allclose(cross, cross.swapaxes(-1, -2), rtol=1e-10, atol=1e-12):
        raise ValueError("cross must be symmetric")
    zero = mass == 0
    if np.any(sums[zero] != 0) or np.any(cross[zero] != 0):
        raise ValueError("zero mass must have zero sums and cross products")
    if (~zero).any():
        _covariance(mass[~zero], sums[~zero], cross[~zero])
    return mass, sums, cross


def _energy(vector, matrix):
    terms = np.outer(vector, vector) * matrix
    value, tolerance = float(terms.sum()), _EPS * float(np.abs(terms).sum())
    if value < -max(tolerance, 1e-10 * float(np.max(np.abs(matrix)))):
        raise ValueError("negative squared norm from inconsistent moments")
    return 0. if abs(value) <= tolerance else max(0., value)


def _mean(values):
    return None if any(value is None for value in values) else float(sum(value / len(values) for value in values))


def _target(mass, sums, cross):
    second = residual = np.zeros((8, 8))
    if mass > 0:
        second, residual = _covariance(np.asarray(mass), sums, cross)
        if residual[0, 0] > _EPS * abs(second[0, 0]):
            residual = residual - np.outer(residual[:, 0], residual[0]) / residual[0, 0]
    d2 = _energy(_DELTA, residual)
    seeds = []
    for seed in range(3):
        j = 2 + 2 * seed
        u, e0, e1 = _EYE[j + 1] - _EYE[j], _EYE[j] - _EYE[0], _EYE[j + 1] - _EYE[1]
        u2, e02, e12 = (_energy(v, residual) for v in (u, e0, e1))
        beta, a0, a1, fraction, identity, orthogonal = (None,) * 6
        if d2:
            projections = [float(v @ residual @ _DELTA) for v in (u, e0, e1)]
            beta, a0, a1 = (value / d2 for value in projections)
            if not np.isfinite([beta, a0, a1]).all():
                raise ValueError("retention projection overflowed")
            identity = abs(beta - (1 + a1 - a0))
            orthogonal = float(np.sqrt(_energy(u - beta * _DELTA, residual)))
            if e12:
                fraction = float(np.clip((projections[2] / np.sqrt(e12) / np.sqrt(d2)) ** 2, 0., 1.))
        elif mass > 0:
            orthogonal = float(np.sqrt(u2))
        seeds.append({"seed": seed, "beta": beta, "a0": a0, "a1": a1,
                      "identity_error": identity, "refreshed_error_explained_fraction": fraction,
                      "orthogonal_change_rms": orthogonal,
                      "imitation_rms": {"ordinary": float(np.sqrt(_energy(e0, second))) if mass else None,
                                        "refreshed": float(np.sqrt(_energy(e1, second))) if mass else None,
                                        "ordinary_nonaffine": float(np.sqrt(e02)) if mass else None,
                                        "refreshed_nonaffine": float(np.sqrt(e12)) if mass else None}})
    noise = {name: [float((_EYE[a] - _EYE[b]) @ residual @ _DELTA / d2) if d2 else None
                    for a, b in combinations(indices, 2)]
             for name, indices in (("ordinary", (2, 4, 6)), ("refreshed", (3, 5, 7)))}
    noise["max_abs"] = max(abs(v) for name in ("ordinary", "refreshed") for v in noise[name]) if d2 else None
    return {"mass": float(mass),
            "teacher_increment_rms": float(np.sqrt(_energy(_DELTA, second))) if mass else None,
            "nonaffine_teacher_increment_rms": float(np.sqrt(d2)) if mass else None,
            "seeds": seeds, "mean": {key: _mean([s[key] for s in seeds]) for key in _MEANS},
            "within_teacher_seed_projection_noise": noise}


def _summarize_totals(mass, sums, cross, sequences):
    if not all(np.isfinite(a).all() for a in (mass, sums, cross)):
        raise ValueError("aggregated moments overflowed")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            targets = [_target(mass[d], sums[d], cross[d]) for d in range(2)]
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("moment decomposition overflowed") from error
    return {"sequences": int(sequences), "columns": list(COLUMNS),
            "targets": targets}


def summarize(mass, sums, cross):
    """Remove affine span [1,T0] analytically, then decompose each paired change.

    Noise pairs are (seed0-seed1, seed0-seed2, seed1-seed2). A zero-weight target
    has null norms; a numerically zero nonaffine increment has null ratios.
    Pooled weights are used, never a mean of per-sequence normalized statistics.
    """
    arrays = _validate(mass, sums, cross)
    return _summarize_totals(*(a.sum(0) for a in arrays), len(arrays[0]))


def _number(value, name, minimum=None, maximum=None):
    if value is None:
        return None
    if (isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value)
            or (minimum is not None and value < minimum) or (maximum is not None and value > maximum)):
        raise ValueError(f"invalid summary value: {name}")
    return float(value)


def _gate_cell(target, numerical_error):
    try:
        mass = _number(target["mass"], "mass", 0)
        rms = _number(target["nonaffine_teacher_increment_rms"], "increment RMS", 0)
        seeds = target["seeds"]
        if len(seeds) != 3 or [s["seed"] for s in seeds] != [0, 1, 2]:
            raise ValueError("summary must contain three ordered seeds")
        values = [{key: _number(s[key], key, 0 if key.endswith("fraction") else None,
                                1 if key.endswith("fraction") else None) for key in (*_MEANS, "a0")}
                  for s in seeds]
        means = {key: _mean([s[key] for s in values]) for key in _MEANS}
        for key, mean in means.items():
            recorded = _number(target["mean"][key], key)
            if (recorded is None) != (mean is None) or (mean is not None and not np.isclose(recorded, mean)):
                raise ValueError("summary means disagree with its seeds")
        noise = target["within_teacher_seed_projection_noise"]
        pairs = [_number(v, "seed projection") for name in ("ordinary", "refreshed") for v in noise[name]]
        if len(pairs) != 6:
            raise ValueError("summary must contain six within-teacher seed differences")
        maximum = None if any(v is None for v in pairs) else max(abs(v) for v in pairs)
        recorded = _number(noise["max_abs"], "maximum seed noise", 0)
        if (recorded is None) != (maximum is None) or (maximum is not None and not np.isclose(recorded, maximum)):
            raise ValueError("summary maximum noise disagrees with its pairs")
        errors = [_number(s["identity_error"], "identity error", 0) for s in seeds]
    except (KeyError, TypeError) as error:
        raise ValueError("malformed target summary") from error
    reasons, threshold = [], max(.001, _number(10 * float(numerical_error), "material threshold", 0))
    if mass is None or mass <= 0 or rms is None or rms <= threshold:
        reasons.append("teacher increment is not material")
    if any(v is None for v in (*means.values(), maximum, *errors)):
        reasons.append("undefined retention or error geometry")
    else:
        if any(e > 1e-8 for e in errors) or any(
                s["a0"] is None or abs(s["beta"] - (1 + s["a1"] - s["a0"])) > 1e-8 for s in values):
            reasons.append("paired identity does not reconstruct")
        if means["beta"] >= .5:
            reasons.append("mean beta is not below 0.5")
        if means["a1"] >= -.5:
            reasons.append("mean a1 is not below -0.5")
        if means["refreshed_error_explained_fraction"] < .25:
            reasons.append("mean explained fraction is below 0.25")
        if 1 - means["beta"] <= 2 * maximum:
            reasons.append("retention deficit does not exceed twice seed noise")
    count = sum(all(s[key] is not None for key in _MEANS) and s["beta"] < .5 and s["a1"] < -.5
                and s["refreshed_error_explained_fraction"] >= .25 for s in values)
    if count < 2:
        reasons.append("fewer than two seeds meet all three directional criteria")
    return {"passed": not reasons, "reasons": reasons, "material_threshold": threshold,
            "individual_passes": count, "mean": means}


def evaluate_gate(cohort_summaries, numerical_error):
    """Require both targets of both cohorts; the caller verifies cohort disjointness.

    This fitting-data gate only licenses consideration of a specified experiment.
    It is not evidence of generalization, trainability, or insufficient capacity.
    """
    error = _array(numerical_error, "numerical_error")
    if error.shape != (2,) or (error < 0).any():
        raise ValueError("numerical_error must contain two nonnegative RMS values")
    if not isinstance(cohort_summaries, (list, tuple)) or len(cohort_summaries) != 2:
        raise ValueError("exactly two cohort summaries are required")
    cells = []
    for c, summary in enumerate(cohort_summaries):
        if (not isinstance(summary, dict) or summary.get("columns") != list(COLUMNS)
                or not isinstance(summary.get("targets"), list) or len(summary["targets"]) != 2):
            raise ValueError("malformed cohort summary")
        for d, target in enumerate(summary["targets"]):
            cells.append({"cohort": c, "target": d, **_gate_cell(target, error[d])})
    return {"passed": all(cell["passed"] for cell in cells), "cells": cells,
            "failures": [f"cohort {c['cohort']} target {c['target']}: {reason}"
                         for c in cells for reason in c["reasons"]]}


def bootstrap(mass, sums, cross, chain_ids, replicates=1000, seed=42):
    """Whole-chain percentile intervals, conditional on these fixed checkpoints.

    No seed models are resampled. Any undefined replicate makes that interval null;
    valid counts are retained. Bootstrap intervals do not change evaluate_gate.
    """
    arrays = _validate(mass, sums, cross)
    chains = np.asarray(chain_ids)
    if chains.shape != (len(arrays[0]),) or not np.issubdtype(chains.dtype, np.integer):
        raise ValueError("chain_ids must contain one integer per sequence")
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (replicates, seed)) or replicates < 2 or seed < 0:
        raise ValueError("replicates must be >=2 and seed nonnegative integers")
    groups, inverse = np.unique(chains, return_inverse=True)
    grouped = []
    for array in arrays:
        total = np.zeros((len(groups), *array.shape[1:]))
        np.add.at(total, inverse, array)
        grouped.append(total)
    rng = np.random.default_rng(seed)
    samples = [{key: [] for key in _MEANS} for _ in range(2)]
    for _ in range(replicates):
        counts = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
        result = _summarize_totals(*(np.tensordot(counts, a, axes=1) for a in grouped), len(chains))
        for d, target in enumerate(result["targets"]):
            for key in _MEANS:
                value = target["mean"][key]
                if value is not None:
                    samples[d][key].append(value)
    return {"replicates": int(replicates), "seed": int(seed), "chains": len(groups),
            "conditional_on_fixed_checkpoints": True,
            "targets": [{key: {"valid": len(values),
                               "ci95": np.quantile(values, [.025, .975]).tolist() if len(values) == replicates else None}
                         for key, values in target.items()} for target in samples]}
