"""Paired, row-weighted event losses and whole-chain uncertainty for a fixed probe."""
from __future__ import annotations

import hashlib

import numpy as np

ARMS = ("S", "F", "S+F", "S+permuted-F")
ENDPOINTS = ("direction_log_loss", "standardized_size_mse")
COMPARISONS = ("S_minus_S+F", "placebo_minus_S+F")
QUANTILES = (.0125, .9875)


def loss_sums(targets, predictions, masks):
    """Return counts (Q) and loss sums (Q,4,2), in mask insertion order.

    Targets contain binary direction and fitting-standardized signed size.
    Predictions contain direction logits and standardized signed-size estimates.
    Labels outside every selected mask may be missing, including censored rows.
    """
    targets = np.asarray(targets, dtype=np.float64)
    if targets.ndim != 2 or targets.shape[1] != 2 or set(predictions) != set(ARMS):
        raise ValueError("need two target columns and exactly the four probe arms")
    n = len(targets)
    selected = []
    for mask in masks.values():
        mask = np.asarray(mask)
        if mask.shape != (n,) or mask.dtype != np.bool_:
            raise ValueError("strata must be one-dimensional boolean row masks")
        selected.append(mask)
    if not selected:
        raise ValueError("at least one stratum is required")
    used = np.logical_or.reduce(selected)
    if (not np.isfinite(targets[used]).all()
            or not np.isin(targets[used, 0], (0, 1)).all()):
        raise ValueError("observed targets need finite size and binary direction")
    counts = np.array([mask.sum() for mask in selected], dtype=np.int64)
    sums = np.zeros((len(selected), len(ARMS), len(ENDPOINTS)), dtype=np.float64)
    for arm, name in enumerate(ARMS):
        pred = np.asarray(predictions[name], dtype=np.float64)
        if pred.shape != targets.shape or not np.isfinite(pred[used]).all():
            raise ValueError("every arm needs finite, row-aligned predictions")
        logit, label = pred[used, 0], targets[used, 0]
        # The signed form avoids cancellation for a correctly classified huge logit.
        ce = np.logaddexp(0., np.where(label == 1, -logit, logit))
        mse = np.square(pred[used, 1] - targets[used, 1])
        if not np.isfinite(mse).all():
            raise ValueError("nonfinite squared event error")
        losses = np.column_stack((ce, mse))
        for q, mask in enumerate(selected):
            sums[q, arm] = losses[mask[used]].sum(0, dtype=np.float64)
    return counts, sums


def _validate_chain_sums(counts, sums, strata):
    counts, sums = np.asarray(counts), np.asarray(sums, dtype=np.float64)
    if (counts.ndim != 2 or not len(counts) or counts.dtype.kind not in "iu"
            or (counts < 0).any() or counts.shape[1] != len(strata)
            or len(set(strata)) != len(strata) or not all(isinstance(s, str) for s in strata)
            or sums.shape != (*counts.shape, len(ARMS), len(ENDPOINTS))
            or not np.isfinite(sums).all() or (sums < 0).any()
            or np.any(sums[counts == 0] != 0)):
        raise ValueError("invalid whole-chain stratum counts or loss sums")
    return counts.astype(np.int64), sums


def _bootstrap_primary(count, sums, *, seed, repeats):
    """Resample the same chain indices for both comparisons and endpoints."""
    n_chains = len(count)
    total = int(count.sum())
    delta = np.stack((sums[:, 0] - sums[:, 2], sums[:, 3] - sums[:, 2]), axis=1)
    gains = delta.sum(0) / total if total else np.full((2, 2), np.nan)
    sampled = np.full((repeats, 2, 2), np.nan)
    rng, digest, zero_draws = np.random.default_rng(seed), hashlib.sha256(), 0
    for lo in range(0, repeats, 256):
        hi = min(lo + 256, repeats)
        draw = rng.integers(0, n_chains, size=(hi - lo, n_chains), dtype=np.int64)
        digest.update(draw.astype("<i8", copy=False).tobytes())
        denominator = count[draw].sum(1)
        good = denominator > 0
        zero_draws += int((~good).sum())
        values = delta[draw].sum(1)
        sampled[lo:hi][good] = values[good] / denominator[good, None, None]
    valid = total > 0 and np.count_nonzero(count) >= 2 and zero_draws == 0
    intervals = np.quantile(sampled, QUANTILES, axis=0).transpose(1, 2, 0) if valid else None
    result = {}
    for comparison, name in enumerate(COMPARISONS):
        result[name] = {
            "gain": [float(v) if np.isfinite(v) else None for v in gains[comparison]],
            "interval": intervals[comparison].tolist() if valid else [[None, None], [None, None]],
        }
    receipt = {"seed": int(seed), "repeats": int(repeats), "chains": n_chains,
               "primary_contributing_chains": int(np.count_nonzero(count)),
               "zero_population_draws": zero_draws, "draws_sha256": digest.hexdigest(),
               "quantiles": list(QUANTILES), "valid": bool(valid),
               "method": "paired whole-chain resampling; summed losses / summed row counts"}
    return result, receipt


def summarize(counts, sums, strata, *, seed=20261030, repeats=10000):
    """Summarize arrays (chains,strata) and (chains,strata,arms,endpoints).

    Rows must already have been aggregated by complete recording chain. No
    per-sequence or per-chain mean is averaged. Empty and single-chain primary
    populations cannot supply a qualifying interval.
    """
    if type(repeats) is not int or repeats < 2:
        raise ValueError("at least two bootstrap repeats are required")
    counts, sums = _validate_chain_sums(counts, sums, strata)
    totals = counts.sum(0)
    summary = {}
    for q, name in enumerate(strata):
        loss = sums[:, q].sum(0) / totals[q] if totals[q] else None
        summary[name] = {"count": int(totals[q]),
                         "chains": int(np.count_nonzero(counts[:, q])),
                         "losses": {arm: loss[k].tolist() if loss is not None else [None, None]
                                    for k, arm in enumerate(ARMS)}}
    if "quiet_class3" in strata:
        q = strata.index("quiet_class3")
        primary, bootstrap = _bootstrap_primary(counts[:, q], sums[:, q], seed=seed, repeats=repeats)
    else:
        primary, bootstrap = {}, {"valid": False, "reason": "missing quiet_class3 stratum"}
    return {"arms": list(ARMS), "endpoints": list(ENDPOINTS), "strata": summary,
            "primary": primary, "bootstrap": bootstrap}


def _finite(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and bool(np.isfinite(value))


def decision(reports):
    """Apply the frozen two-cohort gate; missing evidence fails closed."""
    endpoints = {}
    for k, endpoint in enumerate(ENDPOINTS):
        checks = {}
        for cohort in ("B", "holdout"):
            report = reports.get(cohort, {})
            checks[f"{cohort}_bootstrap_valid"] = report.get("bootstrap", {}).get("valid") is True
            for name in COMPARISONS:
                comparison = report.get("primary", {}).get(name, {})
                gains = comparison.get("gain", [None, None])
                bounds = comparison.get("interval", [[None, None], [None, None]])
                gain, lower = gains[k], bounds[k][0]
                checks[f"{cohort}_{name}_positive"] = _finite(gain) and gain > 0
                checks[f"{cohort}_{name}_lower_positive"] = _finite(lower) and lower > 0
            overall = report.get("strata", {}).get("all", {}).get("losses", {})
            baseline, candidate = overall.get("S", [None, None])[k], overall.get("S+F", [None, None])[k]
            checks[f"{cohort}_all_row_nonnegative"] = (
                _finite(baseline) and _finite(candidate) and baseline >= candidate)
        endpoints[endpoint] = {"passed": bool(all(checks.values())), "checks": checks}
    return {"passed": any(value["passed"] for value in endpoints.values()), "endpoints": endpoints}
