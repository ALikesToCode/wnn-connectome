"""Paired chain statistics and fixed decisions for joint recurrent attention."""
from __future__ import annotations

import numpy as np

from connectome.input_prediction_metrics import shared_chain_scores

ARMS = ("attention", "instant", "base")
MODES = ("p3", "all")
BOOTSTRAP_SEED = 2026103017


def _score(values):
    return {"mean": float(np.mean(values)), "targets": np.asarray(values).tolist()}


def paired_summary(moments, chains, seeds, repeats=10_000):
    if not seeds or len(seeds) != len(moments) or len(set(seeds)) != len(seeds):
        raise ValueError("unique model seeds must match the moment array")
    observed, sampled, provenance = shared_chain_scores(
        moments, chains, repeats=repeats, seed=BOOTSTRAP_SEED)
    scores = {str(s): {arm: {mode: _score(observed[i, a, m]) for m, mode in enumerate(MODES)}
                       for a, arm in enumerate(ARMS)} for i, s in enumerate(seeds)}
    comparisons = {}
    for a, control in enumerate(ARMS[1:], 1):
        paired = observed[:, 0] - observed[:, a]
        mean_draws = (sampled[:, 0] - sampled[:, a]).mean(0)
        comparisons[control] = {
            "per_seed": [{"seed": s, **{mode: _score(paired[i, m]) for m, mode in enumerate(MODES)}}
                         for i, s in enumerate(seeds)],
            "mean": {mode: _score(paired.mean(0)[m]) for m, mode in enumerate(MODES)},
            "ci95": {mode: {"mean": np.quantile(mean_draws[m].mean(-1), [.025, .975]).tolist(),
                             "targets": np.quantile(mean_draws[m], [.025, .975], axis=0).T.tolist()}
                     for m, mode in enumerate(MODES)}}
    return {"seeds": list(seeds), "scores": scores, "comparisons": comparisons,
            "bootstrap": provenance,
            "nondegenerate": bool(np.isfinite(observed).all() and np.isfinite(sampled).all())}


def decision_gates(summary, phase, unlinked):
    if phase not in ("screen", "confirm"):
        raise ValueError("phase must be screen or confirm")
    expected = [0] if phase == "screen" else [0, 1, 2]
    checks = {"expected_seeds": summary.get("seeds") == expected and unlinked.get("seeds") == expected,
              "finite_nondegenerate": summary.get("nondegenerate") is True,
              "unlinked_finite_nondegenerate": unlinked.get("nondegenerate") is True}
    for control in ARMS[1:]:
        comparison = summary["comparisons"][control]
        means, pairs = comparison["mean"], comparison["per_seed"]
        checks[f"{control}_p3_gain"] = bool(means["p3"]["mean"] >= (.0005 if phase == "screen" else .001))
        checks[f"{control}_targets_nonnegative"] = bool(np.all(np.asarray(means["p3"]["targets"]) >= 0))
        checks[f"{control}_all_rows_guard"] = all(p["all"]["mean"] >= -.0003 for p in pairs)
        checks[f"{control}_unlinked_nonnegative"] = bool(unlinked["comparisons"][control]["mean"]["p3"]["mean"] >= 0)
        if phase == "confirm":
            checks[f"{control}_every_seed_positive"] = all(p["p3"]["mean"] > 0 for p in pairs)
            checks[f"{control}_positive_lower_ci"] = bool(comparison["ci95"]["p3"]["mean"][0] > 0)
    return {"passed": all(checks.values()), "checks": checks}
