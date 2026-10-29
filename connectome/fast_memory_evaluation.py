"""Sequence-level evaluation for the fixed error-feedback memory comparison."""
from __future__ import annotations

import numpy as np
import torch

from connectome.input_prediction_metrics import sequence_moments, shared_chain_scores

ARMS = ("delta", "memory", "base")
MODES = ("p3", "all")
BOOTSTRAP_SEED = 2026102915
BOOTSTRAP_DRAWS = 10_000


def tensor_batch(arrays, indices, device):
    """Own the selected mmap rows before transferring them to the training device."""
    return {name: torch.from_numpy(np.array(arrays[name][indices], copy=True)).to(device)
            for name in ("features", "base", "y", "p3", "mask")}


def aggregate_windows(moments, window_ids, sequence_ids):
    """Sum sampled-window contributions before resampling whole sequence chains."""
    moments, window_ids, sequence_ids = map(np.asarray, (moments, window_ids, sequence_ids))
    if (moments.shape != (3, 2, len(window_ids), 6, 2)
            or sequence_ids.ndim != 1 or not len(sequence_ids)
            or (np.diff(sequence_ids) <= 0).any()
            or window_ids.dtype.kind not in "iu" or sequence_ids.dtype.kind not in "iu"
            or not np.array_equal(np.unique(window_ids), sequence_ids)
            or not np.isfinite(moments).all()):
        raise ValueError("finite arm/mode/window moments and complete unique sequence identities required")
    indices = np.searchsorted(sequence_ids, window_ids)
    result = np.zeros((3, 2, len(sequence_ids), 6, 2), np.float64)
    for arm in range(3):
        for mode in range(2):
            np.add.at(result[arm, mode], indices, moments[arm, mode])
    return result


@torch.no_grad()
def collect_moments(arrays, models, sequence_ids, inclusion_weight, device, batch=64):
    if set(models) != {"delta", "memory"} or inclusion_weight != 2.5:
        raise ValueError("both fixed adapters and the 40/16 window inclusion weight are required")
    for model in models.values():
        model.to(device=device, dtype=torch.float32).eval()
    blocks = []
    for start in range(0, len(arrays["ids"]), batch):
        values = tensor_batch(arrays, slice(start, start + batch), device)
        mask = values["mask"].float() * inclusion_weight
        row_weights = (values["p3"] * mask, mask)
        predictions = [values["base"] + models[arm](values["features"]) for arm in ARMS[:2]]
        predictions.append(values["base"])
        blocks.append(np.stack([np.stack([sequence_moments(values["y"], pred, weight).cpu().numpy()
                                          for weight in row_weights]) for pred in predictions]))
    return aggregate_windows(np.concatenate(blocks, axis=2), arrays["ids"], sequence_ids)


def _score(values):
    return {"mean": float(np.mean(values)), "targets": np.asarray(values).tolist()}


def summarize(moments, chains, *, repeats=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    observed, sampled, bootstrap = shared_chain_scores(np.asarray(moments)[None], chains,
                                                       repeats=repeats, seed=seed)
    observed, sampled = observed[0], sampled[0]
    scores = {arm: {mode: _score(observed[a, m]) for m, mode in enumerate(MODES)}
              for a, arm in enumerate(ARMS)}
    comparisons = {}
    for index, control in enumerate(ARMS[1:], 1):
        delta, draws = observed[0] - observed[index], sampled[0] - sampled[index]
        comparisons[control] = {
            "difference": {mode: _score(delta[m]) for m, mode in enumerate(MODES)},
            "ci95": {mode: {"mean": np.quantile(draws[m].mean(-1), [.025, .975]).tolist(),
                             "targets": np.quantile(draws[m], [.025, .975], axis=0).T.tolist()}
                     for m, mode in enumerate(MODES)}}
    return {"scores": scores, "comparisons": comparisons, "bootstrap": bootstrap,
            "nondegenerate": bool(np.isfinite(observed).all() and np.isfinite(sampled).all())}


def decision(summary):
    checks = {"finite_nondegenerate": summary.get("nondegenerate") is True}
    for control, minimum in (("base", .002), ("memory", .001)):
        comparison = summary["comparisons"][control]
        difference = comparison["difference"]
        checks[f"{control}_p3_gain"] = bool(difference["p3"]["mean"] >= minimum)
        checks[f"{control}_positive_lower_ci"] = bool(comparison["ci95"]["p3"]["mean"][0] > 0)
        checks[f"{control}_target_floor"] = bool(np.all(np.asarray(difference["p3"]["targets"]) >= -.0005))
        checks[f"{control}_all_rows_nonnegative"] = bool(difference["all"]["mean"] >= 0)
    return {"passed": all(checks.values()), "checks": checks}


def joint_decision(summaries):
    if set(summaries) != {"eval0", "eval1"}:
        raise ValueError("both fixed evaluation cohorts are required")
    gates = {role: decision(summary) for role, summary in summaries.items()}
    return {"passed": all(gate["passed"] for gate in gates.values()), "cohorts": gates}


def finite_json(value):
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [finite_json(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
