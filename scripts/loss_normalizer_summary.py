"""Signed aggregates and batch-resampling summaries for the normalization audit."""
import numpy as np


def directional_summary(local, fixed, blocks):
    """Fit one positive common scale after aggregation, shared by every block."""
    local, fixed = np.asarray(local, np.float64), np.asarray(fixed, np.float64)
    denominator = float(fixed @ fixed)
    scale = max(0., float(local @ fixed) / denominator) if denominator else 0.
    values = {}
    for name, (a, b) in {"all": (0, len(local)), **blocks}.items():
        x, y = local[a:b], fixed[a:b]
        nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
        raw = float(np.linalg.norm(x - y))
        adjusted = float(np.linalg.norm(x - scale * y))
        values[name] = {"local_norm": nx, "fixed_norm": ny, "raw_difference": raw,
                        "raw_relative": raw / ny if ny else None,
                        "adjusted_difference": adjusted,
                        "adjusted_relative": adjusted / ny if ny else None,
                        "cosine": float(np.clip((x @ y) / (nx * ny), -1, 1)) if nx and ny else None}
    return {"common_scale": scale, "blocks": values}


def cohort_summaries(local, fixed, blocks):
    if local.shape != fixed.shape or local.ndim != 2 or len(local) < 4 or len(local) % 2:
        raise ValueError("use equal nonempty vectors from an even number of at least four batches")
    if not np.isfinite(local).all() or not np.isfinite(fixed).all():
        raise ValueError("gradient vectors must be finite")
    midpoint = len(local) // 2
    return {name: directional_summary(local[s].mean(0), fixed[s].mean(0), blocks)
            for name, s in (("all", slice(None)), ("first_half", slice(None, midpoint)),
                            ("second_half", slice(midpoint, None)))}


def bootstrap_ranges(local, fixed, blocks, draws=1000, seed=20261029):
    """Whole-batch resampling via Gram matrices; never allocate draws x parameters."""
    if local.shape != fixed.shape or local.ndim != 2 or not len(local) or draws < 1:
        raise ValueError("use matching batch-gradient matrices and positive draws")
    n = len(local)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws) / n

    def quadratic(left, right):
        return np.einsum("bi,ij,bj->b", weights, left @ right.T, weights)

    fixed_norm = quadratic(fixed, fixed)
    scale = np.maximum(0., np.divide(quadratic(local, fixed), fixed_norm,
                                    out=np.zeros(draws), where=fixed_norm > 0))
    ranges = {}
    for name, (a, b) in {"all": (0, local.shape[1]), **blocks}.items():
        x, y = local[:, a:b], fixed[:, a:b]
        xx, yy, xy = quadratic(x, x), quadratic(y, y), quadratic(x, y)
        valid = yy > 0
        residual = np.maximum(0., xx - 2 * scale * xy + scale ** 2 * yy)
        relative = np.sqrt(residual[valid] / yy[valid])
        ranges[name] = {"valid_draws": int(valid.sum()),
                        "adjusted_relative_p025_p50_p975": np.percentile(relative, [2.5, 50, 97.5]).tolist()
                        if len(relative) else None}
    return {"draws": draws, "seed": seed, "unit": "whole 128-sequence batch",
            "interpretation": "resampling range conditional on these batches, not an independent validation interval",
            "blocks": ranges}


def screening_decision(cohorts, repeat_errors):
    passed = []
    for block in cohorts["all"]["blocks"]:
        if block != "inp" and not block.startswith("rnns."):
            continue
        requirements = []
        for name, threshold in (("all", .05), ("first_half", .025), ("second_half", .025)):
            value = cohorts[name]["blocks"][block]
            relative = value["adjusted_relative"]
            requirements.append(relative is not None and relative >= threshold
                                and value["adjusted_difference"] > 1e-6
                                and value["adjusted_difference"] > 100 * repeat_errors[block])
        if all(requirements):
            passed.append(block)
    return {"screen_pass": bool(passed), "qualifying_blocks": passed,
            "scope": "Only the early checkpoint can authorize a matched training screen."}
