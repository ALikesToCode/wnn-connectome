"""Run synthetic nested-plan, lineage and global-metric checks without training.

PYTHONPATH=. python scripts/pipeline_preflight.py --out runs/pipeline_preflight.json
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from connectome.data import WARMUP
from connectome.pipeline_isolation import (
    FIT_ROLES,
    Artifact,
    FrozenRecipe,
    MetricMoments,
    PipelineRun,
    make_nested_plans,
)


def run_preflight(root):
    """Exercise the same public guard interfaces that future trainers must use."""
    root = Path(root)
    plans = make_nested_plans(np.repeat(np.arange(8), 2), seed=342)
    recipe = FrozenRecipe.create({"stages": {r: "fit" for r in FIT_ROLES},
                                  "checkpoint_policy": "fixed_final", "student_epochs": 6})
    rng = np.random.default_rng(342)
    y = rng.uniform(-3, 3, (16, WARMUP + 5, 2))
    predictions = y + rng.normal(size=y.shape)
    masks = rng.random(y.shape[:2]) > 0.4
    fold_moments, receipts, rejection_count = [], [], 0
    for index, plan in enumerate(plans):
        for inner in (0, 1):
            run = PipelineRun(plan, recipe, inner_fold=inner)
            for role in FIT_ROLES:
                run.guard_fit(role, run.fit_ids)
                try:
                    run.guard_fit(role, plan.inner_folds[inner].selection_ids)
                except ValueError:
                    rejection_count += 1
                else:
                    raise AssertionError("inner-selection chains were accepted for fitting")
        run = PipelineRun(plan, recipe)
        parents = ()
        for role in ("teacher", "teacher_targets", *[r for r in FIT_ROLES if r != "teacher"]):
            path = root / f"fold{index}_{role}.bin"
            path.write_bytes(f"synthetic fold {index}: {role}".encode())
            target = role == "teacher_targets"
            ancestor = parents if role in ("teacher_targets", "student") else ()
            item = Artifact.create(role, role, path, plan=plan, recipe=recipe,
                                   fit_ids=() if target else plan.fit_ids,
                                   input_ids=plan.fit_ids if target else (), parents=ancestor)
            run.register(item)
            if role in ("teacher", "teacher_targets"):
                parents = ((item.name, item.sha256),)
        try:
            run.evaluate_outer(predictions[list(plan.outer_ids)],
                               lambda ids: (_ for _ in ()).throw(AssertionError("early target read")))
        except ValueError:
            rejection_count += 1
        else:
            raise AssertionError("outer labels were opened before locking")
        run.lock()
        fold_moments.append(run.evaluate_outer(
            predictions[list(plan.outer_ids)], lambda ids: (y[list(ids)], masks[list(ids)])))
        receipts.append(run.receipt())
    pooled = MetricMoments.pool(fold_moments)
    direct = MetricMoments.from_predictions(y, predictions, masks)
    np.testing.assert_allclose(pooled.sums, direct.sums, atol=1e-10, rtol=1e-12)
    return {"status": "PASS", "scope": "synthetic only; no production trainer or dataset was evaluated",
            "outer_folds": 2, "inner_folds": 2, "expected_rejections": rejection_count,
            "pooled_rows": pooled.rows, "pooled_scores": pooled.scores(), "fold_receipts": receipts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="connectome-pipeline-preflight-") as root:
        report = run_preflight(root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "fold_receipts"}))


if __name__ == "__main__":
    main()
