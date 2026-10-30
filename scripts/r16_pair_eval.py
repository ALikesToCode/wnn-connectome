"""Evaluate the predeclared R16 equal raw-output pair; never fit blend weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from connectome.data import WARMUP, Split
from connectome.metric import predict_split
from connectome.train import RUNS, git_sha
from scripts.followup_eval import (load_run, moments, select_cohorts, sha256,
                                   summary, validate_outputs, write_report)
from scripts.layer_probe import bootstrap


RUN_NAMES = {
    "ens6": "r16_ens6_s2_validA",
    "la16": "ft_gru_la16e6_vA_la5",
    "reference": "ftA_ens6base_ENS6_a0.5_s0",
}


def equal_raw_pair(first, second):
    """Match the export: average FP32 predictions before metric clipping."""
    first, second = np.asarray(first, np.float32), np.asarray(second, np.float32)
    if (first.shape != second.shape or first.ndim != 3 or first.shape[-1] != 2
            or not first.shape[0] or not first.shape[1]):
        raise ValueError("members need matching nonempty (N,T,2) predictions")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("member predictions must be finite")
    return np.float32(.5) * first + np.float32(.5) * second


def qualification(scores, ci95):
    """Apply the quality gate frozen in RESEARCH_20261030_CPU_BUDGET.md."""
    base, pair = scores["ens6"], scores["pair"]
    best = max(RUN_NAMES, key=lambda name: scores[name]["masked"]["wp"])
    gains = {
        "masked_vs_best": pair["masked"]["wp"] - scores[best]["masked"]["wp"],
        "masked_vs_ens6": pair["masked"]["wp"] - base["masked"]["wp"],
        "t0_vs_ens6": pair["masked"]["t0"] - base["masked"]["t0"],
        "t1_vs_ens6": pair["masked"]["t1"] - base["masked"]["t1"],
        "all_rows_vs_ens6": pair["all_rows"]["wp"] - base["all_rows"]["wp"],
        "unlinked_vs_ens6": pair["unlinked"]["wp"] - base["unlinked"]["wp"],
        "holdout_vs_ens6": pair["holdout_p3"]["wp"] - base["holdout_p3"]["wp"],
    }
    if not np.isfinite([*gains.values(), *ci95]).all() or len(ci95) != 2 or ci95[0] > ci95[1]:
        raise ValueError("finite scores and an ordered two-sided interval are required")
    checks = {
        "best_single_gain_at_least_0.0002": gains["masked_vs_best"] >= .0002,
        "both_targets_nonnegative": min(gains["t0_vs_ens6"], gains["t1_vs_ens6"]) >= 0,
        "all_rows_nonnegative": gains["all_rows_vs_ens6"] >= 0,
        "unlinked_nonnegative": gains["unlinked_vs_ens6"] >= 0,
        "holdout_loss_at_most_0.0003": gains["holdout_vs_ens6"] >= -.0003,
        "chain_ci_lower_positive": ci95[0] > 0,
    }
    return {"passed": all(checks.values()), "best_single": best, "gains": gains, "checks": checks}


def collect_cohort(split, ids, models, device, proxy=None):
    """Keep two raw members for mixing, with bounded-memory metric reduction."""
    values, members = {}, {}
    labels = mask = None
    for name, model in models.items():
        print(f"predict {name}: {len(ids)} sequences", flush=True)
        pred, current_labels, current_mask = predict_split(model, split, ids, device, batch=32)
        if labels is None:
            labels, mask = current_labels, current_mask
        elif not np.array_equal(labels, current_labels) or not np.array_equal(mask, current_mask):
            raise ValueError("member prediction rows do not align")
        pred = pred[:, WARMUP:]
        if name in ("ens6", "la16"):
            members[name] = pred
        weights = ({"holdout_p3": proxy[:, WARMUP:]} if proxy is not None else
                   {"masked": mask[:, WARMUP:], "all_rows": np.ones(mask[:, WARMUP:].shape, bool)})
        values[name] = {key: moments(pred, labels[:, WARMUP:], weight) for key, weight in weights.items()}
    mixed = equal_raw_pair(members["ens6"], members["la16"])
    values["pair"] = {key: moments(mixed, labels[:, WARMUP:], weight) for key, weight in weights.items()}
    return values


def evaluate(out):
    validate_outputs(out, save_moments=True)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.3, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    valid, train = Split("valid"), Split("train", "P3")
    chain_path = RUNS / "probes/chain_ids_m2.npy"
    cohorts = select_cohorts(np.load(chain_path, allow_pickle=False), train.n, valid.n)
    models, metadata = {}, {}
    for key, name in RUN_NAMES.items():
        models[key], metadata[key] = load_run(name, device)
    valid_values = collect_cohort(valid, cohorts["evaluated_ids"], models, device)
    holdout = cohorts["holdout_ids"]
    holdout_values = collect_cohort(train, holdout, models, device, np.asarray(train.Pa.mm[holdout], np.float32))
    scores, arrays, keys = {}, dict(cohorts), {}
    for name in (*RUN_NAMES, "pair"):
        values = {**valid_values[name], **holdout_values[name]}
        keys[name] = {kind: f"{name}_{kind}" for kind in values}
        arrays.update({keys[name][kind]: value for kind, value in values.items()})
        scores[name] = {kind: summary(value) for kind, value in values.items()}
        scores[name]["unlinked"] = summary(values["masked"][cohorts["unlinked_mask"]])
    comparisons = {
        name: bootstrap(valid_values[name]["masked"], valid_values["pair"]["masked"],
                        cohorts["evaluated_chain_ids"], seed=42, repeats=1000)
        for name in ("ens6", "reference")
    }
    sources = [*sorted(Path("connectome").glob("*.py")), Path(__file__),
               Path("scripts/followup_eval.py"), Path("scripts/layer_probe.py"),
               Path("RESEARCH_20261030_CPU_BUDGET.md")]
    report = {
        "git": git_sha(), "precision": "FP32, TF32 disabled", "weights": [.5, .5],
        "semantics": "raw weighted sum before metric clipping", "runs": RUN_NAMES,
        "models": metadata, "scores": scores, "chain_ci95": comparisons,
        "quality_gate": qualification(scores, comparisons["ens6"]),
        "source_sha256": {str(path): sha256(path) for path in sources},
        "chain_sha256": sha256(chain_path), "moments_artifact": {"runs": keys},
        "counts": {"B": len(cohorts["evaluated_ids"]), "unlinked_B": int(cohorts["unlinked_mask"].sum()),
                   "holdout": len(holdout)},
        "limitations": ["B and train holdout have prior research exposure.",
                        "Known chain exclusions do not remove every dependence.",
                        "P3 weights proxy the train holdout's unavailable scoring mask.",
                        "Current initializer metadata and hashes cannot prove historical teacher lineage.",
                        "Quality pass alone does not establish official runtime or a production replacement."],
    }
    write_report(out, report, arrays)
    print(json.dumps({key: report[key] for key in ("scores", "chain_ci95", "quality_gate")}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.out)


if __name__ == "__main__":
    main()
