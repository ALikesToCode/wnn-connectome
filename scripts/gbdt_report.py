"""Exact competition-metric evaluation of persisted float16 G1 predictions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from connectome.metric import weighted_pearson


def valid_halves(n: int) -> tuple[np.ndarray, np.ndarray]:
    perm = np.random.default_rng(123).permutation(n)
    return np.sort(perm[:n // 2]), np.sort(perm[n // 2:])


def gather(data: Path, indices: np.ndarray, scored: bool, output_name: str = "G1"):
    arrays = {name: np.load(data / f"{output_name if name == 'G1' else name}.npy", mmap_mode="r")
              for name in ("Y", "G1", "T12", "M")}
    counts = []
    for i in indices:
        count = int(arrays["M"][i, 99:].sum()) if scored else arrays["Y"].shape[1] - 99
        counts.append(count)
    result = {name: np.empty((sum(counts), 2), np.float32) for name in ("Y", "G1", "T12")}
    pos = 0
    for i, count in zip(indices, counts):
        mask = np.asarray(arrays["M"][i, 99:]) if scored else slice(None)
        for name, dest in result.items():
            dest[pos:pos + count] = arrays[name][i, 99:][mask]
        pos += count
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("nonfinite predictions or labels during evaluation")
    return result


def score(y: np.ndarray, p: np.ndarray) -> dict:
    targets = [weighted_pearson(y[:, k], p[:, k]) for k in range(2)]
    return {"t0": targets[0], "t1": targets[1], "wp": float(np.mean(targets))}


def evaluate(data: Path, output_name: str = "G1") -> dict:
    n = np.load(data / "Y.npy", mmap_mode="r").shape[0]
    result = {}
    for half, idx in zip(("A", "B"), valid_halves(n)):
        a = gather(data, idx, scored=True, output_name=output_name)
        res = {"sequences": len(idx), "scored_rows": len(a["Y"]),
               "G1": score(a["Y"], a["G1"]), "T12": score(a["Y"], a["T12"]), "blends": []}
        for j in range(11):
            w = j / 20
            p = w * a["G1"] + (1 - w) * a["T12"]
            res["blends"].append({"w": w, **score(a["Y"], p)})
        result[half] = res
    del a, p
    all_b = gather(data, valid_halves(n)[1], scored=False, output_name=output_name)
    result["B_all_rows"] = {"rows": len(all_b["Y"]), **score(all_b["Y"], all_b["G1"])}
    return result


def write_report(run: Path, metadata: dict, results: dict, report_path: Path | None = None) -> None:
    b = results["B"]
    best = max(b["blends"], key=lambda r: r["wp"])
    delta = best["wp"] - b["T12"]["wp"]
    lines = ["# G1 gradient-boosted-tree teacher", "",
             (f"B: G1 **{b['G1']['wp']:.8f}**, T12 **{b['T12']['wp']:.8f}**; "
             f"best grid blend **{best['wp']:.8f}** at w={best['w']:.2f} "
             f"(delta **{delta:+.8f}**)."),
             f"The blend {'beats' if delta > 0 else 'does not beat'} T12 on B.", "",
             ("The weight is selected on B from the requested grid; this is an in-sample blend "
             "selection result, not a new untouched-holdout estimate. A is a sanity check. "
             "Neither validation half was used to select features, tree settings, rounds, "
             "sampling, or stopping. Supplied P3 and T12 are taken as given; their upstream "
             "training provenance is not independently certified here."), "",
             "## Features and training", "",
             ("365 features: all 112 raw columns and 112 first differences; 120 temporal "
             "features (EMA of level and absolute first difference at half-lives 5, 50, 500 "
             "for 12 within-instrument group means and each a0-a7); 20 event features "
             "(log age and inclusive rolling counts over 32, 128, 512, 2048 rows for i0/i1 "
             "price changes and trade-volume changes); log step. Columns are identifiers, "
             "not assumed depth levels. No fitted scaler or validation-derived feature."), "",
             ("Features reset per sequence and use only rows through t. Warm-up rows 0-98 "
             "update feature state. Predictions use features from the latest i0 price event "
             "(row 0 before the first event) and are held until the next event. Training "
             "samples use the same causal event anchor. No target quantum or target-derived "
             "scale is used as a feature."), "",
             ("Event holding is an approximation. Train-only audit: "
              f"{metadata['train_event_holding_exceptions']['rows']:,} adjacent rows have a target "
              "change without an i0 price change "
              f"({metadata['train_event_holding_exceptions']['post_warmup_rows']:,} after warm-up; "
              "largest absolute target change "
              f"{metadata['train_event_holding_exceptions']['max_abs_target_change']:.8g}). "
              "These exceptions are retained, not filtered or used as features."), "",
             (f"Seed {metadata['args']['seed']}; {metadata['args']['folds']} folds by sequence; "
             f"{metadata['sampled_rows']:,} uniform sampled post-warm-up rows total "
             f"({metadata['args']['rows_per_sequence']} per sequence). Each target uses "
             "clipped labels and exact weight abs(clip(y,-2,2)) * (P3 + 0.05); no extra "
             "P3 sampling bias. Two independent CPU LightGBM regressors per fold. "
             "Fixed rounds; no validation early stopping. Train output is OOF; validation "
             "output averages all fold models, clips to [-2,2], then stores float16. "
             "T12 is used only in evaluation."), "",
             "```json", json.dumps(metadata['parameters'], indent=2), "```", "",
             "## Validation scores", "",
             ("All scores below call connectome.metric.weighted_pearson separately per target "
             "and average them. It clips both inputs to [-2,2] and weights by absolute "
             "clipped target. Mask scores use M & (step >= 99)."), "",
             "| Model / G1 weight | A t0 | A t1 | A mean WP | B t0 | B t1 | B mean WP |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    rows = [("G1", results['A']['G1'], b['G1']), ("T12", results['A']['T12'], b['T12'])]
    rows.extend((f"blend w={a['w']:.2f}", a, bb)
                for a, bb in zip(results['A']['blends'], b['blends']))
    for name, a, bb in rows:
        lines.append(f"| {name} | {a['t0']:.8f} | {a['t1']:.8f} | {a['wp']:.8f} | "
                     f"{bb['t0']:.8f} | {bb['t1']:.8f} | {bb['wp']:.8f} |")
    r = results['B_all_rows']
    lines += ["", (f"G1 on all post-warm-up B rows (mask ignored): t0={r['t0']:.8f}, "
              f"t1={r['t1']:.8f}, mean WP={r['wp']:.8f}, rows={r['rows']:,}."), "",
              (f"A: {results['A']['sequences']} sequences / {results['A']['scored_rows']:,} scored rows; "
              f"B: {b['sequences']} sequences / {b['scored_rows']:,} scored rows."), "",
              "## Runtime and reproduction", "",
              (f"Elapsed: {metadata['elapsed_seconds']:.1f} s "
              f"({metadata['elapsed_seconds'] / 3600:.3f} h). "
              f"Peak process RSS: {metadata['peak_rss_gib']:.3f} GiB. "
              f"CPU thread cap: {metadata['args']['threads']}; GPU unused."), "",
              "Stage seconds: " + json.dumps(metadata['stage_seconds'], sort_keys=True), "",
              "Versions: " + json.dumps(metadata['versions'], sort_keys=True), "",
              "```bash", metadata['command'], "```", "",
              ("Use a fresh --run-dir and --output-name to repeat without overwriting outputs. "
              "Input data and software versions must match for reproducibility. "
              "See metadata.json, metrics.json, sequence_folds.npy, sample_rows.npy, "
              "feature_names.json, and fold_*_t*.txt for the audit trail. "
              "Prediction files are float16 .npy memmaps finalized from .tmp paths only "
              "after all rows pass finite/coverage checks."), ""]
    lines += [f"Audit directory: {run}", ""]
    report = report_path if report_path is not None else run / "report.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines))
