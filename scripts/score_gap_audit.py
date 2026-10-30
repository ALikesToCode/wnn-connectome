"""Run the fixed score-gap audit and causal specialist-gate screen."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from connectome.data import WARMUP, Prefetcher, Split, holdout_split
from connectome.error_gate import affine_error, apply_gate, causal_features, fit_gate
from connectome.input_prediction_metrics import scores_from_moments
from connectome.metric import weighted_pearson
from connectome.train import VALID_B
from scripts.student_anatomy import load
from tools.utils import weighted_pearson as reference_pearson

NAMES = ("hardctl_s0", "hard25_s0")
ARMS = ("base", "constant", "gate", "hard", "label_informed")
QS = np.array([.125433, .241330, .468536, .656868])


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


@torch.no_grad()
def collect(split, ids, models):
    result = {name: [] for name in ("features", "y", "p0", "p1", "weight", "sequence")}
    batches = [ids[start:start + 8] for start in range(0, len(ids), 8)]
    for batch_ids, (x, y, mask, p3) in zip(batches, Prefetcher(split, batches, with_p=True, reuse=True)):
        gx = x.cuda()
        predictions = []
        for model in models:
            state, parts = None, []
            for start in range(0, x.shape[1], 1000):
                p, state = model(gx[:, start:start + 1000], state)
                parts.append(p.cpu().numpy())
            predictions.append(np.concatenate(parts, axis=1))
        for j, seq in enumerate(batch_ids):
            select = np.arange(x.shape[1]) >= WARMUP
            weight = p3[j].numpy() if split.dir.name == "train" else mask[j].numpy().astype(np.float32)
            select &= weight > 0
            p0, p1 = predictions[0][j], predictions[1][j]
            result["features"].append(causal_features(x[j].numpy(), p0, p1)[select])
            for name, value in (("y", y[j].numpy()), ("p0", p0), ("p1", p1), ("weight", weight)):
                result[name].append(value[select].copy())
            result["sequence"].append(np.full(select.sum(), seq, np.int32))
    return {name: np.concatenate(parts) for name, parts in result.items()}


def moments(y, p, row_weight, group, count):
    y = np.clip(np.asarray(y, np.float32), -2, 2).astype(np.float64)
    p = np.clip(np.asarray(p, np.float32), -2, 2).astype(np.float64)
    w = np.abs(y) * row_weight[:, None]
    out = np.empty((count, 6, 2))
    for k in range(2):
        values = (w[:, k], w[:, k] * y[:, k], w[:, k] * p[:, k],
                  w[:, k] * y[:, k]**2, w[:, k] * p[:, k]**2, w[:, k] * y[:, k] * p[:, k])
        for j, value in enumerate(values):
            out[:, j, k] = np.bincount(group, value, minlength=count)
    return out


def paired_intervals(all_moments, chains):
    unique, group = np.unique(chains, return_inverse=True)
    sums = np.zeros((len(ARMS), len(unique), 6, 2))
    for arm in range(len(ARMS)):
        np.add.at(sums[arm], group, all_moments[arm])
    draws = np.random.default_rng(2026103018).integers(0, len(unique), (10000, len(unique)))
    counts = np.zeros(draws.shape)
    np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
    sampled = np.stack([scores_from_moments((counts @ arm.reshape(len(unique), 12)).reshape(-1, 6, 2))
                        for arm in sums[:3]])
    intervals = {name: np.quantile((sampled[2] - sampled[i]).mean(-1), [.025, .975]).tolist()
                 for i, name in enumerate(ARMS[:2])}
    return intervals, {"draws": 10000, "seed": 2026103018, "chains": len(unique),
                       "draws_sha256": hashlib.sha256(draws.astype('<i8').tobytes()).hexdigest()}


def error_audit(data, classes):
    records = []
    for k in range(2):
        y, p = data["y"][:, k], data["p0"][:, k]
        result, residual, weight = affine_error(y, p, data["weight"])
        result["prediction_clipped_row_fraction"] = float((np.abs(p) > 2).mean())
        result["target_clipped_row_fraction"] = float((np.abs(y) > 2).mean())
        result["classes"] = {}
        for c in range(4):
            selected = classes == c
            result["classes"][str(c)] = {
                "weight_share": float(weight[selected].sum() / weight.sum()),
                "affine_error_share": float((weight[selected] * residual[selected]**2).sum()
                                            / (weight * residual**2).sum()),
            }
        result["metric_reference_error"] = abs(weighted_pearson(y, p) - reference_pearson(y, p))
        result["perfect_label_score"] = reference_pearson(y, np.clip(y, -2, 2))
        result["negative_label_score"] = reference_pearson(y, -np.clip(y, -2, 2))
        records.append(result)
    return records


def evaluate(data, fitted, ids, classes):
    p0, p1 = np.clip(data["p0"], -2, 2), np.clip(data["p1"], -2, 2)
    y, delta = np.clip(data["y"], -2, 2), p1 - p0
    routed, gates = apply_gate(fitted, data["features"], p0, p1)
    oracle = np.clip(np.divide(y - p0, delta, out=np.zeros_like(p0), where=delta != 0), 0, 1)
    predictions = (p0, p0 + fitted["blend"] * delta, routed, p1, p0 + oracle * delta)
    group = np.searchsorted(ids, data["sequence"])
    all_moments, class_moments, scores, class_scores = [], [], {}, {}
    for name, p in zip(ARMS, predictions):
        m = moments(y, p, data["weight"], group, len(ids))
        mc = moments(y, p, data["weight"], classes, 4)
        all_moments.append(m)
        class_moments.append(mc)
        scores[name] = scores_from_moments(m.sum(0)).tolist()
        class_scores[name] = scores_from_moments(mc).tolist()
    usage = {"mean": gates.mean(0, dtype=np.float64).tolist(),
             "fraction_above_half": (gates > .5).mean(0).tolist(),
             "fraction_zero": (gates == 0).mean(0).tolist()}
    return {"scores": scores, "class_scores": class_scores, "gate_usage": usage,
            "rows": len(y), "sequences": len(ids)}, np.stack(all_moments), np.stack(class_moments)


def gate_decision(valid, hold, intervals):
    checks = {}
    for control in ARMS[:2]:
        gain = np.array(valid["scores"]["gate"]) - valid["scores"][control]
        checks[f"{control}_mean_gain"] = bool(gain.mean() >= .001)
        checks[f"{control}_target_gains"] = bool((gain >= 0).all())
        checks[f"{control}_positive_interval"] = bool(intervals[control][0] > 0)
        checks[f"{control}_holdout"] = bool(np.mean(hold["scores"]["gate"]) >= np.mean(hold["scores"][control]))
    checks["class3"] = bool(np.mean(valid["class_scores"]["gate"][3]) >= np.mean(valid["class_scores"]["base"][3]))
    checks["finite"] = bool(np.isfinite([*valid["scores"].values(), *hold["scores"].values()]).all())
    return {"passed": all(checks.values()), "checks": checks}


def source_receipt():
    names = ["RESEARCH_20261030_SCORE_GAP.md", "connectome/error_gate.py", __file__,
             "scripts/student_anatomy.py", "connectome/model.py", "connectome/data.py",
             "connectome/input_prediction_metrics.py", "connectome/metric.py", "tools/utils.py",
             "runs/probes/chain_ids_m2.npy", "runs/r12_input_pretraining/cohort.json"]
    names += [f"runs/{name}/{file}" for name in (*NAMES, "gru128_ens6_e6") for file in ("last.pt", "meta.json")]
    return {str(Path(name)): digest(name) for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/score_gap_20261030"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    if (args.out / "fit.json").exists() or (args.out / "result.json").exists():
        raise FileExistsError("preserve the existing fit/evaluation; no repeated screen")
    integrity = json.loads((args.out / "integrity.json").read_text())
    assert integrity["passed"] and integrity["source_sha256"] == digest("scripts/score_gap_integrity.py")
    for name, expected in integrity["streaming"]["export_sha256"].items():
        assert digest(name) == expected, "streaming export changed"
    started, sources = time.monotonic(), source_receipt()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train, valid = Split("train", "P3"), Split("valid", "P3")
    full_hold = np.sort(holdout_split(train.n, 400, seed=0)[1])
    reserved = json.loads(Path("runs/r12_input_pretraining/cohort.json").read_text())["reserved_ids"]
    hold = np.setdiff1d(full_hold, reserved)
    assert len(hold) == 200 and not np.intersect1d(hold, reserved).size
    b = np.sort(VALID_B)
    chains = np.load("runs/probes/chain_ids_m2.npy")
    assert chains.shape == (train.n + valid.n,)
    a0 = np.setdiff1d(np.arange(valid.n), b)
    forbidden = np.r_[chains[train.n + b], chains[full_hold]]
    a = a0[~np.isin(chains[train.n + a0], forbidden)]
    assert not np.intersect1d(chains[train.n + a], forbidden).size
    partition = {"fit_A": a.tolist(), "B": b.tolist(), "holdout": hold.tolist(),
                 "purged_A": np.setdiff1d(a0, a).tolist(), "excluded_reserved": reserved,
                 "known_chain_disjoint": True}
    save_json(args.out / "partitions.json", partition)
    models = [load(name, torch.device("cuda")) for name in NAMES]
    fit_data = collect(valid, a, models)
    fitted = fit_gate(*(fit_data[name] for name in ("features", "y", "p0", "p1", "weight")))
    save_json(args.out / "fit.json", {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in fitted.items()})
    print(json.dumps({"phase": "fit", "sequences": len(a), "rows": len(fit_data["y"]),
                      "blend": fitted["blend"].tolist(), "fit_sha256": digest(args.out / "fit.json")}), flush=True)
    del fit_data
    reports, archives = {}, {}
    for label, split, ids, offset in (("B", valid, b, train.n), ("holdout", train, hold, 0)):
        data = collect(split, ids, models)
        tick = np.load(f"runs/probes/{split.dir.name}_tick.npy")
        classes = np.argmin(np.abs(tick[:, None] - QS), axis=1)[data["sequence"]]
        report, mom, cmom = evaluate(data, fitted, ids, classes)
        if label == "B":
            report["error_audit"] = error_audit(data, classes)
            intervals, bootstrap = paired_intervals(mom, chains[offset + ids])
            report["intervals"], report["bootstrap"] = intervals, bootstrap
        reports[label] = report
        archives.update({f"{label}_moments": mom, f"{label}_class_moments": cmom,
                         f"{label}_ids": ids, f"{label}_chains": chains[offset + ids]})
        print(json.dumps({"phase": label, "scores": report["scores"], "gate_usage": report["gate_usage"]}), flush=True)
        del data
    decision = gate_decision(reports["B"], reports["holdout"], reports["B"]["intervals"])
    assert source_receipt() == sources, "source bytes changed during the experiment"
    with (args.out / "moments.npz").open("xb") as stream:
        np.savez_compressed(stream, **archives, arms=ARMS)
    result = {"decision": decision, "reports": reports, "sources": sources,
              "integrity_sha256": digest(args.out / "integrity.json"),
              "fit_sha256": digest(args.out / "fit.json"), "moments_sha256": digest(args.out / "moments.npz"),
              "partition_sha256": digest(args.out / "partitions.json"), "seconds": time.monotonic() - started}
    save_json(args.out / "result.json", result)
    print(json.dumps({"decision": decision, "seconds": result["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
