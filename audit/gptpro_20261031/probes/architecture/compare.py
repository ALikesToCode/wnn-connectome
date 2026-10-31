"""Compare matched post-FT recipes; bootstrap the MEAN of per-seed score differences.

No prediction averaging, no independent resampling of arms or seeds, and no
interpretation of conditional chain intervals as correcting historical selection.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_probes.evidence_core import score_moments
from architecture.evaluation import split_halves


def paired_delta(candidate, baseline):
    """Both are (seeds, sequences, 6, 2); return per-seed, per-target deltas."""
    return score_moments(np.asarray(candidate).sum(1))-score_moments(np.asarray(baseline).sum(1))


def chain_interval(candidate, baseline, chains, draws=10000, seed=2201):
    c, b = np.asarray(candidate), np.asarray(baseline)
    groups, inverse = np.unique(chains, return_inverse=True)
    cg, bg = np.zeros((len(c), len(groups), 6, 2)), np.zeros((len(b), len(groups), 6, 2))
    for i in range(len(c)):
        np.add.at(cg[i], inverse, c[i])
        np.add.at(bg[i], inverse, b[i])
    rng, output = np.random.default_rng(seed), []
    for start in range(0, draws, 128):
        count = min(128, draws-start)
        repeats = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=count)
        # Identical chain weights for every seed and arm; average recipe scores.
        cm = np.einsum("dg,sgkt->sdkt", repeats, cg)
        bm = np.einsum("dg,sgkt->sdkt", repeats, bg)
        values = (score_moments(cm)-score_moments(bm)).mean(axis=(0, 2))
        output.extend(values.tolist())
    return np.quantile(output, [.025, .975]).tolist()


def load_run(path):
    path = Path(path)
    report = json.loads((path/"report.json").read_text())
    with np.load(path/"valid_moments.npz", allow_pickle=False) as f:
        valid = {k: f[k] for k in f.files}
    with np.load(path/"train_holdout_moments.npz", allow_pickle=False) as f:
        train = {k: f[k] for k in f.files}
    return {"report": report, "valid": valid, "train": train, "path": str(path)}


def validate_pairs(runs):
    if "base" not in runs or "unsigned" not in runs or not set(runs) <= {"base", "unsigned", "signed"}:
        raise ValueError("BASE and UNSIGNED are required; SIGNED is optional only at confirmation")
    n = len(runs["base"])
    if n not in (1, 3) or any(len(v) != n for v in runs.values()):
        raise ValueError("supply one matched seed for screen or three for confirmation")
    if n == 1 and "signed" not in runs:
        raise ValueError("initial registered screen requires all three arms")
    seeds, objectives = [], []
    for i in range(n):
        reference = runs["base"][i]
        ref = reference["report"]["training_metadata"]
        prior = ref.get("initializer_metadata", {})
        if (ref.get("candidate_eligible") is not True or prior.get("candidate_eligible") is not True
                or ref.get("arguments", {}).get("training_split") != "valid-a"
                or prior.get("arguments", {}).get("training_split") != "train"):
            raise ValueError("post-FT comparison requires eligible full train continuation then identical A fine-tune")
        seeds.append(ref["arguments"]["seed"])
        objectives.append(prior["arguments"]["objective"])
        for arm in runs:
            run = runs[arm][i]
            meta = run["report"]["training_metadata"]
            ancestor = meta.get("initializer_metadata", {})
            if meta.get("candidate_eligible") is not True or ancestor.get("candidate_eligible") is not True:
                raise ValueError("an ineligible profiling/subset ancestor cannot be promoted through fine-tuning")
            for a, b in ((meta, ref), (ancestor, prior)):
                fields = ("objective", "training_split", "epochs", "batch", "chunk", "lr", "wd", "warmup_frac",
                          "row_floor", "seed", "holdout", "max_train", "max_updates", "teacher")
                if any(a["arguments"].get(k) != b["arguments"].get(k) for k in fields):
                    raise ValueError("matched optimization/objective flags differ")
                if any(a.get(k) != b.get(k) for k in ("cohort", "order_sha256", "optimizer_steps", "source_files", "data", "precision")):
                    raise ValueError("paired source/cohort/order/update/precision receipts differ")
            if ancestor["initializer"]["sha256"] != prior["initializer"]["sha256"]:
                raise ValueError("paired initializers differ")
            if meta["arguments"].get("arm") != arm or ancestor["arguments"].get("arm") != arm:
                raise ValueError("arm labels do not match saved architecture ancestry")
            if (meta["arguments"]["objective"] != "mixed" or meta["arguments"]["warmup_frac"] != .1
                    or meta["arguments"]["row_floor"] != .05 or meta["arguments"]["wd"] != 1e-4):
                raise ValueError("A fine-tune does not match the fixed protocol")
            for split in ("valid", "train"):
                for k in ("ids", "seq_ix", "chains"):
                    if k not in run[split] or not np.array_equal(run[split][k], runs["base"][0][split][k]):
                        raise ValueError("paired evaluation rows/chains differ or chain map missing")
    if len(set(seeds)) != n or len(set(objectives)) != 1:
        raise ValueError("confirmation needs distinct seeds within one fixed objective block")
    if objectives[0] not in ("mixed", "direct"):
        raise ValueError("teacher-only is a compression diagnostic, not a funded target-information candidate")
    return objectives[0]


def compare(runs, draws=10000):
    objective = validate_pairs(runs)
    n = len(runs["base"])
    reference = runs["base"][0]["valid"]
    a, b = split_halves(len(reference["ids"]))
    if not np.array_equal(reference["ids"], np.arange(len(reference["ids"]))):
        raise ValueError("full validation replay required before subcohort comparison")
    chains = reference["chains"]
    unlinked = b[~np.isin(chains[b], chains[a])]
    if not len(unlinked):
        raise ValueError("empty A-unlinked B guard")
    report = {"stage": "screen" if n == 1 else "confirmation", "training_objective": objective,
              "estimand": "mean over seeds of paired single-model score deltas, not score of averaged predictions",
              "scope": "conditional fitted-model chain resampling; inherited selection/exposure/period shift remain",
              "draws": draws, "contrasts": {}}
    contrasts = [("unsigned", "base")]
    if "signed" in runs:
        contrasts += [("signed", "base"), ("signed", "unsigned")]
    for arm, control in contrasts:
        key = arm+"_minus_"+control
        result, guard_values = {}, []
        for name, ids, split, metric in (("B", b, "valid", "mask"), ("B_unlinked", unlinked, "valid", "mask"),
                    ("B_all_rows", b, "valid", "all"), ("train_P3", None, "train", "p3"),
                    ("train_P3_plus_floor", None, "train", "p3_plus_floor")):
            c = np.stack([r[split][metric] for r in runs[arm]])
            d = np.stack([r[split][metric] for r in runs[control]])
            if ids is not None:
                c, d = c[:, ids], d[:, ids]
            delta = paired_delta(c, d)
            result[name] = {"per_seed_target_delta": delta.tolist(), "per_seed_mean_delta": delta.mean(1).tolist(),
                            "mean_target_delta": delta.mean(0).tolist(), "mean_delta": float(delta.mean())}
            if name in ("B", "B_unlinked"):
                result[name]["conditional_chain_ci95"] = chain_interval(c, d, chains[ids], draws)
            if name == "B":
                guard_values.extend(delta.ravel().tolist())
            elif name in ("B_all_rows", "train_P3", "train_P3_plus_floor"):
                guard_values.extend(delta.mean(1).tolist())
        full, un = result["B"], result["B_unlinked"]
        if control == "base":
            if n == 1:
                passed = full["mean_delta"] >= .001 and un["mean_delta"] >= .0005
            else:
                pd = np.asarray(full["per_seed_mean_delta"])
                passed = (full["mean_delta"] >= .0015 and (pd > 0).sum() >= 2 and pd.min() >= -.0005
                          and full["conditional_chain_ci95"][0] > 0 and un["mean_delta"] > 0)
            result["performance_spend_gate"] = bool(passed and min(guard_values) >= -.0005)
        else:
            result["signed_performance_attribution_gate"] = bool(
                full["mean_delta"] > 0 and un["mean_delta"] > 0 if n == 1 else
                full["mean_delta"] >= .0005 and full["conditional_chain_ci95"][0] > 0 and un["mean_delta"] > 0)
            result["mechanism_gate_pending"] = "must additionally show erase>1 usage, nonzero head and same-checkpoint cap=1 ablation; benefit is not identified by gate curve alone"
        result["train_guard_status"] = "diagnostic only unless complete upstream holdout exclusion is independently proven"
        report["contrasts"][key] = result
    upass = report["contrasts"]["unsigned_minus_base"]["performance_spend_gate"]
    spass = report["contrasts"].get("signed_minus_base", {}).get("performance_spend_gate", False)
    sadvantage = report["contrasts"].get("signed_minus_unsigned", {}).get("signed_performance_attribution_gate", False)
    selected = "signed" if spass and (not upass or sadvantage) else "unsigned" if upass else None
    report["selection"] = {"candidate": selected,
                           "retain_unsigned_control": selected == "signed",
                           "rule": "prefer unsigned when both qualify but signed lacks its registered paired advantage; signed alone may qualify as nonspecific memory benefit",
                           "pending": "runtime/cost/provenance gates, and usage+cap diagnostic for a negative-carry interpretation"}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arm in ("base", "unsigned", "signed"):
        p.add_argument("--"+arm, type=Path, action="append", required=arm != "signed", default=[], help="post-FT evaluation directory, once per matched seed")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--draws", type=int, default=10000)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.draws < 1000:
        p.error("at least1000 conditional bootstrap draws required")
    result = compare({k: [load_run(x) for x in getattr(a, k)] for k in ("base", "unsigned", "signed") if getattr(a, k)}, a.draws)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
