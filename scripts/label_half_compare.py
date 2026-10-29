"""Apply the frozen label-half gates to verified per-sequence moments on CPU.

--report is a followup_eval JSON with its sibling NPZ; --plan is the frozen plan.
--stage-one selects reverse-fold mode and requires the passed forward aggregate.
Each bootstrap draw uses one shared chain sample and averages paired score
contrasts. Seeds are neither independent observations nor an ensemble prediction.
"""
import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
PLAN_SHA256 = "83893362a105deb243a4e58d1ea9addce72bb2a6bde594ed55434ea5db7e5139"
SEED, REPEATS, N_VALID, N_TRAIN = 2026102903, 1000, 1873, 10607
VALID_B = np.sort(np.random.default_rng(123).permutation(N_VALID)[N_VALID // 2:])
HOLDOUT_IDS = np.sort(np.random.default_rng(0).permutation(N_TRAIN)[:400])
KINDS = ("masked", "all_rows", "holdout_p3")
COHORTS = ("masked", "all_rows", "unlinked", "holdout_p3")
SCORE_KEYS = ("wp", "t0", "t1")
ID_KEYS = {"evaluated_ids", "evaluated_chain_ids", "opposite_ids", "opposite_chain_ids",
           "unlinked_mask", "holdout_ids", "holdout_chain_ids"}
AXIS = ["w", "wy", "wp", "wyy", "wpp", "wyp"]
HASH_ENCODING = "SHA256(JSON([shape,dtype.str],compact)+newline+C-order bytes)"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_hash(value):
    value = np.ascontiguousarray(value)
    header = json.dumps([list(value.shape), value.dtype.str], separators=(",", ":")).encode() + b"\n"
    return hashlib.sha256(header + value.tobytes()).hexdigest()


def payload_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def command_options(command):
    require(command[1:3] == ["-m", "connectome.train"], "unexpected planned training command")
    result, i = {}, 3
    while i < len(command):
        flag = command[i]
        key = flag[2:].replace("-", "_")
        require(flag.startswith("--") and key not in result, "invalid planned command flag")
        i += 1
        value = True
        if i < len(command) and not command[i].startswith("--"):
            try:
                value = json.loads(command[i])
            except json.JSONDecodeError:
                value = command[i]
            i += 1
        result[key] = value
    return result


def planned_pairs(plan, reverse=False):
    jobs = {job["name"]: job for job in plan["jobs"]}
    expected = {f"r11_ft{half}_{arm}_b{seed}" for half, seeds in (("A", range(3)), ("B", range(1)))
                for seed in seeds for arm in ("control", "la64")}
    require(len(jobs) == len(plan["jobs"]) and set(jobs) == expected, "plan must contain exactly the fixed eight jobs")
    half, seeds, result = ("B", range(1), []) if reverse else ("A", range(3), [])
    for seed in seeds:
        pair = [jobs[f"r11_ft{half}_{arm}_b{seed}"] for arm in ("control", "la64")]
        initializers = []
        for job, arm in zip(pair, ("control", "la64")):
            require(job["fit_half"] == half and job["base_seed"] == seed and job["arm"] == arm
                    and job["requires_stage_one_pass"] is reverse, "planned pair metadata differs")
            options = command_options(job["command"])
            require(options["name"] == job["name"] and options["train_on_valid"] == half, "planned job identity differs")
            initializers.append(options["init"])
        base = "gru128_ens6_e6" + (f"_s{seed}" if seed else "")
        require(initializers == [f"runs/{base}/last.pt"] * 2, "planned pair must share its fixed base")
        result.append(pair)
    return result


def load_plan(path):
    require(sha256(path) == PLAN_SHA256, "frozen plan hash differs")
    plan = json.loads(Path(path).read_text())
    require(sha256(REPOSITORY / plan["protocol"]) == plan["protocol_sha256"], "frozen protocol hash differs")
    require(plan["bootstrap"]["seed"] == SEED and plan["bootstrap"]["repeats"] == REPEATS, "bootstrap settings differ")
    planned_pairs(plan)
    planned_pairs(plan, True)
    return plan


def check_model(model, job, plan):
    expected = command_options(job["command"])
    args = model["meta"]["args"]
    require(all(args.get(key) == value for key, value in expected.items()), f"run recipe differs: {job['name']}")
    lineage = model["initializer_lineage"]
    require(len(lineage) == 2, "fixed initializer lineage must contain leaf and base")
    leaf, base = lineage
    require(Path(model["checkpoint"]).parts[-3:] == ("runs", job["name"], "last.pt")
            and leaf["checkpoint"] == model["checkpoint"] and leaf["current_sha256"] == model["sha256"], "leaf identity differs")
    require(leaf["init"] == expected["init"] and leaf["train_on_valid"] == job["fit_half"]
            and leaf["holdout"] == 400 and base["init"] == "" and base["train_on_valid"] == ""
            and base["holdout"] == 400, "fixed lineage cohort provenance differs")
    hashes = plan["input_and_source_sha256"]
    require(Path(base["checkpoint"]).parts[-3:] == Path(expected["init"]).parts[-3:]
            and base["current_sha256"] == hashes[expected["init"]]
            and base["meta_sha256"] == hashes[str(Path(expected["init"]).with_name("meta.json"))], "fixed initializer hash differs")


def check_cohorts(arrays, report, half):
    evaluated, opposite, holdout = (arrays[key] for key in ("evaluated_ids", "opposite_ids", "holdout_ids"))
    expected = VALID_B if half == "B" else np.setdiff1d(np.arange(N_VALID), VALID_B)
    for ids in (evaluated, opposite, holdout):
        require(ids.ndim == 1 and ids.dtype.kind in "iu" and (ids >= 0).all()
                and (np.diff(ids) > 0).all(), "cohort IDs must be sorted unique nonnegative integers")
    require(np.array_equal(evaluated, expected) and np.array_equal(opposite, np.setdiff1d(np.arange(N_VALID), expected))
            and np.array_equal(holdout, HOLDOUT_IDS), "fixed cohort sizes, half indices or holdout IDs differ")
    for prefix, ids in (("evaluated", evaluated), ("opposite", opposite), ("holdout", holdout)):
        chains = arrays[f"{prefix}_chain_ids"]
        require(chains.shape == ids.shape and chains.dtype.kind in "iu" and (chains >= 0).all(), "invalid cohort chain IDs")
    keep = arrays["unlinked_mask"]
    require(keep.shape == evaluated.shape and keep.dtype == bool and keep.any()
            and np.array_equal(keep, ~np.isin(arrays["evaluated_chain_ids"], arrays["opposite_chain_ids"])), "unlinked mask differs")
    require(report[f"n_{half}"] == len(evaluated) and report[f"n_unlinked_{half}"] == int(keep.sum())
            and report["n_holdout"] == 400, "declared cohort sizes differ")


def score_totals(total):
    """Vectorized organizer conventions from six sums; last axes are (6,2)."""
    weight, wy, wp, wyy, wpp, wyp = np.moveaxis(np.asarray(total, np.float64), -2, 0)
    valid = weight >= 1e-8
    normalized = [np.divide(value, weight, out=np.zeros_like(value), where=valid) for value in (wy, wp, wyy, wpp, wyp)]
    my, mp, yy, pp, yp = normalized
    sy, sp = np.sqrt(np.maximum(yy - my * my, 0)), np.sqrt(np.maximum(pp - mp * mp, 0))
    corr = np.divide(yp - my * mp, sy * sp, out=np.zeros_like(weight), where=valid & (sy > 1e-8) & (sp > 1e-8))
    corr = np.clip(corr, -1, 1)
    return np.concatenate([corr.mean(-1, keepdims=True), corr], -1)


def as_score(value):
    return dict(zip(SCORE_KEYS, np.asarray(value).tolist()))


def mean_contrast(value):
    # Anchoring the mean also makes exact duplicate pairs reproduce a single pair.
    return value[0] + (value - value[0]).mean(0)


def check_moments(arrays, mapping, models, half):
    reference = {}
    for name, keys in mapping.items():
        for kind in KINDS:
            value = arrays[keys[kind]]
            n = len(arrays["holdout_ids"] if kind == "holdout_p3" else arrays["evaluated_ids"])
            require(value.shape == (n, 6, 2) and value.dtype == np.float64 and np.isfinite(value).all()
                    and (value[:, [0, 3, 4]] >= 0).all(), "invalid six-moment array")
            invariant = value[:, [0, 1, 3]]
            require(kind not in reference or np.array_equal(invariant, reference[kind]), "paired label/weight moments differ")
            reference[kind] = invariant
            reported = models[name]["train_holdout_p3"] if kind == "holdout_p3" else models[name][half][kind]
            require(np.allclose(score_totals(value.sum(0)), [reported[k] for k in SCORE_KEYS], atol=1e-12, rtol=0), "reported score differs from moments")
            if kind != "holdout_p3":
                reported = models[name][f"{half}_unlinked"][kind]
                require(np.allclose(score_totals(value[arrays["unlinked_mask"]].sum(0)), [reported[k] for k in SCORE_KEYS],
                                    atol=1e-12, rtol=0), "reported unlinked score differs")
        require((arrays[keys["all_rows"]][:, 0] + 1e-10 >= arrays[keys["masked"]][:, 0]).all(), "masked mass exceeds all-row mass")


def load_report(path, plan, reverse=False):
    path = Path(path).resolve()
    report = json.loads(path.read_text())
    half, pairs = ("A" if reverse else "B"), planned_pairs(plan, reverse)
    names = {job["name"] for pair in pairs for job in pair}
    artifact = report["moments_artifact"]
    require(report["half"] == half and set(report["models"]) == names
            and report["precision"] == "FP32, TF32 disabled", "report must contain exactly the fixed runs, half and precision")
    require(artifact["schema_version"] == 1 and artifact["moment_axis"] == AXIS and artifact["target_axis"] == ["t0", "t1"]
            and artifact["id_spaces"] == {"evaluated_ids": "valid", "opposite_ids": "valid", "holdout_ids": "train"}
            and artifact["hash_encoding"] == HASH_ENCODING, "moment schema differs")
    archive = Path(artifact["path"])
    archive = archive if archive.is_absolute() else REPOSITORY / archive
    require(archive.resolve() == path.with_suffix(".npz") and sha256(archive) == artifact["sha256"], "moment artifact path or hash differs")
    mapping = artifact["runs"]
    require(set(mapping) == names, "moment run mapping differs")
    expected_keys, prefixes = set(ID_KEYS), set()
    for keys in mapping.values():
        require(set(keys) == set(KINDS), "run moment kinds differ")
        prefix = keys["masked"].removesuffix("_masked")
        require(prefix in {f"run{i:03d}" for i in range(len(names))} and prefix not in prefixes
                and all(keys[kind] == f"{prefix}_{kind}" for kind in KINDS), "run moment keys are aliased or invalid")
        prefixes.add(prefix)
        expected_keys.update(keys.values())
    with np.load(archive, allow_pickle=False) as stored:
        require(set(stored.files) == expected_keys == set(artifact["arrays"]), "artifact array set differs")
        arrays = {key: stored[key] for key in stored.files}
    for key, value in arrays.items():
        meta = artifact["arrays"][key]
        require(value.dtype.kind in "fiub" and np.isfinite(value).all() and meta["shape"] == list(value.shape)
                and meta["dtype"] == str(value.dtype) and meta["sha256"] == array_hash(value), f"array hash/schema differs: {key}")
    check_cohorts(arrays, report, half)
    for pair in pairs:
        for job in pair:
            check_model(report["models"][job["name"]], job, plan)
    check_moments(arrays, mapping, report["models"], half)
    return arrays, mapping, pairs, {"path": str(path), "sha256": sha256(path), "artifact_path": str(archive), "artifact_sha256": artifact["sha256"]}


def bootstrap_draws(values, chains, repeats=REPEATS, seed=SEED):
    """values is (pairs, control/treatment, sequences, moments, targets)."""
    values, chains = np.asarray(values, np.float64), np.asarray(chains)
    require(values.ndim == 5 and values.shape[1] == 2 and values.shape[3:] == (6, 2)
            and chains.shape == (values.shape[2],) and values.shape[0] > 0 and len(chains) > 0, "invalid paired bootstrap shape")
    unique, inverse = np.unique(chains, return_inverse=True)
    grouped = np.zeros((len(unique), *values.shape[:2], 6, 2))
    np.add.at(grouped, inverse, np.moveaxis(values, 2, 0))
    rng, draws = np.random.default_rng(seed), []
    for _ in range(repeats):
        selected = rng.integers(0, len(unique), len(unique))
        scores = score_totals(grouped[selected].sum(0))
        draws.append(mean_contrast(scores[:, 1] - scores[:, 0]))
    return np.asarray(draws)


def compare(arrays, mapping, pairs):
    reports = [{"base_seed": pair[0]["base_seed"], "control": pair[0]["name"],
                "treatment": pair[1]["name"], "cohorts": {}} for pair in pairs]
    aggregate = {}
    for cohort in COHORTS:
        kind = "masked" if cohort == "unlinked" else cohort
        keep = arrays["unlinked_mask"] if cohort == "unlinked" else slice(None)
        values = np.stack([np.stack([arrays[mapping[job["name"]][kind]][keep] for job in pair]) for pair in pairs])
        scores = score_totals(values.sum(2))
        differences = scores[:, 1] - scores[:, 0]
        for i, report in enumerate(reports):
            report["cohorts"][cohort] = {"control": as_score(scores[i, 0]), "treatment": as_score(scores[i, 1]),
                                         "difference": as_score(differences[i])}
        chains = arrays["holdout_chain_ids"] if cohort == "holdout_p3" else arrays["evaluated_chain_ids"][keep]
        draws = bootstrap_draws(values, chains)
        aggregate[cohort] = {"mean_difference": as_score(mean_contrast(differences)),
                             "ci95": dict(zip(SCORE_KEYS, np.quantile(draws, [.025, .975], axis=0).T.tolist())),
                             "draws_sha256": array_hash(draws), "known_chains": len(np.unique(chains))}
    return reports, aggregate


def stage_one_checks(pairs, aggregate, plan):
    gates = plan["stage_one_gates"]
    return {"mean_masked_gain": aggregate["masked"]["mean_difference"]["wp"] >= gates["mean_masked_gain"],
            **{f"pair_b{p['base_seed']}_positive": p["cohorts"]["masked"]["difference"]["wp"] > 0 for p in pairs},
            **{f"mean_{target}_nonnegative": aggregate["masked"]["mean_difference"][target] >= 0 for target in ("t0", "t1")},
            **{f"pair_b{p['base_seed']}_holdout": p["cohorts"]["holdout_p3"]["difference"]["wp"] >= -gates["max_each_pair_holdout_loss"] for p in pairs},
            **{f"pair_b{p['base_seed']}_all_rows": p["cohorts"]["all_rows"]["difference"]["wp"] >= 0 for p in pairs},
            "mean_unlinked_positive": aggregate["unlinked"]["mean_difference"]["wp"] > 0,
            "mean_masked_ci_positive": aggregate["masked"]["ci95"]["wp"][0] > 0}


def load_stage_one(path, plan):
    receipt = json.loads(Path(path).read_text())
    digest = receipt.pop("receipt_sha256")
    require(payload_hash(receipt) == digest and receipt["schema_version"] == 1 and receipt["stage"] == "stage_one"
            and receipt["plan_sha256"] == PLAN_SHA256 and receipt["bootstrap"]["seed"] == SEED
            and receipt["bootstrap"]["repeats"] == REPEATS, "stage-one receipt integrity differs")
    expected = planned_pairs(plan)
    pairs, aggregate = receipt["pairs"], receipt["aggregate"]
    require(len(pairs) == 3 and all(p["control"] == jobs[0]["name"] and p["treatment"] == jobs[1]["name"]
                                   and p["base_seed"] == i for i, (p, jobs) in enumerate(zip(pairs, expected))), "stage-one pair identities differ")
    for cohort in COHORTS:
        differences = [[p["cohorts"][cohort]["difference"][key] for key in SCORE_KEYS] for p in pairs]
        require(np.allclose(mean_contrast(np.asarray(differences)), [aggregate[cohort]["mean_difference"][key] for key in SCORE_KEYS],
                            atol=1e-15, rtol=0), "stage-one aggregate does not match its pairs")
    checks = stage_one_checks(pairs, aggregate, plan)
    require(receipt["checks"] == checks and receipt["passed"] is True and all(checks.values()), "stage one did not pass its fixed gates")
    return {"path": str(path), "sha256": sha256(path), "forward_mean_gain": aggregate["masked"]["mean_difference"]["wp"]}


def reverse_checks(aggregate, stage_one, plan):
    gates, masked = plan["reverse_gate"], aggregate["masked"]["mean_difference"]
    return {"positive": masked["wp"] > 0,
            "fraction_of_forward": masked["wp"] >= gates["mean_gain_at_least_fraction_of_forward"] * stage_one["forward_mean_gain"],
            **{f"{target}_nonnegative": masked[target] >= 0 for target in ("t0", "t1")},
            "all_rows_nonnegative": aggregate["all_rows"]["mean_difference"]["wp"] >= 0,
            "holdout": aggregate["holdout_p3"]["mean_difference"]["wp"] >= -gates["max_holdout_loss"]}


def write_result(path, result):
    path = Path(path)
    require(not path.exists() and not path.is_symlink(), "output already exists")
    text = json.dumps({**result, "receipt_sha256": payload_hash(result)}, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "plan", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--stage-one", type=Path)
    args = parser.parse_args()
    require(not args.out.exists() and not args.out.is_symlink(), "output already exists")
    plan = load_plan(args.plan)
    stage_one = load_stage_one(args.stage_one, plan) if args.stage_one else None
    arrays, mapping, pairs, source = load_report(args.report, plan, reverse=stage_one is not None)
    pairs, aggregate = compare(arrays, mapping, pairs)
    checks = reverse_checks(aggregate, stage_one, plan) if stage_one else stage_one_checks(pairs, aggregate, plan)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPOSITORY, text=True).strip()
    result = {"schema_version": 1, "stage": "reverse" if stage_one else "stage_one", "pairs": pairs,
              "aggregate": aggregate, "checks": checks, "passed": bool(all(checks.values())),
              "plan_path": str(args.plan), "plan_sha256": PLAN_SHA256, "source_report": source,
              "stage_one": stage_one, "bootstrap": {"seed": SEED, "repeats": REPEATS,
                "statistic": "mean of paired global score contrasts; one shared known-chain draw across pairs"},
              "recorded_at_utc": datetime.now(UTC).isoformat(), "source_commit": revision,
              "source_sha256": sha256(Path(__file__)), "numpy_version": np.__version__,
              "limitations": plan["limitations"]}
    write_result(args.out, result)
    print(json.dumps({"out": str(args.out), "passed": result["passed"], "checks": checks}), flush=True)


if __name__ == "__main__":
    main()
