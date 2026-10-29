"""Synthetic CPU verification of the fixed paired label-half aggregate."""
import copy
import json
import sys

import numpy as np
import pytest

from connectome.metric import weighted_pearson
from scripts import label_half_compare as compare
from scripts.followup_eval import moments, summary, write_report


def synthetic_plan():
    plan = {"jobs": [], "input_and_source_sha256": {}, "limitations": ["synthetic fixture"],
            "bootstrap": {"seed": compare.SEED, "repeats": compare.REPEATS},
            "stage_one_gates": {"mean_masked_gain": .0007, "max_each_pair_holdout_loss": .0005},
            "reverse_gate": {"mean_gain_at_least_fraction_of_forward": .5, "max_holdout_loss": .0005}}
    for half, seeds in (("A", range(3)), ("B", range(1))):
        for seed in seeds:
            base = "gru128_ens6_e6" + (f"_s{seed}" if seed else "")
            init = f"runs/{base}/last.pt"
            plan["input_and_source_sha256"][init] = f"{seed + 1:064x}"
            plan["input_and_source_sha256"][init.replace("last.pt", "meta.json")] = f"{seed + 11:064x}"
            for arm in ("control", "la64"):
                name = f"r11_ft{half}_{arm}_b{seed}"
                args = {"name": name, "train_on_valid": half, "init": init, "epochs": 4, "holdout": 400,
                        "distill": "ENS6" if arm == "control" else "MIX_ENS6_LA64_F32",
                        "distill_alpha": .5 if arm == "control" else 1}
                command = [".venv/bin/python", "-m", "connectome.train"]
                for key, value in args.items():
                    command.extend(["--" + key.replace("_", "-"), str(value)])
                plan["jobs"].append({"name": name, "fit_half": half, "base_seed": seed, "arm": arm,
                                     "requires_stage_one_pass": half == "B", "command": command})
    return plan


def synthetic_payload(root, plan, reverse=False):
    half = "A" if reverse else "B"
    ids = np.setdiff1d(np.arange(compare.N_VALID), compare.VALID_B) if reverse else compare.VALID_B.copy()
    opposite = np.setdiff1d(np.arange(compare.N_VALID), ids)
    chains = 20_000 + np.arange(compare.N_VALID) // 2
    holdout = compare.HOLDOUT_IDS.copy()
    arrays = {"evaluated_ids": ids, "opposite_ids": opposite, "evaluated_chain_ids": chains[ids],
              "opposite_chain_ids": chains[opposite], "unlinked_mask": ~np.isin(chains[ids], chains[opposite]),
              "holdout_ids": holdout, "holdout_chain_ids": holdout // 2}
    report = {"half": half, "precision": "FP32, TF32 disabled", f"n_{half}": len(ids),
              f"n_unlinked_{half}": int(arrays["unlinked_mask"].sum()), "n_holdout": 400,
              "models": {}, "moments_artifact": {"runs": {}}}
    y = np.random.default_rng(10).normal(0, .6, (len(ids), 7, 2)).astype(np.float32)
    hy = np.random.default_rng(11).normal(0, .6, (400, 7, 2)).astype(np.float32)
    mask = np.random.default_rng(12).random(y.shape[:2]) < .7
    p3 = np.random.default_rng(13).uniform(0, 1, hy.shape[:2]).astype(np.float32)
    jobs = [job for pair in compare.planned_pairs(plan, reverse) for job in pair]
    for i, job in enumerate(jobs):
        seed, name = job["base_seed"], job["name"]
        noise = .6 if job["arm"] == "control" else .3
        pred = y + np.random.default_rng(50 + seed).normal(0, noise, y.shape).astype(np.float32)
        hp = hy + np.random.default_rng(60 + seed).normal(0, noise, hy.shape).astype(np.float32)
        values = {"masked": moments(pred, y, mask), "all_rows": moments(pred, y, np.ones(mask.shape, bool)),
                  "holdout_p3": moments(hp, hy, p3)}
        keys = {kind: f"run{i:03d}_{kind}" for kind in compare.KINDS}
        arrays.update({keys[kind]: value for kind, value in values.items()})
        report["moments_artifact"]["runs"][name] = keys
        args = compare.command_options(job["command"])
        checkpoint = str(root / "runs" / name / "last.pt")
        base = str(root / args["init"])
        digest = f"{100 + i:064x}"
        lineage = [{"checkpoint": checkpoint, "current_sha256": digest, "meta_sha256": "a" * 64,
                    "init": args["init"], "train_on_valid": job["fit_half"], "holdout": 400},
                   {"checkpoint": base, "current_sha256": plan["input_and_source_sha256"][args["init"]],
                    "meta_sha256": plan["input_and_source_sha256"][args["init"].replace("last.pt", "meta.json")],
                    "init": "", "train_on_valid": "", "holdout": 400}]
        report["models"][name] = {"checkpoint": checkpoint, "sha256": digest, "meta": {"args": args},
                                  "initializer_lineage": lineage, "train_holdout_p3": summary(values["holdout_p3"]),
                                  half: {kind: summary(values[kind]) for kind in ("masked", "all_rows")},
                                  f"{half}_unlinked": {kind: summary(values[kind][arrays["unlinked_mask"]]) for kind in ("masked", "all_rows")}}
    return report, arrays


def small_pair(seed=2):
    rng = np.random.default_rng(seed)
    y = rng.normal(0, .6, (8, 9, 2)).astype(np.float32)
    a, b = y + rng.normal(0, .5, y.shape), y + rng.normal(0, .2, y.shape)
    weights = np.ones(y.shape[:2], bool)
    return np.stack([moments(a, y, weights), moments(b, y, weights)])[None], np.array([0, 0, 1, 2, 3, 3, 4, 5])


def test_global_moment_scores_match_clipped_weighted_metric():
    rng = np.random.default_rng(22)
    y, p = (rng.normal(0, 3, (19, 11, 2)).astype(np.float32) for _ in range(2))
    mask = rng.random(y.shape[:2]) < .6
    actual = compare.score_totals(moments(p, y, mask).sum(0))
    targets = [weighted_pearson(y[..., k][mask], p[..., k][mask]) for k in range(2)]
    np.testing.assert_allclose(actual, [np.mean(targets), *targets], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(compare.score_totals(np.zeros((6, 2))), np.zeros(3))


def test_duplicate_pair_three_times_has_identical_single_pair_interval():
    values, chains = small_pair()
    single = compare.bootstrap_draws(values, chains)
    repeated = compare.bootstrap_draws(np.repeat(values, 3, axis=0), chains)
    np.testing.assert_array_equal(repeated, single)
    np.testing.assert_array_equal(np.quantile(repeated, [.025, .975], axis=0), np.quantile(single, [.025, .975], axis=0))


def test_zero_contrast_and_shared_chain_resampling_cancel_swapped_pairs():
    values, chains = small_pair()
    identical = values.copy()
    identical[:, 1] = identical[:, 0]
    np.testing.assert_array_equal(compare.bootstrap_draws(identical, chains), np.zeros((1000, 3)))
    swapped = np.concatenate([values, values[:, ::-1]], axis=0)
    np.testing.assert_array_equal(compare.bootstrap_draws(swapped, chains), np.zeros((1000, 3)))
    assert compare.bootstrap_draws(values, chains)[:, 0].std() > .001


def test_shared_draws_match_literal_resampling_of_whole_chains():
    values, chains = small_pair()
    other, _ = small_pair(7)
    values = np.concatenate([values, other], axis=0)
    actual = compare.bootstrap_draws(values, chains, repeats=23)
    rng, expected = np.random.default_rng(compare.SEED), []
    unique = np.unique(chains)
    for _ in range(23):
        selected = unique[rng.integers(0, len(unique), len(unique))]
        rows = np.concatenate([np.flatnonzero(chains == chain) for chain in selected])
        scores = compare.score_totals(values[:, :, rows].sum(2))
        expected.append((scores[:, 1] - scores[:, 0]).mean(0))
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)


def gate_fixture(plan):
    pairs = [{"base_seed": i, "control": jobs[0]["name"], "treatment": jobs[1]["name"],
              "cohorts": {kind: {"difference": dict.fromkeys(compare.SCORE_KEYS, .002)} for kind in compare.COHORTS}}
             for i, jobs in enumerate(compare.planned_pairs(plan))]
    return pairs


def gate_aggregate(pairs):
    return {kind: {"mean_difference": compare.as_score(np.mean([[p["cohorts"][kind]["difference"][key]
                                                                 for key in compare.SCORE_KEYS] for p in pairs], 0)),
                   "ci95": {key: [.0001, .004] for key in compare.SCORE_KEYS}} for kind in compare.COHORTS}


@pytest.mark.parametrize("failure", ["mean", "pair", "target", "holdout", "all_rows", "unlinked", "ci"])
def test_each_stage_one_gate_can_independently_block_advancement(failure):
    plan = synthetic_plan()
    pairs = gate_fixture(plan)
    if failure == "mean":
        for pair in pairs:
            pair["cohorts"]["masked"]["difference"] = dict.fromkeys(compare.SCORE_KEYS, .000699)
    elif failure == "pair":
        pairs[0]["cohorts"]["masked"]["difference"] = dict.fromkeys(compare.SCORE_KEYS, -.0001)
    elif failure == "target":
        for pair in pairs:
            pair["cohorts"]["masked"]["difference"].update(t0=-.0001, t1=.0041)
    elif failure == "holdout":
        pairs[0]["cohorts"]["holdout_p3"]["difference"]["wp"] = -.000501
    elif failure == "all_rows":
        pairs[2]["cohorts"]["all_rows"]["difference"]["wp"] = -.000001
    elif failure == "unlinked":
        for pair in pairs:
            pair["cohorts"]["unlinked"]["difference"]["wp"] = 0
    aggregate = gate_aggregate(pairs)
    if failure == "ci":
        aggregate["masked"]["ci95"]["wp"][0] = 0
    checks = compare.stage_one_checks(pairs, aggregate, plan)
    assert sum(not passed for passed in checks.values()) == 1


def test_stage_one_inclusive_boundaries_and_reverse_has_only_registered_gates():
    plan = synthetic_plan()
    pairs = gate_fixture(plan)
    for pair in pairs:
        pair["cohorts"]["masked"]["difference"] = {"wp": .0007, "t0": 0, "t1": .0014}
        pair["cohorts"]["all_rows"]["difference"] = dict.fromkeys(compare.SCORE_KEYS, 0)
        pair["cohorts"]["holdout_p3"]["difference"] = dict.fromkeys(compare.SCORE_KEYS, -.0005)
    aggregate = gate_aggregate(pairs)
    assert all(compare.stage_one_checks(pairs, aggregate, plan).values())
    aggregate["unlinked"]["mean_difference"]["wp"] = -.2
    aggregate["masked"]["ci95"]["wp"][0] = -.1
    assert all(compare.reverse_checks(aggregate, {"forward_mean_gain": .0014}, plan).values())
    aggregate["masked"]["mean_difference"]["wp"] = .000699
    assert not compare.reverse_checks(aggregate, {"forward_mean_gain": .0014}, plan)["fraction_of_forward"]


@pytest.mark.parametrize("failure", ["positive", "t0", "t1", "all_rows", "holdout"])
def test_reverse_gate_failures(failure):
    plan = synthetic_plan()
    aggregate = gate_aggregate(gate_fixture(plan))
    if failure == "positive":
        aggregate["masked"]["mean_difference"]["wp"] = 0
    elif failure in ("t0", "t1"):
        aggregate["masked"]["mean_difference"][failure] = -.00001
    else:
        aggregate[failure if failure == "all_rows" else "holdout_p3"]["mean_difference"]["wp"] = -.000501
    assert not all(compare.reverse_checks(aggregate, {"forward_mean_gain": .002}, plan).values())


def test_verified_report_loads_fixed_pairs_and_matches_pair_scores(tmp_path):
    plan = synthetic_plan()
    report, arrays = synthetic_payload(tmp_path, plan)
    path = tmp_path / "evaluation.json"
    write_report(path, report, arrays)
    loaded, mapping, pairs, provenance = compare.load_report(path, plan)
    actual, aggregate = compare.compare(loaded, mapping, pairs)
    assert len(actual) == 3 and provenance["sha256"] == compare.sha256(path)
    assert all(compare.stage_one_checks(actual, aggregate, plan).values())
    for pair in actual:
        for kind in ("masked", "all_rows", "holdout_p3"):
            a, b = (summary(arrays[mapping[pair[arm]][kind]]) for arm in ("control", "treatment"))
            assert pair["cohorts"][kind]["difference"] == pytest.approx({key: b[key] - a[key] for key in compare.SCORE_KEYS})


@pytest.mark.parametrize("fault", ["artifact_hash", "array_hash", "schema", "mapping", "half", "recipe",
                                   "base_hash", "cohort_count", "holdout_ids", "unlinked", "label_moments",
                                   "dtype", "score", "extra_run"])
def test_artifact_schema_provenance_and_pairing_mismatches_are_rejected(tmp_path, fault):
    plan = synthetic_plan()
    report, arrays = synthetic_payload(tmp_path, plan)
    first, second = list(report["models"])[:2]
    if fault == "recipe":
        report["models"][first]["meta"]["args"]["distill_alpha"] = .25
    elif fault == "base_hash":
        report["models"][first]["initializer_lineage"][1]["current_sha256"] = "0" * 64
    elif fault == "cohort_count":
        report["n_B"] -= 1
    elif fault == "holdout_ids":
        arrays["holdout_ids"] = np.sort(np.r_[arrays["holdout_ids"][1:], np.setdiff1d(np.arange(compare.N_TRAIN), compare.HOLDOUT_IDS)[0]])
    elif fault == "unlinked":
        arrays["unlinked_mask"] = ~arrays["unlinked_mask"]
        report["n_unlinked_B"] = int(arrays["unlinked_mask"].sum())
    elif fault == "label_moments":
        arrays[report["moments_artifact"]["runs"][second]["masked"]][0, 1, 0] += .1
    elif fault == "dtype":
        key = report["moments_artifact"]["runs"][first]["masked"]
        arrays[key] = arrays[key].astype(np.float32)
    elif fault == "score":
        report["models"][first]["B"]["masked"]["wp"] += .01
    elif fault == "extra_run":
        report["models"]["unplanned"] = copy.deepcopy(report["models"][first])
    path = tmp_path / "evaluation.json"
    write_report(path, report, arrays)
    stored = json.loads(path.read_text())
    if fault == "artifact_hash":
        path.with_suffix(".npz").write_bytes(path.with_suffix(".npz").read_bytes() + b"changed")
    elif fault == "array_hash":
        stored["moments_artifact"]["arrays"]["run000_masked"]["sha256"] = "0" * 64
    elif fault == "schema":
        stored["moments_artifact"]["moment_axis"] = list(reversed(compare.AXIS))
    elif fault == "mapping":
        stored["moments_artifact"]["runs"][second] = stored["moments_artifact"]["runs"][first].copy()
    elif fault == "half":
        stored["half"] = "A"
    path.write_text(json.dumps(stored))
    with pytest.raises(ValueError):
        compare.load_report(path, plan)


def test_forward_and_reverse_cli_use_frozen_plan_and_stage_one_receipt(tmp_path, monkeypatch):
    plan = synthetic_plan()
    protocol = tmp_path / "protocol.md"
    protocol.write_text("synthetic fixed protocol")
    plan.update(protocol=str(protocol), protocol_sha256=compare.sha256(protocol))
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    monkeypatch.setattr(compare, "PLAN_SHA256", compare.sha256(plan_path))
    forward_out = tmp_path / "forward.json"
    for reverse in (False, True):
        report, arrays = synthetic_payload(tmp_path, plan, reverse)
        input_path = tmp_path / ("reverse_input.json" if reverse else "forward_input.json")
        write_report(input_path, report, arrays)
        out = tmp_path / "reverse.json" if reverse else forward_out
        flags = ["--stage-one", str(forward_out)] if reverse else []
        monkeypatch.setattr(sys, "argv", ["compare", "--report", str(input_path), "--plan", str(plan_path), "--out", str(out), *flags])
        compare.main()
        result = json.loads(out.read_text())
        digest = result.pop("receipt_sha256")
        assert compare.payload_hash(result) == digest and result["passed"]
        assert result["stage"] == ("reverse" if reverse else "stage_one")
        assert len(result["pairs"]) == (1 if reverse else 3)
        assert "ci95" in result["aggregate"]["unlinked"]
    frozen = json.loads(forward_out.read_text())
    frozen["passed"] = False
    forward_out.write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="integrity"):
        compare.load_stage_one(forward_out, plan)
    frozen.pop("receipt_sha256")
    refused = tmp_path / "failed_forward.json"
    compare.write_result(refused, frozen)
    with pytest.raises(ValueError, match="did not pass"):
        compare.load_stage_one(refused, plan)
    plan_path.write_text("changed")
    with pytest.raises(ValueError, match="plan hash"):
        compare.load_plan(plan_path)


def test_existing_output_is_rejected_before_inputs_and_never_overwritten(tmp_path, monkeypatch):
    out = tmp_path / "keep.json"
    out.write_text("keep")
    monkeypatch.setattr(compare, "load_plan", lambda *a: pytest.fail("read inputs before output refusal"))
    monkeypatch.setattr(sys, "argv", ["compare", "--report", "absent.json", "--plan", "absent_plan.json", "--out", str(out)])
    with pytest.raises(ValueError, match="already exists"):
        compare.main()
    with pytest.raises(ValueError, match="already exists"):
        compare.write_result(out, {})
    assert out.read_text() == "keep"
