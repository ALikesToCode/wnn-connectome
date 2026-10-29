"""Synthetic tests; no real checkpoints, data scoring or CUDA initialization."""
import copy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import event_student_diagnostic as diagnostic
from scripts.followup_eval import array_hash, moments


def steps(events, length=300):
    x = np.zeros((1, length, 112), np.float32)
    for row in events:
        x[:, row:, 21] += 1
    return x


@pytest.mark.parametrize(("distance", "expected"), [(1, 0), (16, 0), (17, 1), (64, 1), (65, 2)])
def test_exact_next_event_boundaries(distance, expected):
    bucket = diagnostic.event_buckets(steps([99, 99 + distance]))
    assert bucket[0, 99] == expected
    assert bucket[0, 99 + distance] == 3  # Its current event is not its next event.


def test_empty_events_censoring_and_ignored_columns():
    x = steps([])
    x[:, 120:, 22:] = 5
    bucket = diagnostic.event_buckets(x)
    np.testing.assert_array_equal(bucket[:, :99], -1)
    np.testing.assert_array_equal(bucket[:, 99:236], 3)
    np.testing.assert_array_equal(bucket[:, 236:], -1)
    assert (bucket >= 0).sum() == 300 - 99 - 64
    assert diagnostic.event_buckets(steps([299]))[0, 235] == 1  # Last eligible row has d=64.
    with pytest.raises(ValueError, match="complete follow-up"):
        diagnostic.event_buckets(np.zeros((1, 163, 112)))
    x[0, 130, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        diagnostic.event_buckets(x)


def literal_scores(pred, labels, weights):
    targets = []
    for k in range(2):
        y = np.clip(labels[..., k].astype(np.float32), -2, 2).astype(np.float64)
        p = np.clip(pred[..., k].astype(np.float32), -2, 2).astype(np.float64)
        w = np.abs(y) * weights
        yc, pc = y - (w * y).sum() / w.sum(), p - (w * p).sum() / w.sum()
        targets.append((w * yc * pc).sum() / np.sqrt((w * yc ** 2).sum() * (w * pc ** 2).sum()))
    return np.array([np.mean(targets), *targets])


def test_bucket_moments_match_direct_global_weighted_correlation():
    rng = np.random.default_rng(9)
    x = np.concatenate([steps([110, 140, 200, 290]), steps([118, 190, 260]), steps([])])
    buckets = diagnostic.event_buckets(x)
    labels, pred = (rng.normal(0, 2, (3, 300, 2)).astype(np.float32) for _ in range(2))
    p3 = rng.uniform(.05, .9, (3, 300)).astype(np.float16).astype(np.float32)
    result = diagnostic.bucket_moments(pred, labels, p3, buckets)
    for weight in diagnostic.WEIGHTS:
        actual, bad = diagnostic.score_totals(result[weight].sum((0, 1)))
        row_weight = (buckets >= 0) * (p3 if weight == "p3" else 1)
        np.testing.assert_allclose(actual, literal_scores(pred, labels, row_weight), atol=1e-13, rtol=0)
        assert not bad.any()
        np.testing.assert_allclose(result[weight][:, :, 0].sum((0, 1)),
                                   (np.abs(np.clip(labels, -2, 2)).astype(np.float64) * row_weight[..., None]).sum((0, 1)))


def test_warmup_tail_and_no_observed_event_mass_account_for_both_targets():
    labels = np.broadcast_to(np.array([1., 4.], np.float32), (2, 300, 2)).copy()
    p3 = np.full((2, 300), .25, np.float32)
    buckets = diagnostic.event_buckets(np.concatenate([steps([]), steps([200])]))
    values = diagnostic.bucket_moments(labels, labels, p3, buckets)
    excluded = diagnostic.excluded_masses(labels, p3)
    np.testing.assert_array_equal(excluded["p3"][0], [[24.75, 49.5], [16, 32]])
    report = diagnostic.weight_accounting({w: values[w][:, :, 0] for w in diagnostic.WEIGHTS}, excluded, np.array([0, 3]))
    assert report["all"]["p3"]["total_mass"] == {"t0": 150., "t1": 300., "combined": 450.}
    assert report["class0"]["p3"]["regions"]["no_observed_next"]["mass"]["combined"] == 137 * .75
    for target in ("t0", "t1", "combined"):
        assert sum(r["share_of_all_rows"][target] for r in report["all"]["p3"]["regions"].values()) == pytest.approx(1)


def synthetic_moments():
    rng = np.random.default_rng(31)
    models = []
    labels = rng.normal(0, .7, (32, 4, 16, 2)).astype(np.float32)
    noise = rng.normal(0, 1, labels.shape).astype(np.float32)
    for scales in ([.4, .4, .4, .4], [.7, .2, .3, .5]):
        pred = labels + noise * np.array(scales, np.float32)[None, :, None, None]
        p3 = np.broadcast_to(np.linspace(.2, .8, 16), (32, 16))
        models.append(np.stack([np.stack([moments(pred[:, b], labels[:, b], weight) for b in range(4)], 1)
                                for weight in (p3, np.ones((32, 16)))]))
    return np.stack(models), np.arange(32) // 2, np.arange(32) % 4


def test_identical_students_have_exact_zero_shared_draws_and_fail_gates():
    values, chains, classes = synthetic_moments()
    values[1] = values[0]
    output = diagnostic.paired_statistics(values, chains, classes, repeats=47)
    np.testing.assert_array_equal(output[2], 0)
    _, checks = diagnostic.summarize_statistics(*output)
    assert checks["required_statistics_defined"]
    assert not checks["dense_harm"] and not checks["middle_benefit"] and not checks["contrast"]


def test_every_stratum_target_and_bucket_uses_the_same_literal_chain_draw():
    values, chains, classes = synthetic_moments()
    actual = diagnostic.paired_statistics(values, chains, classes, repeats=11)
    rng = np.random.default_rng(diagnostic.SEED)
    unique = np.unique(chains)
    expected, bad_counts = [], np.zeros((2, 2, 5, 4, 2), np.int64)
    for _ in range(11):
        selected = unique[rng.integers(0, len(unique), len(unique))]
        rows = np.concatenate([np.flatnonzero(chains == chain) for chain in selected])
        subsets = [rows, *(rows[classes[rows] == c] for c in range(4))]
        total = np.stack([values[:, :, subset].sum(2) for subset in subsets], axis=2)
        scores, bad = diagnostic.score_totals(total)
        expected.append(scores[1] - scores[0])
        bad_counts += bad
    np.testing.assert_allclose(actual[2], expected, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(actual[3], bad_counts)
    np.testing.assert_allclose(actual[2][:, 0, 4, 1, 0] - actual[2][:, 0, 4, 0, 0],
                               np.asarray(expected)[:, 0, 4, 1, 0] - np.asarray(expected)[:, 0, 4, 0, 0], atol=1e-14)


def passing_statistics():
    points = np.full((2, 2, 5, 4, 3), .5)
    points[1, :, :, 0] -= .02
    points[1, :, :, 1] += .02
    draws = np.repeat((points[1] - points[0])[None], 100, axis=0)
    flags = np.zeros((2, 2, 5, 4, 2), bool)
    return [points, flags, draws, np.zeros_like(flags, dtype=np.int64), np.zeros(100, bool)]


@pytest.mark.parametrize("failure", ["none", "both_lose", "both_win", "small_contrast", "class3", "point_undefined", "draw_undefined"])
def test_strict_gate_does_not_accept_heterogeneous_harm_or_descriptive_rescue(failure):
    result = passing_statistics()
    if failure == "both_lose":
        result[0][1, 0, 0, 1] = .49
    elif failure == "both_win":
        result[0][1, 0, 0, 0] = .51
    elif failure == "small_contrast":
        result[0][1, 0, 0, 0], result[0][1, 0, 0, 1] = .4996, .5004
    elif failure == "class3":
        result[0][1, 0, 4, 0], result[0][1, 0, 4, 1] = .53, .51
    elif failure == "point_undefined":
        result[1][0, 0, 4, 0, 1] = True
    elif failure == "draw_undefined":
        result[4][20] = True
    result[2] = np.repeat((result[0][1] - result[0][0])[None], 100, axis=0)
    _, checks = diagnostic.summarize_statistics(*result)
    assert all(checks.values()) is (failure == "none")


def test_degenerate_required_statistics_fail_closed_and_descriptive_empty_buckets_do_not():
    values, chains, classes = synthetic_moments()
    values[:, :, :, 3] = 0
    output = diagnostic.paired_statistics(values, chains, classes, repeats=29)
    assert not output[4].any()
    np.testing.assert_array_equal(output[3][..., 3, :], 29)
    flags = np.zeros((3, 2, 2, 5, 4, 2), bool)
    flags[1, 1, 0, 4, 1, 1] = True
    flags[2, 1, 1, 4, 1, 1] = True  # All-row weights cannot rescue or block P3.
    np.testing.assert_array_equal(diagnostic.required_degenerate(flags), [False, True, False])
    values[:, 0] = 0
    output = diagnostic.paired_statistics(values, chains, classes, repeats=29)
    assert output[4].sum() == 29
    _, checks = diagnostic.summarize_statistics(*output)
    assert not checks["required_statistics_defined"]


def test_empty_descriptive_class_is_flagged_without_rescuing_or_blocking_primary():
    values, chains, classes = synthetic_moments()
    classes[classes == 1] = 0
    output = diagnostic.paired_statistics(values, chains, classes, repeats=29)
    assert output[1][:, :, 2].all()
    assert not diagnostic.required_degenerate(output[1]) and not output[4].any()
    classes[classes == 3] = 0
    output = diagnostic.paired_statistics(values, chains, classes, repeats=29)
    _, checks = diagnostic.summarize_statistics(*output)
    assert diagnostic.required_degenerate(output[1]) and output[4].all()
    assert not checks["required_statistics_defined"]


def write_fixture(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def plan_fixture(root, monkeypatch):
    monkeypatch.setattr(diagnostic, "REPOSITORY", root)
    paths = ("connectome/example.py", "scripts/followup_eval.py", "scripts/layer_probe.py", "scripts/event_student_diagnostic.py")
    for path in paths:
        write_fixture(root / path, "synthetic source")
    protocol = "RESEARCH_20261029_EVENT_DIAGNOSTIC.md"
    write_fixture(root / protocol, "synthetic fixed protocol")
    plan = {"schema_version": 1, "constants": copy.deepcopy(diagnostic.CONSTANTS),
            "protocol": {"path": protocol, "sha256": diagnostic.sha256(root / protocol)},
            "source_signatures": {p: diagnostic.sha256(root / p) for p in paths}, "runs": [], "inputs": {},
            "limitations": ["synthetic research-exposed fixture"]}
    common = {"holdout": 400, "init": "", "train_on_valid": "", "epochs": 4, "seed": 0, "batch": 128,
              "chunk": 1000, "lr": .002, "wd": .0001, "warmup_frac": .03, "rnn": "gru", "hidden": 128,
              "layers": 2, "d_in": 128, "distill_alpha": 1.}
    for name, teacher in zip(diagnostic.RUN_NAMES, ("LA32", "LA64")):
        run = {"name": name, "checkpoint": f"runs/{name}/last.pt", "meta": f"runs/{name}/meta.json"}
        write_fixture(root / run["checkpoint"], "synthetic checkpoint")
        write_fixture(root / run["meta"], json.dumps({"args": {**common, "name": name, "distill": teacher}}))
        for key in ("checkpoint", "meta"):
            run[f"{key}_sha256"] = diagnostic.sha256(root / run[key])
        plan["runs"].append(run)
    for key, path in diagnostic.INPUT_PATHS.items():
        source = root / path
        source.parent.mkdir(parents=True, exist_ok=True)
        np.save(source, np.zeros((2, 5), np.float16 if key == "P3" else np.float32))
        plan["inputs"][key] = {"path": path, **({"signature": diagnostic.file_signature(source)} if key in ("X", "Y", "P3")
                                                else {"sha256": diagnostic.sha256(source)})}
    return plan


@pytest.mark.parametrize("fault", ["none", "source", "checkpoint", "meta", "fingerprint", "chain", "protocol", "recipe", "recipe_difference", "constants"])
def test_plan_hashes_and_provenance_are_checked_before_gpu(tmp_path, monkeypatch, fault):
    plan = plan_fixture(tmp_path, monkeypatch)
    if fault == "source":
        plan["source_signatures"]["connectome/example.py"] = "0" * 64
    elif fault in ("checkpoint", "meta"):
        plan["runs"][0][f"{fault}_sha256"] = "0" * 64
    elif fault == "fingerprint":
        plan["inputs"]["X"]["signature"]["mtime_ns"] += 1
    elif fault == "chain":
        plan["inputs"]["chain"]["sha256"] = "0" * 64
    elif fault == "protocol":
        plan["protocol"]["sha256"] = "0" * 64
    elif fault == "constants":
        plan["constants"]["bootstrap_repeats"] = 1000
    elif fault in ("recipe", "recipe_difference"):
        path = tmp_path / plan["runs"][0]["meta"]
        data = json.loads(path.read_text())
        data["args"]["train_on_valid" if fault == "recipe" else "aug_shift"] = "A" if fault == "recipe" else .3
        path.write_text(json.dumps(data))
        plan["runs"][0]["meta_sha256"] = diagnostic.sha256(path)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(diagnostic, "configure_cuda", lambda: pytest.fail("GPU initialized before plan validation"))
    if fault == "none":
        assert diagnostic.validate_plan(path) == plan
    else:
        monkeypatch.setattr(sys, "argv", ["diagnostic", "--plan", str(path), "--out", str(tmp_path / "new.json")])
        with pytest.raises(ValueError):
            diagnostic.main()


def test_fixed_holdout_and_sorted_rounded_class_convention(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostic, "REPOSITORY", tmp_path)
    signatures = {key: {"signature": {"shape": [10607, 20000] + ({"X": [112], "Y": [2], "P3": []}[key]),
                                     "dtype": "float16" if key == "P3" else "float32"}} for key in ("X", "Y", "P3")}
    directory = tmp_path / "runs/probes"
    directory.mkdir(parents=True)
    ticks = np.array([.4, .1, .3, .2])[np.arange(10607) % 4] + 1e-9
    chains = np.arange(10607 + 1873) // 2
    np.save(directory / "train_tick.npy", ticks)
    np.save(directory / "chain_ids_m2.npy", chains)
    cohort = diagnostic.cohort_metadata({"inputs": signatures})
    expected = np.sort(np.random.default_rng(0).permutation(10607)[:400])
    np.testing.assert_array_equal(cohort["holdout_ids"], expected)
    np.testing.assert_array_equal(cohort["class_ids"], np.array([3, 0, 2, 1])[expected % 4])
    np.testing.assert_array_equal(cohort["holdout_chain_ids"], chains[expected])
    np.save(directory / "chain_ids_m2.npy", chains[:-1])
    with pytest.raises(ValueError, match="chain metadata"):
        diagnostic.cohort_metadata({"inputs": signatures})


def test_exclusive_output_collision_precedes_inputs(tmp_path, monkeypatch):
    out = tmp_path / "report.json"
    monkeypatch.setattr(diagnostic, "validate_plan", lambda *args: pytest.fail("opened plan before collision check"))
    monkeypatch.setattr(sys, "argv", ["diagnostic", "--plan", "absent.json", "--out", str(out)])
    for path in (out.with_suffix(".npz"), out):
        path.write_text("keep")
        with pytest.raises(FileExistsError):
            diagnostic.main()
        assert path.read_text() == "keep"


def test_mocked_inference_keeps_original_content_hashes_and_serializes(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostic, "T", 300)
    x = np.concatenate([steps([110, 180, 260]), steps([130, 220]), steps([]), steps([150, 290])])
    rng = np.random.default_rng(19)
    y = rng.normal(0, .7, (4, 300, 2)).astype(np.float32)
    p3 = rng.uniform(.1, 1, (4, 300)).astype(np.float16)
    train = SimpleNamespace(Xa=SimpleNamespace(read_into=lambda out, ids: np.copyto(out, x[ids])),
                            Pa=SimpleNamespace(mm=p3, dtype=p3.dtype))
    ids = np.array([0, 2, 3])
    cohort = {"holdout_ids": ids, "holdout_chain_ids": np.array([0, 1, 1]),
              "class_ids": np.array([0, 2, 3]), "class_values": np.arange(4.)}
    calls = []
    monkeypatch.setattr(diagnostic, "load_run", lambda name, device: (SimpleNamespace(float=lambda: name), {"name": name}))
    def predict(model, split, selected, device, batch, chunk):
        calls.append((model, selected.tolist(), str(device), batch, chunk))
        return y[selected] * .8, y[selected].copy(), np.zeros((len(selected), 300), bool)
    monkeypatch.setattr(diagnostic, "predict_split", predict)
    values, arrays, models, mapping, excluded, hashes = diagnostic.infer(train, cohort, torch.device("cpu"))
    assert [call[0] for call in calls] == list(diagnostic.RUN_NAMES)
    assert all(call[1:] == ([0, 2, 3], "cpu", 64, 1000) for call in calls)
    for key, source in (("X", x), ("Y", y), ("P3", p3)):
        assert hashes[key] == array_hash(source[ids])
    assert values.shape == (2, 2, 3, 4, 6, 2)
    assert arrays[mapping[diagnostic.RUN_NAMES[0]]["p3"]["class3"]].shape == (3, 4, 6, 2)
    np.testing.assert_array_equal(arrays[mapping[diagnostic.RUN_NAMES[0]]["p3"]["class3"]][:2], 0)
    assert excluded["p3"].shape == (3, 2, 2) and set(models) == set(diagnostic.RUN_NAMES)
    out = tmp_path / "synthetic.json"
    diagnostic.write_report(out, {"moments_artifact": {"runs": mapping}, "checks": {"passed": False}}, arrays)
    report = json.loads(out.read_text())
    assert report["moments_artifact"]["sha256"] == diagnostic.sha256(out.with_suffix(".npz"))
    with np.load(out.with_suffix(".npz"), allow_pickle=False) as stored:
        for key in arrays:
            assert np.isfinite(stored[key]).all()
            np.testing.assert_array_equal(stored[key], arrays[key])
