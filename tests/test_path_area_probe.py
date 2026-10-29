"""Synthetic CPU tests for the fixed causal signed-area fitting-data screen."""
import copy
import json
import sys

import numpy as np
import pytest
import torch

from connectome.data import holdout_split
from connectome.model import ModelConfig, SeqModel
from scripts import path_area_probe as probe
from scripts import path_area_readout as readout
from scripts.layer_probe import Capture
from scripts.path_area_features import (
    COHORT_NAMES,
    CONTROLS,
    KINDS,
    PAIR_INDICES,
    PRODUCT_PAIRS,
    ROWS,
    SEED,
    joint_permutations,
    path_features,
    project_raw,
    sampled_rows,
    select_cohorts,
    signed_area,
    source_projection,
    time_area,
    validate_samples,
)


def packet(n=32, rows=12, start=0, seed=7, signal=False):
    rng = np.random.default_rng(seed)
    hidden = rng.normal(size=(n, rows, 8)).astype(np.float32)
    pred = np.stack([.2 * hidden[..., 0], -.2 * hidden[..., 1]], -1)
    data = {"ids": np.arange(start, start + n), "chains": np.arange(start, start + n),
            "rows": np.broadcast_to(np.arange(99, 99 + rows), (n, rows)).copy(),
            "inverse": np.full((n, rows), 19901 / rows), "hidden": hidden, "pred": pred,
            "y": pred.copy(), "p3": rng.uniform(.1, .9, (n, rows)).astype(np.float32),
            "permutations": np.broadcast_to(np.arange(64, dtype=np.uint8), (n, rows, 64)).copy()}
    data.update({key: rng.normal(size=(n, rows, 8)) for key in ("endpoint", "displacement", "time_area")})
    data.update({key: rng.normal(size=(n, rows, 16)) for key in ("area", "symmetric", "shuffled")})
    if signal:
        data["y"] += (.35 * data["area"][..., :2]).astype(np.float32)
    return data


def test_signed_area_distinguishes_orders_with_identical_endpoints():
    increments = np.zeros((64, 8))
    increments[0, 0], increments[1, 4] = 2, 3
    reversed_order = increments[[1, 0, *range(2, 64)]]
    np.testing.assert_array_equal(increments.sum(0), reversed_order.sum(0))
    assert signed_area(increments)[0, 0] == 3
    assert signed_area(reversed_order)[0, 0] == -3
    expected = np.zeros((4, 4))
    for i in range(64):
        for j in range(i + 1, 64):
            expected += .5 * (np.outer(increments[i, :4], increments[j, 4:])
                              - np.outer(increments[j, :4], increments[i, 4:]))
    np.testing.assert_array_equal(signed_area(increments), expected)


def test_time_area_literal_formula_and_constant_velocity_zero():
    d = np.random.default_rng(1).normal(size=(64, 8))
    z, expected = np.zeros(8), np.zeros(8)
    for k, step in enumerate(d):
        expected += .5 * ((k / 64) * step - z / 64)
        z += step
    np.testing.assert_allclose(time_area(d), expected, atol=1e-14, rtol=1e-14)
    np.testing.assert_array_equal(time_area(np.tile(np.arange(8) / 2, (64, 1))), np.zeros(8))


def test_joint_shuffle_preserves_increments_endpoints_and_simultaneity():
    d = np.random.default_rng(2).normal(size=(1, 1, 64, 8))
    d[..., 4] = 2 * d[..., 0]
    permutations = joint_permutations(np.array([31]), np.array([[200]]))
    expected = np.random.default_rng(np.random.SeedSequence([SEED, 3, 31, 200])).permutation(64)
    np.testing.assert_array_equal(permutations[0, 0], expected)
    shuffled = np.take_along_axis(d, permutations[..., None], axis=-2)
    np.testing.assert_array_equal(np.sort(permutations, -1), np.arange(64)[None, None])
    np.testing.assert_array_equal(shuffled[0, 0], d[0, 0, expected])
    np.testing.assert_array_equal(shuffled[..., 4], 2 * shuffled[..., 0])
    np.testing.assert_allclose(shuffled.sum(-2), d.sum(-2), atol=1e-13, rtol=0)


def test_projection_uses_frozen_raw_blocks_normalization_and_saves_svd():
    rng = np.random.default_rng(3)
    w, mean, std = rng.normal(size=(16, 224)), rng.normal(size=224), rng.uniform(.5, 2, 224)
    projection = source_projection(w, mean, std)
    x = rng.normal(size=(2, 70, 112))
    q = project_raw(x, projection)
    for i, a in enumerate((0, 52)):
        u, s, vh = (projection[key][i] for key in ("svd_left", "singular_values", "svd_right"))
        np.testing.assert_allclose((u * s) @ vh, w[:, a:a + 52], atol=1e-13, rtol=1e-13)
        assert (vh[np.arange(len(vh)), np.abs(vh).argmax(1)] > 0).all()
        np.testing.assert_array_equal(projection["matrix"][i], vh[:4])
        np.testing.assert_allclose(q[..., i * 4:(i + 1) * 4],
                                   ((x[..., a:a + 52] - mean[a:a + 52]) / std[a:a + 52]) @ vh[:4].T)
    w[:, 104:], mean[104:], std[104:], x[..., 104:] = 1e5, 2e5, 3e5, -1e5
    changed = source_projection(w, mean, std)
    np.testing.assert_array_equal(project_raw(x, changed), q)
    std[0] = 0
    with pytest.raises(ValueError, match="positive"):
        source_projection(w, mean, std)


def test_path_windows_are_causal_and_independent_of_batch_order():
    q = np.random.default_rng(4).normal(size=(2, 250, 8)).cumsum(1)
    ids, rows = np.array([8, 17]), np.array([[99, 150], [110, 130]])
    first = path_features(q, ids, rows)
    for key, value in first.items():
        np.testing.assert_array_equal(path_features(q[::-1], ids[::-1], rows[::-1])[key][::-1], value)
    np.testing.assert_array_equal(first["endpoint"], q[np.arange(2)[:, None], rows])
    np.testing.assert_array_equal(first["displacement"], q[np.arange(2)[:, None], rows] - q[np.arange(2)[:, None], rows - 64])
    q[:, 151:] = np.nan
    for key, value in first.items():
        np.testing.assert_array_equal(path_features(q, ids, rows)[key], value)
    with pytest.raises(ValueError, match="positions"):
        path_features(q, ids, rows - 100)


def test_fixed_sampling_and_chain_exclusion_include_prior_cohort_neighbors():
    n, nv = 6000, 7
    chains, prior = np.arange(n + nv) // 2, np.arange(1024)
    fitting, holdout = holdout_split(n, 400, 0)
    chains[3000] = chains[prior[0]]
    cohorts, receipt = select_cohorts(chains, n, nv, prior)
    assert receipt["prior_chain_excluded_after_holdout"] > 0
    assert all(len(ids) == 256 for ids in cohorts)
    for i, ids in enumerate(cohorts):
        assert np.isin(ids, fitting).all() and 3000 not in ids
        assert not np.intersect1d(chains[ids], chains[np.r_[holdout, prior]]).size
        for other in cohorts[:i]:
            assert not np.intersect1d(chains[ids], chains[other]).size
    rows = sampled_rows(np.array([31, 9]), 1101)
    assert rows.shape == (2, ROWS) and (rows >= 99).all() and (rows < 1101).all()
    assert (np.diff(rows, axis=1) > 0).all()
    expected = np.sort(np.random.default_rng(np.random.SeedSequence([SEED, 1, 31])).choice(np.arange(99, 1101), 128, False))
    np.testing.assert_array_equal(rows[0], expected)


@pytest.mark.parametrize("fault", ["length", "negative", "float", "prior", "too_small"])
def test_invalid_chain_or_prior_metadata_fails_closed(fault):
    chains, prior = np.arange(4003), np.arange(1024)
    if fault == "length":
        chains = chains[:-1]
    elif fault == "negative":
        chains[0] = -1
    elif fault == "float":
        chains = chains.astype(float)
    elif fault == "prior":
        prior[0] = 5000
    else:
        chains[:] = 0
    with pytest.raises(ValueError):
        select_cohorts(chains, 4000, 3, prior)


def test_extraction_carries_chunks_resets_batches_and_hashes_only_selected_labels():
    torch.manual_seed(13)
    rng = np.random.default_rng(13)
    model = SeqModel(ModelConfig(hidden=8, d_in=8)).eval()
    arrays = {"X": rng.normal(size=(2, 1101, 112)).astype(np.float32),
              "Y": rng.normal(size=(2, 1101, 2)).astype(np.float32), "P3": np.full((2, 1101), .375, np.float16)}
    arrays["Y"][:, :99] = np.nan
    projection = source_projection(model.inp.weight.detach().numpy(), model.feat_mean.numpy(), model.feat_std.numpy())
    before = copy.deepcopy(model.state_dict())
    first, hashes = probe.extract(model, arrays, np.arange(2), np.arange(2), projection, 1, "cpu")
    batched, other_hashes = probe.extract(model, arrays, np.arange(2), np.arange(2), projection, 2, "cpu")
    assert hashes["raw_X_per_sequence_sha256"] == other_hashes["raw_X_per_sequence_sha256"]
    for sid in range(2):
        assert hashes["raw_X_per_sequence_sha256"][str(sid)] == probe.array_hash(arrays["X"][sid])
    with torch.no_grad(), Capture(model) as capture:
        full = model(torch.from_numpy(arrays["X"]))[0].numpy()
        h2 = capture.values["h2"].numpy().copy()
    for key in first:
        np.testing.assert_allclose(batched[key], first[key], atol=2e-6, rtol=2e-5)
    np.testing.assert_allclose(first["pred"], full[np.arange(2)[:, None], first["rows"]], atol=2e-6, rtol=2e-5)
    np.testing.assert_allclose(first["hidden"], h2[np.arange(2)[:, None], first["rows"]], atol=2e-6, rtol=2e-5)
    np.testing.assert_array_equal(first["p3"], np.full((2, 128), .375, np.float32))
    np.testing.assert_array_equal(first["inverse"].sum(1), np.full(2, 1002))
    arrays["X"][:, 700:] += 50
    later, _ = probe.extract(model, arrays, np.arange(2), np.arange(2), projection, 2, "cpu")
    early = first["rows"] < 700
    for key in ("pred", "hidden", "area", "shuffled", "time_area", "endpoint"):
        np.testing.assert_allclose(later[key][early], first[key][early], atol=2e-6, rtol=2e-5)
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in before.items())
    assert not model.training and not model.rnns[1]._forward_hooks


def test_pca_fit_partition_and_equal_width_controls_keep_actual_common_path():
    data = packet()
    indices = np.arange(24)
    pca = readout.preprocess(data, indices)
    data["hidden"][24:] += 10000
    for key, value in pca.items():
        np.testing.assert_array_equal(value, readout.preprocess(data, indices)[key])
    np.testing.assert_array_equal(pca["scale"], np.ones(8))
    designs = readout.designs(data, indices, pca)
    for key in KINDS[1:]:
        assert designs[key].shape[-1] == designs["common"].shape[-1] + 16
        np.testing.assert_array_equal(designs[key][..., :-16], designs["common"])
    expected = np.sort(np.random.default_rng(SEED).choice(36, 16, False))
    np.testing.assert_array_equal(PAIR_INDICES, expected)
    assert len(np.unique(PRODUCT_PAIRS, axis=0)) == 16


def test_null_and_zero_mass_choose_zero_correction_with_fold_local_pca():
    fit, evaluation = packet(), packet(start=100, seed=12)
    for data in (fit, evaluation):
        data["y"][..., 1] = data["pred"][..., 1] = 0
    report, saved, moments = readout.fit_pair(fit, evaluation)
    for kind in KINDS:
        assert all(choice["shrink"] == 0 for choice in report["choices"][kind])
        np.testing.assert_array_equal(moments[kind], moments["base"])
    for fold in range(4):
        inner, held = saved["fold_ids"] != fold, saved["fold_ids"] == fold
        np.testing.assert_allclose(saved[f"fold{fold}_hidden_mean"], fit["hidden"][inner].astype(float).reshape(-1, 8).mean(0))
        np.testing.assert_array_equal(saved[f"fold{fold}_fit_ids"], fit["ids"][inner])
        assert not np.intersect1d(saved[f"fold{fold}_fit_ids"], fit["ids"][held]).size


def test_ridge_pipeline_recovers_synthetic_area_signal_against_all_controls():
    _, _, moments = readout.fit_pair(packet(n=64, signal=True), packet(start=100, seed=19, signal=True))
    scores = {kind: readout.score_moments(value)["mean"] for kind, value in moments.items()}
    assert scores["area"] > .99
    assert all(scores["area"] > scores[kind] + .1 for kind in ("base", *CONTROLS))


def test_sample_weight_global_clipped_pearson_has_no_floor():
    data = packet(n=5, rows=8)
    rng = np.random.default_rng(11)
    data["y"] = (rng.normal(size=(5, 8, 2)) * 3).astype(np.float32)
    pred = (rng.normal(size=(5, 8, 2)) * 3).astype(np.float32)
    data["p3"][:, :2] = 0
    data["inverse"] *= np.arange(1, 6)[:, None]
    moments = readout.prediction_moments(data, {"base": pred})["base"]
    expected = []
    for target in range(2):
        y, p = np.clip(data["y"][..., target], -2, 2).astype(float), np.clip(pred[..., target], -2, 2).astype(float)
        w = abs(y) * data["p3"].astype(float) * data["inverse"]
        dy, dp = y - (w * y).sum() / w.sum(), p - (w * p).sum() / w.sum()
        expected.append((w * dy * dp).sum() / np.sqrt((w * dy * dy).sum() * (w * dp * dp).sum()))
    score = readout.score_moments(moments)
    assert [score["t0"], score["t1"]] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("control", CONTROLS)
def test_every_tied_control_fails_the_strict_gate(control):
    data = packet(n=16)
    rng = np.random.default_rng(33)
    data["y"] = rng.normal(size=data["y"].shape).astype(np.float32)
    predictions = {kind: rng.normal(size=data["y"].shape).astype(np.float32) for kind in ("base", *KINDS)}
    predictions["area"] = predictions[control] = data["y"]
    result = readout.summarize(readout.prediction_moments(data, predictions), data["chains"], SEED)
    assert result["checks"]["gain_base"]
    assert not result["checks"][f"gain_{control}"] and not result["checks"][f"ci_lower_{control}"]
    assert not result["passed"]


def test_pooled_or_first_cohort_success_cannot_rescue_second_failure(monkeypatch):
    packets = {name: packet(n=16, start=100 * i, seed=50 + i) for i, name in enumerate(COHORT_NAMES)}
    def fit(fitting, evaluation, pair, device):
        rng = np.random.default_rng(80 + pair)
        evaluation["y"] = rng.normal(size=evaluation["y"].shape).astype(np.float32)
        predictions = {kind: rng.normal(size=evaluation["y"].shape).astype(np.float32) for kind in ("base", *KINDS)}
        predictions["area"] = evaluation["y"] if pair == 0 else predictions["base"]
        return {}, {}, readout.prediction_moments(evaluation, predictions)
    monkeypatch.setattr(readout, "fit_pair", fit)
    report, saved = readout.screen(packets, "cpu")
    assert report["evaluations"]["eval0"]["passed"] and not report["evaluations"]["eval1"]["passed"]
    assert not report["passed"] and saved["eval1_area_moments"].shape == (16, 6, 2)
    packets["eval1"]["chains"][0] = packets["fit0"]["chains"][0]
    with pytest.raises(ValueError, match="share known"):
        readout.screen(packets, "cpu")


def test_large_mean_gain_does_not_rescue_target_loss():
    data = packet(n=16)
    rng = np.random.default_rng(91)
    data["y"] = rng.normal(size=data["y"].shape).astype(np.float32)
    predictions = {kind: rng.normal(size=data["y"].shape).astype(np.float32) for kind in ("base", *KINDS)}
    predictions["base"][..., 0] = data["y"][..., 0]
    predictions["area"] = data["y"].copy()
    predictions["area"][..., 0] += rng.normal(0, .1, data["y"].shape[:2]).astype(np.float32)
    result = readout.summarize(readout.prediction_moments(data, predictions), data["chains"], SEED)
    assert result["checks"]["gain_base"] and not result["checks"]["target_t0_no_loss"]
    assert not result["passed"]


def test_invalid_packets_reject_permutation_and_nonfinite_features():
    data = packet()
    data["permutations"][0, 0, 0] = 1
    with pytest.raises(ValueError, match="permutations"):
        validate_samples(data)
    data = packet()
    data["area"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        validate_samples(data)


def test_input_loader_reads_headers_and_chain_metadata_only(tmp_path, monkeypatch):
    class Header:
        def __init__(self, shape):
            self.shape, self.ndim, self.dtype = shape, len(shape), np.dtype(np.float32)
        def __len__(self):
            return self.shape[0]
        def __getitem__(self, key):
            pytest.fail("selected data before persisted preflight")
    opened = []
    def read(path, **kwargs):
        key = "/".join(path.parts[-2:])
        opened.append(key)
        return {"train/X.npy": Header((4000, 20000, 112)), "train/Y.npy": Header((4000, 20000, 2)),
                "train/P3.npy": Header((4000, 20000)), "valid/X.npy": Header((3, 20000, 112)),
                "probes/chain_ids_m2.npy": np.arange(4003)}[key]
    prior = {"cohorts": {name: {"ids": list(range(i * 256, (i + 1) * 256)),
                               "chains": list(range(i * 256, (i + 1) * 256))} for i, name in enumerate(COHORT_NAMES)}}
    monkeypatch.setattr(probe, "ROOT", tmp_path / "data")
    monkeypatch.setattr(probe, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(np, "load", read)
    monkeypatch.setattr(probe, "sha256", lambda _: "0" * 64)
    _, cohorts, _, _ = probe.open_inputs(prior)
    assert all(len(ids) == 256 for ids in cohorts)
    assert opened == ["train/X.npy", "train/Y.npy", "train/P3.npy", "valid/X.npy", "probes/chain_ids_m2.npy"]


@pytest.fixture
def frozen_files(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    (runs / probe.BASE_RUN).mkdir(parents=True)
    (runs / "r10_path_area").mkdir()
    model = SeqModel(ModelConfig())
    checkpoint = runs / probe.BASE_RUN / "last.pt"
    torch.save({"config": model.cfg.to_json(), "state_dict": model.state_dict()}, checkpoint)
    checkpoint.with_name("meta.json").write_text(json.dumps({"args": {"init": "", "train_on_valid": "", "holdout": 400}}))
    (tmp_path / "protocol.md").write_text("fixed protocol")
    (tmp_path / "prior.json").write_text(json.dumps({"cohorts": {}}))
    plan = {"protocol_path": "protocol.md", "protocol_sha256": probe.sha256(tmp_path / "protocol.md"),
            "prior_cohorts": "prior.json", "prior_cohorts_sha256": probe.sha256(tmp_path / "prior.json"),
            "checkpoint_sha256": probe.sha256(checkpoint)}
    plan_path = runs / probe.PLAN_PATH
    plan_path.write_text(json.dumps(plan))
    monkeypatch.setattr(probe, "RUNS", runs)
    monkeypatch.setattr(probe, "PLAN_SHA256", probe.sha256(plan_path))
    return tmp_path, checkpoint, plan_path


def test_frozen_loader_validates_hashes_and_explicit_metadata_before_data(frozen_files, monkeypatch):
    _directory, checkpoint, plan_path = frozen_files
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("data opened before provenance validation"))
    model, projection, _, _ = probe.load_base("cpu")
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    assert projection["matrix"].shape == (2, 4, 52)
    checkpoint.with_name("meta.json").write_text(json.dumps({"args": {"train_on_valid": "", "holdout": 400}}))
    with pytest.raises(ValueError, match="explicitly declare"):
        probe.load_base("cpu")
    plan_path.write_text("changed")
    with pytest.raises(ValueError, match="plan hash"):
        probe.load_base("cpu")


@pytest.mark.parametrize("fault", ["protocol", "prior", "checkpoint"])
def test_provenance_hash_mismatch_stops_before_checkpoint_or_data_load(frozen_files, monkeypatch, fault):
    directory, checkpoint, _plan = frozen_files
    path = {"protocol": directory / "protocol.md", "prior": directory / "prior.json", "checkpoint": checkpoint}[fault]
    path.write_bytes(path.read_bytes() + b"changed")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("loaded an unverified checkpoint"))
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("opened data before verifying provenance"))
    with pytest.raises(ValueError, match="hash differs|frozen base differs"):
        probe.load_base("cpu")


def test_preflight_is_written_before_inference_and_label_selection(tmp_path, monkeypatch):
    out = tmp_path / "screen.json"
    cohorts, chains = [np.arange(i * 4, (i + 1) * 4) for i in range(4)], np.arange(16)
    arrays = {"X": np.empty((16, 227, 0))}
    monkeypatch.setattr(probe, "load_base", lambda device: (None, {"matrix": np.eye(2)}, {}, {}))
    monkeypatch.setattr(probe, "open_inputs", lambda prior: (arrays, cohorts, chains, {}))
    class ReachedExtraction(Exception):
        pass
    def stop(*args):
        receipt = json.loads(out.with_suffix(".preflight.json").read_text())
        assert receipt["recorded_at_utc"].endswith("+00:00")
        assert receipt["inference_or_label_selection"] is False
        assert set(receipt["cohorts"]) == set(COHORT_NAMES)
        assert all(len(value["rows"][0]) == 128 for value in receipt["cohorts"].values())
        assert not out.exists() and not out.with_suffix(".npz").exists()
        raise ReachedExtraction
    monkeypatch.setattr(probe, "extract", stop)
    monkeypatch.setattr(sys, "argv", ["probe", "--out", str(out), "--device", "cpu"])
    with pytest.raises(ReachedExtraction):
        probe.main()
    with pytest.raises(FileExistsError):
        probe.validate_paths(out)


@pytest.mark.parametrize("flags,expected", [((), "cuda:0"), (("--device", "cuda"), "cuda:0"),
                                           (("--device", "cuda:0"), "cuda:0"), (("--device", "cpu"), "cpu")])
def test_cli_resolves_cuda_index_without_using_gpu(tmp_path, monkeypatch, flags, expected):
    from torch.cuda._utils import _get_device_index
    calls = []
    class BeforeData(Exception):
        pass
    def stop(device):
        assert str(device) == expected
        raise BeforeData
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda fraction, device: calls.append((fraction, _get_device_index(device))))
    monkeypatch.setattr(probe, "load_base", stop)
    monkeypatch.setattr(sys, "argv", ["probe", "--out", str(tmp_path / "screen.json"), *flags])
    with pytest.raises(BeforeData):
        probe.main()
    assert calls == ([] if expected == "cpu" else [(.3, 0)])


@pytest.mark.parametrize("flags", [("--batch", "0"), ("--window", "32"), ("--rows", "16")])
def test_cli_rejects_invalid_or_research_options_before_data(tmp_path, monkeypatch, flags):
    monkeypatch.setattr(probe, "load_base", lambda *args: pytest.fail("read checkpoint"))
    monkeypatch.setattr(sys, "argv", ["probe", "--out", str(tmp_path / "screen.json"), "--device", "cpu", *flags])
    with pytest.raises(SystemExit) as error:
        probe.main()
    assert error.value.code == 2 and not list(tmp_path.iterdir())


def test_output_refuses_existing_receipts_and_preserves_saved_arrays(tmp_path):
    out = tmp_path / "screen.json"
    data = packet(n=4)
    probe.write_outputs(out, {"passed": False}, data)
    receipt = json.loads(out.read_text())
    assert receipt["artifact_sha256"] == probe.sha256(out.with_suffix(".npz"))
    with np.load(out.with_suffix(".npz"), allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["permutations"], data["permutations"])
    previous = out.read_bytes()
    with pytest.raises(FileExistsError):
        probe.validate_paths(out)
    with pytest.raises(FileExistsError):
        probe.write_outputs(out, {}, {})
    assert out.read_bytes() == previous
