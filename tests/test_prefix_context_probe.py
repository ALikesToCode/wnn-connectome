"""Synthetic CPU checks for the preregistered frozen context screen."""
import copy
import json
import sys

import numpy as np
import pytest
import torch

from connectome.data import holdout_split
from connectome.model import ModelConfig, SeqModel
from scripts import prefix_context_probe as probe
from scripts.layer_probe import Capture
from scripts.prefix_context_core import (
    KINDS,
    PAIR_INDICES,
    PRODUCT_PAIRS,
    ROWS,
    SEED,
    class_shuffle,
    designs,
    fit_pair,
    fit_pca,
    prediction_moments,
    prefix_features,
    preprocess,
    sampled_rows,
    select_cohorts,
    transform,
)


def packet(n=32, rows=12, start=0, seed=7, interaction=False):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 4))
    hidden = rng.normal(size=(n, rows, 16)).astype(np.float32)
    pred = np.stack([.2 * hidden[..., 0], -.2 * hidden[..., 1]], -1)
    y = pred.copy()
    if interaction:
        y[..., 0] += .35 * z[:, None, 0] * hidden[..., 2]
        y[..., 1] += .35 * z[:, None, 1] * hidden[..., 3]
    return {"ids": np.arange(start, start + n), "chains": np.arange(start, start + n),
            "classes": np.arange(n) % 4, "rows": np.broadcast_to(np.arange(99, 99 + rows), (n, rows)).copy(),
            "inverse": np.full((n, rows), 19901 / rows), "context": np.tile(z, (1, 56)),
            "hidden": hidden, "pred": pred, "y": y, "p3": rng.uniform(.1, .9, (n, rows)).astype(np.float32)}


def test_prefix_uses_exactly_first_99_raw_rows_and_population_std():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(3, 310, 112)).astype(np.float32)
    actual = prefix_features(x)
    np.testing.assert_array_equal(actual[:, :112], x[:, :99].astype(np.float64).mean(1))
    np.testing.assert_array_equal(actual[:, 112:], x[:, :99].astype(np.float64).std(1, ddof=0))
    x[:, 99:] = np.nan
    np.testing.assert_array_equal(prefix_features(x), actual)
    with pytest.raises(ValueError, match="shape"):
        prefix_features(x[:, :98])


def test_row_sampling_is_fixed_distinct_and_independent_of_batch_order():
    ids = np.array([17, 3, 81])
    rows = sampled_rows(ids, 1200)
    assert rows.shape == (3, 128) and (rows >= 99).all() and (rows < 1200).all()
    assert (np.diff(rows, axis=1) > 0).all()
    np.testing.assert_array_equal(rows[::-1], sampled_rows(ids[::-1], 1200))
    expected = np.sort(np.random.default_rng(np.random.SeedSequence([SEED, 1, 17]))
                       .choice(np.arange(99, 1200), 128, replace=False))
    np.testing.assert_array_equal(rows[0], expected)
    with pytest.raises(ValueError, match="too short"):
        sampled_rows(ids, 200)


def test_frozen_extraction_carries_prefix_and_state_without_label_or_future_leakage():
    torch.manual_seed(13)
    rng = np.random.default_rng(13)
    model = SeqModel(ModelConfig(hidden=16, d_in=16)).eval()
    arrays = {"X": rng.normal(size=(2, 1101, 112)).astype(np.float32),
              "Y": rng.normal(size=(2, 1101, 2)).astype(np.float32),
              "P3": np.full((2, 1101), .375, np.float16)}
    arrays["Y"][:, :99] = np.nan  # Prefix labels are never read.
    before = copy.deepcopy(model.state_dict())
    data = probe.extract(model, arrays, np.arange(2), np.arange(2), np.arange(2), 1, "cpu")
    with torch.no_grad(), Capture(model) as capture:
        full = model(torch.from_numpy(arrays["X"]))[0].numpy()
        h2 = capture.values["h2"].numpy().copy()
    np.testing.assert_allclose(data["pred"], full[np.arange(2)[:, None], data["rows"]], atol=2e-6, rtol=2e-5)
    np.testing.assert_allclose(data["hidden"], h2[np.arange(2)[:, None], data["rows"]], atol=2e-6, rtol=2e-5)
    np.testing.assert_array_equal(data["p3"], np.full((2, ROWS), .375, np.float32))
    np.testing.assert_allclose(data["inverse"].sum(1), [1002, 1002], atol=0, rtol=0)
    arrays["X"][:, 700:] += 50
    changed = probe.extract(model, arrays, np.arange(2), np.arange(2), np.arange(2), 2, "cpu")
    np.testing.assert_array_equal(changed["context"], data["context"])
    early = data["rows"] < 700
    np.testing.assert_allclose(changed["pred"][early], data["pred"][early], atol=2e-6, rtol=2e-5)
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in before.items())
    assert not model.training and not model.rnns[1]._forward_hooks


def test_cohorts_are_exact_disjoint_and_exclude_every_holdout_chain():
    n, nv = 4000, 13
    chains = np.arange(n + nv) // 2
    fitting, holdout = holdout_split(n, 400, 0)
    chains[fitting[0]] = chains[holdout[0]]
    cohorts, receipt = select_cohorts(chains, n, nv)
    again, _ = select_cohorts(chains, n, nv)
    assert len(cohorts) == 4 and all(len(ids) == 256 for ids in cohorts)
    assert receipt["chain_linked_fitting_excluded"] > 0
    for i, ids in enumerate(cohorts):
        np.testing.assert_array_equal(ids, again[i])
        assert not np.intersect1d(ids, holdout).size
        assert not np.intersect1d(chains[ids], chains[holdout]).size
        for other in cohorts[:i]:
            assert not np.intersect1d(chains[ids], chains[other]).size


@pytest.mark.parametrize("fault", ["length", "negative", "float", "too_small"])
def test_invalid_chain_maps_or_insufficient_pool_fail_closed(fault):
    chains = np.arange(1600)
    if fault == "length":
        chains = chains[:-1]
    elif fault == "negative":
        chains[0] = -1
    elif fault == "float":
        chains = chains.astype(float)
    else:
        chains[:] = 0
    with pytest.raises(ValueError):
        select_cohorts(chains, 1590, 10)


def test_preprocessing_is_fit_only_and_hidden_pca_is_unscaled():
    data = packet()
    indices = np.arange(24)
    first = preprocess(data, indices)
    data["context"][24:] += 10000
    data["hidden"][24:] *= 2000
    second = preprocess(data, indices)
    for branch in first:
        for key in first[branch]:
            np.testing.assert_array_equal(first[branch][key], second[branch][key])
    np.testing.assert_array_equal(first["hidden"]["scale"], np.ones(16))
    np.testing.assert_allclose(first["context"]["mean"], data["context"][indices].mean(0))
    constant = fit_pca(np.ones((20, 8)), 4, True)
    assert np.isfinite(transform(np.ones((3, 8)), constant)).all()
    np.testing.assert_array_equal(constant["explained_ratio"], np.zeros(4))


def test_class_shuffle_is_local_class_preserving_and_reports_singletons():
    classes = np.array([0, 0, 0, 1, 1, 2])
    order, receipt = class_shuffle(classes, SEED)
    np.testing.assert_array_equal(classes[order], classes)
    assert sorted(order) == list(range(6)) and order[-1] == 5
    assert receipt["singleton_sequences"] == 1
    assert receipt["unchanged_sequences"] == int(np.count_nonzero(order == np.arange(6)))
    np.testing.assert_array_equal(order, class_shuffle(classes, SEED)[0])


def test_controls_keep_actual_additive_context_and_match_interaction_width():
    data = packet()
    pca = preprocess(data, np.arange(24))
    indices = np.arange(24, 32)
    output, order, _ = designs(data, indices, pca, SEED)
    additive = output["additive"]
    assert additive.shape[-1] == 21
    for kind in KINDS[1:]:
        assert output[kind].shape[-1] == 85
        np.testing.assert_array_equal(output[kind][..., :21], additive)
    z = transform(data["context"][indices], pca["context"])
    v = transform(data["hidden"][indices], pca["hidden"])
    expected = (z[order, None, :, None] * v[:, :, None, :]).reshape(8, 12, 64)
    np.testing.assert_array_equal(output["shuffled_interaction_only"][..., 21:], expected)
    np.testing.assert_array_equal(data["classes"][indices][order], data["classes"][indices])
    expected_indices = np.sort(np.random.default_rng(SEED).choice(136, 64, replace=False))
    np.testing.assert_array_equal(PAIR_INDICES, expected_indices)
    assert len(np.unique(PRODUCT_PAIRS, axis=0)) == 64


def test_encoded_context_can_be_the_same_product_as_the_hidden_control():
    data = packet(n=8)
    z = data["context"][:, :4]
    data["hidden"][..., :4] = z[:, None, :]
    # Identity PCA coordinates make this exact rather than relying on approximate fitting.
    pca = {"context": {"mean": np.zeros(224), "scale": np.ones(224), "components": np.eye(224)[:4]},
           "hidden": {"mean": np.zeros(16), "scale": np.ones(16), "components": np.eye(16)}}
    out, _, _ = designs(data, np.arange(8), pca, SEED)
    selected = int(np.flatnonzero(PRODUCT_PAIRS[:, 0] < 4)[0])
    i, j = PRODUCT_PAIRS[selected]
    # z is already a coordinate of h2: this apparent context interaction adds no new information.
    np.testing.assert_allclose(out["interaction"][..., 21 + i * 16 + j],
                               out["hidden_products"][..., 21 + selected], atol=1e-7, rtol=1e-7)


def test_zero_correction_and_zero_target_mass_remain_exact_baselines_with_fold_local_pcas():
    fit, evaluation = packet(), packet(start=100, seed=12)
    for data in (fit, evaluation):
        data["y"][..., 1] = 0
        data["pred"][..., 1] = 0
    report, saved, moments = fit_pair(fit, evaluation)
    for kind in KINDS:
        assert all(choice["shrink"] == 0 for choice in report["choices"][kind])
        assert not np.count_nonzero(saved[f"coef_{kind}"])
        for part in moments:
            np.testing.assert_array_equal(moments[part][kind], moments[part]["base"])
    for fold in range(4):
        inner, held = saved["fold_ids"] != fold, saved["fold_ids"] == fold
        np.testing.assert_array_equal(saved[f"fold{fold}_fit_ids"], fit["ids"][inner])
        np.testing.assert_array_equal(saved[f"fold{fold}_other_ids"], fit["ids"][held])
        np.testing.assert_allclose(saved[f"fold{fold}_context_mean"], fit["context"][inner].mean(0))
        assert not np.intersect1d(saved[f"fold{fold}_fit_shuffled_ids"], fit["ids"][held]).size
        assert set(saved[f"fold{fold}_other_shuffled_ids"]) == set(fit["ids"][held])


def test_interaction_screen_recovers_synthetic_context_dependence_against_both_controls():
    fit, evaluation = packet(n=64, interaction=True), packet(n=32, start=100, seed=19, interaction=True)
    _, _, moments = fit_pair(fit, evaluation)
    scores = {kind: probe.score_moments(value)["mean"] for kind, value in moments["all"].items()}
    assert scores["interaction"] > .99
    for kind in ("base", "additive", "shuffled_interaction_only", "hidden_products"):
        assert scores["interaction"] > scores[kind] + .1


def test_weighted_global_clipped_metric_and_early_window_match_literal_calculation():
    data = packet(n=5, rows=8)
    rng = np.random.default_rng(11)
    data["y"] = (rng.normal(size=(5, 8, 2)) * 3).astype(np.float32)
    pred = (rng.normal(size=(5, 8, 2)) * 3).astype(np.float32)
    data["rows"][:, 4:] += 500
    moments = prediction_moments(data, {"base": pred})
    for part, keep in (("all", np.ones((5, 8), bool)), ("early_99_500", data["rows"] < 500)):
        expected = []
        for target in range(2):
            y, p = np.clip(data["y"][..., target], -2, 2).astype(float), np.clip(pred[..., target], -2, 2).astype(float)
            w = np.abs(y) * data["p3"].astype(float) * data["inverse"] * keep
            dy, dp = y - (w * y).sum() / w.sum(), p - (w * p).sum() / w.sum()
            expected.append((w * dy * dp).sum() / np.sqrt((w * dy * dy).sum() * (w * dp * dp).sum()))
        score = probe.score_moments(moments[part]["base"])
        assert [score["t0"], score["t1"]] == pytest.approx(expected, abs=1e-12)


def test_hidden_product_tie_fails_fixed_gate_even_when_other_gains_are_large():
    data = packet(n=20)
    rng = np.random.default_rng(99)
    data["y"] = rng.normal(size=data["y"].shape).astype(np.float32)
    predictions = {kind: rng.normal(size=data["y"].shape).astype(np.float32) for kind in ("base", *KINDS)}
    predictions["interaction"] = data["y"]
    predictions["hidden_products"] = data["y"]
    summary = probe.summarize(prediction_moments(data, predictions), data["chains"], SEED)
    assert summary["checks"]["gain_base"] and summary["checks"]["gain_additive"]
    assert not summary["checks"]["gain_hidden_products"] and not summary["checks"]["ci_lower_hidden_products"]
    assert not summary["passed"]


def test_two_pair_null_screen_saves_independent_cohorts_and_pooled_moments():
    packets = {name: packet(n=16, start=100 * i, seed=50 + i) for i, name in enumerate(probe.COHORT_NAMES)}
    report, saved = probe.screen(packets, "cpu")
    assert not report["passed"] and set(report["evaluations"]) == {"eval0", "eval1", "pooled"}
    assert report["evaluations"]["pooled"]["sequences"] == 32
    for pair in range(2):
        for kind in KINDS:
            assert all(choice["shrink"] == 0 for choice in report["pairs"][str(pair)]["choices"][kind])
        assert saved[f"eval{pair}_all_base_moments"].shape == (16, 6, 2)
    packets["eval1"]["chains"][0] = packets["fit0"]["chains"][0]
    with pytest.raises(ValueError, match="share known"):
        probe.screen(packets, "cpu")


@pytest.mark.parametrize("bad", [{}, {"train_on_valid": "A", "init": "", "holdout": 400},
                                  {"train_on_valid": "", "holdout": 400},
                                  {"train_on_valid": "", "init": "base.pt", "holdout": 400},
                                  {"train_on_valid": "", "init": "", "holdout": 0}])
def test_checkpoint_metadata_requires_explicit_fixed_train_only_provenance(bad):
    with pytest.raises(ValueError, match="explicitly declare"):
        probe.checked_metadata({"args": bad})


def test_input_loader_never_opens_validation_labels_or_masks(tmp_path, monkeypatch):
    class Header:
        def __init__(self, shape):
            self.shape, self.ndim, self.dtype = shape, len(shape), np.dtype(np.float32)

        def __len__(self):
            return self.shape[0]

    opened = []
    def read(path, **kwargs):
        key = "/".join(path.parts[-2:])
        opened.append(key)
        return {"train/X.npy": Header((1500, 20000, 112)), "train/Y.npy": Header((1500, 20000, 2)),
                "train/P3.npy": Header((1500, 20000)), "valid/X.npy": Header((3, 20000, 112)),
                "probes/chain_ids_m2.npy": np.arange(1503),
                "probes/train_tick.npy": np.tile([.0001, .00015, .0002, .00025], 375)}[key]

    monkeypatch.setattr(probe, "ROOT", tmp_path / "data")
    monkeypatch.setattr(probe, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(np, "load", read)
    monkeypatch.setattr(probe, "sha256", lambda _: "0" * 64)
    _, cohorts, _, classes, _ = probe.open_inputs()
    assert all(len(ids) == 256 for ids in cohorts) and set(classes) == {0, 1, 2, 3}
    assert opened == ["train/X.npy", "train/Y.npy", "train/P3.npy", "valid/X.npy",
                      "probes/chain_ids_m2.npy", "probes/train_tick.npy"]


def test_output_receipt_hash_and_exclusive_paths(tmp_path):
    out = tmp_path / "result.json"
    probe.write_outputs(out, {"passed": False}, {"ids": np.arange(4)})
    value = json.loads(out.read_text())
    assert value["artifact_sha256"] == probe.sha256(out.with_suffix(".npz"))
    with np.load(out.with_suffix(".npz"), allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["ids"], np.arange(4))
    previous = out.read_bytes()
    with pytest.raises(FileExistsError):
        probe.write_outputs(out, {}, {})
    assert out.read_bytes() == previous


def test_output_rejects_invalid_data_and_cleans_only_new_partial_files(tmp_path, monkeypatch):
    out = tmp_path / "result.json"
    neighbor = tmp_path / "keep.txt"
    neighbor.write_text("keep")
    with pytest.raises(ValueError):
        probe.write_outputs(out, {"nan": float("nan")}, {})
    with pytest.raises(ValueError, match="object arrays"):
        probe.write_outputs(out, {}, {"bad": np.array([{}], dtype=object)})
    def fail(*args, **kwargs):
        raise OSError("synthetic write failure")
    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError, match="synthetic write"):
        probe.write_outputs(out, {}, {})
    assert not out.exists() and not out.with_suffix(".npz").exists()
    assert neighbor.read_text() == "keep"


@pytest.mark.parametrize("flags", [("--batch", "0"), ("--rows", "16"), ("--prefix", "50")])
def test_cli_rejects_invalid_or_research_options_before_input_access(tmp_path, monkeypatch, flags):
    monkeypatch.setattr(probe, "load_base", lambda *args: pytest.fail("read checkpoint"))
    monkeypatch.setattr(sys, "argv", ["probe", "--out", str(tmp_path / "result.json"), "--device", "cpu", *flags])
    with pytest.raises(SystemExit) as error:
        probe.main()
    assert error.value.code == 2 and not list(tmp_path.iterdir())


@pytest.mark.parametrize("flags,expected", [((), "cuda:0"), (("--device", "cuda"), "cuda:0"),
                                           (("--device", "cuda:0"), "cuda:0"), (("--device", "cpu"), "cpu")])
def test_cli_resolves_index_before_cuda_memory_limit(tmp_path, monkeypatch, flags, expected):
    from torch.cuda._utils import _get_device_index

    class BeforeData(Exception):
        pass

    calls = []

    def memory_limit(fraction, device):
        # Use the installed API's validator without initializing or allocating on a GPU.
        calls.append((fraction, _get_device_index(device)))

    def stop(device):
        assert str(device) == expected
        raise BeforeData

    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", memory_limit)
    monkeypatch.setattr(probe, "load_base", stop)
    monkeypatch.setattr(sys, "argv", ["probe", "--out", str(tmp_path / "result.json"), *flags])
    with pytest.raises(BeforeData):
        probe.main()
    assert calls == ([] if expected == "cpu" else [(.3, 0)])
    assert not list(tmp_path.iterdir())
