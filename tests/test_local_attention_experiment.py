"""Cohort-independent tests for the fixed attention fitting/evaluation boundary."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from connectome import local_attention_experiment as experiment
from connectome.input_prediction_metrics import sequence_moments
from connectome.local_attention_metrics import ARMS, decision_gates, paired_summary
from connectome.model import ModelConfig, SeqModel
from scripts import local_attention_eval as evaluation
from scripts import local_attention_train as training

torch.set_num_threads(2)


def synthetic_moments(correlations):
    correlations = np.asarray(correlations)
    values = np.zeros((*correlations.shape, 2, 5, 6, 2))
    values[..., 0, :] = values[..., 3, :] = values[..., 4, :] = 1.
    values[..., 5, :] = correlations[:, :, None, None, None]
    return values


def passing(phase="screen"):
    count = 1 if phase == "screen" else 3
    return paired_summary(synthetic_moments(np.tile([.62, .6, .59], (count, 1))),
                          np.array([1, 1, 2, 3, 4]), list(range(count)), repeats=29)


def test_shared_chain_scores_average_paired_model_scores():
    correlations = np.array([[.3, .2, .1], [.8, .3, .2], [.5, .4, .3]])
    result = paired_summary(synthetic_moments(correlations), np.array([1, 1, 2, 3, 4]),
                            [0, 1, 2], repeats=31)
    for index, control in enumerate(ARMS[1:], 1):
        expected = np.mean(correlations[:, 0] - correlations[:, index])
        assert result["comparisons"][control]["mean"]["p3"]["mean"] == pytest.approx(expected)
        np.testing.assert_allclose(result["comparisons"][control]["ci95"]["p3"]["mean"], expected)
    assert result["bootstrap"]["seed"] == 2026103017
    assert result["bootstrap"]["chains"] == 4


@pytest.mark.parametrize("control", ("instant", "base"))
@pytest.mark.parametrize("fault", ("gain", "target", "all", "unlinked", "finite"))
def test_each_screen_requirement_blocks_both_controls(control, fault):
    full, unlinked = passing(), passing()
    assert decision_gates(full, "screen", unlinked)["passed"]
    comparison = full["comparisons"][control]
    if fault == "gain":
        comparison["mean"]["p3"]["mean"] = .00049999
    elif fault == "target":
        comparison["mean"]["p3"]["targets"][1] = -1e-10
    elif fault == "all":
        comparison["per_seed"][0]["all"]["mean"] = -.000300001
    elif fault == "unlinked":
        unlinked["comparisons"][control]["mean"]["p3"]["mean"] = -1e-10
    else:
        unlinked["nondegenerate"] = False
    assert not decision_gates(full, "screen", unlinked)["passed"]


@pytest.mark.parametrize("fault", ("gain", "seed", "lower", "seeds"))
def test_confirmation_requires_effect_size_replication_and_interval(fault):
    full, unlinked = passing("confirm"), passing("confirm")
    assert decision_gates(full, "confirm", unlinked)["passed"]
    compared = full["comparisons"]["base"]
    if fault == "gain":
        compared["mean"]["p3"]["mean"] = .0009999
    elif fault == "seed":
        compared["per_seed"][1]["p3"]["mean"] = 0
    elif fault == "lower":
        compared["ci95"]["p3"]["mean"][0] = 0
    else:
        full["seeds"] = [0, 1, 3]
    assert not decision_gates(full, "confirm", unlinked)["passed"]


def test_exact_screen_boundaries_and_negative_descriptive_interval():
    full, unlinked = passing(), passing()
    for control in ARMS[1:]:
        full["comparisons"][control]["mean"]["p3"] = {"mean": .0005, "targets": [0., .001]}
        full["comparisons"][control]["per_seed"][0]["all"]["mean"] = -.0003
        full["comparisons"][control]["ci95"]["p3"]["mean"][0] = -.1
        unlinked["comparisons"][control]["mean"]["p3"]["mean"] = 0.
    assert decision_gates(full, "screen", unlinked)["passed"]


def test_degenerate_statistics_fail():
    moments = synthetic_moments([[.6, .5, .4]])
    moments[..., 4, :] = 0
    result = paired_summary(moments, np.arange(5), [0], repeats=13)
    assert not decision_gates(result, "screen", result)["passed"]


@pytest.mark.parametrize("seed", (0, 1, 2))
def test_initializers_and_checkpoint_contract(monkeypatch, seed):
    torch.manual_seed(0)
    source = SeqModel(ModelConfig()).state_dict()
    source["feat_mean"] = torch.linspace(-.3, .3, 224)
    monkeypatch.setattr(experiment, "source_state", lambda cohort: source)
    cohort = SimpleNamespace(receipt={"plan_sha256": "synthetic"})
    checkpoints = experiment.make_initializers(cohort, seed, {"test": True})
    base = checkpoints["base"]["state_dict"]
    for arm in ARMS:
        assert all(torch.equal(value, checkpoints[arm]["state_dict"][name]) for name, value in base.items())
        assert experiment.load_model(checkpoints[arm]).arm == arm
    extra = set(checkpoints["attention"]["state_dict"]) - set(base)
    assert extra
    assert all(torch.equal(checkpoints["attention"]["state_dict"][name],
                           checkpoints["instant"]["state_dict"][name]) for name in extra)
    bad = copy.deepcopy(checkpoints["attention"])
    bad["state_dict"]["out_proj.weight"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        experiment.load_model(bad)


def test_collector_matches_full_sequence_moments_with_warmup_and_partial_batch(monkeypatch):
    generator = torch.Generator().manual_seed(71)
    x = torch.randn(5, 137, 112, generator=generator)
    y = torch.randn(5, 137, 2, generator=generator) * 2
    p3 = torch.rand(5, 137, generator=generator)
    ids = np.arange(5)

    class Model(torch.nn.Module):
        def forward(self, value, state=None):
            return value[..., :2] * .3, None

    def prefetch(split, batches, **kwargs):
        for indices in batches:
            yield x[indices], y[indices], None, p3[indices]

    monkeypatch.setattr(evaluation, "Prefetcher", prefetch)
    actual = evaluation.collect(Model(), None, ids, torch.device("cpu"), batch=2, chunk=27)
    expected = torch.stack([sequence_moments(y[:, 99:], x[:, 99:, :2] * .3, p3[:, 99:]),
                            sequence_moments(y[:, 99:], x[:, 99:, :2] * .3)]).numpy()
    np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=2e-13)


@pytest.mark.parametrize("passed,protocol", [(False, experiment.PROTOCOL_SHA256), (True, "stale")])
def test_failed_or_stale_runtime_cannot_fit(tmp_path, monkeypatch, passed, protocol):
    monkeypatch.setattr(experiment, "DIRECTORY", tmp_path)
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime/summary.json").write_text(json.dumps({"passed": passed, "protocol_sha256": protocol}))
    with pytest.raises(ValueError, match="CPU runtime"):
        training.runtime_barrier()


def test_fitting_refuses_existing_output_before_reading_initial_data(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "DIRECTORY", tmp_path)
    (tmp_path / "attention_s0").mkdir()
    with pytest.raises(FileExistsError, match="must be new"):
        training.prepare_initializers(None, [0], {})


def test_runtime_pass_cannot_authorize_unbound_source(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "DIRECTORY", tmp_path)
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime/summary.json").write_text(json.dumps({
        "passed": True, "protocol_sha256": experiment.PROTOCOL_SHA256, "source_sha256": {}}))
    with pytest.raises(ValueError, match="source bytes"):
        training.runtime_barrier()


@pytest.mark.parametrize("arm,seed", [("base", 0), ("attention", 1)])
def test_directory_role_cannot_mislabel_another_checkpoint(tmp_path, monkeypatch, arm, seed):
    monkeypatch.setattr(experiment, "DIRECTORY", tmp_path)
    directory = tmp_path / "attention_s0"
    directory.mkdir()
    torch.save({"arm": arm, "seed": seed}, directory / "last.pt")
    with pytest.raises(ValueError, match="requested arm and seed"):
        experiment.validate_final("attention", 0, None, {})
