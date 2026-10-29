"""Synthetic CPU parity and backwards compatibility for GRU input normalization."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from connectome import engine
from connectome.export import export_submission
from connectome.model import ModelConfig, SeqModel
from scripts.boundary_norm_bench import matched_models, timing_summary

torch.set_num_threads(1)


def scenario(mode="layer", count=1037, learned=True):
    torch.manual_seed(91)
    model = SeqModel(ModelConfig(extra={"boundary_norm": mode} if mode else {})).eval()
    rng = np.random.default_rng(92)
    rows = rng.normal(size=(count, 112)).astype(np.float32)
    with torch.no_grad():
        model.feat_mean.copy_(torch.from_numpy(rng.normal(0, .2, 224).astype(np.float32)))
        model.feat_std.copy_(torch.from_numpy(rng.uniform(.4, 1.8, 224).astype(np.float32)))
        if learned and mode:
            for normalizer in model.boundary_norms:
                normalizer.weight.copy_(torch.linspace(.6, 1.4, 128))
                normalizer.bias.copy_(torch.linspace(-.1, .2, 128))
    return model, rows


def stream(wrapper, rows, sequence=0, start=0):
    outputs = []
    for index, row in enumerate(rows, start):
        value = wrapper.predict(SimpleNamespace(seq_ix=sequence, step_in_seq=index,
                                               need_prediction=index >= 99, state=row))
        if index < 99:
            assert value is None
        else:
            assert value.dtype == np.float32 and value.shape == (2,)
        outputs.append(wrapper.engine.output.copy() if value is None else value)
    return np.stack(outputs)


@pytest.mark.parametrize("mode", ["affine", "layer"])
@pytest.mark.parametrize("gates", ["separate", "fused"])
@pytest.mark.parametrize("dtype,tolerance", [("fp32", 2e-5), ("bf16", .008), ("int8", .02)])
def test_stream_parity_with_trained_affine_parameters(tmp_path, mode, gates, dtype, tolerance):
    model, rows = scenario(mode, 337)
    directory = export_submission([model], [1.], tmp_path / "model", dtype, gates)
    wrapper = engine.PredictionModel(directory)
    with torch.no_grad():
        expected, state = model(torch.from_numpy(rows[None]))
    actual = stream(wrapper, rows)
    np.testing.assert_allclose(actual, expected[0].numpy(), atol=tolerance, rtol=0)
    if dtype == "fp32":
        hidden = wrapper.engine.args[-1][:256].reshape(2, 128)
        np.testing.assert_allclose(hidden, torch.cat(state[1], dim=0)[:, 0].numpy(), atol=2e-5, rtol=0)
    config = json.loads((directory / "config.json").read_text())
    assert config["boundary_norm_version"] == 1
    assert all(len(row) == 10 for row in config["layers"])
    assert np.isfinite(actual).all()


@pytest.mark.parametrize("mode", ["affine", "layer"])
def test_causal_prefix_chunking_and_sequence_reset(tmp_path, mode):
    model, rows = scenario(mode)
    directory = export_submission([model], [1.], tmp_path / "model")
    wrapper = engine.PredictionModel(directory)
    uninterrupted = stream(wrapper, rows)
    altered = rows.copy()
    altered[257:] *= -5
    np.testing.assert_array_equal(stream(wrapper, altered, 1)[:257], uninterrupted[:257])
    np.testing.assert_array_equal(stream(wrapper, rows, 2), uninterrupted)
    parts = [stream(wrapper, rows[:17], 3), stream(wrapper, rows[17:1000], 3, 17),
             stream(wrapper, rows[1000:], 3, 1000)]
    np.testing.assert_array_equal(np.concatenate(parts), uninterrupted)
    with torch.no_grad():
        first, state = model(torch.from_numpy(rows[None, :1000]))
        second, _ = model(torch.from_numpy(rows[None, 1000:]), state)
    np.testing.assert_allclose(uninterrupted, torch.cat([first, second], dim=1)[0].numpy(), atol=2e-5, rtol=0)


def test_constant_learned_input_has_no_variance_and_preserves_hidden(tmp_path):
    model, rows = scenario("layer", 137)
    with torch.no_grad():
        model.inp.weight.zero_()
        model.inp.bias.fill_(1.37)
    wrapper = engine.PredictionModel(export_submission([model], [1.], tmp_path / "constant"))
    with torch.no_grad():
        expected, state = model(torch.from_numpy(rows[None]))
    actual = stream(wrapper, rows)
    np.testing.assert_allclose(actual, expected[0].numpy(), atol=2e-5, rtol=0)
    hidden = wrapper.engine.args[-1][:256].reshape(2, 128)
    np.testing.assert_allclose(hidden, torch.cat(state[1], dim=0)[:, 0].numpy(), atol=2e-5, rtol=0)


def test_affine_identity_and_legacy_exports_remain_unchanged(tmp_path):
    models = matched_models()
    rows = np.random.default_rng(4).normal(size=(173, 112)).astype(np.float32)
    directories = {arm: export_submission([model], [1.], tmp_path / arm) for arm, model in models.items()}
    base_config = json.loads((directories["base"] / "config.json").read_text())
    assert "boundary_norm_version" not in base_config
    assert all(len(row) == 7 for row in base_config["layers"])
    base = stream(engine.PredictionModel(directories["base"]), rows)
    affine = stream(engine.PredictionModel(directories["affine"]), rows)
    np.testing.assert_array_equal(base, affine)
    with torch.no_grad():
        expected = models["base"](torch.from_numpy(rows[None]))[0][0].numpy()
    np.testing.assert_allclose(base, expected, atol=2e-5, rtol=0)


def test_mixed_legacy_and_normalized_members_with_numba_loop_backend(tmp_path, monkeypatch):
    ordinary, rows = scenario("", 137)
    normalized, _ = scenario("layer", 137)
    directory = export_submission([ordinary, normalized], [.3, .7], tmp_path / "mixed")
    config = json.loads((directory / "config.json").read_text())
    assert [len(row) for row in config["layers"]] == [7, 7, 10, 10]
    monkeypatch.setattr(engine, "USE_BLAS", False)
    wrapper = engine.PredictionModel(directory)
    assert wrapper.engine.backend == "numba-loops"
    with torch.no_grad():
        expected = sum(weight * model(torch.from_numpy(rows[None]))[0][0].numpy()
                       for weight, model in ((.3, ordinary), (.7, normalized)))
    np.testing.assert_allclose(stream(wrapper, rows), expected, atol=2e-5, rtol=0)


@pytest.mark.parametrize("fault", ["version", "missing_version", "kind", "kind_bool", "missing_mode",
                                   "descriptor", "short", "vector_index", "vector_shape", "nonfinite"])
def test_malformed_normalization_exports_fail_closed(tmp_path, fault):
    model, _ = scenario("layer", 1)
    directory = export_submission([model], [1.], tmp_path / fault)
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text())
    if fault == "version":
        config["boundary_norm_version"] = 2
    elif fault == "missing_version":
        del config["boundary_norm_version"]
    elif fault == "kind":
        config["layers"][0][engine.NORM] = 3
    elif fault == "kind_bool":
        config["layers"][0][engine.NORM] = True
    elif fault == "missing_mode":
        config["models"][0]["extra"] = {}
    elif fault == "descriptor":
        config["models"] = []
    elif fault == "short":
        config["layers"][0] = config["layers"][0][:8]
    elif fault == "vector_index":
        config["layers"][0][engine.NORM_WEIGHT] = -1
    else:
        with np.load(directory / "model.npz", allow_pickle=False) as source:
            arrays = {key: source[key].copy() for key in source.files}
        key = config["vectors"][config["layers"][0][engine.NORM_WEIGHT]]
        if fault == "vector_shape":
            arrays[key] = arrays[key][:-1]
        else:
            arrays[key][0] = np.nan
        np.savez(directory / "model.npz", **arrays)
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="boundary normalization"):
        engine.Engine(directory)


def test_export_rejects_malformed_parameter_before_writing(tmp_path):
    model, _ = scenario("layer", 1)
    model.boundary_norms[0].weight = torch.nn.Parameter(torch.ones(127))
    with pytest.raises(ValueError, match="boundary normalization parameter"):
        export_submission([model], [1.], tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("mode", ["affine", "layer"])
def test_self_contained_export_without_numba_or_torch(tmp_path, mode):
    model, rows = scenario(mode, 137)
    directory = export_submission([model], [1.], tmp_path / "self-contained")
    np.save(tmp_path / "rows.npy", rows)
    script = '''import importlib.util, sys
from types import SimpleNamespace
import numpy as np
sys.modules["numba"] = None
sys.modules["torch"] = None
spec = importlib.util.spec_from_file_location("solution", sys.argv[1] + "/solution.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
model = module.PredictionModel()
assert model.engine.backend == "numpy"
rows = np.load(sys.argv[2])
output = []
for i, row in enumerate(rows):
    output.append(model.predict(SimpleNamespace(seq_ix=0, state=row, need_prediction=True)))
np.save(sys.argv[3], np.array(output))
assert "connectome" not in sys.modules
'''
    subprocess.run([sys.executable, "-c", script, str(directory), str(tmp_path / "rows.npy"),
                    str(tmp_path / "actual.npy")], check=True, cwd=tmp_path, timeout=60,
                   env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                   capture_output=True, text=True)
    with torch.no_grad():
        expected = model(torch.from_numpy(rows[None]))[0][0].numpy()
    np.testing.assert_allclose(np.load(tmp_path / "actual.npy"), expected, atol=2e-5, rtol=0)


def test_benchmark_checks_both_limits_and_five_finite_pairs():
    assert timing_summary([20, 21, 23, 19, 22], [22, 23, 25, 21, 24])["passed"]
    assert not timing_summary([40] * 5, [42.1] * 5)["passed"]
    assert not timing_summary([10] * 5, [11.1] * 5)["passed"]
    assert not timing_summary([20] * 5, [21] * 5, finite=False)["passed"]
    for base, added in (([20] * 4, [21] * 4), ([20] * 5, [np.nan] * 5), ([0] * 5, [1] * 5)):
        with pytest.raises(ValueError, match="five finite positive"):
            timing_summary(base, added)


def test_synthetic_arms_share_weights_and_add_only_512_parameters():
    models = matched_models()
    baseline = models["base"].state_dict()
    base_parameters = sum(value.numel() for value in models["base"].parameters())
    for mode in ("affine", "layer"):
        state = models[mode].state_dict()
        for key, value in baseline.items():
            assert torch.equal(value, state[key])
        assert sum(value.numel() for value in models[mode].parameters()) == base_parameters + 512
        for norm in models[mode].boundary_norms:
            assert torch.equal(norm.weight, torch.ones(128))
            assert torch.equal(norm.bias, torch.zeros(128))
