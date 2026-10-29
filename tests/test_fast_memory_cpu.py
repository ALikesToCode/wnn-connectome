"""Synthetic streaming parity, sequence isolation and complete-wrapper checks."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from connectome.engine import PredictionModel
from connectome.export import export_submission
from connectome.fast_memory import FastMemory
from connectome.fast_memory_cpu import FastMemoryCPU, MemoryPredictionModel
from connectome.model import ModelConfig, SeqModel
from scripts.fast_memory_bench import timing_summary


def scenario(mode="delta", rows=1103):
    torch.manual_seed(37)
    memory = FastMemory(mode).eval()
    with torch.no_grad():
        memory.head.weight.normal_(0, .4)
        memory.head.bias.normal_(0, .1)
    rng = np.random.default_rng(38)
    raw = rng.normal(size=(rows, 112)).astype(np.float32)
    mean = rng.normal(0, .2, 224).astype(np.float32)
    std = rng.uniform(.4, 1.8, 224).astype(np.float32)
    return memory, raw, mean, std


def reference(memory, raw, mean, std):
    differences = np.concatenate([np.zeros_like(raw[:1]), np.diff(raw, axis=0)])
    features = (np.concatenate([raw, differences], axis=-1) - mean) / std
    with torch.no_grad():
        return torch.cat([memory(torch.from_numpy(features[None, start:start + 512]))[0]
                          for start in range(0, len(raw), 512)]).numpy()


def stream(memory, raw, start_new=True):
    return np.stack([memory.step(row, reset=start_new and i == 0) for i, row in enumerate(raw)])


@pytest.mark.parametrize("mode", ["delta", "hebbian"])
@pytest.mark.parametrize("rows", [1, 16, 17, 511, 512, 513, 529, 1103])
def test_cpu_matches_torch_at_blocks_periodic_resets_and_partial_windows(mode, rows):
    model, raw, mean, std = scenario(mode, rows)
    actual = stream(FastMemoryCPU(model.export_arrays(), mean, std, mode), raw)
    np.testing.assert_allclose(actual, reference(model, raw, mean, std), atol=1e-5, rtol=0)


@pytest.mark.parametrize("mode", ["delta", "hebbian"])
def test_causal_prefix_stream_chunking_and_new_sequence_reset(mode):
    model, raw, mean, std = scenario(mode)
    make = lambda: FastMemoryCPU(model.export_arrays(), mean, std, mode)
    uninterrupted = stream(make(), raw)
    altered = raw.copy()
    altered[257:] += 100
    np.testing.assert_array_equal(stream(make(), altered)[:257], uninterrupted[:257])
    chunked = make()
    parts = [stream(chunked, raw[:17]), stream(chunked, raw[17:512], False),
             stream(chunked, raw[512:529], False), stream(chunked, raw[529:], False)]
    np.testing.assert_array_equal(np.concatenate(parts), uninterrupted)
    np.testing.assert_array_equal(stream(chunked, raw), uninterrupted)
    # Returned outputs must not alias the state's reusable output buffer.
    first = chunked.step(raw[0], reset=True)
    saved = first.copy()
    chunked.step(raw[1])
    np.testing.assert_array_equal(first, saved)


def test_periodic_reset_preserves_the_raw_difference_history():
    model, raw, mean, std = scenario(rows=560)
    correct = stream(FastMemoryCPU(model.export_arrays(), mean, std), raw)
    broken = FastMemoryCPU(model.export_arrays(), mean, std)
    wrong = np.concatenate([stream(broken, raw[:512]), stream(broken, raw[512:], True)])
    np.testing.assert_allclose(correct, reference(model, raw, mean, std), atol=1e-5, rtol=0)
    assert np.max(np.abs(correct[528:] - wrong[528:])) > 1e-5


@pytest.mark.parametrize("mode", ["delta", "hebbian"])
@pytest.mark.parametrize("cut", [15, 16, 17, 511, 512, 513])
def test_future_changes_preserve_prefix_at_block_and_window_boundaries(mode, cut):
    model, raw, mean, std = scenario(mode, rows=560)
    expected = stream(FastMemoryCPU(model.export_arrays(), mean, std, mode), raw)
    raw[cut:] += 11
    actual = stream(FastMemoryCPU(model.export_arrays(), mean, std, mode), raw)
    np.testing.assert_array_equal(actual[:cut], expected[:cut])


@pytest.mark.parametrize("fault", ["rank", "shape", "nonfinite", "std_zero", "std_negative", "mode"])
def test_constructor_rejects_invalid_runtime_parameters(fault):
    model, _raw, mean, std = scenario(rows=2)
    arrays, mode = model.export_arrays(), "delta"
    if fault == "rank":
        arrays = FastMemory(rank=4).export_arrays()
    elif fault == "shape":
        mean = mean[:112]
    elif fault == "nonfinite":
        arrays["query.weight"][0, 0] = np.nan
    elif fault == "std_zero":
        std[0] = 0
    elif fault == "std_negative":
        std[0] = -1
    else:
        mode = "unknown"
    with pytest.raises(ValueError):
        FastMemoryCPU(arrays, mean, std, mode)


@pytest.mark.parametrize("mode", ["delta", "hebbian"])
@pytest.mark.parametrize("open_head", [False, True])
def test_complete_prediction_wrapper_matches_unchanged_base_plus_adapter(tmp_path, mode, open_head):
    memory, raw, mean, std = scenario(mode, rows=1073)
    if not open_head:
        with torch.no_grad():
            memory.head.weight.zero_()
            memory.head.bias.zero_()
    torch.manual_seed(43)
    base = SeqModel(ModelConfig(hidden=4, d_in=4)).eval()
    with torch.no_grad():
        base.feat_mean.copy_(torch.from_numpy(mean))
        base.feat_std.copy_(torch.from_numpy(std))
    directory = export_submission([base], [1.], tmp_path / "synthetic", "fp32")
    original = PredictionModel(directory)
    combined = MemoryPredictionModel(PredictionModel(directory),
                                     FastMemoryCPU(memory.export_arrays(), mean, std, mode))
    expected_delta = reference(memory, raw, mean, std)
    outputs = []
    for sequence in (72, 73):
        for index, row in enumerate(raw):
            point = SimpleNamespace(seq_ix=sequence, step_in_seq=index, need_prediction=index >= 99, state=row)
            unchanged, adjusted = original.predict(point), combined.predict(point)
            if index < 99:
                assert unchanged is None and adjusted is None
            else:
                np.testing.assert_allclose(adjusted, unchanged + expected_delta[index], atol=1e-5, rtol=0)
                outputs.append(adjusted)
    assert np.isfinite(outputs).all()
    assert json.loads((directory / "config.json").read_text())["models"][0]["hidden"] == 4


def test_timing_gates_use_paired_median_and_require_both_absolute_and_relative_limits():
    result = timing_summary([20, 21, 23, 19, 22], [22, 23, 25, 21, 24])
    assert result["passed"] and result["median_extra_us"] == 2
    assert result["relative_overhead"] == pytest.approx(2 / 21)
    assert not timing_summary([40] * 5, [42.1] * 5)["passed"]
    assert not timing_summary([10] * 5, [11.1] * 5)["passed"]
    assert not timing_summary([20] * 5, [21] * 5, finite=False)["passed"]
    with pytest.raises(ValueError, match="five finite"):
        timing_summary([20] * 4, [21] * 4)
    with pytest.raises(ValueError, match="five finite"):
        timing_summary([20] * 5, [21, 21, np.nan, 21, 21])
