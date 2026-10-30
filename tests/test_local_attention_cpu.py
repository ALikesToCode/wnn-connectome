"""Independent attention arithmetic, streaming boundaries and runtime gates."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from connectome.engine import PredictionModel
from connectome.export import export_submission
from connectome.local_attention_cpu import (
    LocalAttentionCPU,
    LocalAttentionPredictionModel,
)
from connectome.model import ModelConfig, SeqModel
from scripts.local_attention_bench import timing_summary


def projection_arrays():
    rng = np.random.default_rng(20261030)
    arrays = {f"{name}_proj.{part}": rng.normal(0, .09, shape).astype(np.float32)
              for name in ("q", "k", "v")
              for part, shape in (("weight", (32, 128)), ("bias", (32,)))}
    arrays["age_bias"] = rng.normal(0, .3, (2, 128)).astype(np.float32)
    arrays["out_proj.weight"] = rng.normal(0, .2, (2, 32)).astype(np.float32)
    return arrays


def reference(hidden, arrays, arm="attention"):
    projected = {name: hidden @ arrays[f"{name}_proj.weight"].T + arrays[f"{name}_proj.bias"]
                 for name in ("q", "k", "v")}
    values = projected["v"] / (1 + np.exp(-projected["v"]))
    if arm == "instant":
        return values @ arrays["out_proj.weight"].T
    output = []
    for index, query in enumerate(projected["q"]):
        start = max(0, index - 127)
        keys = projected["k"][start:index + 1].reshape(-1, 2, 16)
        logits = np.einsum("hd,thd->ht", query.reshape(2, 16), keys) / 4
        logits += arrays["age_bias"][:, index - np.arange(start, index + 1)]
        weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        context = np.einsum("ht,thd->hd", weights, values[start:index + 1].reshape(-1, 2, 16))
        output.append(context.ravel() @ arrays["out_proj.weight"].T)
    return np.asarray(output)


def stream(runtime, hidden, reset=True):
    return np.stack([runtime.step(row, reset=reset and index == 0) for index, row in enumerate(hidden)])


@pytest.mark.parametrize("arm", ["instant", "attention"])
@pytest.mark.parametrize("rows", [1, 127, 128, 129, 257, 1003])
def test_streaming_matches_independent_window_arithmetic(arm, rows):
    arrays = projection_arrays()
    hidden = np.random.default_rng(70).normal(0, .3, (rows, 128)).astype(np.float32)
    actual = stream(LocalAttentionCPU(arrays, arm), hidden)
    np.testing.assert_allclose(actual, reference(hidden, arrays, arm), atol=2e-6, rtol=0)
    assert np.isfinite(actual).all()


def test_eviction_reset_chunking_prefix_and_private_outputs():
    arrays = projection_arrays()
    hidden = np.random.default_rng(71).normal(size=(403, 128)).astype(np.float32)
    runtime = LocalAttentionCPU(arrays)
    expected = stream(runtime, hidden)
    chunks = [stream(runtime, hidden[:19]), stream(runtime, hidden[19:128], False),
              stream(runtime, hidden[128:251], False), stream(runtime, hidden[251:], False)]
    np.testing.assert_array_equal(np.concatenate(chunks), expected)
    altered = hidden.copy()
    altered[128:] += 17
    np.testing.assert_array_equal(stream(runtime, altered)[:128], expected[:128])
    # A changed row has no influence once it becomes the 128th previous row.
    altered = hidden.copy()
    altered[0] += 1
    np.testing.assert_allclose(stream(runtime, altered)[128:], expected[128:], atol=0, rtol=0)
    np.testing.assert_array_equal(stream(runtime, hidden), expected)
    first = runtime.step(hidden[0], reset=True)
    saved = first.copy()
    runtime.step(hidden[1])
    np.testing.assert_array_equal(first, saved)


def test_softmax_is_stable_for_large_common_logits():
    arrays = projection_arrays()
    arrays["age_bias"][:] = 1000
    hidden = np.random.default_rng(72).normal(size=(141, 128)).astype(np.float32)
    actual = stream(LocalAttentionCPU(arrays), hidden)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, reference(hidden, arrays), atol=2e-5, rtol=0)


@pytest.mark.parametrize("fault", ["missing", "extra", "shape", "nonfinite", "arm"])
def test_invalid_runtime_parameters_are_rejected(fault):
    arrays, arm = projection_arrays(), "attention"
    if fault == "missing":
        del arrays["q_proj.bias"]
    elif fault == "extra":
        arrays["head.bias"] = np.zeros(2)
    elif fault == "shape":
        arrays["age_bias"] = np.zeros((2, 129))
    elif fault == "nonfinite":
        arrays["out_proj.weight"][0, 0] = np.nan
    else:
        arm = "unknown"
    with pytest.raises(ValueError):
        LocalAttentionCPU(arrays, arm)


@pytest.fixture(scope="module")
def exported_base(tmp_path_factory):
    torch.set_num_threads(1)
    torch.manual_seed(73)
    base = SeqModel(ModelConfig()).eval()
    destination = tmp_path_factory.mktemp("local_attention_cpu") / "base"
    return base, export_submission([base], [1.], destination, "fp32")


@pytest.mark.parametrize("arm", ["instant", "attention"])
def test_complete_wrapper_consumes_warmup_and_resets_sequences(exported_base, arm):
    base, directory = exported_base
    arrays = projection_arrays()
    raw = np.random.default_rng(74).normal(size=(281, 112)).astype(np.float32)
    captures = []
    hook = base.rnns[-1].register_forward_hook(lambda _m, _args, out: captures.append(out[0]))
    with torch.no_grad():
        ordinary, _ = base(torch.from_numpy(raw[None]))
    hook.remove()
    expected = ordinary[0].numpy() + reference(captures[0][0].numpy(), arrays, arm)
    wrapper = LocalAttentionPredictionModel(PredictionModel(directory), LocalAttentionCPU(arrays, arm))
    for sequence in (72, 73):
        actual = []
        for index, row in enumerate(raw):
            value = wrapper.predict(SimpleNamespace(seq_ix=sequence, state=row, need_prediction=index >= 99))
            if index < 99:
                assert value is None
            actual.append(wrapper.engine.output.copy())
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=0)


def test_wrapper_rejects_wrong_recurrent_topology(tmp_path):
    base = SeqModel(ModelConfig(hidden=4, d_in=4)).eval()
    directory = export_submission([base], [1.], tmp_path / "wrong", "fp32")
    with pytest.raises(ValueError, match="GRU128x2"):
        LocalAttentionPredictionModel(PredictionModel(directory), LocalAttentionCPU(projection_arrays()))


def test_gate_uses_worst_paired_ratio_and_all_resource_limits():
    result = timing_summary([10, 12, 11], [15, 21, 18], [1000] * 7)
    assert result["passed"]
    assert result["max_paired_ratio"] == 21 / 12
    assert result["projected_seconds"] == pytest.approx(172 + (1541 - 172) * 21 / 12)
    assert not timing_summary([10] * 3, [23] * 3, [1000] * 7)["passed"]
    stress = timing_summary([10] * 3, [22.7] * 3, [1000] * 7)
    assert stress["gates"]["projected_at_most_55_minutes"]
    assert not stress["gates"]["stress_below_60_minutes"]
    assert not timing_summary([10] * 3, [10] * 3, [12 * 1024**3] * 7)["passed"]
    assert not timing_summary([10] * 3, [10] * 3, [1000] * 7, finite=False)["passed"]
    for values in ([10, 11], [10, 11, np.nan], [10, 11, 0]):
        with pytest.raises(ValueError):
            timing_summary(values, [11] * 3, [1000] * 7)
