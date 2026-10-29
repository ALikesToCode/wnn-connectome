"""CPU-only contract checks for the fixed synthetic GPU cost pilot."""
import copy
import json
import math
import os
from types import SimpleNamespace

import pytest
import torch

from connectome.chunk_order import ARMS
from connectome.model import ModelConfig
from scripts import chunk_order_bench as bench


@pytest.fixture(autouse=True)
def restore_settings():
    precision = torch.get_float32_matmul_precision()
    settings = (torch.get_num_threads(), torch.backends.cudnn.allow_tf32,
                torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    torch.set_num_threads(1)
    yield
    torch.set_float32_matmul_precision(precision)
    torch.set_num_threads(settings[0])
    torch.backends.cudnn.allow_tf32 = settings[1]
    torch.backends.cudnn.benchmark = settings[2]
    torch.backends.cudnn.deterministic = settings[3]


def tiny_trial(arm="base"):
    shape = bench.Shape(batch=2, length=12, chunk=4, pool=4, warmup=1)
    checkpoint = bench.initial_checkpoint(ModelConfig(hidden=4, d_in=4))
    hosts = bench.synthetic_batches(shape)
    return bench.run_trial(arm, checkpoint, hosts, shape, torch.device("cpu")), shape, checkpoint, hosts


@pytest.mark.parametrize("arm", ARMS)
def test_real_training_engine_runs_tiny_cpu_pilot_with_fresh_optimizer_and_shared_inputs(arm):
    record, shape, checkpoint, hosts = tiny_trial(arm)
    before = [bench.tensor_digest(host) for host in hosts]
    repeated = bench.run_trial(arm, checkpoint, hosts, shape, torch.device("cpu"))
    assert record["totals"]["steps"] == repeated["totals"]["steps"] == 12
    assert record["trace"] == repeated["trace"]
    assert record["initial_sha256"] == repeated["initial_sha256"]
    assert record["initial_sha256"] == bench.tensor_digest(checkpoint["state_dict"].values())
    assert all(record["checks"].values()) and record["finite_gradients"]
    assert record["peak_bytes"] is None
    assert [bench.tensor_digest(host) for host in hosts] == before
    assert record["totals"]["prefix_rows"] == (0 if arm == "base" else 96)


def test_all_arms_share_initialization_row_counts_and_learning_rate_sequence():
    records = {arm: tiny_trial(arm)[0] for arm in ARMS}
    assert len({record["initial_sha256"] for record in records.values()}) == 1
    for key in ("steps", "chunks", "supervised_rows", "target_elements"):
        assert len({record["totals"][key] for record in records.values()}) == 1
    rates = [[entry["used_lr"] for entry in record["trace"]] for record in records.values()]
    assert rates[0] == rates[1] == rates[2]
    orders = {arm: [(entry["batch"], entry["start"]) for entry in record["trace"]]
              for arm, record in records.items()}
    assert orders["base"] == orders["refresh"]
    assert orders["interleave"] != orders["refresh"]
    assert sorted(orders["interleave"]) == sorted(orders["refresh"])


@pytest.mark.parametrize("fault", ["order", "loss", "lr", "step", "prefix", "targets"])
def test_trace_validation_rejects_wrong_schedule_or_nonfinite_values(fault):
    record, shape, _, _ = tiny_trial("interleave")
    if fault == "order":
        record["trace"][0]["batch"] = 9
    elif fault == "loss":
        record["trace"][0]["loss"] = math.nan
    elif fault == "lr":
        record["trace"][1]["used_lr"] *= 2
    elif fault == "step":
        record["trace"][0]["step"] = 0
    elif fault == "prefix":
        record["totals"]["prefix_rows"] -= 1
    else:
        record["totals"]["target_elements"] -= 1
    with pytest.raises(ValueError, match="pilot training contract failed"):
        bench.verify_trace("interleave", shape, record["trace"], record["totals"])


def trial_table(seconds=20., peak=100):
    return {arm: [{"seconds": seconds, "totals": {"steps": 80},
                   "peak_bytes": {"allocated": peak, "reserved": peak},
                   "checks": {"order": True}, "finite_gradients": True}
                  for _ in range(2)] for arm in ARMS}


def test_projection_uses_two_repeat_median_and_all_memory_and_time_limits():
    records = trial_table()
    records["base"][0]["seconds"] = 10.
    result = bench.timing_summary(records, 100)
    assert result["arms"]["base"]["median_seconds"] == 15.
    assert result["arms"]["base"]["projected_fit_seconds"] == 15 / 80 * 9360
    assert not result["passed"]  # All three projections together exceed 100 minutes.
    assert not result["gates"]["three_fits_at_most_100min"]
    assert bench.timing_summary(trial_table(10), 100)["passed"]
    assert not bench.timing_summary(trial_table(10, 101), 100)["passed"]
    assert not bench.timing_summary(trial_table(24), 100)["gates"]["base_time"]
    records = trial_table(10)
    records["refresh"][1]["checks"]["order"] = False
    assert not bench.timing_summary(records, 100)["gates"]["refresh_checks"]


@pytest.mark.parametrize("fault", ["arm", "repeat", "steps", "seconds", "peak", "cap"])
def test_projection_rejects_incomplete_or_invalid_receipts(fault):
    records, cap = trial_table(10), 100
    if fault == "arm":
        del records["base"]
    elif fault == "repeat":
        records["base"].pop()
    elif fault == "steps":
        records["base"][0]["totals"]["steps"] = 79
    elif fault == "seconds":
        records["base"][0]["seconds"] = math.inf
    elif fault == "peak":
        records["base"][0]["peak_bytes"]["reserved"] = -1
    else:
        cap = 0
    with pytest.raises(ValueError):
        bench.timing_summary(records, cap)


@pytest.mark.parametrize("precision", ["highest", "high", "medium"])
def test_training_context_restores_precision_threads_and_environment_on_failure(monkeypatch, precision):
    torch.set_float32_matmul_precision(precision)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    prior_threads = torch.get_num_threads()
    with pytest.raises(RuntimeError, match="synthetic"), bench.training_settings():
        assert torch.backends.cuda.matmul.allow_tf32
        assert torch.backends.cudnn.allow_tf32
        assert not torch.backends.cudnn.benchmark
        assert not torch.backends.cudnn.deterministic
        assert torch.get_num_threads() == 2
        assert os.environ["OMP_NUM_THREADS"] == "2"
        raise RuntimeError("synthetic")
    assert torch.get_float32_matmul_precision() == precision
    assert not torch.backends.cudnn.allow_tf32
    assert torch.backends.cudnn.benchmark
    assert torch.backends.cudnn.deterministic
    assert torch.get_num_threads() == prior_threads
    assert os.environ["OMP_NUM_THREADS"] == "3"
    assert "MKL_NUM_THREADS" not in os.environ


def test_trial_failure_retains_scalar_progress_and_does_not_retry(monkeypatch):
    calls = []
    def fail(*_args, **kwargs):
        calls.append(kwargs["arm"])
        kwargs["on_step"]({"step": 1, "loss": .5})
        raise RuntimeError("simulated allocation failure")
    monkeypatch.setattr(bench, "train_epoch", fail)
    with pytest.raises(RuntimeError, match="allocation failure") as caught:
        tiny_trial("interleave")
    assert calls == ["interleave"]
    assert caught.value.pilot_progress["completed_updates"] == 1
    assert caught.value.pilot_progress["trace"] == [{"step": 1, "loss": .5}]


def test_device_batches_wait_before_advancing_to_the_next_host_buffer(monkeypatch):
    events = []
    monkeypatch.setattr(bench, "make_batch", lambda index, _device: events.append(("copy", index)) or index)
    monkeypatch.setattr(bench.torch.cuda, "synchronize", lambda _device: events.append(("synchronize",)))
    batches = bench.device_batches([(0,), (1,)], torch.device("cuda:0"))
    assert next(batches) == 0
    assert events == [("copy", 0)]
    assert next(batches) == 1
    assert events == [("copy", 0), ("synchronize",), ("copy", 1)]
    with pytest.raises(StopIteration):
        next(batches)
    assert events[-1] == ("synchronize",)


def test_absent_cuda_records_failed_pilot_without_generating_data(tmp_path, monkeypatch):
    protocol, out = tmp_path / "protocol.md", tmp_path / "pilot.json"
    protocol.write_text("fixed synthetic pilot")
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *_a, **_k: "synthetic hardware")
    monkeypatch.setattr(bench.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(bench.torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(bench, "synthetic_batches", lambda *_a: pytest.fail("must not allocate input data"))
    result = bench.run(SimpleNamespace(out=out, protocol=protocol))
    assert not result["passed"]
    assert result["failure"]["type"] == "RuntimeError"
    assert "requires CUDA" in result["failure"]["message"]
    assert json.loads(out.read_text())["trials"] == {arm: [] for arm in ARMS}
    with pytest.raises(ValueError, match="new receipt"):
        bench.run(SimpleNamespace(out=out, protocol=protocol))


def test_synthetic_host_batches_are_reproducible_and_independent():
    shape = bench.Shape(batch=2, length=12, chunk=4, pool=4, warmup=1)
    first, second = bench.synthetic_batches(shape), bench.synthetic_batches(shape)
    assert [bench.tensor_digest(values) for values in first] == [bench.tensor_digest(values) for values in second]
    assert len({bench.tensor_digest(values) for values in first}) == 4
    preserved = copy.deepcopy(second[0])
    first[0][0].zero_()
    assert all(torch.equal(left, right) for left, right in zip(second[0], preserved))
    with pytest.raises(ValueError, match="contiguous host"):
        bench.tensor_digest([second[0][0].transpose(0, 1)])


def test_initializer_preserves_cpu_rng_and_is_reproducible():
    before = torch.get_rng_state().clone()
    first = bench.initial_checkpoint(ModelConfig(hidden=4, d_in=4))
    assert torch.equal(torch.get_rng_state(), before)
    second = bench.initial_checkpoint(ModelConfig(hidden=4, d_in=4))
    assert bench.tensor_digest(first["state_dict"].values()) == bench.tensor_digest(second["state_dict"].values())
    assert torch.equal(torch.get_rng_state(), before)


def test_changed_resource_amendment_prevents_pilot_allocation(tmp_path, monkeypatch):
    protocol, resource = tmp_path / "protocol.md", tmp_path / "resource.md"
    protocol.write_text("synthetic protocol")
    resource.write_text("changed allocation")
    monkeypatch.setattr(bench, "RESOURCE_AMENDMENT", resource)
    monkeypatch.setattr(bench.torch.cuda, "is_available", lambda: pytest.fail("GPU queried"))
    with pytest.raises(ValueError, match="resource amendment changed"):
        bench.run(SimpleNamespace(out=tmp_path / "result.json", protocol=protocol))
