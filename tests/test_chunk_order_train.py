"""Synthetic-only artifact, provenance and data-loading tests for the narrow trainer."""
import copy
import json
import queue
from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from connectome import chunk_order as order
from connectome import chunk_order_experiment as experiment
from connectome import data
from connectome.model import ModelConfig, SeqModel
from connectome.research_cohort import ResearchCohort
from scripts import chunk_order_train as trainer
from tests import train_harness as harness
from tests.test_chunk_order import host_batches, model


def initial_directory(path, checkpoint):
    path.mkdir()
    torch.save(checkpoint, path / "initial.pt")
    provenance = checkpoint.get("chunk_order_initialization", {})
    receipt = {**provenance, "initial_sha256": experiment.digest(path / "initial.pt"),
               "cohort_sha256": checkpoint["research_cohort"]["plan_sha256"]}
    (path / "initialization.json").write_text(json.dumps(receipt))


@pytest.fixture
def prepared_environment(tmp_path, monkeypatch):
    cohort = ResearchCohort(np.arange(10051), np.array([10051]), np.array([10052]),
                            {"plan_sha256": "a" * 64, "n_train": 10053})
    torch.manual_seed(0)
    source = SeqModel(ModelConfig()).state_dict()
    sources = {"protocol_sha256": "b" * 64, "code_sha256": {"source.py": "c" * 64}}
    expected = experiment.make_initializers(source, 0, cohort, sources)
    monkeypatch.setattr(experiment, "role_directory", lambda role: tmp_path / f"r15_order_{role}")
    monkeypatch.setattr(experiment, "load_fixed_cohort", lambda path: cohort)
    monkeypatch.setattr(experiment, "source_state", lambda selected: source)
    monkeypatch.setattr(experiment, "source_receipt", lambda: sources)
    for arm, checkpoint in expected.items():
        initial_directory(tmp_path / f"r15_order_{arm}_s0", checkpoint)
    args = Namespace(arm="base", seed=0, cohort_plan=str(tmp_path / "cohort.json"),
                     mem_frac=.30, name="", init="")
    return args, cohort, expected, sources


@pytest.mark.parametrize("arm", order.ARMS)
def test_prepare_preserves_exact_initializer_and_fixed_metadata(prepared_environment, arm):
    args, cohort, expected, sources = prepared_environment
    args.arm = arm
    directory, actual_cohort, checkpoint, metadata = trainer.prepare(args)
    assert actual_cohort is cohort
    assert metadata["sources"] == sources
    assert metadata["research_cohort"] == cohort.receipt
    assert metadata["optimizer_steps"] == 9360 and metadata["n_train"] == 10051
    assert metadata["args"] | trainer.RECIPE == metadata["args"]
    assert metadata["args"]["full_prefix_refresh"] == (arm != "base")
    assert metadata["args"]["chunk_order"] == ("round_robin4" if arm == "interleave" else "blocked")
    assert metadata["args"]["order_arm"] == arm
    assert metadata["initializer"]["sha256"] == experiment.digest(directory / "initial.pt")
    assert metadata["initial_state_sha256"] == experiment.state_digest(expected[arm]["state_dict"])
    assert checkpoint["config"] == ModelConfig().to_json()
    for name, value in checkpoint["state_dict"].items():
        assert torch.equal(value, expected[arm]["state_dict"][name])
    assert {p.name for p in directory.iterdir()} == trainer.INITIAL_FILES


@pytest.mark.parametrize("change", [{"name": "another"}, {"init": "/wrong/initial.pt"},
                                   {"mem_frac": .31}, {"mem_frac": 0}, {"seed": 3}, {"arm": "other"}])
def test_prepare_rejects_unprescribed_role_or_resources_before_data(prepared_environment, change, monkeypatch):
    args = prepared_environment[0]
    for key, value in change.items():
        setattr(args, key, value)
    monkeypatch.setattr(experiment, "load_fixed_cohort", lambda path: pytest.fail("read cohort before CLI validation"))
    with pytest.raises(ValueError):
        trainer.prepare(args)


@pytest.mark.parametrize("mutation", ["output", "weight", "receipt", "cohort"])
def test_prepare_rejects_completed_run_or_modified_initialization(prepared_environment, mutation):
    args = prepared_environment[0]
    directory = experiment.role_directory("base_s0")
    if mutation == "output":
        (directory / "last.pt").write_bytes(b"existing")
    elif mutation == "receipt":
        (directory / "initialization.json").write_text("{}")
    else:
        checkpoint = torch.load(directory / "initial.pt", map_location="cpu", weights_only=False)
        if mutation == "weight":
            checkpoint["state_dict"]["inp.bias"][0] += 1
        else:
            checkpoint["research_cohort"]["plan_sha256"] = "stale"
        torch.save(checkpoint, directory / "initial.pt")
    with pytest.raises((FileExistsError, ValueError)):
        trainer.prepare(args)


def fit_fixture(tmp_path, arm):
    candidate = model()
    directory = tmp_path / arm
    cohort = {"plan_sha256": "synthetic", "fit_ids": list(range(13))}
    initial_directory(directory, {"config": candidate.cfg.to_json(), "state_dict": candidate.state_dict(),
                                  "research_cohort": cohort})
    args = {**trainer.RECIPE, "arm": arm, "seed": 0, "epochs": 2, "batch": 2,
            "chunk": 4, "prefix_chunk": 3}
    metadata = {"args": args, "optimizer_steps": 24, "research_cohort": cohort,
                "initial_state_sha256": experiment.state_digest(candidate.state_dict()),
                "config": json.loads(candidate.cfg.to_json())}
    arrays = host_batches(1, batch=13)[0]
    received = []

    def loader(jobs):
        received.append([ids.copy() for ids in jobs])
        for ids in jobs:
            ordered = np.sort(ids)
            yield order.make_batch(*(values[ordered] for values in arrays), "cpu")

    return candidate, directory, metadata, loader, received


@pytest.mark.parametrize("arm", order.ARMS)
def test_cpu_fit_roundtrip_has_final_only_ordinary_checkpoint_and_no_evaluation(tmp_path, arm):
    candidate, directory, metadata, loader, received = fit_fixture(tmp_path, arm)
    initial_hash = experiment.digest(directory / "initial.pt")
    initial_keys = set(candidate.state_dict())
    final = trainer.fit(candidate, loader, np.arange(13), directory, metadata, length=11, warmup=5)
    assert {path.name for path in directory.iterdir()} == trainer.INITIAL_FILES | {"meta.json", "log.jsonl", "last.pt"}
    assert experiment.digest(directory / "initial.pt") == initial_hash
    assert final["config"] == candidate.cfg.to_json() and set(final["state_dict"]) == initial_keys
    assert final["optimizer_steps"] == 24 and final["order_arm"] == arm
    reloaded = torch.load(directory / "last.pt", weights_only=False)
    assert reloaded["training_meta_sha256"] == experiment.digest(directory / "meta.json")
    restored = SeqModel(ModelConfig.from_json(reloaded["config"]))
    restored.load_state_dict(reloaded["state_dict"], strict=True)
    records = [json.loads(line) for line in (directory / "log.jsonl").read_text().splitlines()]
    assert [item["epoch"] for item in records] == [0, 1]
    assert [item["optimizer_steps"] for item in records] == [12, 24]
    assert [item["steps"] for item in records] == [12, 12]
    assert all(item["target_elements"] == 144 and np.isfinite(item["train_loss"]) for item in records)
    assert records[-1]["lr"] == 0
    assert [item["batch_order_sha256"] for item in records] == [trainer.order_digest(jobs) for jobs in received]
    assert all(not any("valid" in key or "hold" in key for key in item) for item in records)
    with pytest.raises(FileExistsError):
        trainer.fit(candidate, loader, np.arange(13), directory, metadata, length=11, warmup=5)


def test_fit_requires_matching_initial_weights_and_update_budget_before_writing(tmp_path):
    candidate, directory, metadata, loader, _ = fit_fixture(tmp_path, "base")
    for key, value in (("optimizer_steps", 25), ("initial_state_sha256", "incorrect")):
        bad = {**metadata, key: value}
        with pytest.raises(ValueError):
            trainer.fit(candidate, loader, np.arange(13), directory, bad, length=11, warmup=5)
        assert {p.name for p in directory.iterdir()} == trainer.INITIAL_FILES


def test_device_loader_requests_only_train_p3_teacher_and_copies_before_next_host_batch(monkeypatch):
    arrays = host_batches(1)[0]
    events = []
    split, jobs = object(), [np.array([2, 0]), np.array([3, 1])]

    def prefetcher(actual_split, actual_jobs, **kwargs):
        assert actual_split is split and actual_jobs is jobs
        assert kwargs == {"with_p": True, "with_t": True, "reuse": True}
        for index in range(2):
            events.append(("host", index))
            yield arrays[0], arrays[1], torch.zeros_like(arrays[2], dtype=torch.bool), arrays[2], arrays[3]
            events.append(("recycle", index))

    def transfer(*values):
        assert values[-1] == "synthetic-device"
        events.append(("copy", len([event for event in events if event[0] == "copy"])))
        return tuple(value.clone() for value in values[:-1])

    monkeypatch.setattr(trainer, "Prefetcher", prefetcher)
    monkeypatch.setattr(trainer, "make_batch", transfer)
    result = list(trainer.device_batches(split, jobs, "synthetic-device"))
    assert len(result) == 2
    assert events == [("host", 0), ("copy", 0), ("recycle", 0), ("host", 1), ("copy", 1), ("recycle", 1)]


def test_reusable_prefetcher_waits_for_async_copy_before_recycling_host_buffers(monkeypatch):
    prefetcher = data.Prefetcher.__new__(data.Prefetcher)
    prefetcher.q, prefetcher.reuse = queue.Queue(), True
    payload = (torch.ones(2, 3),)
    prefetcher.q.put(payload)
    prefetcher.q.put(None)
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("copy completed"))
    monkeypatch.setattr(data, "_pinned_release", lambda item: events.append("host recycled"))
    iterator = iter(prefetcher)
    assert next(iterator) is payload
    events.append("async copy enqueued")
    with pytest.raises(StopIteration):
        next(iterator)
    assert events == ["async copy enqueued", "copy completed", "host recycled"]


def test_validate_train_headers_without_opening_any_reference_values():
    cohort = SimpleNamespace(receipt={"n_train": 10})
    def header(shape, dtype=np.float32):
        return SimpleNamespace(shape=shape, dtype=np.dtype(dtype))
    split = SimpleNamespace(X=header((10, trainer.T, 112)), Y=header((10, trainer.T, 2)),
                            M=header((10, trainer.T), bool), Pa=header((10, trainer.T), np.float16),
                            Ta=header((10, trainer.T, 2), np.float16))
    trainer.validate_split(split, cohort)
    for name in ("X", "Y", "M", "Pa", "Ta"):
        bad = copy.deepcopy(split)
        getattr(bad, name).shape = (1,)
        with pytest.raises(ValueError, match="schema"):
            trainer.validate_split(bad, cohort)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable; actual legacy integration requires it")
def test_cuda_base_matches_actual_legacy_cli_with_shared_initializer_and_cached_teacher(tmp_path, monkeypatch, request):
    previous_fraction = torch.cuda.get_per_process_memory_fraction()
    request.addfinalizer(lambda: torch.cuda.set_per_process_memory_fraction(previous_fraction))
    root = harness.synthetic_root(tmp_path, n_train=15, n_valid=3)
    rng = np.random.default_rng(15001)
    for split, count in (("train", 15), ("valid", 3)):
        packet = (3 * rng.normal(size=(count, harness.T_SYN, 2))).astype(np.float16)
        np.save(root / split / "LA16.npy", packet)
    torch.manual_seed(33)
    fresh = SeqModel(ModelConfig(d_in=8, hidden=8))
    with torch.no_grad():
        fresh.feat_mean.copy_(torch.linspace(-.2, .2, 224))
        fresh.feat_std.copy_(torch.linspace(.7, 1.3, 224))
    fit_ids, _ = data.holdout_split(15, 2, seed=0)
    cohort = {"plan_sha256": "synthetic-cuda", "fit_ids": fit_ids.tolist()}
    initial = {"config": fresh.cfg.to_json(), "state_dict": copy.deepcopy(fresh.state_dict()),
               "research_cohort": cohort}
    initial_path = tmp_path / "shared_initial.pt"
    torch.save(initial, initial_path)
    initial_hash = experiment.digest(initial_path)
    phase = ["legacy"]
    rates, identities = {"legacy": [], "new": []}, {"legacy": [], "new": []}
    original_step, original_batch = torch.optim.AdamW.step, data.Split.batch

    def capture_step(optimizer, *args, **kwargs):
        rates[phase[0]].append(optimizer.param_groups[0]["lr"])
        return original_step(optimizer, *args, **kwargs)

    def capture_batch(split, indices, *args, **kwargs):
        if split.dir.name == "train" and kwargs.get("with_t"):
            identities[phase[0]].append(np.sort(indices).tolist())
        return original_batch(split, indices, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", capture_step)
    monkeypatch.setattr(data.Split, "batch", capture_batch)
    old_records, old_final = harness.run(
        monkeypatch, root, tmp_path / "runs", "legacy", "--init", str(initial_path),
        "--distill", "LA16", "--distill-alpha", "1", "--no-valid-eval",
        "--chunk", "73", "--warmup-frac", ".25", "--mem-frac", ".30")
    phase[0] = "new"
    directory = tmp_path / "new_base"
    initial_directory(directory, initial)
    new_initial_hash = experiment.digest(directory / "initial.pt")
    candidate = SeqModel(ModelConfig.from_json(initial["config"]))
    candidate.load_state_dict(initial["state_dict"], strict=True)
    candidate.cuda()
    args = {**trainer.RECIPE, "arm": "base", "seed": 0, "epochs": 2, "batch": 2,
            "chunk": 73, "prefix_chunk": 73, "warmup_frac": .25}
    metadata = {"args": args, "optimizer_steps": 36, "research_cohort": cohort,
                "initial_state_sha256": experiment.state_digest(initial["state_dict"]),
                "config": json.loads(initial["config"])}
    split = data.Split("train", "P3", "LA16")
    final = trainer.fit(candidate, lambda jobs: trainer.device_batches(split, jobs, "cuda"),
                        fit_ids, directory, metadata, length=harness.T_SYN, warmup=99)
    new_records = [json.loads(line) for line in (directory / "log.jsonl").read_text().splitlines()]
    assert identities["new"] == identities["legacy"] and len(identities["new"]) == 12
    assert rates["new"] == rates["legacy"] and len(rates["new"]) == 36
    assert final["config"] == old_final["config"]
    assert [r["train_loss"] for r in new_records] == pytest.approx(
        [r["train_loss"] for r in old_records], abs=2e-7, rel=2e-6)
    for name, value in final["state_dict"].items():
        torch.testing.assert_close(value.cpu(), old_final["state_dict"][name], atol=2e-6, rtol=0)
    assert experiment.digest(initial_path) == initial_hash
    assert experiment.digest(directory / "initial.pt") == new_initial_hash
