"""Lookahead curriculum: cached teacher files switched at epoch boundaries."""
import os
import sys

import numpy as np
import pytest
import torch

from connectome import data
from connectome import train as train_mod
from connectome.moments import distillation_targets
from connectome.train import main, parse_distill_schedule
from tests import train_harness as harness

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
VALUES = {"LA8": 0.25, "LA16": -0.5, "LA32": 1.75}  # exact in float16


def test_schedule_expands_to_one_teacher_per_epoch():
    assert parse_distill_schedule("LA8:2,LA16:2,LA32:2", 6) == ["LA8", "LA8", "LA16", "LA16", "LA32", "LA32"]
    assert parse_distill_schedule(" LA16 : 1 , LA8:1,LA16:1", 3) == ["LA16", "LA8", "LA16"]


@pytest.mark.parametrize("spec,epochs,match", [
    ("LA8:2,LA16:2", 6, "covers 4 epochs"),
    ("LA8:2,LA16:2,LA32:3", 6, "covers 7 epochs"),
    ("LA8:0,LA16:6", 6, "NAME:EPOCHS"),
    ("LA8:-1,LA16:7", 6, "NAME:EPOCHS"),
    ("LA8,LA16:6", 6, "NAME:EPOCHS"),
    ("LA8:x", 6, "NAME:EPOCHS"),
    (":6", 6, "NAME:EPOCHS"),
    ("LA8:3,,LA16:3", 6, "NAME:EPOCHS"),
    ("../train/Y:6", 6, "NAME:EPOCHS"),
])
def test_malformed_schedules_are_rejected(spec, epochs, match):
    with pytest.raises(ValueError, match=match):
        parse_distill_schedule(spec, epochs)


def write_teachers(root, names=VALUES):
    for split in ("train", "valid"):
        n = np.load(root / split / "Y.npy", mmap_mode="r").shape[0]
        for name in names:
            np.save(root / split / f"{name}.npy", np.full((n, harness.T_SYN, 2), VALUES[name], np.float16))


@cuda
def test_split_reads_the_selected_teacher_file(tmp_path, monkeypatch):
    root = harness.synthetic_root(tmp_path)
    write_teachers(root)
    monkeypatch.setattr(data, "ROOT", root)
    split = data.Split("train", "P3", "LA8")
    first = split.Ta
    try:
        for name in ("LA16", "LA8", "LA32"):
            split.set_teacher(name)
            assert (split.batch(np.array([3, 1]), with_t=True)[-1] == VALUES[name]).all()
        split.set_teacher("LA8")
        assert split.Ta is first and len(split._teachers) == 3
    finally:
        for arr in (split.Xa, split.Ya, split.Ma, split.Pa, *split._teachers.values()):
            os.close(arr.fd)


@cuda
def test_each_epoch_trains_on_its_scheduled_teacher(tmp_path, monkeypatch):
    root = harness.synthetic_root(tmp_path)
    write_teachers(root)
    seen = []

    def spy(packet, y, alpha, mode="label"):
        seen.append(set(packet.float().unique().tolist()))
        return distillation_targets(packet, y, alpha, mode)

    monkeypatch.setattr(train_mod, "distillation_targets", spy)
    log, _ = harness.run(monkeypatch, root, tmp_path / "runs", "sched", "--epochs", "3", "--distill-alpha", "1.0",
                         "--distill-schedule", "LA16:1,LA8:2", "--train-on-valid", "all")
    # per epoch: three two-sequence train batches and one valid batch
    assert seen == [{VALUES["LA16"]}] * 4 + [{VALUES["LA8"]}] * 8
    assert [r["teacher"] for r in log] == ["LA16", "LA8", "LA8"]
    assert all(np.isfinite(r["train_loss"]) for r in log)


@pytest.mark.parametrize("options", [
    ["--distill-schedule", "LA8:1,LA16:1", "--epochs", "3"],
    ["--distill-schedule", "LA8:1,LA16:1", "--epochs", "2", "--distill", "LA16"],
    ["--distill-schedule", "LA8:1,LA16:1", "--epochs", "2", "--online-teacher", "{ckpt}", "--distill-online"],
    ["--distill-schedule", "LA8:1,NOPE:1", "--epochs", "2"],
])
def test_schedule_cli_errors_before_work(options, monkeypatch, tmp_path):
    root = harness.synthetic_root(tmp_path)
    write_teachers(root)
    monkeypatch.setattr(train_mod, "ROOT", root)
    harness.save_teacher(tmp_path / "t.pt")
    options = [o.format(ckpt=tmp_path / "t.pt") for o in options]
    out = tmp_path / "not-created"
    monkeypatch.setattr(sys, "argv", ["train", "--name", str(out), *options])
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2 and not out.exists()


@cuda
def test_every_scheduled_file_is_shape_checked_before_training(tmp_path, monkeypatch):
    root = harness.synthetic_root(tmp_path)
    write_teachers(root)
    n = np.load(root / "valid" / "Y.npy", mmap_mode="r").shape[0]
    np.save(root / "valid" / "LA32.npy", np.zeros((n, harness.T_SYN - 1, 2), np.float16))
    with pytest.raises(ValueError, match="teacher packet"):
        harness.run(monkeypatch, root, tmp_path / "runs", "bad", "--distill-schedule", "LA8:1,LA32:1")
    assert not (tmp_path / "runs" / "bad" / "log.jsonl").exists()
