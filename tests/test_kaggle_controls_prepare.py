import json
from pathlib import Path

import pytest

from scripts.kaggle_controls_prepare import prepare


def test_controls_bundle_is_private_cpu_only_and_reuses_saved_inputs(tmp_path, monkeypatch):
    import scripts.kaggle_controls_prepare as module

    root, data, output = tmp_path / "root", tmp_path / "data", tmp_path / "bundle"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts/kaggle_controls_entry.py").write_text("# remote controls\n")
    data.mkdir()
    for name in ("train.npz", "val.npz", "eval.npz", "local_controls.json"):
        (data / name).write_bytes(b"synthetic")
    monkeypatch.setattr(module.subprocess, "run", lambda args, **kwargs: Path(args[-1]).write_bytes(b"archive"))
    monkeypatch.setattr(module.subprocess, "check_output", lambda *args, **kwargs: "abc123\n")
    result = prepare(root, data, output, "example")
    metadata = json.loads((output / "kernel/kernel-metadata.json").read_text())
    dataset_metadata = json.loads((output / "dataset/dataset-metadata.json").read_text())
    assert metadata["title"] != dataset_metadata["title"]
    assert metadata["id"] == "example/connectome-gemini-controls-cpu-20261031"
    assert metadata["is_private"] and not metadata["enable_gpu"] and not metadata["enable_internet"]
    assert metadata["dataset_sources"] == [result["dataset"]]
    assert (output / "dataset/train.npz").stat().st_ino == (data / "train.npz").stat().st_ino
    assert (output / "dataset/controls-code.tar.gz.bin").is_file()
    assert (output / "dataset/reference_controls.json").is_file()
    with pytest.raises(FileExistsError):
        prepare(root, data, output, "example")


def test_controls_bundle_rejects_missing_inputs_before_writing(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare(tmp_path, tmp_path, tmp_path / "bundle", "example")
    assert not (tmp_path / "bundle").exists()
