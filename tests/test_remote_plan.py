import json
import sys
from pathlib import Path

import pytest

from connectome.remote_plan import read_plan, run_plan, sync_files
from scripts.kaggle_prepare import ARRAYS, prepare


@pytest.mark.parametrize("text", ["", "../escape train", "safe unknown", "same train\nsame gemma",
                                  "safe train --name=other", "safe train --resume-every 1"])
def test_reject_invalid_plan(tmp_path, text):
    path = tmp_path / "plan"
    path.write_text(text)
    with pytest.raises(ValueError):
        read_plan(path)


def test_plan_preserves_quoted_args(tmp_path):
    path = tmp_path / "plan"
    path.write_text('# comment\na train --tag "two words" # tail\n')
    assert read_plan(path) == [("a", "train", ["--tag", "two words"])]


def fake_worker(tmp_path, monkeypatch, train_code=""):
    (tmp_path / "connectome").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "connectome/__init__.py").touch()
    (tmp_path / "connectome/train.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "out=Path('runs')/sys.argv[sys.argv.index('--name')+1]\n" + train_code + "\n"
        "(out/'last.pt').write_bytes(b'checkpoint')\n")
    (tmp_path / "scripts/holdout_eval.py").write_text('print(\'{"B":0.5}\')\n')
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    plan = tmp_path / "plan"
    plan.write_text("one train --epochs 4\n")
    return plan, tmp_path / "saved"


def test_stage_requires_training_and_matched_evaluation(tmp_path, monkeypatch):
    plan, saved = fake_worker(tmp_path, monkeypatch)
    result = run_plan(plan, tmp_path, saved, python=sys.executable)
    assert result["state"] == "SUCCEEDED"
    assert (saved / "one/DONE").exists()
    assert json.loads((saved / "one/holdout.json").read_text()) == {"B": 0.5}
    # A completed stage is skipped even if its executable has subsequently become unavailable.
    assert run_plan(plan, tmp_path, saved, python="missing") == result


def test_failure_preserves_logs_without_done(tmp_path, monkeypatch):
    plan, saved = fake_worker(tmp_path, monkeypatch, "print('failure evidence'); sys.exit(3)")
    with pytest.raises(RuntimeError, match="exit 3"):
        run_plan(plan, tmp_path, saved)
    assert "failure evidence" in (saved / "one/stdout.log").read_text()
    assert not (saved / "one/DONE").exists()
    assert not (saved / "one/holdout.json").exists()


def test_resume_evaluation_without_retraining(tmp_path, monkeypatch):
    plan, saved = fake_worker(tmp_path, monkeypatch, "sys.exit(3)")
    stage = saved / "one"
    stage.mkdir(parents=True)
    (stage / "TRAINED").touch()
    (stage / "last.pt").write_bytes(b'complete')
    assert run_plan(plan, tmp_path, saved)["state"] == "SUCCEEDED"


def test_timeout_preserves_checkpoint_and_does_not_promote(tmp_path, monkeypatch):
    plan, saved = fake_worker(tmp_path, monkeypatch,
                              "(out/'resume.pt').write_bytes(b'resume'); import time; time.sleep(30)")
    result = run_plan(plan, tmp_path, saved, max_seconds=0.5)
    assert result == {"state": "PAUSED", "stage": "one", "resume_available": True}
    assert (saved / "one/resume.pt").read_bytes() == b'resume'
    assert not (saved / "one/DONE").exists()


def test_sync_excludes_temporary_checkpoints_and_uses_atomic_destination(tmp_path, monkeypatch):
    source, target = tmp_path / "local", tmp_path / "saved"
    source.mkdir()
    (source / "resume.pt").write_bytes(b'closed')
    (source / "resume.tmp").write_bytes(b'partial')
    sync_files(source, target)
    assert (target / "resume.pt").read_bytes() == b'closed'
    assert not (target / "resume.tmp").exists()
    import connectome.remote_plan as module
    copy = module.shutil.copy2

    def racing_copy(path, destination):
        copy(path, destination)
        path.write_bytes(b'new checkpoint')

    monkeypatch.setattr(module.shutil, "copy2", racing_copy)
    (source / "resume.pt").write_bytes(b'replacement')
    sync_files(source, target)
    assert (target / "resume.pt").read_bytes() == b'closed'
    assert not (target / "resume.pt.tmp").exists()


def test_missing_kaggle_inputs_leave_no_partial_package(tmp_path):
    out = tmp_path / "bundle"
    with pytest.raises(FileNotFoundError):
        prepare(tmp_path, tmp_path / "compressed", out, "example")
    assert not out.exists()


def test_kaggle_package_is_private_and_links_data(tmp_path, monkeypatch):
    import scripts.kaggle_prepare as module
    root, compressed, out = tmp_path / "source", tmp_path / "compressed", tmp_path / "bundle"
    for path in ARRAYS:
        raw, encoded = root / "data" / path, compressed / (path + ".zst")
        raw.parent.mkdir(parents=True, exist_ok=True)
        encoded.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(b'raw')
        encoded.write_bytes(b'encoded')
    (root / "scripts").mkdir()
    (root / "scripts/kaggle_entry.py").write_text("# remote entry\n")
    monkeypatch.setattr(module.subprocess, "run", lambda args, **kw: Path(args[-1]).write_bytes(b'archive'))
    monkeypatch.setattr(module.subprocess, "check_output", lambda *a, **kw: "abc123\n")
    result = prepare(root, compressed, out, "example", "example/previous-run")
    metadata = json.loads((out / "kernel/kernel-metadata.json").read_text())
    assert metadata["is_private"] is True
    assert metadata["kernel_sources"] == ["example/previous-run"]
    assert result["dataset"] == "example/connectome-scale-private-20261031"
    assert (out / "dataset/train_X.npy.zst").stat().st_ino == (compressed / "train/X.npy.zst").stat().st_ino
    with pytest.raises(FileExistsError):
        prepare(root, compressed, out, "example")
