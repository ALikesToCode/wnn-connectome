"""--resume-every: a run cut short after any checkpoint finishes exactly as the uninterrupted run."""
import pytest
import torch

from connectome import train as train_mod
from tests import train_harness as harness

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


class Preempted(Exception):
    pass


def same_run(log_a, ckpt_a, log_b, ckpt_b):
    assert [r["epoch"] for r in log_a] == [r["epoch"] for r in log_b] == [0, 1]
    for a, b in zip(log_a, log_b):
        a, b = {k: v for k, v in a.items() if k != "secs"}, {k: v for k, v in b.items() if k != "secs"}
        assert a.keys() == b.keys()
        assert all(a[k] == pytest.approx(b[k], abs=1e-6) for k in a)
    sa, sb = ckpt_a["state_dict"], ckpt_b["state_dict"]
    assert sa.keys() == sb.keys()
    assert all(torch.allclose(sa[k].float(), sb[k].float(), atol=1e-6) for k in sa)


def test_checkpointing_leaves_training_unchanged(tmp_path, monkeypatch):
    root = harness.synthetic_root(tmp_path, n_train=9, n_valid=3)
    plain = harness.run(monkeypatch, root, tmp_path / "runs", "plain")
    saved = harness.run(monkeypatch, root, tmp_path / "runs", "saved", "--resume-every", "1")
    same_run(*plain, *saved)
    assert (tmp_path / "runs" / "saved" / "resume.pt").exists()
    assert not (tmp_path / "runs" / "plain" / "resume.pt").exists()


# 7 fitting sequences in batches of 2 make 3 batches an epoch; saves follow each batch, then each epoch's
# evaluation: 2 = mid-epoch 0, 3 = after epoch 0's batches but before its evaluation, 4 = after epoch 0,
# 5 = mid-epoch 1
@pytest.mark.parametrize("stop_after,epoch,batch", [(2, 0, 2), (3, 0, 3), (4, 1, 0), (5, 1, 1)])
def test_interrupted_run_resumes_to_the_uninterrupted_result(tmp_path, monkeypatch, capsys, stop_after, epoch,
                                                             batch):
    root = harness.synthetic_root(tmp_path, n_train=9, n_valid=3)
    full = harness.run(monkeypatch, root, tmp_path / "runs", "full", "--resume-every", "1")
    original, calls = train_mod.save_resume, []

    def preempt(path, state):
        original(path, state)
        calls.append(path)
        if len(calls) == stop_after:
            raise Preempted

    monkeypatch.setattr(train_mod, "save_resume", preempt)
    with pytest.raises(Preempted):
        harness.run(monkeypatch, root, tmp_path / "runs", "cut", "--resume-every", "1")
    monkeypatch.setattr(train_mod, "save_resume", original)
    capsys.readouterr()
    resumed = harness.run(monkeypatch, root, tmp_path / "runs", "cut", "--resume-every", "1")
    assert f"resumed at epoch {epoch} batch {batch} " in capsys.readouterr().out
    same_run(*full, *resumed)
