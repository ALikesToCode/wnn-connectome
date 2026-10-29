"""Learning-rate budgets count actual updates, excluding unscored warm-up chunks."""
import pytest
import torch

from connectome.train import optimizer_step_count
from tests import train_harness as harness


@pytest.mark.parametrize("sizes,batch,chunk,epochs,length,warmup,expected", [
    ([10207], 128, 1000, 6, 20000, 99, 9480),
    ([1873], 64, 1000, 4, 20000, 99, 2320),
    ([7, 3], 2, 80, 2, 240, 99, 16),
    ([3, 3], 2, 100, 1, 201, 99, 6),
    ([4], 2, 99, 1, 198, 99, 2),
])
def test_step_counts_match_complete_batches_and_scored_chunks(sizes, batch, chunk, epochs, length, warmup, expected):
    assert optimizer_step_count(sizes, batch, chunk, epochs, length, warmup) == expected


@pytest.mark.parametrize("sizes,length", [([1, 1], 240), ([4], 99), ([], 240)])
def test_empty_supervised_schedules_are_rejected(sizes, length):
    with pytest.raises(ValueError, match="no supervised"):
        optimizer_step_count(sizes, 2, 80, 2, length, 99)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_schedule_reaches_endpoint_with_source_remainders_and_warmup(tmp_path, monkeypatch):
    original = torch.optim.lr_scheduler.LambdaLR
    schedulers = []

    def capture(*args, **kwargs):
        scheduler = original(*args, **kwargs)
        schedulers.append(scheduler)
        return scheduler

    monkeypatch.setattr(torch.optim.lr_scheduler, "LambdaLR", capture)
    root = harness.synthetic_root(tmp_path, n_train=9, n_valid=3)
    harness.run(monkeypatch, root, tmp_path / "runs", "schedule", "--train-on-valid", "all")
    assert schedulers[0].last_epoch == 16  # 2 epochs * (3 train + 1 valid batches) * 2 scored chunks
    assert schedulers[0].get_last_lr() == [0.0]
