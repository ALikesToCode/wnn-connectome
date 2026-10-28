import numpy as np
import pytest
import torch

from connectome import data
from connectome.data import Prefetcher, Split

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned buffers need CUDA")


def test_reused_pinned_batches_match_plain_reads():
    valid = Split("valid", "P3")
    batches = [np.arange(i, i + 3) for i in range(0, 18, 3)] + [np.arange(18, 20)]
    want = [valid.batch(b) for b in batches]
    got = []
    for item in Prefetcher(valid, batches, reuse=True):
        got.append([t.numpy().copy() for t in item])
        assert item[0].is_pinned()
    for g, w in zip(got, want):
        for a, b in zip(g, w):
            np.testing.assert_array_equal(a, b)
    # six full batches went through at most depth + 2 = 4 buffers of each array
    full = [v for k, v in data._PINNED.items() if k[0][0] == 3]
    assert full and all(1 <= len(v) <= 4 for v in full)


def test_read_errors_reach_the_consumer():
    valid = Split("valid", "P3")
    with pytest.raises(OSError):  # reading past the end of X.npy
        for _ in Prefetcher(valid, [np.array([0]), np.array([valid.n + 5])], reuse=True):
            pass


def test_abandoned_prefetchers_do_not_break_later_ones():
    valid = Split("valid", "P3")
    for _ in range(3):
        it = iter(Prefetcher(valid, [np.arange(4), np.arange(4, 8), np.arange(8, 12)], reuse=True))
        next(it)
        del it
    import gc
    gc.collect()
    got = [t[0].numpy().copy() for t in Prefetcher(valid, [np.arange(4), np.arange(4, 8)], reuse=True)]
    np.testing.assert_array_equal(got[1], valid.batch(np.arange(4, 8))[0])


def test_train_folds_partition_the_non_holdout_sequences():
    from connectome.data import holdout_split, train_folds
    tr, ho = holdout_split(500, 40, seed=0)
    folds = train_folds(500, 4, n_hold=40)
    np.testing.assert_array_equal(np.sort(np.concatenate(folds)), tr)
    assert not np.intersect1d(np.concatenate(folds), ho).size
    assert max(len(f) for f in folds) - min(len(f) for f in folds) <= 1
    for a, b in zip(folds, train_folds(500, 4, n_hold=40)):
        np.testing.assert_array_equal(a, b)
