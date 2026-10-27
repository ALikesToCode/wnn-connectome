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
