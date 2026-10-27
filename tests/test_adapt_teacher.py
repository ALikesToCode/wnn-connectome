import numpy as np

from scripts.adapt_teacher import folds_of


def test_folds_partition_the_fit_set_deterministically():
    idx = np.setdiff1d(np.arange(50), [3, 7, 11])
    folds = folds_of(idx, 3, seed=5)
    np.testing.assert_array_equal(np.sort(np.concatenate(folds)), idx)
    assert sum(len(f) for f in folds) == len(idx)
    assert all(len(np.intersect1d(a, b)) == 0 for i, a in enumerate(folds) for b in folds[i + 1:])
    assert all((np.diff(f) > 0).all() for f in folds)
    for a, b in zip(folds, folds_of(idx, 3, seed=5)):
        np.testing.assert_array_equal(a, b)
