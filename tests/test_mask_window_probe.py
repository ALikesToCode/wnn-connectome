import numpy as np

from connectome.data import WARMUP
from connectome.model import EVENT_GROUPS
from scripts.mask_window_probe import row_features


def test_offsets_read_the_right_rows_and_pad_edges_as_no_change():
    x = np.zeros((WARMUP + 6, 112), np.float32)
    x[WARMUP + 2, 0] = 1          # i0 price change on row WARMUP+2, and back on WARMUP+3
    x[WARMUP + 5, 104:112] = 7    # a0-a7 change on the last row
    f, names = row_features(x, k=2)
    assert f.shape == (6, 5 * len(EVENT_GROUPS) + 8) and len(names) == f.shape[1]
    col = {n: i for i, n in enumerate(names)}
    # row WARMUP+2 changed: seen at offset 0 from itself, +1 from the row before, -1 from the row after
    assert f[:, col["g0@+0"]].tolist() == [0, 0, 1, 1, 0, 0]
    assert f[:, col["g0@+1"]].tolist() == [0, 1, 1, 0, 0, 0]
    assert f[:, col["g0@-1"]].tolist() == [0, 0, 0, 1, 1, 0]
    # beyond the last row there is no change, and a0-a7 carry current raw values
    assert f[-1, col["g6@+0"]] == 1 and f[-1, col["g6@+1"]] == 0 and f[-1, col["a3"]] == 7
