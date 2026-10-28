import numpy as np
import pytest
import torch

from connectome.lattice import SUPPORT, cell_values, half_width, lattice_index
from connectome.mixup import LATTICE_Q
from scripts.lattice_audit import summarize


def test_support_keeps_every_unclipped_multiple_and_one_terminal_cell_per_side():
    assert [half_width(q) for q in LATTICE_Q] == [15, 8, 4, 3]
    assert SUPPORT == (33, 19, 11, 9)
    for q in LATTICE_Q:
        c = half_width(q)
        assert c * q <= 2 < (c + 1) * q
        values = cell_values(q)
        assert len(values) == 2 * c + 3
        torch.testing.assert_close(values[1:-1], torch.arange(-c, c + 1, dtype=torch.float32) * float(q))
        assert values[0] == -2 and values[-1] == 2


def test_lattice_index_rounds_float_noise_and_collapses_clipped_labels():
    q = float(LATTICE_Q[3])
    y = np.array([0, q * (1 + 2e-5), -3 * q, 4 * q, -9 * q, 3 * q - 1e-5], dtype=np.float32)
    want = [4, 5, 1, 8, 0, 7]
    assert lattice_index(y, q).tolist() == want
    assert lattice_index(torch.from_numpy(y), q).tolist() == want


def test_audit_summary_finds_no_joint_structure_in_a_product_distribution():
    q = float(LATTICE_Q[3])
    rng = np.random.default_rng(3)
    a, b = rng.random(9), rng.random(9)
    s = summarize(np.outer(a, b), a, b, q)
    assert abs(s["mutual_information_nats"]) < 1e-12 and abs(s["weighted_corr_k"]) < 1e-12
    diag = np.diag(a)
    s = summarize(diag, a, a, q)
    assert s["mutual_information_nats"] > 1 and s["weighted_corr_k"] == pytest.approx(1)
