import pytest
import torch

from scripts.ft_interp_probe import interpolate


def states():
    base = {"w": torch.tensor([1.0, 2.0]), "n": torch.tensor([3])}
    ft = {"w": torch.tensor([2.0, 0.0]), "n": torch.tensor([3])}
    return base, ft


def test_endpoints_are_exact_and_lambda_extrapolates_linearly():
    base, ft = states()
    assert torch.equal(interpolate(base, ft, 0.0)["w"], base["w"])
    assert torch.equal(interpolate(base, ft, 1.0)["w"], ft["w"])
    torch.testing.assert_close(interpolate(base, ft, 0.5)["w"], torch.tensor([1.5, 1.0]))
    torch.testing.assert_close(interpolate(base, ft, 2.0)["w"], torch.tensor([3.0, -2.0]))
    assert torch.equal(interpolate(base, ft, 1.5)["n"], base["n"])


def test_mismatched_checkpoints_are_rejected():
    base, ft = states()
    with pytest.raises(ValueError, match="different parameters"):
        interpolate(base, {"w": ft["w"]}, 0.5)
    with pytest.raises(ValueError, match="shape mismatch"):
        interpolate(base, {**ft, "w": torch.zeros(3)}, 0.5)
    with pytest.raises(ValueError, match="differs"):
        interpolate(base, {**ft, "n": torch.tensor([4])}, 0.5)
