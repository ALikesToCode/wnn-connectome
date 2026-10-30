import numpy as np
import pytest

from scripts.residual_target import residual, write


def test_residual_clips_each_source_before_subtracting():
    t = np.array([[[3.0, -0.5]]], np.float16)
    c = np.array([[[0.5, -3.0]]], np.float16)
    np.testing.assert_allclose(residual(t, c), [[[1.5, 1.5]]])


def test_write_is_exclusive_and_checks_shapes(tmp_path):
    rng = np.random.default_rng(0)
    t = rng.normal(size=(5, 7, 2)).astype(np.float16)
    c = rng.normal(size=(5, 7, 2)).astype(np.float16)
    np.save(tmp_path / "T.npy", t)
    np.save(tmp_path / "C.npy", c)
    write(tmp_path / "T.npy", tmp_path / "C.npy", tmp_path / "R.npy", block=2)
    out = np.load(tmp_path / "R.npy")
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, residual(t, c))
    with pytest.raises(FileExistsError):
        write(tmp_path / "T.npy", tmp_path / "C.npy", tmp_path / "R.npy")
    np.save(tmp_path / "S.npy", c[:, :3])
    with pytest.raises(ValueError, match="matching"):
        write(tmp_path / "T.npy", tmp_path / "S.npy", tmp_path / "Q.npy")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["C.npy", "R.npy", "S.npy", "T.npy"]
