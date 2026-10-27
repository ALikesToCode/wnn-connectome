import numpy as np
import pytest

from scripts.mix_teachers import mix


def test_teacher_mix_is_blocked_clipped_and_exclusive(tmp_path):
    a = np.linspace(-3, 3, 5 * 9 * 2).reshape(5, 9, 2).astype(np.float16)
    b = -0.5 * a
    paths = [tmp_path / 'a.npy', tmp_path / 'b.npy']
    np.save(paths[0], a)
    np.save(paths[1], b)
    out = tmp_path / 'mix.npy'
    mix(paths, out, [1, 3], block=2)
    want = (0.25 * a.astype(np.float32).clip(-2, 2) + 0.75 * b.astype(np.float32).clip(-2, 2)).astype(np.float16)
    np.testing.assert_array_equal(np.load(out), want)
    with pytest.raises(FileExistsError):
        mix(paths, out, [1, 1])
    np.testing.assert_array_equal(np.load(paths[0]), a)


def test_teacher_mix_rejects_bad_inputs_without_publication(tmp_path):
    p = tmp_path / 'a.npy'
    np.save(p, np.zeros((3, 9, 2), np.float16))
    for weights in ([0], [-1], [float('nan')], [1, 1]):
        with pytest.raises(ValueError):
            mix([p], tmp_path / 'bad.npy', weights)
    q = tmp_path / 'b.npy'
    np.save(q, np.zeros((2, 9, 2), np.float16))
    with pytest.raises(ValueError):
        mix([p, q], tmp_path / 'bad.npy', [1, 1])
    np.save(p, np.full((3, 9, 2), np.nan, np.float16))
    with pytest.raises(ValueError):
        mix([p], tmp_path / 'bad.npy', [1])
    assert not (tmp_path / 'bad.npy').exists()
    assert not list(tmp_path.glob('.teacher-mix-*'))
