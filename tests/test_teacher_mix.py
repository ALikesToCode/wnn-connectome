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


def test_float32_mix_preserves_average_without_additional_half_rounding(tmp_path):
    paths = [tmp_path / 'a.npy', tmp_path / 'b.npy']
    a = np.full((3, 7, 2), 0.5, np.float16)
    b = np.full_like(a, 0.0001)
    np.save(paths[0], a)
    np.save(paths[1], b)
    out = tmp_path / 'float32.npy'
    mix(paths, out, [1, 1], block=2, dtype='float32')
    actual = np.load(out)
    expected = 0.5 * a.astype(np.float32) + 0.5 * b.astype(np.float32)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)
    assert np.any(actual != expected.astype(np.float16).astype(np.float32))
    np.testing.assert_array_equal(np.load(paths[0]), a)
    np.testing.assert_array_equal(np.load(paths[1]), b)


@pytest.mark.parametrize('dtype', ['int32', 'float64', 'bool'])
def test_teacher_mix_rejects_unsupported_output_dtype(tmp_path, dtype):
    source = tmp_path / 'source.npy'
    np.save(source, np.ones((1, 3, 2), np.float16))
    out = tmp_path / 'out.npy'
    with pytest.raises(ValueError, match='output dtype'):
        mix([source], out, [1], dtype=dtype)
    assert not out.exists()
    assert not list(tmp_path.glob('.teacher-mix-*'))
