"""The shared number checks: what passes comes back as plain floats, and a refusal says what was wrong."""
import numpy as np
import pytest

from greenware._arrays import real, reals, whole


def test_accepted_values_keep_their_shape_and_become_float64():
    out = reals([[1, 2, 3], [4, 5, 6]], "points", (None, 3))
    assert out.dtype == np.float64 and out.shape == (2, 3)
    assert reals(np.float32(2), "width").shape == ()
    assert reals(np.arange(3, dtype=np.uint8), "sizes", (None,)).tolist() == [0., 1., 2.]
    assert real(np.float32(.5), "share", least=0, below=1) == .5 and real(0, "gap", least=0) == 0.
    assert whole(np.int64(2), "count", 2) == 2


@pytest.mark.parametrize("value, shape, words", [
    ([[1, 2], [3, 4]], (None, 3), r"path needs an array of shape \(n, 3\), got shape \(2, 2\)"),
    ([1, 2, 3, 4], (3,), r"path needs an array of shape \(3,\), got shape \(4,\)"),
    (np.zeros((0, 3)), (None, 3), r"got shape \(0, 3\)"),
    ([], None, r"path needs an array with values, got shape \(0,\)"),
    ([[1, 2, 3], [4, 5]], (None, 3), r"shape \(n, 3\), got rows of different lengths"),
    ([[0, 0, 0], [0, np.nan, 0]], (None, 3), r"path must be finite, got nan at index \[1, 1\]"),
    (["1", "2"], None, "path needs real numbers"),
    ([True, False], None, "path needs real numbers"),
    ([1j], None, "path needs real numbers"),
    (None, None, "path needs real numbers, got None"),
])
def test_an_array_refusal_names_the_value_and_what_it_needs(value, shape, words):
    with pytest.raises(ValueError, match=words):
        reals(value, "path", shape)


@pytest.mark.parametrize("call, words", [
    (lambda: real(1, "share", least=0, below=1), "share must be a finite number, 0 or more and below 1, got 1"),
    (lambda: real(0, "width", above=0), "width must be a finite number, above 0, got 0"),
    (lambda: real(float("inf"), "width"), "width must be a finite number, got inf"),
    (lambda: real(True, "width"), "got True"),
    (lambda: real("3", "width"), "got '3'"),
    (lambda: whole(1, "count", 2), "count must be a whole number, 2 or more, got 1"),
    (lambda: whole(2., "count", 2), r"got 2\.0"),
    (lambda: whole(True, "count", 0), "got True"),
])
def test_a_number_refusal_gives_the_bounds(call, words):
    with pytest.raises(ValueError, match=words):
        call()
