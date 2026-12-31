"""Triangle rows, masks and upper bounds: a refusal names the row, the vertex and what would do."""
import numpy as np
import pytest

from greenware._arrays import flags, real, triples, whole


def test_accepted_rows_and_masks():
    rows = triples(np.array([[0, 1, 2], [2, 1, 3]], np.uint8), "faces", 4)
    assert rows.dtype == np.intp and rows.tolist() == [[0, 1, 2], [2, 1, 3]]
    assert triples(np.zeros((0, 3), int), "faces", 4, loose=True).shape == (0, 3)
    assert triples([[1, 1, 2]], "faces", 4, loose=True).tolist() == [[1, 1, 2]]
    assert flags([True, False], "pinned", (2,)).tolist() == [True, False]
    assert real(.5, "ratio", above=0, most=.5) == .5 and whole(32, "rings", 0, 32) == 32


@pytest.mark.parametrize("rows, words", [
    ([[0, 1, 4]], "faces row 0 uses vertex 4, and there are 4 vertices"),
    ([[0, 1, 2], [0, -1, 2]], "faces row 1 uses vertex -1"),
    ([[0, 1, 2], [3, 1, 3]], r"faces row 1 uses one vertex twice, \[3, 1, 3\]\. Leave it out"),
    ([[0, 1]], r"rows of three whole vertex numbers, got shape \(1, 2\)"),
    ([[0., 1., 2.]], "got shape .* of float64"),
    (np.zeros((0, 3), int), r"got shape \(0, 3\)"),
    ([[0, 1, 2], [3]], "faces has rows of different lengths"),
])
def test_a_refused_triangle_is_named(rows, words):
    with pytest.raises(ValueError, match=words):
        triples(rows, "faces", 4)


@pytest.mark.parametrize("call, words", [
    (lambda: flags([0, 1], "pinned", (2,)),
     r"pinned needs True or False values of shape \(2,\), got shape \(2,\) of int"),
    (lambda: flags([True], "pinned", (2,)), r"got shape \(1,\) of bool"),
    (lambda: real(.6, "ratio", above=0, most=.5), r"above 0 and at most 0\.5, got 0\.6"),
    (lambda: whole(33, "rings", 0, 32), "rings must be a whole number, from 0 to 32, got 33"),
])
def test_a_refused_mask_or_number_gives_what_it_needs(call, words):
    with pytest.raises(ValueError, match=words):
        call()
