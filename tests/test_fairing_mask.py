import numpy as np
import pytest

from greenware.measure.fairing import fairing_mask


def grid():
    points = [[i, j, 0] for j in range(9) for i in range(9)]
    faces = [[a+k for k in tri] for a in range(72) if a % 9 != 8
             for tri in ((0, 1, 9), (1, 10, 9))]
    return np.array(points, float), np.array(faces)


def test_boundary_and_falloff():
    v, f = grid()
    w = fairing_mask(v, f, rings=1).reshape(9, 9)
    np.testing.assert_array_equal(w[4], [0, 0, .5, 1, 1, 1, .5, 0, 0])
    np.testing.assert_array_equal(w, fairing_mask(v, f[::-1], rings=1).reshape(9, 9))


def test_crossing_freezes_interior():
    v, f = grid()
    assert fairing_mask(v, f)[40] == 1
    v = np.vstack((v, [[4.2, 4.1, -1], [4.2, 4.1, 1], [4.2, 4.6, 0]]))
    assert fairing_mask(v, np.vstack((f, [81, 82, 83])), rings=0)[40] == 0


@pytest.mark.parametrize("rings", [True, -1, 1.25, 33])
def test_reject_invalid_settings(rings):
    with pytest.raises(ValueError):
        fairing_mask(*grid(), rings=rings)


def test_bad_face():
    v, f = grid()
    with pytest.raises(ValueError):
        fairing_mask(v, [[0, 1, 2]])
    with pytest.raises(ValueError):
        fairing_mask(v, f + 1)
