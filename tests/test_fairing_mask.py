"""Which vertices a smoothing tool may move."""
import numpy as np
import pytest

from greenware.measure.fairing import fairing_mask


def grid():
    points = [[i, j, 0] for j in range(9) for i in range(9)]
    faces = [[a + k for k in row] for a in range(72) if a % 9 != 8 for row in ((0, 1, 9), (1, 10, 9))]
    return np.array(points, float), np.array(faces)


def test_an_open_edge_is_held_and_the_weight_rises_away_from_it():
    points, faces = grid()
    mask = fairing_mask(points, faces, rings=1).reshape(9, 9)
    np.testing.assert_array_equal(mask[4], [0, 0, .5, 1, 1, 1, .5, 0, 0])
    np.testing.assert_array_equal(mask, fairing_mask(points, faces[::-1], rings=1).reshape(9, 9))


def test_a_triangle_through_the_surface_holds_the_place_it_crosses():
    points, faces = grid()
    assert fairing_mask(points, faces)[40] == 1
    points = np.vstack((points, [[4.2, 4.1, -1], [4.2, 4.1, 1], [4.2, 4.6, 0]]))
    mask = fairing_mask(points, np.vstack((faces, [81, 82, 83])), rings=0)
    assert mask[40] == 0 and mask[24] == 1


def test_a_seam_and_an_edge_with_three_triangles_are_held():
    points, faces = grid()
    fin = np.vstack((points, [[4, 4.5, 3.]]))
    assert fairing_mask(fin, np.vstack((faces, [[40, 49, 81]])), rings=0)[[40, 49, 24]].tolist() == [0, 0, 1]
    seam = np.vstack((points, points[36:45]))  # the triangles above the middle row get their own copy of it
    above = (faces >= 36).all(axis=1)
    split = faces.copy()
    split[above] = np.where(faces[above] < 45, faces[above] + 45, faces[above])
    assert fairing_mask(points, faces, rings=0)[40] == 1
    assert fairing_mask(seam, split, rings=0)[[40, 85]].tolist() == [0, 0]


@pytest.mark.parametrize("rings", [True, -1, 1.25, 33])
def test_rings_out_of_range_are_refused(rings):
    with pytest.raises(ValueError, match="rings must be a whole number, from 0 to 32"):
        fairing_mask(*grid(), rings=rings)


def test_a_bad_triangle_is_named():
    points, faces = grid()
    with pytest.raises(ValueError, match="triangle 0 has no area"):
        fairing_mask(points, [[0, 1, 2]])
    with pytest.raises(ValueError, match="uses vertex 81"):
        fairing_mask(points, faces + 1)
