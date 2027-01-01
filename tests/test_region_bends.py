"""How sharply a finished region bends, whoever shaped it."""
import numpy as np
import pytest

from greenware.measure.bends import region_bends


def roof(angle, rows=6):
    """Two flat strips that meet in a straight ridge along Y, `angle` degrees from flat."""
    half = np.radians(angle / 2)
    x = np.array([-.01, 0, .01])
    z = -abs(x) * np.tan(half)
    y = np.arange(rows) * .01
    points = np.array([(a, b, c) for b in y for a, c in zip(x, z)])
    k = (np.arange(rows - 1)[:, None] * 3 + [0, 1]).ravel()
    return points, np.vstack((np.column_stack((k, k + 1, k + 4)), np.column_stack((k, k + 4, k + 3))))


@pytest.mark.parametrize("angle", [0, 12, 70, 140])
def test_a_ridge_measures_the_angle_it_was_made_with(angle):
    points, faces = roof(angle)
    got = region_bends(points, faces, {"all": np.ones(len(points), bool)}, height=0, share=1)["all"]
    assert got.bend_deg == pytest.approx(angle, abs=1e-5) == got.sharpest_deg
    if angle:
        assert got.at[0] == pytest.approx(0) and got.at[2] == pytest.approx(0)


def test_each_region_counts_only_edges_with_both_ends_in_it():
    points, faces = roof(50)
    ridge, side = abs(points[:, 0]) < 1e-9, points[:, 0] >= 0
    side[1] = ridge[1] = False  # one vertex less, so neither holds the first edge of the ridge
    got = region_bends(points, faces, {"ridge": ridge, "side": side}, height=0)
    assert got["ridge"].edges == 4 and got["side"].edges > 4
    assert got["ridge"].bend_deg == pytest.approx(50)


def test_a_hair_thin_triangle_does_not_decide_the_answer():
    """A vertex laid almost on an edge, lifted by less than anyone can see, turns its triangle's normal right over."""
    points = np.array([[-.01, 0, 0], [.01, 0, 0], [0, 2e-6, 4e-6], [0, -.01, 0], [0, .01, 0]])
    faces = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 4], [2, 1, 4]])
    everywhere = {"all": np.ones(5, bool)}
    assert region_bends(points, faces, everywhere, height=0)["all"].sharpest_deg > 60
    assert region_bends(points, faces, everywhere, height=.0002)["all"].sharpest_deg < 1


def test_the_share_leaves_out_a_stray_edge_and_keeps_it_as_the_sharpest():
    n = 30
    y, x = np.mgrid[:n, :n] * .01
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(n * n)))
    points[n * n // 2 + n // 2, 2] = .01
    k = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    faces = np.vstack((np.column_stack((k, k + 1, k + n + 1)), np.column_stack((k, k + n + 1, k + n))))
    got = region_bends(points, faces, {"all": np.ones(n * n, bool)}, height=.001)["all"]
    assert got.bend_deg == pytest.approx(0, abs=1e-9) and got.sharpest_deg > 40
    np.testing.assert_allclose(got.at[:2], [.15, .15], atol=.011)


def test_it_says_what_is_wrong_with_the_regions():
    points, faces = roof(20)
    with pytest.raises(ValueError, match="region 'tip' holds no edge"):
        region_bends(points, faces, {"tip": np.arange(len(points)) == 0}, height=0)
    with pytest.raises(TypeError, match="regions must be a dict"):
        region_bends(points, faces, np.ones(len(points), bool), height=0)
    with pytest.raises(ValueError, match="share"):
        region_bends(points, faces, {"all": np.ones(len(points), bool)}, height=0, share=0)
