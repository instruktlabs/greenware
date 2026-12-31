"""Offsets on thin triangles: held so that they cannot turn a normal over."""
import numpy as np
import pytest

from greenware.motion.stability import stabilize_offsets

# Triangle 0 is a thousandth as tall as its long edge. Its tip moves ten times its height, out of the plane.
P = np.array([[0., 0, 0], [1., 0, 0], [.5, .001, 0], [.5, 2., 0]])
F = np.array([[0, 1, 2], [3, 1, 0]])
D = np.zeros_like(P)
D[2, 2] = .01


def tilt(points):
    """How far triangle 0 has turned out of the plane it was in, in degrees."""
    normal = np.cross(points[1] - points[0], points[2] - points[0])
    return np.degrees(np.arccos(normal[2] / np.linalg.norm(normal)))


def test_the_normal_turns_no_further_than_the_limit_allows():
    kept = D.copy()
    got = stabilize_offsets(P, D, F)
    assert tilt(P + D) > 84 and tilt(P + got.offsets) == pytest.approx(np.degrees(np.arctan(.14)))
    assert (got.selected, got.degenerate, got.passes, got.remaining) == (1, 0, 1, 0)
    assert got.peak_before == pytest.approx(10) and got.peak_after == pytest.approx(.14)
    assert got.max_edit == pytest.approx(.01 - .00014)
    assert not got.offsets[[0, 1, 3]].any()  # what had no offset stays
    np.testing.assert_array_equal(D, kept)


def test_the_change_is_the_smallest_that_meets_the_limit():
    """With every corner free: the point of a ball about the offsets where the tip's lead over the edge is allowed."""
    got = stabilize_offsets(P, D, F, movable=np.ones(4, bool))
    lead = np.array([-.5, -.5, 1])  # the tip against the middle of its long edge
    want = D[:3] - lead[:, None] / (lead @ lead) * (lead @ D[:3]) * (1 - .14 * .001 / .01)
    np.testing.assert_allclose(got.offsets[:3], want, atol=1e-15)


def test_a_shift_a_slide_and_a_sound_triangle_cost_nothing():
    along = P[:, [0, 2, 0]] * -.4 + .3  # every offset follows the long edge
    for offsets in (np.tile([3., -2, 5], (4, 1)), along):
        np.testing.assert_array_equal(stabilize_offsets(P, offsets, F).offsets, offsets)
    sound = stabilize_offsets(P, D, F[1:])
    assert sound.selected == 0 and np.array_equal(sound.offsets, D)


def test_pins_in_the_way_are_counted():
    got = stabilize_offsets(P, D, F, movable=np.zeros(4, bool))
    np.testing.assert_array_equal(got.offsets, D)
    assert got.remaining == 1 and got.passes == 0 and got.max_edit == 0


def test_neighbours_settle_and_the_order_and_winding_of_triangles_do_not_matter():
    points = np.vstack([P, [.25, .0011, 0], [.75, .0012, 0]])
    faces = np.array([[0, 1, 2], [0, 2, 4], [1, 5, 2], [3, 1, 0]])
    offsets = np.arange(points.size, dtype=float).reshape(-1, 3) / 20
    a = stabilize_offsets(points, offsets, faces, passes=200)
    b = stabilize_offsets(points, offsets, faces[::-1, ::-1], passes=200)
    np.testing.assert_array_equal(a.offsets, b.offsets)
    assert a.selected == 3 and a.remaining == 0 and a.passes > 1
    assert stabilize_offsets(points, offsets, faces, passes=1).remaining > 0


def test_turning_moving_and_scaling_the_mesh_does_the_same_to_the_answer():
    turn = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    a = stabilize_offsets(P, D, F)
    b = stabilize_offsets((P @ turn + 4) * .45, D @ turn * .45, F)
    np.testing.assert_allclose(a.offsets @ turn * .45, b.offsets, atol=1e-13)
    assert b.peak_before == pytest.approx(a.peak_before)


def test_a_triangle_with_no_height_is_counted_and_left_and_no_triangles_is_fine():
    got = stabilize_offsets(P, D, [[0, 0, 0], [0, 0, 2], [1, 2, 1]])
    assert got.degenerate == 3 and got.selected == got.remaining == 0
    assert not np.shares_memory(got.offsets, D)
    assert stabilize_offsets(P, D, F[:0]).max_edit == 0


@pytest.mark.parametrize("change, words", [
    ({"movable": [0, 0, 0, 1]}, r"movable needs True or False values of shape \(4,\)"),
    ({"movable": [False]}, "movable"),
    ({"limit": 0}, "limit must be a finite number, above 0 and below 1"), ({"limit": 1}, "limit"),
    ({"tolerance": -1}, "tolerance must be a finite number, 0 or more and below 1"),
    ({"tolerance": np.inf}, "tolerance"),
    ({"passes": 0}, "passes must be a whole number, 1 or more"), ({"passes": 1.1}, "passes"),
    ({"aspect": 0}, "aspect must be a finite number, above 0 and at most 1"), ({"aspect": True}, "aspect"),
    ({"offsets": P[:1]}, r"offsets needs an array of shape \(4, 3\)"),
    ({"offsets": P * np.nan}, "offsets must be finite"),
    ({"triangles": F + 4}, "triangles row 0 uses vertex 4"), ({"triangles": F * 1.}, "triangles needs rows of three"),
])
def test_a_refusal_names_the_value(change, words):
    with pytest.raises(ValueError, match=words):
        stabilize_offsets(**{"bind": P, "offsets": D, "triangles": F, **change})
