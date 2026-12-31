"""Widening triangles that are nearly a line."""
import numpy as np
import pytest

from greenware.measure.slivers import condition_slivers

# Vertex 2 lies almost on the long edge 0 to 1 and a little above it. The triangles around it are sound.
V = np.array([[-1., 0, 0], [1, 0, 0], [0, .002, .03], [0, -1, 0], [-1, 1, 0], [1, 1, 0], [7, 7, 6]])
F = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 4], [4, 2, 5], [5, 2, 1]])
M = np.arange(len(V)) == 2


def fit(v=V, f=F, m=M, **options):
    return condition_slivers(v, f, m, **({"ratio": .14, "height": .08, "distance": .21} | options))


def test_the_heights_are_the_area_over_the_longest_edge_and_the_thin_one_gets_the_height_asked_for():
    flat = V * [1, 1, 0]  # flat before and after, so a triangle's own area is the one along the surface
    kept = flat.copy()
    got = fit(flat)
    corners = [p[F] for p in (flat, got.positions)]
    area = [np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1) for c in corners]
    longest = np.linalg.norm(corners[0] - np.roll(corners[0], 1, axis=1), axis=2).max(axis=1)
    np.testing.assert_allclose(got.before, area[0] / longest)
    np.testing.assert_allclose(got.after, area[1] / longest)
    assert got.selected.tolist() == [True] + [False] * 4 and got.after[0] == pytest.approx(.08)
    np.testing.assert_array_equal(flat, kept)
    np.testing.assert_array_equal(got.positions[~M], flat[~M])


def test_a_vertex_goes_no_further_than_it_may_and_the_shortfall_shows():
    got = fit(distance=.012)
    assert np.linalg.norm(got.positions - V) == pytest.approx(.012)
    assert got.before[0] < got.after[0] < got.requested[0]
    np.testing.assert_array_equal(fit(m=np.zeros(len(V), bool)).positions, V)


def test_the_height_asked_for_is_the_lower_of_the_two():
    got = fit(ratio=.01)
    assert got.requested[0] == pytest.approx(.02) and got.after[0] == pytest.approx(.02)
    assert fit(ratio=.5).requested[0] == .08


def test_a_sound_mesh_is_returned_as_it_was():
    v = V.copy()
    v[2] = [.15, .42, .01]
    got = fit(v)
    assert not got.selected.any()
    np.testing.assert_array_equal(got.positions, v)


@pytest.mark.parametrize("near", [-.003, 0., .0004])
def test_a_flat_triangle_and_one_folded_back_open_to_the_side_their_neighbours_face(near):
    v = V.copy()
    v[2] = [0, near, 0]
    got = fit(v)
    assert got.before[0] == pytest.approx(near) and got.after[0] == pytest.approx(.08)
    np.testing.assert_allclose(got.positions[2], [0, .08, 0])


def test_two_thin_triangles_that_share_a_free_vertex_are_both_widened():
    points = np.array([[-1., 0, 0], [1, 0, 0], [0, .001, 0], [-1, .002, 0], [1, .002, 0], [0, -1, 0], [0, 1, 0]])
    faces = np.array([[0, 1, 2], [3, 2, 4], [0, 5, 1], [0, 2, 3], [1, 4, 2], [3, 4, 6]])
    # The gap between the long edges is all there is, so free the far edge's ends as well.
    got = condition_slivers(points, faces, np.isin(np.arange(7), [2, 3, 4]), ratio=.02, height=.02, distance=.1)
    assert got.selected[:2].all() and (got.after[:2] > got.before[:2] + .01).all()
    assert (np.linalg.norm(got.positions - points, axis=1) <= .1 + 1e-12).all()


@pytest.mark.parametrize("scale", [.0001, 1, 10])
def test_turning_moving_and_scaling_the_mesh_does_the_same_to_the_answer(scale):
    a = np.pi * .17
    turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1., 0], [-np.sin(a), 0, np.cos(a)]])
    shift = np.array([-11., 3, 15])
    want = fit()
    got = fit(V @ turn * scale + shift, F[::-1], height=.08 * scale, distance=.21 * scale)
    np.testing.assert_allclose(got.positions, want.positions @ turn * scale + shift, atol=1e-9)
    np.testing.assert_allclose(got.after, want.after[::-1] * scale, atol=1e-9)


def test_with_nothing_around_to_say_which_way_is_up_it_refuses():
    v = V.copy()
    v[2] = 0
    with pytest.raises(ValueError, match="nothing around triangle 0 says which way it faces.*oriented ring"):
        fit(v, F[:1])


@pytest.mark.parametrize("args, words", [
    ({"v": V[:, 0]}, r"positions needs an array of shape \(n, 3\)"), ({"v": V * np.nan}, "positions must be finite"),
    ({"v": np.zeros_like(V)}, "triangle 0 has all its corners in one place"),
    ({"f": F + 100}, "triangles row 0 uses vertex 100"), ({"f": F * 0}, "uses one vertex twice"),
    ({"f": F.astype(float)}, "triangles needs rows of three"),
    ({"m": M.astype(int)}, "movable needs True or False"), ({"m": M[:-1]}, "movable needs True or False"),
    ({"iterations": 0}, "iterations must be a whole number"), ({"iterations": False}, "iterations"),
    ({"height": 0}, "height must be a finite number, above 0"), ({"height": True}, "height"),
    ({"distance": np.inf}, "distance"), ({"ratio": .9}, "ratio must be a finite number, above 0 and at most 0.5"),
    ({"ratio": 0.}, "ratio"),
])
def test_a_refusal_names_the_value(args, words):
    with pytest.raises(ValueError, match=words):
        fit(**args)
