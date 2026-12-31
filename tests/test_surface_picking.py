"""The triangle behind a point of a picture, and the place on it."""
import numpy as np
import pytest

import greenware
from greenware.measure.picking import pick_surface
from greenware.view.camera import project

V = np.array([[0, 0, 1], [1, 0, 2], [0, 1, 4]], float)
F = np.array([[0, 1, 2]])
Q = np.array([[.25, .25], [.5, .5], [0, 0], [1, 1]])


def test_depth_and_values_follow_the_perspective():
    hit = pick_surface(V, F, Q)
    assert hit.triangle.tolist() == [0, 0, 0, -1] and hit.covered.tolist() == [True, True, True, False]
    np.testing.assert_allclose(hit.weights[0], [8 / 11, 2 / 11, 1 / 11])
    np.testing.assert_allclose(hit.depth, [16 / 11, 8 / 3, 1, np.inf])
    np.testing.assert_allclose(hit.interpolate(V[:, 2]), [16 / 11, 8 / 3, 1, np.nan])
    np.testing.assert_allclose(hit.interpolate(V[:, :2], outside=0)[-1], [0, 0])


def test_a_pick_lies_on_its_triangle_and_its_ray_and_nothing_is_nearer():
    """Checked in camera space against every triangle, by solving each ray and plane apart."""
    rng = np.random.default_rng(29)
    points = rng.normal(size=(120, 3)) * [1, 1, 0] + [0, 0, 1] * rng.uniform(1, 9, (120, 1))
    faces = rng.permutation(120).reshape(-1, 3)
    query = rng.uniform(-.8, .8, (400, 2))
    hit = pick_surface(np.column_stack((points[:, :2] / points[:, 2:], points[:, 2])), faces, query)
    rays = np.column_stack((query, np.ones(len(query))))
    solved = np.linalg.solve(points[faces].transpose(0, 2, 1)[None], rays[:, None, :, None])[..., 0]
    depth = np.where((solved >= 0).all(axis=2), 1 / solved.sum(axis=2), np.inf)
    np.testing.assert_allclose(hit.depth, depth.min(axis=1), rtol=1e-9)
    assert hit.covered.any() and not hit.covered.all()
    np.testing.assert_array_equal(hit.triangle[hit.covered], depth.argmin(axis=1)[hit.covered])
    np.testing.assert_allclose(hit.interpolate(points)[hit.covered], (rays * hit.depth[:, None])[hit.covered])


def test_a_pixel_of_a_saved_view_leads_to_the_part_of_the_surface_it_shows():
    pad = greenware.draw(greenware.box(.4, .4, .1, radius=.03))
    lens = {"eye": [.5, -.9, .6], "target": [0, 0, 0], "up": [0, 0, 1], "size": [640, 480]}
    for view, straight in (({**lens, "fov_deg": 40.}, True), ({**lens, "ortho_height": .8}, False)):
        seen = np.array([project(view, p) for p in pad.positions])
        hit = pick_surface(seen, pad.indices, [project(view, [.05, .02, .05])[:2], [.5, .5]], perspective=straight)
        assert hit.covered.tolist() == [True, False]
        np.testing.assert_allclose(hit.interpolate(pad.positions)[0], [.05, .02, .05], atol=1e-9)


def test_perspective_decides_which_of_two_crossing_triangles_is_nearer():
    second = V.copy()
    second[:, 2] = 1.63
    points, faces = np.vstack([V, second]), np.vstack([F, F[:, ::-1] + 3])  # the second is seen from its back
    assert pick_surface(points, faces, Q).triangle.tolist() == [0, 1, 0, -1]
    flat = pick_surface(points, faces, Q, perspective=False)
    assert flat.triangle.tolist() == [1, 1, 0, -1] and flat.vertices[0].tolist() == [5, 4, 3]
    np.testing.assert_allclose(flat.interpolate(points[:, :2])[:3], Q[:3])


def test_at_one_depth_the_first_row_is_taken_and_a_triangle_seen_edge_on_is_passed_over():
    points = np.vstack([V, [2, 0, 2]])
    faces = np.vstack([F[:, ::-1], F, [[0, 1, 3]]])  # the same triangle twice, then one that is a line in the picture
    hit = pick_surface(points, faces, [[0, 0], [1, 0], [1, 0], [2, 0]])
    assert hit.triangle.tolist() == [0, 0, 0, -1] and (hit.vertices[:3] == faces[0]).all()
    assert not pick_surface(points, faces[-1:], Q).covered.any()


@pytest.mark.parametrize("points, faces, query, words", [
    (-V, F, Q, "vertex 0 has depth -1, and depth must be above 0"),
    (np.full_like(V, np.nan), F, Q, "projected must be finite"),
    (V, F + 2, Q, "triangles row 0 uses vertex 3"),
    (V, F, np.empty((0, 2)), r"query needs an array of shape \(n, 2\)"),
    (V, F, V, r"query needs an array of shape \(n, 2\)"),
])
def test_a_refusal_names_the_value(points, faces, query, words):
    with pytest.raises(ValueError, match=words):
        pick_surface(points, faces, query)


def test_the_kind_of_camera_is_said_with_true_or_false():
    with pytest.raises(TypeError, match="perspective must be True or False, got 'ortho'"):
        pick_surface(V, F, Q, perspective="ortho")
