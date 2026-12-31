"""Moving a few places of a mesh and letting the surface around them follow."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("igl")
from greenware.measure.patch import PatchSamples
from greenware.measure.picking import pick_surface
from greenware.measure.sculpt import edit_surface, nearest_samples
from greenware.view.camera import axes, project


def grid(n=15):
    y, x = np.mgrid[:n, :n]
    i = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    return (np.column_stack((x.ravel(), y.ravel(), np.ones(n * n))),
            np.vstack([np.column_stack((i, i + 1, i + n)), np.column_stack((i + 1, i + n + 1, i + n))]))


P, F = grid()
H = pick_surface(P, F, [[7.11, 7.29]])
D = np.array([[.2, -.1, .5]])


def test_the_edit_is_the_least_squares_answer_worked_out_apart():
    """The move, its slope and its curvature, weighed by area in units of the radius, against the handles' misses."""
    points, faces = grid(6)
    points[:, 2] += np.random.default_rng(2).normal(size=36) * .2
    held = points[:, 0] == 0
    hits = pick_surface(points, faces, [[2.2, 3.1], [3.7, 1.6]])
    offsets, trust, radius, strength = np.array([[.1, 0, .3], [0, .2, -.2]]), np.array([1, 2.5]), 1.7, 30.
    x = points / radius
    mass, slope = np.zeros(36), np.zeros((36, 36))
    for face in faces:
        for a, b, c in (face, np.roll(face, 1), np.roll(face, 2)):
            u, v = x[a] - x[c], x[b] - x[c]
            twice = np.linalg.norm(np.cross(u, v))
            mass[c] += twice / 6
            half = u @ v / twice / 2  # half the cotangent of the angle at c, for the edge opposite
            slope[[a, b], [b, a]] -= half
            slope[[a, b], [a, b]] += half
    rows = np.zeros((2, 36))
    for k in range(2):
        rows[k, hits.vertices[k]] = hits.weights[k]
    calm = (np.diag(mass) + slope) / np.sqrt(mass)[:, None]
    pull = np.sqrt(strength * trust)[:, None]
    wanted = np.zeros((36, 3))
    wanted[~held] = np.linalg.lstsq(np.vstack((calm, pull * rows))[:, ~held],
                                    np.vstack((np.zeros((36, 3)), pull * offsets)), rcond=None)[0]
    got = edit_surface(points, faces, hits, offsets, radius=radius, strength=strength, pinned=held, confidence=trust)
    np.testing.assert_allclose(got.displacement, wanted, atol=1e-10)
    np.testing.assert_allclose(got.residuals, rows @ wanted - offsets, atol=1e-10)


def test_another_sheet_close_by_and_a_loose_vertex_stay_exactly_where_they_are():
    points = np.vstack([P, P + [0, 0, .00001], [2, 3, 1]])
    faces = np.concatenate([F, F + len(P)])
    kept = points.copy()
    hits = pick_surface(points, faces, [[7.1, 7.4]])
    points.setflags(write=False)
    edit = edit_surface(points, faces, hits, D, radius=2, strength=1000)
    np.testing.assert_array_equal(points, kept)
    np.testing.assert_array_equal(edit.positions[len(P):], kept[len(P):])
    np.testing.assert_allclose(hits.interpolate(edit.displacement), D + edit.residuals, atol=1e-10)
    assert np.linalg.norm(edit.residuals) < .012
    assert edit.displacement[1, 2] < edit.displacement[7 + 7 * 15, 2] * .08  # it fades toward the edge


def test_two_copies_of_a_seam_part_when_only_one_side_is_pulled():
    """What the guide warns of: the copies are two vertices, so weld them first."""
    left, right = grid(5), grid(5)
    points = np.vstack((left[0], right[0] + [4, 0, 0]))
    edit = edit_surface(points, np.vstack((left[1], right[1] + 25)), pick_surface(*left, [[3.6, 2.2]]), D, radius=2)
    seam = np.arange(4, 25, 5)
    np.testing.assert_array_equal(points[seam], points[seam - 4 + 25])
    assert np.linalg.norm(edit.displacement[seam], axis=1).min() > .01
    assert not edit.displacement[25:].any()


def test_the_nearest_place_is_found_within_the_distance_and_refused_past_it():
    points = [[5.15, 4.66, 1.1], [4.1, 3.1, .9], [14.03, -.12, 1]]
    found = nearest_samples(P, F, points, max_distance=.13)
    np.testing.assert_allclose(found.interpolate(P), [[5.15, 4.66, 1], [4.1, 3.1, 1], [14, 0, 1]])
    with pytest.raises(ValueError, match=r"point 2 is at a distance of 0\.1236\d+ from the surface, more than"):
        nearest_samples(P, F, points, max_distance=.12)


def test_a_pull_along_one_direction_leaves_the_others_alone():
    edit = edit_surface(P, F, H, [[.41]], radius=3, directions=[[[.6, 0, .8]]])
    x, y, z = edit.displacement.T
    np.testing.assert_allclose(x * .8, z * .6, atol=2e-12)
    assert not y.any() and -.03 < edit.residuals[0, 0] < 0


def test_two_views_put_a_handle_where_both_pictures_show_it():
    """The two rows of the guide, for each of two cameras."""
    points = P * [.02, .02, 0]
    handle = pick_surface(points + [0, 0, 1], F, [[.1422, .1458]], perspective=False)
    start = handle.interpolate(points)[0]
    goal = start + [.004, -.003, .009]
    rows, offsets = [], []
    for eye in ([.1, -.4, .5], [.6, .2, .4]):
        view = {"eye": eye, "target": [.14, .14, 0], "up": [0, 0, 1], "fov_deg": 40., "size": [640, 480]}
        right, up, back = axes(view["eye"], view["target"], view["up"])
        focal = 240 / np.tan(np.radians(20))
        x, y, depth = project(view, start)
        want = np.array(project(view, goal)[:2]) - [320, 240]
        pair = np.array([right, -up]) - want[:, None] / focal * -back
        size = np.linalg.norm(pair, axis=1)
        rows.append(pair / size[:, None])
        offsets.append((want - [x - 320, y - 240]) * depth / focal / size)
    twice = PatchSamples(np.repeat(handle.vertices, 2, axis=0), np.repeat(handle.weights, 2, axis=0), np.ones(2, bool))
    edit = edit_surface(points, F, twice, offsets, radius=.04, strength=1e6, directions=rows)
    np.testing.assert_allclose(handle.interpolate(edit.positions)[0], goal, atol=2e-6)


def test_three_directions_are_the_same_as_none():
    plain = edit_surface(P, F, H, D, radius=2.2)
    turned = edit_surface(P, F, H, D, radius=2.2, directions=np.eye(3)[None])
    np.testing.assert_allclose(plain.positions, turned.positions, atol=2e-12)


def test_pins_hold_scale_does_not_matter_and_confidence_settles_a_quarrel():
    pins = (P[:, 0] == 0) | (P[:, 1] == 0)
    small = edit_surface(P, F, H, D, radius=3, pinned=pins)
    large = edit_surface(1000 * P, F, H, D * 1000, radius=3000, pinned=pins)
    np.testing.assert_allclose(large.positions, small.positions * 1000)
    np.testing.assert_array_equal(small.positions[pins], P[pins])
    pair = pick_surface(P, F, [[7.11, 7.29]] * 2)
    against = np.concatenate([D, -D])
    assert np.abs(edit_surface(P, F, pair, against, radius=2).displacement).max() < 1e-12
    swayed = edit_surface(P, F, pair, against, radius=2, confidence=[9., 1])
    assert .375 < H.interpolate(swayed.displacement)[0, 2] < .4  # (9 - 1) / 10 of .5, less what the surface keeps


def test_a_larger_radius_reaches_further():
    near, far = (edit_surface(P, F, H, D, radius=r).displacement[3 + 15 * 7, 2] for r in (.8, 2))
    assert near * 5 < far


@pytest.mark.parametrize("option, words", [
    ({"pinned": np.ones(len(P), bool)}, "sample 0 lies wholly on pinned vertices"),
    ({"pinned": [True]}, r"pinned needs True or False values of shape \(225,\)"),
    ({"pinned": np.zeros(len(P))}, "pinned"),
    ({"confidence": [0]}, "confidence must be above 0"), ({"confidence": [np.inf]}, "confidence must be finite"),
    ({"confidence": [1, 1]}, r"confidence needs an array of shape \(1,\)"),
    ({"radius": True}, "radius must be"), ({"radius": 0}, "radius must be a finite number, above 0"),
    ({"strength": -.1}, "strength must be"),
    ({"directions": np.zeros((1, 3, 3))}, "1 to 3 rows per sample, none of them all zeros"),
    ({"directions": np.eye(3)}, r"directions needs an array of shape \(1, n, 3\)"),
    ({"directions": np.ones((1, 4, 3))}, "1 to 3 rows per sample"),
    ({"directions": np.ones((1, 2, 3))}, r"offsets needs an array of shape \(1, 2\)"),
])
def test_an_option_that_cannot_be_used_is_named(option, words):
    with pytest.raises(ValueError, match=words):
        edit_surface(P, F, H, D, **{"radius": 2, **option})


@pytest.mark.parametrize("sample, words", [
    (replace(H, covered=np.zeros(1, bool)), "sample 0 hit nothing"),
    (replace(H, weights=np.ones((1, 3))), "must be 0 or more and sum to 1"),
    (replace(H, weights=np.array([[1.1, -.1, 0]])), "must be 0 or more and sum to 1"),
    (PatchSamples(np.array([[0, 1, 2]]), H.weights, H.covered), r"on the triangle \[0, 1, 2\], which is not in this"),
])
def test_a_sample_of_another_mesh_or_of_nothing_is_refused(sample, words):
    with pytest.raises(ValueError, match=words):
        edit_surface(P, F, sample, D, radius=2)
    with pytest.raises(TypeError, match="samples must come from pick_surface"):
        edit_surface(P, F, [[7, 7, 1]], D, radius=2)


def test_a_degenerate_triangle_is_named():
    faces = np.vstack([F, [1, 2, 3]])
    for call in (lambda: edit_surface(P, faces, H, D, radius=3),
                 lambda: nearest_samples(P, faces, P[:1], max_distance=.2)):
        with pytest.raises(ValueError, match=f"triangle {len(F)} is degenerate"):
            call()
