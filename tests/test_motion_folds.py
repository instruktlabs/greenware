"""Keys fitted to a few poses of a flap, and checked on poses in between."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from greenware.motion.folds import fit_fold_limits


def flap(scale=1.):
    """Two triangles hinged on the edge 0 to 1. Vertex 3 swings from below to above over five poses."""
    points = np.array([[0., 0, 0], [1, 0, 0], [.5, 1, 0], [.5, -.65, 0]])
    x = np.linspace(-1, 1, 5)
    poses = np.tile(points, (5, 1, 1))
    poses[:, 3, 2] = x
    return poses * scale, np.array([[0, 1, 2], [1, 0, 3]]), x[:, None], np.array([False, False, False, True])


def solve(data=None, **options):
    return fit_fold_limits(*(data or flap()), **({"angle_deg": 31., "distance": .339} | options))


def bend(poses):
    """The flap's angle from its geometry: vertex 3 turns about the x axis."""
    return np.degrees(np.arctan2(np.abs(poses[:, 3, 2]), -poses[:, 3, 1]))


def test_a_key_fitted_to_three_poses_opens_the_two_in_between_as_well():
    poses, faces, weights, free = flap()
    kept = [a.copy() for a in (poses, faces, weights, free)]
    got = solve((poses[::2], faces, weights[::2], free))
    edited = poses + np.einsum("ik,knd->ind", weights, got.offsets)
    assert got.pairs.tolist() == [[0, 1]] and 0 < got.iterations <= 160
    np.testing.assert_allclose(got.before[:, 0], bend(poses)[::2])
    np.testing.assert_allclose(got.after[:, 0], bend(edited)[::2], atol=1e-6)
    assert got.after.max() < got.before.max() - 7 and (bend(edited)[1::2] < bend(poses)[1::2]).all()
    assert .25 <= got.minimum_area_ratio <= 1 and .15 < got.max_edit <= .339
    assert not got.offsets[:, ~free].any() and np.array_equal(edited[2], poses[2])  # the pose with no key is as it was
    for before, after in zip(kept, (poses, faces, weights, free), strict=True):
        np.testing.assert_array_equal(before, after)


def test_the_slope_the_solver_is_given_is_the_slope_of_the_cost(monkeypatch):
    """Taken from inside a fit with two keys, several folds and free single axes."""
    import scipy.optimize

    rng = np.random.default_rng(4)
    y, x = np.mgrid[:4, :4]
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(16)))
    row = np.arange(16).reshape(4, 4)[:-1, :-1].ravel()
    faces = np.vstack((np.column_stack((row, row + 1, row + 5)), np.column_stack((row, row + 5, row + 4))))
    poses = points + rng.normal(size=(3, 16, 3)) * .3
    seen = []

    def check(fun, x0, **options):
        at = rng.normal(size=len(x0)) * .4
        step = rng.normal(size=len(x0))
        value, slope = fun(at)
        numeric = (fun(at + 1e-6 * step)[0] - fun(at - 1e-6 * step)[0]) / 2e-6
        seen.append((slope @ step, numeric, value))
        return real_minimize(fun, x0, **options)

    real_minimize = scipy.optimize.minimize
    monkeypatch.setattr(scipy.optimize, "minimize", check)
    fit_fold_limits(poses, faces, rng.normal(size=(3, 2)), rng.random((2, 16, 3)) < .6, angle_deg=15, distance=.4)
    (slope, numeric, value), = seen
    assert value > 0 and slope == pytest.approx(numeric, rel=1e-5)


@pytest.mark.parametrize("scale", [.001, 1., 1250.])
def test_the_unit_and_the_place_do_not_matter(scale):
    want = solve()
    poses, faces, weights, free = flap(scale)
    got = solve((poses + [8., 3, 12], faces, weights, free), distance=.339 * scale)
    np.testing.assert_allclose(want.offsets, got.offsets / scale, atol=1e-7)
    np.testing.assert_allclose(want.after, got.after, atol=1e-5)


def test_single_axes_can_be_held_and_keys_added_together_stay_within_the_distance():
    poses, faces, weights, _ = flap()
    free = np.zeros((2, 4, 3), bool)
    free[:, 3, 2] = True
    both = np.hstack([weights, weights * 2])
    got = solve((poses, faces, both, free))
    assert not got.offsets[~free].any()
    peak = np.linalg.norm(np.einsum("pk,knd->pnd", both, got.offsets), axis=2).max()
    assert .15 < peak <= .339 + 1e-12 and peak == pytest.approx(got.max_edit)
    assert got.after.max() < got.before.max()


@pytest.mark.parametrize("why", ["all held", "flat", "no shared edge", "no weight"])
def test_with_nothing_to_do_the_offsets_are_zero(why):
    poses, faces, weights, free = flap()
    if why == "all held":
        free[:] = False
    if why == "flat":
        poses[:, :, 2] = 0
    if why == "no shared edge":
        faces = faces[:1]
    if why == "no weight":
        weights[:] = 0
    got = solve((poses, faces, weights, free))
    assert (got.iterations, got.max_edit, got.minimum_area_ratio) == (0, 0, 1) and not got.offsets.any()
    np.testing.assert_array_equal(got.before, got.after)


@pytest.mark.parametrize("change, words", [
    ({"distance": -1.}, "distance must be a finite number, above 0"), ({"distance": True}, "distance"),
    ({"angle_deg": 0.}, "angle_deg must be a finite number, above 0 and below 180"), ({"angle_deg": 180.}, "angle_deg"),
    ({"regularization": 0.}, "regularization must be"),
    ({"iterations": 0}, "iterations must be a whole number, from 1 to 2000"), ({"iterations": 1.5}, "iterations"),
])
def test_a_control_out_of_range_is_named(change, words):
    with pytest.raises(ValueError, match=words):
        solve(**change)


@pytest.mark.parametrize("place, bad, words", [
    (0, np.zeros((5, 4, 3)), "triangle 0 has no area in pose 0"),
    (0, np.zeros((0, 4, 3)), r"poses needs an array of shape \(n, n, 3\)"),
    (0, np.full((5, 4, 3), np.inf), "poses must be finite"),
    (1, [[0, 1, 5]], "triangles row 0 uses vertex 5"), (1, [[0, 1, 1]], "uses one vertex twice"),
    (1, [[0, 1, 2], [0, 1, 3]], "triangles 0 and 1 face opposite ways at the edge 0 to 1"),
    (1, [[0, 1, 2], [1, 0, 3], [0, 1, 3]], "more than two triangles meet at the edge"),
    (2, [1, 1, 1, 1, 1], r"weights needs an array of shape \(5, n\)"),
    (2, np.ones((3, 1)), r"weights needs an array of shape \(5, n\)"),
    (3, np.zeros((4, 3), bool), r"movable needs True or False values of shape \(4,\)"),
    (3, [0, 0, 0, 1], "movable needs True or False"),
    (3, np.ones((2, 4, 3), bool), r"movable needs True or False values of shape \(1, 4, 3\)"),
])
def test_a_refusal_names_the_value(place, bad, words):
    data = list(flap())
    data[place] = bad
    with pytest.raises(ValueError, match=words):
        solve(data)
