"""Values blurred along a surface: checked against what heat does on a plane."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from greenware.measure.diffusion import diffuse_field

# Two slanted triangles whose angles opposite the shared edge pass 180 degrees together, and a vertex in neither.
V = np.array([[0., 0, 0], [2, 0, 0], [.5, .07, 0], [1.6, -.25, 0], [5, 5, 0]])
F = np.array([[0, 1, 2], [1, 0, 3]])
S = np.array([0., 1, .42, .07, 4])


def grid(n):
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    j = i + x.shape[1]
    return (np.column_stack([x.ravel(), y.ravel(), 0 * x.ravel()]).astype(float),
            np.vstack([np.column_stack((i, i + 1, j + 1)), np.column_stack((i, j + 1, j))]))


def test_an_even_slope_stays_as_it_is_and_a_curve_rises_by_its_spread():
    """On a plane heat leaves a linear field alone and lifts x squared by sigma squared, away from the edges."""
    points, faces = grid(20)
    points[:, 2] = .5 * points[:, 0]  # a slanted plane: 1 across is this many metres along it
    along = np.hypot(1, .5)
    middle = (np.abs(points[:, :2]) <= 3).all(axis=1)
    fields = np.column_stack((3 - 2 * points[:, 0] + points[:, 1], points[:, 1] ** 2, (points[:, 0] * along) ** 2))
    got = diffuse_field(points, faces, fields, sigma=1.5, steps=5)
    np.testing.assert_allclose(got[middle], (fields + [0, 1.5 ** 2, 1.5 ** 2])[middle], atol=1e-4)


def test_a_point_spreads_to_the_standard_deviation_asked_for():
    points, faces = grid(14)
    source = np.zeros(len(points))
    source[len(points) // 2] = 1
    got = diffuse_field(points, faces, source, sigma=2, steps=6)
    assert got.sum() == pytest.approx(1, abs=.001)
    assert (got @ points[:, :2] ** 2).tolist() == pytest.approx([4, 4], abs=.01)


def test_the_total_is_kept_and_no_value_passes_the_extremes():
    area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    mass = np.bincount(F.ravel(), np.repeat(area / 6, 3), minlength=len(V))
    fields = np.column_stack((S, 1 - S, S * 0 + 2))
    got = diffuse_field(V, F, fields, sigma=.1)
    one = diffuse_field(V, F, S, sigma=.1)
    assert one.shape == S.shape and one[:4].min() > 0 and one[:4].max() < 1
    np.testing.assert_allclose(got, np.column_stack((one, 1 - one, S * 0 + 2)))
    np.testing.assert_allclose(mass @ got, mass @ fields)
    assert one[4] == S[4]  # in no triangle


def test_layers_and_the_two_sides_of_a_seam_do_not_mix():
    got = diffuse_field(np.vstack([V, V]), np.vstack([F, F + 5]), np.r_[S, 0 * S], sigma=.7)
    np.testing.assert_allclose(got[:5], diffuse_field(V, F, S, sigma=.7))
    np.testing.assert_array_equal(got[5:], 0)


def test_an_edge_with_three_triangles_spreads_into_all_of_them():
    points = np.array([[0., 0, 0], [0, 1, 0], [1, .5, 0], [-1, .5, 0], [0, .5, 1]])
    got = diffuse_field(points, [[0, 1, 2], [0, 1, 3], [0, 1, 4]], [1., 1, 0, 0, 0], sigma=.4)
    assert got[2] > .01 and got[2:] == pytest.approx(got[2])


def test_units_winding_and_row_order_do_not_matter():
    want = diffuse_field(V, F, S, sigma=.4)
    np.testing.assert_allclose(diffuse_field(1000 * V, F[::-1, ::-1].astype("u8"), S, sigma=400), want)
    assert np.abs(S - want).max() > .2


@pytest.mark.parametrize("faces, sigma", [(F, 0), (F[:0], 1)])
def test_nothing_to_blur_gives_a_copy(faces, sigma):
    got = diffuse_field(V, faces, S, sigma=sigma)
    np.testing.assert_array_equal(got, S)
    assert not np.shares_memory(got, S)


@pytest.mark.parametrize("change, words", [
    ({"sigma": -1}, "sigma must be a finite number, 0 or more"), ({"sigma": True}, "sigma"),
    ({"sigma": np.nan}, "sigma"),
    ({"steps": 0}, "steps must be a whole number, 1 or more"), ({"steps": 2.3}, "steps"),
    ({"vertices": V[:, :2]}, r"vertices needs an array of shape \(n, 3\)"),
    ({"faces": F + 3}, "faces row 0 uses vertex 5"), ({"faces": F.astype(float)}, "faces needs rows of three"),
    ({"values": S[:-1]}, r"one row for each of the 5 vertices, got shape \(4,\)"),
    ({"values": np.full_like(S, np.nan)}, "values must be finite"),
    ({"faces": [[0, 1, 2], [0, 1, 1]]}, "triangle 1 has no area"),
])
def test_a_refusal_names_the_value(change, words):
    with pytest.raises(ValueError, match=words):
        diffuse_field(**{"vertices": V, "faces": F, "values": S, "sigma": 1, **change})
