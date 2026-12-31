"""Normals can turn over under a warp while every triangle still faces out."""
import numpy as np
import pytest

from greenware.measure.patch import normal_agreement

P = np.array([(0., 0, 0), (1., 0, 0), (1., 1, 0), (0., 1, 0)])
F = np.array([(0, 1, 2), (0, 2, 3)])
N = np.tile([0., 0, 1], (4, 1))


def test_the_angle_is_the_tilt_given_to_the_normal():
    tilt = np.radians([0, 25, 90, 140])
    normals = np.column_stack((np.sin(tilt), np.zeros(4), np.cos(tilt))) * 3
    got = normal_agreement(P, F, normals)
    np.testing.assert_allclose(got.angle_deg, [0, 25, 90, 140], atol=1e-6)
    assert got.opposed.tolist() == [3] and got.opposed_corners.tolist() == [[1, 2]]


def test_a_vertex_on_a_fold_faces_between_its_triangles_by_their_corner_angles():
    """At the end of a right-angled fold: one triangle has a corner of 90 degrees there, the other of 45."""
    points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, -1]])
    faces = np.array([[0, 1, 2], [1, 0, 3]])  # the second stands square to the first
    second = np.cross(points[0] - points[1], points[3] - points[1])
    want = 90 * np.array([0, 0, 1]) + 45 * second / np.linalg.norm(second)
    got = normal_agreement(points, faces, np.tile(want, (4, 1)))
    assert got.angle_deg[0] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("scale", [1e-90, 1., 1e140])
def test_a_turned_normal_is_found_at_any_scale(scale):
    normals = N.copy()
    normals[2, 2] = -2
    got = normal_agreement(P * scale, F, normals)
    np.testing.assert_allclose(got.angle_deg, [0, 0, 180, 0])
    assert got.opposed.tolist() == [2] and got.opposed_corners.tolist() == [[0, 2], [1, 1]]
    assert not got.degenerate_faces.size and not got.unresolved.size


def test_copies_of_a_vertex_at_a_hard_edge_stay_apart():
    points = np.concatenate([P[F[0]], P[F[1]][::-1]])
    normals = np.concatenate([N[:3], -N[:3]])
    got = normal_agreement(points, np.arange(6).reshape(2, 3), normals)
    np.testing.assert_allclose(got.angle_deg, 0)
    assert not got.opposed_corners.size


def test_no_answer_is_said_apart_from_a_wrong_one():
    points, normals = np.vstack([P, [.5, 0, 0]]), np.vstack([N, N[:1]])
    normals[2] = 0
    got = normal_agreement(points, [[0, 1, 2], [1, 0, 2], [0, 1, 4]], normals)  # one triangle and its back, one flat
    assert got.degenerate_faces.tolist() == [2]
    assert got.unresolved.tolist() == [0, 1, 2, 3, 4] and np.isnan(got.angle_deg).all()
    assert got.opposed_corners.tolist() == [[1, 0], [1, 1]] and not got.opposed.size


def test_one_opposed_corner_is_not_a_turned_vertex():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, .1, .18]])  # a narrow triangle leans back over a wide one
    got = normal_agreement(points, [[0, 1, 2], [1, 0, 3]], N)
    assert got.opposed_corners.tolist() == [[1, 0], [1, 1], [1, 2]]
    assert 0 not in got.opposed and got.angle_deg[0] < 10 and 3 in got.opposed


def test_a_refusal_names_what_was_wrong():
    with pytest.raises(ValueError, match="one normal for each of the 4 positions, got 3"):
        normal_agreement(P, F, N[:-1])
    with pytest.raises(ValueError, match="normals must be finite"):
        normal_agreement(P, F, N * np.nan)
    with pytest.raises(ValueError, match="triangles row 0 uses one vertex twice"):
        normal_agreement(P, [[0, 0, 2]], N)
