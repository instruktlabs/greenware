"""Normals can reverse under a local warp even on an unbroken surface."""

import numpy as np
import pytest

from greenware.measure.patch import normal_agreement

P = np.array([(0.0, 0, 0), (1.0, 0, 0), (1.0, 1, 0), (0.0, 1, 0)])
F = np.array([(0, 1, 2), (0, 2, 3)])
N = np.tile([0.0, 0, 1], (4, 1))


@pytest.mark.parametrize("scale", [1.0e-90, 1.0, 1.0e140])
def test_locates_bad_fan_and_corners_at_any_scale(scale):
    normals = N.copy()
    normals[2, 2] = -2
    result = normal_agreement(P * scale, F, normals)
    np.testing.assert_allclose(result.angle_deg, [0, 0, 180, 0])
    assert result.opposed.tolist() == [2]
    assert result.opposed_corners.tolist() == [[0, 2], [1, 1]]
    assert not result.degenerate_faces.size
    assert not result.unresolved.size


def test_split_corner_is_not_welded_to_its_other_fan():
    p = np.concatenate([P[F[0]], P[F[1]][::-1]])
    n = np.concatenate([N[:3], -N[:3]])
    q = normal_agreement(p, np.arange(6).reshape(2, 3), n)
    np.testing.assert_allclose(q.angle_deg, 0.0)
    assert not q.opposed_corners.size


def test_cancellation_zero_normal_unused_and_collinear_are_separate():
    p = np.vstack([P, [0.5, 0.0, 0.0]])
    n = np.vstack([N, N[:1]])
    n[2] = 0
    q = normal_agreement(p, [[0, 1, 2], [1, 0, 2], [0, 1, 4]], n)
    assert q.degenerate_faces.tolist() == [2]
    assert q.unresolved.tolist() == list(range(5))
    assert np.isnan(q.angle_deg).all()
    assert q.opposed_corners.tolist() == [[1, 0], [1, 1]]
    assert not q.opposed.size


def test_one_corner_opposed_does_not_imply_reversed_fan():
    # Fan spans 120 degrees. The short, tilted triangle has a much
    # smaller corner angle at the origin.
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0.1, 0.18]])
    n = N.copy()
    q = normal_agreement(p, [[0, 1, 2], [1, 0, 3]], n)
    assert q.opposed_corners.tolist() == [[1, 0], [1, 1], [1, 2]]
    assert 0 not in q.opposed and q.angle_deg[0] < 10
    assert 3 in q.opposed


def test_input_checks():
    with pytest.raises(ValueError, match="one normal"):
        normal_agreement(P, F, N[:-1])
    with pytest.raises(ValueError, match="finite"):
        normal_agreement(P, F, N * np.nan)
    with pytest.raises(ValueError, match="repeated"):
        normal_agreement(P, [[0, 0, 2]], N)
