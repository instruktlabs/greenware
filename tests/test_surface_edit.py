"""Surface handles on two closely spaced sheets and camera observations."""

from dataclasses import replace

import numpy as np
import pytest

from greenware.measure.patch import PatchSamples
from greenware.measure.picking import pick_surface
from greenware.measure.sculpt import edit_surface, nearest_samples

pytest.importorskip("igl")


def grid(n=15):
    y, x = np.mgrid[:n, :n]
    p = np.c_[x.ravel(), y.ravel(), np.ones(n * n)]
    i = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    return p, np.vstack([np.c_[i, i + 1, i + n], np.c_[i + 1, i + n + 1, i + n]])


P, F = grid()
H = pick_surface(P, F, [[7.11, 7.29]])
D = np.array([[0.2, -0.1, 0.5]])


def test_camera_drag_preserves_other_sheet_and_unused_vertices():
    delta = [0, 0, 0.00001]
    p = np.vstack([P, P + delta, [2, 3, 1]])
    f = np.concatenate([F, F + len(P)])
    original = p.copy()
    hits = pick_surface(p, f, [[7.1, 7.4]])
    assert hits.covered.all() and hits.triangle[0] < len(F)
    p.setflags(write=False)
    edit = edit_surface(p, f, hits, D, radius=2, strength=1000)
    np.testing.assert_array_equal(p, original)
    np.testing.assert_array_equal(edit.positions[len(P) :], original[len(P) :])
    np.testing.assert_allclose(
        hits.interpolate(edit.positions) - hits.interpolate(p),
        D + edit.residuals,
        atol=1e-10,
    )
    assert np.linalg.norm(edit.residuals) < 0.012
    assert edit.displacement[1, 2] < edit.displacement[7 + 7 * 15, 2] * 0.08


def test_nearest_handle_projected_point_and_bounded_binding():
    q = [[5.15, 4.66, 1.1], [4.1, 3.1, 0.9], [14.03, -0.12, 1.0]]
    h = nearest_samples(P, F, q, max_distance=0.13)
    np.testing.assert_allclose(
        h.interpolate(P), [[5.15, 4.66, 1], [4.1, 3.1, 1], [14, 0, 1]]
    )
    with pytest.raises(ValueError, match="distance"):
        nearest_samples(P, F, q, max_distance=0.12)


def test_projected_normal_holds_unobserved_tangent():
    result = edit_surface(P, F, H, [[0.41]], radius=3, directions=[[[0.6, 0, 0.8]]])
    dx, dy, dz = result.displacement.T
    np.testing.assert_allclose(dx * 0.8, dz * 0.6, atol=2e-12)
    np.testing.assert_array_equal(dy, np.zeros(len(P)))
    assert -0.03 < result.residuals[0, 0] < 0
    np.testing.assert_allclose(
        (0.6 * dx + 0.8 * dz)[H.vertices[0]] @ H.weights[0],
        0.41 + result.residuals[0, 0],
    )


def test_two_views_of_same_handle_constrain_depth():
    h = pick_surface(P, F, [[7.11, 7.29]] * 2)
    axes = np.array([[[1.0, 0, 0], [0, 1, 0]], [[0.6, 0, 0.8], [0, 1, 0]]])
    target = axes @ D[0]
    edit = edit_surface(P, F, h, target, radius=2, directions=axes, strength=1e4)
    np.testing.assert_allclose(H.interpolate(edit.displacement), D, atol=0.002)
    np.testing.assert_allclose(
        axes @ H.interpolate(edit.displacement)[0], target + edit.residuals, atol=2e-12
    )


def test_full_directions_match_separate_component_solve():
    plain = edit_surface(P, F, H, D, radius=2.2)
    coupled = edit_surface(P, F, H, D, radius=2.2, directions=np.eye(3)[None])
    np.testing.assert_allclose(plain.positions, coupled.positions, atol=2e-12)


def test_pins_scale_and_conflicting_targets():
    pins = (P[:, 0] == 0) | (P[:, 1] == 0)
    a = edit_surface(P, F, H, D, radius=3, pinned=pins)
    b = edit_surface(1000 * P, F, H, D * 1000, radius=3000, pinned=pins)
    np.testing.assert_allclose(b.positions, a.positions * 1000)
    np.testing.assert_array_equal(a.positions[pins], P[pins])
    h = pick_surface(P, F, [[7.11, 7.29]] * 2)
    cancelled = edit_surface(P, F, h, np.concatenate([D, -D]), radius=2)
    assert np.max(abs(cancelled.displacement)) < 1e-12
    nearer = edit_surface(
        P, F, h, np.concatenate([D, -D]), radius=2, confidence=[9.0, 1]
    )
    assert 0.375 < H.interpolate(nearer.displacement)[0, 2] < 0.4


def test_wider_influence_reaches_farther():
    a = edit_surface(P, F, H, D, radius=0.8)
    b = edit_surface(P, F, H, D, radius=2)
    assert a.displacement[3 + 15 * 7, 2] * 5 < b.displacement[3 + 15 * 7, 2]


@pytest.mark.parametrize(
    "option",
    [
        {"pinned": np.ones(len(P), bool)},
        {"pinned": [True]},
        {"pinned": np.zeros(len(P))},
        {"confidence": [0]},
        {"confidence": [-1]},
        {"confidence": [np.inf]},
        {"confidence": [1, 1]},
        {"radius": True},
        {"radius": 0},
        {"radius": float("nan")},
        {"strength": -0.1},
        {"directions": np.zeros((1, 3, 3))},
        {"directions": np.eye(3)},
        {"directions": np.ones((1, 4, 3))},
        {"directions": np.ones((1, 2, 3))},
        {"directions": [[[1, 0, np.nan]]]},
    ],
)
def test_invalid_options(option):
    with pytest.raises(ValueError):
        edit_surface(P, F, H, D, **{"radius": 2, **option})


@pytest.mark.parametrize(
    "sample",
    [
        replace(H, covered=np.zeros(1, bool)),
        replace(H, weights=np.ones((1, 3))),
        replace(H, weights=np.array([[1.1, -0.1, 0]])),
        PatchSamples(np.array([[0, 1, 2]]), H.weights, H.covered),
        replace(H, weights=np.array([[np.nan, 0, 0]])),
    ],
)
def test_invalid_handles(sample):
    with pytest.raises(ValueError):
        edit_surface(P, F, sample, D, radius=2)


def test_degenerate_mesh_rejected():
    f = np.vstack([F, [1, 2, 3]])
    with pytest.raises(ValueError, match="degenerate"):
        edit_surface(P, f, H, D, radius=3)
    with pytest.raises(ValueError, match="degenerate"):
        nearest_samples(P, f, P[:1], max_distance=0.2)
