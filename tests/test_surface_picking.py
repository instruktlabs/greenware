import numpy as np
import pytest

from greenware.measure.picking import pick_surface

V = np.array([[0, 0, 1], [1, 0, 2], [0, 1, 4]], float)
F = np.array([[0, 1, 2]])
Q = np.array([[0.25, 0.25], [0.5, 0.5], [0.0, 0.0], [1.0, 1.0]])


def test_perspective_hit_depth_and_attributes():
    h = pick_surface(V, F, Q)
    np.testing.assert_array_equal(h.triangle, [0, 0, 0, -1])
    np.testing.assert_array_equal(h.covered, h.triangle >= 0)
    np.testing.assert_allclose(h.weights[0], [8 / 11, 2 / 11, 1 / 11])
    np.testing.assert_allclose(h.depth, [16 / 11, 8 / 3, 1, np.inf])
    np.testing.assert_allclose(h.interpolate(V[:, 2]), [16 / 11, 8 / 3, 1, np.nan])
    np.testing.assert_allclose(h.interpolate(V[:, :2], outside=0)[-1], [0, 0])
    uv = h.interpolate(V[:, :2])
    np.testing.assert_allclose(uv[0], [2 / 11, 1 / 11])


def test_orthographic_and_perspective_occlusion_choose_different_surfaces():
    second = V.copy()
    second[:, 2] = 1.63
    p = np.vstack([V, second])
    q = np.r_[F, F[:, ::-1] + 3]
    h = pick_surface(p, q, Q)
    a = pick_surface(p, q, Q, perspective=False)
    np.testing.assert_array_equal(h.triangle, [0, 1, 0, -1])
    np.testing.assert_array_equal(a.triangle, [1, 1, 0, -1])
    np.testing.assert_array_equal(a.vertices[0], [5, 4, 3])
    np.testing.assert_allclose(a.depth, [1.63, 1.63, 1, np.inf])
    np.testing.assert_allclose(a.interpolate(p[:, :2])[:3], Q[:3])


def test_edges_ties_flat_and_duplicate_queries():
    p = np.vstack([V, [2.0, 0.0, 2.0]])
    q = np.r_[F[:, ::-1], F, [[0, 1, 3]]]
    h = pick_surface(p, q, np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 0.0]]))
    np.testing.assert_array_equal(h.triangle, [0, 0, 0, -1])
    np.testing.assert_array_equal(h.vertices[:3], np.repeat(q[:1], 3, axis=0))
    assert not pick_surface(p, q[-1:], Q).covered.any()


def test_camera_space_round_trip():
    rng = np.random.default_rng(29)
    p = rng.normal(size=(240, 3))
    p[:, 2] = rng.uniform(0.2, 18, len(p))
    tri = np.arange(len(p)).reshape(-1, 3)
    w = rng.dirichlet(np.ones(3), len(tri))
    local = (p[tri] * w[:, :, None]).sum(1)

    def screen(x):
        return x[:, :2] / x[:, 2:] * [740, -690] + [460, 391]

    hits = pick_surface(np.column_stack([screen(p), p[:, 2]]), tri, screen(local))
    assert hits.covered.all()
    assert (hits.depth <= local[:, 2] + 1.0e-9).all()
    np.testing.assert_allclose(screen(hits.interpolate(p)), screen(local), atol=1e-10)


@pytest.mark.parametrize(
    "p,f,q",
    [
        (V * 0, F, Q),
        (-V, F, Q),
        (np.full_like(V, np.nan), F, Q),
        (V, F - 1, Q),
        (V, F + 2, Q),
        (V, F.astype(float), Q),
        (V, F, np.empty((0, 2))),
        (V, F, V),
    ],
)
def test_invalid_inputs(p, f, q):
    with pytest.raises(ValueError):
        pick_surface(p, f, q)


def test_mode_is_explicit():
    with pytest.raises(TypeError):
        pick_surface(V, F, Q, perspective="ortho")
