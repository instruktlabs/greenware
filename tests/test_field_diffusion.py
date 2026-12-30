import numpy as np
import pytest

from greenware.measure.diffusion import diffuse_field

pytest.importorskip("scipy")

# Deliberately oblique triangles that share a non-Delaunay edge.
V = np.array([[0.0, 0, 0], [2.0, 0, 0], [0.5, 0.07, 0], [1.6, -0.25, 0], [5.0, 5, 0]])
F = np.array([[0, 1, 2], [1, 0, 3]])
S = np.array([0.0, 1, 0.42, 0.07, 4.0])


def test_conservation_bounds_components_and_isolated():
    area = np.linalg.norm(
        np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1
    )
    mass = np.bincount(F.ravel(), np.repeat(area / 6, 3), minlength=len(V))
    raw = np.stack((S, 1 - S, S * 0 + 2), axis=1)
    a = diffuse_field(V, F, raw, sigma=0.1)
    b = diffuse_field(V, F, S, sigma=0.1)
    assert a.dtype == np.float64 and b.shape == S.shape
    np.testing.assert_allclose(a[:, 0], b)
    np.testing.assert_allclose(a[:, 1], 1 - b)
    np.testing.assert_allclose(a[:, 2], 2)
    np.testing.assert_allclose(mass @ a, mass @ raw)
    assert b[:4].min() > 0 and b[:4].max() < 1
    assert b[-1] == S[-1] and a[0, 0] != 0
    np.testing.assert_array_equal(raw[:, 0], S)


def test_coincident_surfaces_remain_disconnected():
    p = np.vstack([V, V])
    q = np.vstack([F, F + len(V)])
    a = diffuse_field(p, q, np.r_[S, np.zeros_like(S)], sigma=0.7)
    np.testing.assert_allclose(a[: len(V)], diffuse_field(V, F, S, sigma=0.7))
    np.testing.assert_array_equal(a[len(V) :], 0.0)


def test_consistent_units_and_winding():
    x = diffuse_field(V, F, S, sigma=0.4)
    y = diffuse_field(1000 * V, F[::-1, ::-1].astype("u8"), S, sigma=400)
    np.testing.assert_allclose(x, y)
    assert np.abs(S - x).max() > 0.2
    for q, s in [(F, 0), (F[:0], 1)]:
        clean = diffuse_field(V, q, S, sigma=s)
        np.testing.assert_array_equal(clean, S)
        assert not np.shares_memory(clean, S)


def test_scale_on_regular_square():
    # Per-axis second moment on a unit grid, far from the boundary.
    y, x = np.mgrid[-14:15, -14:15]
    p = np.column_stack([x.ravel(), y.ravel(), (x * 0).ravel()])
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    j = i + x.shape[1]
    f = np.vstack([np.stack([i, i + 1, j + 1], 1), np.stack([i, j + 1, j], 1)])
    src = np.zeros(len(p))
    src[len(p) // 2] = 1
    a = diffuse_field(p, f, src, sigma=2, steps=6)
    assert a.sum() == pytest.approx(1, abs=0.001)
    assert (a @ p[:, :2] ** 2).tolist() == pytest.approx([4.0, 4.0], abs=0.01)


@pytest.mark.parametrize(
    "settings",
    [
        {"sigma": -1},
        {"sigma": True},
        {"sigma": np.inf},
        {"sigma": np.nan},
        {"sigma": 1, "steps": 0},
        {"sigma": 1, "steps": False},
        {"sigma": 1, "steps": 2.3},
    ],
)
def test_bad_settings(settings):
    with pytest.raises(ValueError):
        diffuse_field(V, F, S, **settings)


@pytest.mark.parametrize(
    "p,f,s",
    [
        (V[:, :2], F, S),
        (V, F, S[:-1]),
        (np.full_like(V, np.inf), F, S),
        (V, F + 3, S),
        (V, F - 1, S),
        (V, F.astype(float), S),
        (V, F[:, :2], S),
        (V, F, np.full_like(S, np.nan)),
        (V, F, np.ones((len(S), 0))),
        (V, np.array([[0, 1, 1]]), S),
    ],
)
def test_bad_samples(p, f, s):
    with pytest.raises(ValueError):
        diffuse_field(p, f, s, sigma=1)
