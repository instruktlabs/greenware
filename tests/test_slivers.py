from math import pi

import numpy as np
import pytest

from greenware.measure.slivers import condition_slivers

# A slightly folded vertex at the middle of a long edge. Two rows of
# healthy triangles set its orientation and stay pinned while it moves.
V = np.array(
    [
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.002, 0.03],
        [0.0, -1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [7.0, 7.0, 6.0],
    ]
)
F = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 4], [4, 2, 5], [5, 2, 1]])
M = np.arange(len(V)) == 2


def fit(v=V, f=F, m=M, **kwargs):
    options = {"ratio": 0.14, "height": 0.08, "distance": 0.21}
    return condition_slivers(v, f, m, **(options | kwargs))


def test_pinned_ring():
    v = V.copy()
    out = fit(v)
    np.testing.assert_array_equal(v, V)
    assert out.positions is not v
    np.testing.assert_array_equal(out.positions[~M], v[~M])
    np.testing.assert_array_equal(np.flatnonzero(out.selected), [0])
    assert out.before[0] < 0.01
    assert out.after[0] == pytest.approx(0.08)
    assert out.positions[2, 1] > 0.078
    assert np.all(out.after[1:] > 0.75 * out.before[1:])


def test_budget_reports_shortfall():
    q = fit(distance=0.012)
    assert np.linalg.norm(q.positions - V) == pytest.approx(0.012)
    assert q.before[0] < q.after[0] < q.requested[0]
    np.testing.assert_array_equal(fit(m=np.zeros(len(V), bool)).positions, V)


def test_edge_relative_bound():
    q = fit(ratio=0.01)
    assert q.requested[0] == pytest.approx(0.02)
    assert q.after[0] == pytest.approx(0.02)


def test_consistent_winding_is_relative():
    f = F[::-1, ::-1]
    np.testing.assert_allclose(fit(f=f).positions, fit().positions, atol=1e-13)


def test_healthy_mesh_is_exact():
    v = V.copy()
    v[2] = [0.15, 0.42, 0.01]
    q = fit(v)
    assert not q.selected.any()
    np.testing.assert_array_equal(q.positions, v)


@pytest.mark.parametrize("near", [-0.003, 0.0, 0.0004])
def test_flat_and_backfolded(near):
    v = V.copy()
    v[2] = [0, near, 0]
    q = fit(v)
    assert q.before[0] == pytest.approx(near)
    assert q.after[0] == pytest.approx(0.08)
    np.testing.assert_allclose(q.positions[2], [0, 0.08, 0])


def test_missing_orientation():
    v = V.copy()
    v[2] = [0, 0, 0]
    with pytest.raises(ValueError, match="oriented ring"):
        fit(v=v, f=F[:1])


@pytest.mark.parametrize("scale", [0.0001, 1, 10])
def test_transform_covariance(scale):
    a = pi * 0.17
    rotation = np.array(
        [[np.cos(a), 0, np.sin(a)], [0, 1.0, 0], [-np.sin(a), 0, np.cos(a)]]
    )
    shift = [-11.0, 3.0, 15.0]
    q = fit(V @ rotation * scale + shift, height=0.08 * scale, distance=0.21 * scale)
    np.testing.assert_allclose(
        q.positions, fit().positions @ rotation * scale + shift, atol=1e-9
    )
    np.testing.assert_allclose(q.after, fit().after * scale, atol=1e-9)


@pytest.mark.parametrize(
    "args",
    [
        {"v": V[:, 0]},
        {"v": V * np.nan},
        {"v": np.zeros_like(V)},
        {"f": F + 100},
        {"f": F * 0},
        {"f": F.astype(float)},
        {"f": F.ravel()},
        {"m": M.astype(int)},
        {"m": M[:-1]},
        {"iterations": 0},
        {"iterations": False},
        {"iterations": 1.4},
        {"height": 0},
        {"height": -1},
        {"height": True},
        {"distance": np.inf},
        {"ratio": 0.9},
        {"ratio": 0.0},
    ],
)
def test_rejects_invalid_inputs(args):
    with pytest.raises(ValueError):
        fit(**args)


@pytest.mark.parametrize(
    "query", ["fit_fold_limits", "condition_slivers", "stabilize_offsets"]
)
def test_correctives_discovery(query):
    from greenware.ops.discover import discover

    first = discover(query=query).model_dump()["matches"][0]
    assert first["id"] == "technique:deformation-correctives"
