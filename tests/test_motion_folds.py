"""Offline multi-pose authoring with a constrained hinge and held-out motion."""

import numpy as np
import pytest

from greenware.motion.folds import fit_fold_limits

pytest.importorskip("scipy")


def fixture(scale=1.0):
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, -0.65, 0.0]]
    )
    x = np.linspace(-1.0, 1.0, 5)
    poses = np.tile(points, (5, 1, 1))
    poses[:, 3, 2] = x
    return (
        poses * scale,
        np.array([[0, 1, 2], [1, 0, 3]]),
        x[:, None],
        np.array([False, False, False, True]),
    )


def solve(data=None, **kw):
    args = {"angle_deg": 31.0, "distance": 0.339}
    args.update(kw)
    return fit_fold_limits(*(data if data is not None else fixture()), **args)


def test_signed_driver_recovers_held_out_deflections_with_pins():
    points, f, w, allow = fixture()
    originals = [x.copy() for x in (points, f, w, allow)]
    r = solve((points[::2], f, w[::2], allow))
    np.testing.assert_array_equal(r.pairs, [[0, 1]])
    np.testing.assert_allclose(
        r.before[:, 0],
        [np.degrees(np.arctan(1 / 0.65)), 0.0, np.degrees(np.arctan(1 / 0.65))],
    )
    assert 0 < r.iterations <= 160
    assert r.after.max() < r.before.max() - 7.0
    assert 0.25 <= r.minimum_area_ratio <= 1.0
    assert 0.15 < r.max_edit <= 0.339
    assert not np.any(r.offsets[:, ~allow])
    edited = points + np.einsum("ik,knd->ind", w, r.offsets)
    assert np.array_equal(edited[2], points[2])
    for i in [1, 3]:
        assert abs(edited[i, 3, 2]) < 0.4
        assert np.isclose(edited[i, 3, 1], points[i, 3, 1])
    for x, y in zip(originals, (points, f, w, allow), strict=True):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("scale", [0.001, 1.0, 1250.0])
def test_metric_rescaling_and_translation(scale):
    a = solve()
    p, f, w, m = fixture(scale)
    b = solve((p + np.array([8.0, 3.0, 12.0]), f, w, m), distance=0.339 * scale)
    np.testing.assert_allclose(a.offsets, b.offsets / scale, atol=1e-7)
    np.testing.assert_allclose(a.after, b.after, atol=1e-5)


def test_per_axis_keys_and_sum_limit():
    p, f, w, _ = fixture()
    m = np.zeros((2, 4, 3), bool)
    m[:, 3, 2] = True
    w = np.hstack([w, w * 2])
    r = solve((p, f, w, m))
    assert np.count_nonzero(r.offsets[~m]) == 0
    delta = np.einsum("pk,knd->pnd", w, r.offsets)
    peak = np.linalg.norm(delta, axis=2).max()
    assert 0.15 < peak <= 0.339 + 1e-12
    assert np.isclose(peak, r.max_edit)
    assert r.after.max() < r.before.max()


@pytest.mark.parametrize("key", ["pins", "flat", "open", "zero"])
def test_no_op(key):
    p, f, w, m = fixture()
    if key == "pins":
        m[:] = False
    if key == "flat":
        p[:, :, 2] = 0
    if key == "open":
        f = f[:1]
    if key == "zero":
        w[:] = 0
    r = solve((p, f, w, m))
    assert r.iterations == 0 and r.max_edit == 0
    assert r.minimum_area_ratio == 1
    assert not np.any(r.offsets)
    np.testing.assert_array_equal(r.before, r.after)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"distance": -1.0},
        {"distance": float("inf")},
        {"distance": True},
        {"angle_deg": 0.0},
        {"angle_deg": 180.0},
        {"angle_deg": [12.0]},
        {"regularization": 0.0},
        {"iterations": 0},
        {"iterations": False},
        {"iterations": 1.5},
    ],
)
def test_invalid_controls(kwargs):
    with pytest.raises(ValueError):
        solve(**kwargs)


@pytest.mark.parametrize(
    ("index", "bad"),
    [
        (0, np.zeros((5, 4, 3))),
        (0, np.empty((0, 4, 3))),
        (0, np.full((5, 4, 3), np.inf)),
        (1, [[0, 1, 5]]),
        (1, [[0, 1, 1]]),
        (1, [[0, 1, 2], [0, 1, 3]]),
        (1, [[0, 1, 2], [1, 0, 3], [0, 1, 3]]),
        (2, [1, 1, 1, 1, 1]),
        (2, np.empty((3, 1))),
        (2, np.full((5, 2), np.nan)),
        (3, np.zeros((4, 3), bool)),
        (3, [0, 0, 0, 1]),
        (3, np.ones((2, 4, 3), bool)),
    ],
)
def test_bad_input(index, bad):
    data = list(fixture())
    data[index] = bad
    with pytest.raises(ValueError):
        solve(data)
