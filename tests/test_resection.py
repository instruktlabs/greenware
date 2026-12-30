"""Known-pose tests with unseen rows, changed units and bad correspondences."""

import numpy as np
import pytest

from greenware.measure.resection import fit_pinhole

pytest.importorskip("cv2")


def scene():
    rng = np.random.default_rng(507)
    xyz = rng.uniform(-1.4, 1.4, (192, 3))
    a = 0.883
    c, s = np.cos(a), np.sin(a)
    r = np.array([[c, 0, s], [0, -1, 0], [s, 0, -c]])
    center = np.array([-0.14, 0.28, 0.32])
    t = np.array([0.4, -0.25, 7.23]) - r @ center
    p = xyz @ r.T + t
    image = p[:, :2] / p[:, 2:] * [1222, 1137] + [490, 300]
    opt = {"focal": (1222, 1137), "principal": (490, 300)}
    return xyz, image, r, t, opt


@pytest.mark.parametrize("unit", [1e-4, 1.0, 1000.0])
def test_two_focals_and_offset_crop(unit):
    x, y, R, t, lens = scene()
    x = x * unit
    offset = np.array([123, 75])
    lens["principal"] = lens["principal"] - offset
    a = fit_pinhole(x, y - offset, **lens)
    np.testing.assert_allclose(a.rotation, R, atol=1e-9)
    np.testing.assert_allclose(a.translation, t * unit, atol=1e-9)
    np.testing.assert_allclose(a.center, -R.T @ (unit * t), atol=1e-9)
    q = a.project(x)
    np.testing.assert_allclose(q[:, :2] + offset, y, atol=1e-8)
    p = np.column_stack([x, np.ones(len(x))]) @ a.matrix.T
    np.testing.assert_allclose(p[:, 2], q[:, 2], atol=1e-9)
    np.testing.assert_allclose(p[:, :2] / p[:, 2:], q[:, :2], atol=1e-9)
    for value in (a.intrinsics, a.rotation, a.translation, a.residuals, a.weights):
        assert not value.flags.writeable


def test_holdout_and_outliers():
    x, y, _, _, lens = scene()
    train = np.arange(len(x)) % 5 != 0
    damaged = y.copy()
    damaged[~train] += 100.0
    a = fit_pinhole(x, damaged, **lens, confidence=train.astype(float))
    assert not a.weights[~train].any()
    np.testing.assert_allclose(a.residuals[~train], -100, atol=1e-8)
    np.testing.assert_allclose(a.project(x)[:, :2], y, atol=1e-8)
    damaged[1::15] += (-130.0, 85.0)
    b = fit_pinhole(x, damaged, **lens, confidence=train.astype(float), soft_px=1.0)
    assert np.max(np.linalg.norm(b.project(x)[:, :2] - y, axis=-1)) < 0.3
    assert b.weights[1::15].max() < 0.01
    coarse = fit_pinhole(
        x, damaged, **lens, confidence=train.astype(float), soft_px=1e5
    )
    assert (
        np.linalg.norm(b.project(x) - a.project(x))
        < np.linalg.norm(coarse.project(x) - a.project(x)) * 0.06
    )


def test_square_pixels_and_invalid_camera_space():
    x, y, _, _, lens = scene()
    y[:, 1] = (y[:, 1] - 300) * 1222 / 1137 + 300
    a = fit_pinhole(x, y, **{**lens, "focal": 1222})
    np.testing.assert_allclose(a.project(x)[:, :2], y, atol=1e-8)
    with pytest.raises(ValueError):
        a.project([a.center - a.rotation[2]])
    for bad in ([], [1, 2, 3], [[0, 1]], [[1, 2, np.nan]]):
        with pytest.raises(ValueError):
            a.project(bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"focal": (3, 0)},
        {"focal": (10,)},
        {"focal": True},
        {"focal": [10, 11, 12]},
        {"principal": [0]},
        {"principal": [0, np.nan]},
        {"soft_px": 0},
        {"soft_px": True},
        {"iterations": 1.5},
        {"iterations": False},
        {"confidence": [1, 1]},
        {"confidence": -np.ones(192)},
        {"confidence": np.zeros(192)},
        {"confidence": np.full(192, np.inf)},
        {"confidence": np.ones((192, 1))},
    ],
)
def test_bad_input(bad):
    x, y, _, _, lens = scene()
    with pytest.raises(ValueError):
        fit_pinhole(x, y, **{**lens, **bad})


def test_degeneracy():
    x, y, _, _, lens = scene()
    for p, q in [
        (x[:5], y[:5]),
        (x[:5], y),
        (x[:, :2], y),
        (x, y[:, 1]),
        (x * [1, 1, 0], y),
        (x, y * [1, 0]),
        (x * 0, y),
        (x[[2] * 190 + [3, 4]], y),
    ]:
        with pytest.raises(ValueError):
            fit_pinhole(p, q, **lens)
