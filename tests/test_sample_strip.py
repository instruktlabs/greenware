"""Subpixel profiles across a painted line, a depth edge and a curved seam."""

import numpy as np
import pytest

from greenware.measure.trace import sample_strip, trace_feature

pytest.importorskip("cv2")


def test_curve_to_profile():
    y, x = np.mgrid[:54, :80]
    centre = 26 + 3 * np.sin(x / 11)
    original = 1 - 0.8 * np.exp(-(((y - centre) / 2.0) ** 2))
    guide = np.column_stack((x[0], np.full(x.shape[1], 26)))
    line = trace_feature(original, guide, width=2.5, direction=[0, 1])
    band = sample_strip(original, line.xy, [-5, -2, 0, 2, 5], direction=[0, 8])
    assert band.xy.shape == (80, 5, 2) and band.valid.all()
    assert np.allclose(band.xy[:, 2], line.xy)
    assert np.all(band.values.argmin(axis=1) == 2)
    assert np.allclose(
        np.median(band.values, axis=0), [1, 0.705, 0.2, 0.705, 1], atol=0.045
    )


@pytest.mark.parametrize("n", [2, 3, 4])
def test_colour(n):
    rgb = np.arange(7 * 5 * n, dtype=np.uint8).reshape(7, 5, n)
    guide = np.array([[1, 3], [2, 3], [3, 3]])
    band = sample_strip(rgb, guide, [0, 0.5, 1])
    assert band.values.shape == (3, 3, n)
    assert band.values.dtype == np.float32
    assert band.valid.all()
    assert np.allclose(band.values[:, 1], rgb[3:5, 1:-1].mean(0) / 255)
    assert np.allclose(band.values[:, 2], rgb[4, 1:-1] / 255)


def test_subpixel_exclusion():
    data = np.full((6, 5), -7.5)
    mask = np.ones_like(data, dtype=bool)
    data[3, 2] = 211.3
    mask[3, 2] = False
    g = np.array([[1, 2], [2, 2], [3, 2]])
    band = sample_strip(data, g, [-3, 0, 0.5, 1.0, 1.75, 2], mask=mask)
    assert not band.valid[:, 0].any()
    assert np.array_equal(band.valid[1], [0, 1, 0, 0, 0, 1])
    assert np.isnan(band.values[~band.valid]).all()
    assert np.allclose(band.values[band.valid], -7.5)
    assert np.allclose(band.xy[:, 0, 1], -1)


def test_directions():
    g = [[0, 1], [0, 3], [0, 4]]
    field = np.tile(np.arange(5, dtype="f4"), (6, 1))
    strip = sample_strip(field, g, [-2, 0, 1], direction=[[-2, 0], [3, 0], [1, 0]])
    assert np.allclose(
        strip.values, [[2, 0, np.nan], [np.nan, 0, 1], [np.nan, 0, 1]], equal_nan=True
    )


@pytest.mark.parametrize(
    "extra",
    [
        {"mask": np.ones((5, 6))},
        {"mask": np.ones((5, 5), bool)},
        {"direction": [0, 0]},
        {"direction": [1]},
        {"direction": [1, np.inf]},
        {"guide": [[1, 2], [1, 2]]},
        {"guide": [[-1, 1], [3, 1]]},
        {"offsets": []},
        {"offsets": [np.nan]},
        {"offsets": [True]},
        {"offsets": [[0]]},
        {"offsets": [70000]},
        {"offsets": np.arange(32767)},
        {"image": np.full((5, 6), np.nan)},
        {"image": np.zeros((5, 6, 1))},
        {"image": np.zeros((5, 6, 5))},
        {"image": np.zeros((5, 6), int)},
        {"image": np.zeros(3)},
        {"guide": [[1, 2], [1, 3]] * 2048, "offsets": np.arange(1025)},
    ],
)
def test_invalid(extra):
    args = {"image": np.zeros((5, 6)), "guide": [[1, 2], [2, 3]], "offsets": [0]}
    with pytest.raises(ValueError):
        sample_strip(**(args | extra))
