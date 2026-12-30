"""Independent checks of labelled off-grid correspondences."""

import numpy as np
import pytest
from greenware.measure.projection_support import pin_projection

j, i = np.mgrid[:19, :27]
grid = np.stack([i * 3 + j * 0.5, j * 4 - i * 0.2], axis=-1)
size = np.array([27, 19])


def sample(uv, field):
    from scipy.ndimage import map_coordinates

    coords = (uv * size - 0.5).T[::-1]
    return np.stack(
        [
            map_coordinates(ch, coords, order=1, mode="nearest")
            for ch in field.transpose(2, 0, 1)
        ],
        axis=1,
    )


def test_pins_exact_with_overlapping_support():
    pytest.importorskip("scipy")
    uv = np.array([[0.38, 0.46], [0.52, 0.41]])
    original = sample(uv, grid)
    dst = original + [[1.12, 0.38], [0.61, -0.42]]
    changed, before, slope = pin_projection(grid, uv, dst, radius_px=26.0)
    assert not np.shares_memory(grid, changed)
    assert 0 < slope < 1
    np.testing.assert_allclose(before, original, atol=1.0e-11)
    np.testing.assert_allclose(sample(uv, changed), dst, atol=1.0e-11)
    np.testing.assert_array_equal(grid[0], changed[0])
    x, y = changed.T
    assert np.all(
        np.diff(x, axis=0)[:, :-1] * np.diff(y, axis=1)[:-1, :]
        > np.diff(y, axis=0)[:, :-1] * np.diff(x, axis=1)[:-1, :]
    )


def test_last_texel_centre_and_large_field():
    p = np.tile(grid, (10, 30, 1))
    point = p[-1, -1]
    uv = 1.0 - 0.5 / np.array(p.shape[:2][::-1])
    out, before, _ = pin_projection(p, [uv], [point + [1.5, 0]], radius_px=11.0)
    np.testing.assert_allclose(point, before[0])
    np.testing.assert_allclose(out[-1, -1], point + [1.5, 0])


@pytest.mark.parametrize(
    "uv,goals,radius",
    [
        ([[0.3, 0.3], [0.3, 0.3]], [[30, 36], [31, 40]], 25),
        ([[0.0, 0.1]], [[0.0, 0.0]], 64),
        ([[0.45, 0.37]], [[0.1, 0.1]], 1.0),
        ([[0.5, 0.5]], [[14.0, 26.0]], 0),
        ([[0.5, 0.5]], [[14.0, 26.0], [15.0, 26.0]], 80),
        ([[0.5, 0.5]], [[200.0, 184.0]], 35),
        ([[0.6, 0.6]], [[200.0, np.nan]], 20),
    ],
)
def test_reject_bad_or_unsafe_pins(uv, goals, radius):
    with pytest.raises(ValueError):
        pin_projection(grid, uv, goals, radius_px=radius)
