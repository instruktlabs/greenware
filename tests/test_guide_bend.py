import numpy as np
import pytest

from greenware.motion.guides import fit_guide_bend

PATH = np.array(
    [[0.0, 0.0, 0.0], [0.0, 0.18, 0.46], [0.1, 0.49, 0.84], [0.22, 0.92, 1.11]]
)
MOVE = np.array([0.0, -0.27, -0.56, -1.09])
DIR = [0.0, 1.0, 0.0]
FWD = [0.0, 0.0, 1.0]


def fit(p=PATH, s=MOVE, d=DIR, z=FWD):
    return fit_guide_bend(p, s, direction=d, forward=z)


def lengths(v):
    return np.linalg.norm(np.diff(v, axis=-2), axis=-1)


def test_bend_reaches_both_poses():
    p = PATH.copy()
    q = fit(p)
    p[:] = 0
    values = q.pose(np.linspace(0.0, 1.0, 101))
    np.testing.assert_array_equal(values[0], PATH)
    np.testing.assert_allclose(values[-1, :, 1], PATH[:, 1] + MOVE)
    np.testing.assert_allclose(lengths(values[-1]), lengths(PATH))
    assert np.all(values[:, :, 0] == PATH[:, 0])
    assert not values[:, 0].any()
    np.testing.assert_allclose(q.pose(0.5), PATH + q.travel * 0.5 + q.arc)
    err = abs(lengths(values) / lengths(PATH) - 1)
    straight = abs(lengths((values[0] + values[-1]) * 0.5) / lengths(PATH) - 1)
    assert err.max() < 0.04
    assert err.max() < straight.max() * 0.3


def test_rigid_motion_scale_and_axes():
    X = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    p = PATH @ X * 0.001 + [8.0, -4.0, 3.0]
    a = fit(p, (MOVE + 0.6) * 0.001, np.array(DIR) @ X * 3.0, np.array(FWD) @ X * 2.0)
    b = fit()
    np.testing.assert_allclose(a.arc, b.arc @ X * 0.001, atol=1e-11)
    np.testing.assert_allclose(
        a.travel, (b.travel + 0.6 * np.array(DIR)) @ X * 0.001, atol=1e-11
    )


def test_multi_curve_inputs_and_frames():
    curves = np.stack([PATH, PATH * 2, PATH * 2.7])
    field = np.stack([MOVE, MOVE * 2, MOVE * 2.7])
    b = fit(curves, field)
    t = np.linspace(0.0, 1.0, 12).reshape(3, 4)
    samples = b.pose(t)
    assert samples.shape == (3, 4, 3, 4, 3)
    for i in range(3):
        np.testing.assert_allclose(samples[:, :, i], fit(curves[i], field[i]).pose(t))


def test_lateral_and_in_plane_stationary_segments():
    p = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.5, 0.2]])
    a = fit(p, [0.1, 0.1, 0.1])
    np.testing.assert_allclose(a.arc, 0.0, atol=1e-14)
    np.testing.assert_allclose(a.pose(0.8), p + [0, 0.08, 0], atol=1e-14)


@pytest.mark.parametrize(
    "opt",
    [
        {"p": PATH[::-1]},
        {"p": PATH[:, 0]},
        {"p": PATH[:1]},
        {"p": PATH * np.nan},
        {"p": np.ones_like(PATH)},
        {"s": [1] * 5},
        {"s": [0, 0, 2, 0]},
        {"s": [0, 1, np.inf, 1]},
        {"s": True},
        {"d": [0, 1]},
        {"d": [0, 1, 1]},
        {"d": [0, 0, 0]},
        {"d": ["0", "1", "0"]},
        {"z": [0, 0, -1]},
        {"z": [0, 0, np.nan]},
    ],
)
def test_invalid(opt):
    with pytest.raises(ValueError):
        fit(**opt)


@pytest.mark.parametrize("t", [[1.0, 1.1], -1.0, np.nan, True])
def test_weight_check(t):
    with pytest.raises(ValueError):
        fit().pose(t)
