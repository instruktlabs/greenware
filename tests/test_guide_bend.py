"""Two shapes that bend a guide and keep its segments' length."""
import numpy as np
import pytest

from greenware.motion.guides import fit_guide_bend

PATH = np.array([[0., 0, 0], [0, .18, .46], [.1, .49, .84], [.22, .92, 1.11]])
MOVE = np.array([0., -.27, -.56, -1.09])
DIR, FWD = [0., 1, 0], [0., 0, 1]


def fit(points=PATH, displacement=MOVE, direction=DIR, forward=FWD):
    return fit_guide_bend(points, displacement, direction=direction, forward=forward)


def lengths(points):
    return np.linalg.norm(np.diff(points, axis=-2), axis=-1)


@pytest.mark.parametrize("angle", [10, 45, 80])
def test_a_straight_rod_ends_on_the_circle_and_stays_near_it(angle):
    """A rod of length 2 whose tip is asked for the height it has after a turn by `angle`."""
    top = np.radians(angle)
    got = fit([[0, 0, 0], [0, 0, 2.]], [0, 2 * np.sin(top)])
    np.testing.assert_allclose(got.pose(1)[1], [0, 2 * np.sin(top), 2 * np.cos(top)], atol=1e-12)
    t = np.linspace(0, 1, 51)
    reach = np.linalg.norm(got.pose(t)[:, 1], axis=1) / 2 - 1
    straight = np.linalg.norm((1 - t)[:, None] * got.pose(0)[1] + t[:, None] * got.pose(1)[1], axis=1) / 2 - 1
    assert abs(reach).max() < .051 and abs(reach).max() < .25 * abs(straight).max()


def test_both_ends_are_exact_and_the_way_between_is_close():
    points = PATH.copy()
    got = fit(points)
    points[:] = 0  # the answer holds its own copy
    values = got.pose(np.linspace(0, 1, 101))
    np.testing.assert_array_equal(values[0], PATH)
    np.testing.assert_allclose(values[-1, :, 1], PATH[:, 1] + MOVE)
    np.testing.assert_allclose(lengths(values[-1]), lengths(PATH))
    assert (values[:, :, 0] == PATH[:, 0]).all() and not values[:, 0].any()  # the third direction and the root
    np.testing.assert_allclose(got.pose(.5), PATH + got.travel * .5 + got.arc)
    stretch = abs(lengths(values) / lengths(PATH) - 1).max()
    straight = abs(lengths((values[0] + values[-1]) / 2) / lengths(PATH) - 1).max()
    assert stretch < .04 and stretch < straight * .3


def test_turning_moving_and_scaling_the_guide_does_the_same_to_the_shapes():
    turn = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])
    got = fit(PATH @ turn * .001 + [8, -4, 3], (MOVE + .6) * .001, np.array(DIR) @ turn * 3, np.array(FWD) @ turn * 2)
    want = fit()
    np.testing.assert_allclose(got.arc, want.arc @ turn * .001, atol=1e-11)
    np.testing.assert_allclose(got.travel, (want.travel + .6 * np.array(DIR)) @ turn * .001, atol=1e-11)


def test_many_guides_and_many_bends_at_once_match_one_at_a_time():
    guides, moves = np.stack([PATH, PATH * 2, PATH * 2.7]), np.stack([MOVE, MOVE * 2, MOVE * 2.7])
    t = np.linspace(0, 1, 12).reshape(3, 4)
    values = fit(guides, moves).pose(t)
    assert values.shape == (3, 4, 3, 4, 3)
    for i in range(3):
        np.testing.assert_allclose(values[:, :, i], fit(guides[i], moves[i]).pose(t))


def test_a_segment_across_the_bend_and_a_shift_of_the_whole_guide_need_no_arc():
    points = np.array([[0., 0, 0], [1, 0, 0], [1, .5, .2]])
    got = fit(points, [.1, .1, .1])
    np.testing.assert_allclose(got.arc, 0, atol=1e-14)
    np.testing.assert_allclose(got.pose(.8), points + [0, .08, 0], atol=1e-14)


@pytest.mark.parametrize("change, words", [
    ({"points": PATH[::-1]}, "segment 0 runs back along forward. Split the guide there"),
    ({"points": np.stack([PATH, PATH[::-1]]), "displacement": np.zeros((2, 4))}, "segment 0 of guide 1 runs back"),
    ({"points": PATH[:, 0]}, r"points needs an array of shape \(\.\.\., samples, 3\)"),
    ({"points": PATH[:1]}, "2 samples or more"), ({"points": PATH * np.nan}, "points must be finite"),
    ({"points": np.ones_like(PATH)}, "segment 0 has no length"),
    ({"displacement": [1] * 5}, r"displacement needs an array of shape \(4,\)"),
    ({"displacement": [0, 0, 2, 0]}, "segment 1 is too short for the displacement asked of it"),
    ({"displacement": True}, "displacement needs real numbers"),
    ({"direction": [0, 1]}, r"direction needs an array of shape \(3,\)"),
    ({"direction": [0, 1, 1]}, "direction and forward must be square to each other"),
    ({"direction": [0, 0, 0]}, "direction has no direction"), ({"forward": [0, 0, -1]}, "runs back along forward"),
])
def test_a_refusal_names_the_value(change, words):
    with pytest.raises(ValueError, match=words):
        fit(**change)


@pytest.mark.parametrize("t", [[1., 1.1], -1., np.nan, True])
def test_a_bend_outside_the_range_is_refused(t):
    with pytest.raises(ValueError, match="t must be from 0 to 1|t must be finite|t needs real numbers"):
        fit().pose(t)
