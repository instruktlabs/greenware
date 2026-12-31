"""Choosing the next moment by its features, and entering it without a jump in pose or speed."""
import numpy as np
import pytest

from greenware.motion.transitions import join, match


def test_a_cost_is_the_squared_distance_in_the_block_s_own_spread():
    best, worst = match({"speed": [[1], [3]]}, {"speed": [1]}, count=2)  # the spread of 1 and 3 is 1
    assert (best.row, best.cost, worst.row, worst.cost, worst.terms) == (0, 0., 1, 4., {"speed": 4.})
    flat = match({"speed": [[2], [2]]}, {"speed": [5]})[0]  # no spread: its own units
    assert (flat.row, flat.cost) == (0, 9.)


def test_units_and_width_do_not_change_a_cost():
    rng = np.random.default_rng(4)
    path, reach = rng.normal(size=(12, 3)), rng.normal(size=(12, 2))
    want = match({"path": path, "reach": reach}, {"path": path[3] + .1, "reach": reach[8]}, count=12)
    same = match({"path": path * 100, "reach": np.tile(reach, 5)},
                 {"path": (path[3] + .1) * 100, "reach": np.tile(reach[8], 5)}, count=12)
    assert [m.row for m in same] == [m.row for m in want]
    np.testing.assert_allclose([m.cost for m in same], [m.cost for m in want])


def test_weights_and_allowed_rows():
    library = {"target": [[1], [0], [1], [3]], "reach": [[0, 0], [0, 0], [0, 0], [4, 4]]}
    query = {"target": [0], "reach": [4, 4]}
    found = match(library, query, weights={"target": 0}, allowed=[True, False, True, True], count=3)
    assert [m.row for m in found] == [3, 0, 2] and found[0].cost == 0.
    allowed = [True, True, False, True]
    winner = match(library, query, allowed=allowed)
    library["target"][2] = [1.e9]  # a row left out has no say in the spread
    assert match(library, query, allowed=allowed) == winner


def test_groups_keep_each_group_s_best_row_at_its_own_cost():
    library = {"reach": [[0], [3], [1], [-1], [1], [-1], [4]]}
    query, allowed = {"reach": [0]}, [False, True, True, True, True, True, True]
    every = match(library, query, allowed=allowed, count=6)
    assert [m.row for m in every] == [2, 3, 4, 5, 1, 6]
    kept = match(library, query, allowed=allowed, groups=["c", "a", "a", "a", "b", "c", "d"], count=3)
    assert kept == [every[i] for i in (0, 2, 3)]
    ids = np.array([2, 0, 0, 0, 1, 2, 3], dtype=np.uint64)
    assert match(library, query, allowed=allowed, groups=ids, count=3) == kept
    level = {"x": [[1], [1], [1]]}
    assert len(match(level, {"x": [0]}, count=3, groups=[1, "1", -1])) == 3
    with pytest.raises(ValueError, match="only 1 groups have a row"):
        match(level, {"x": [0]}, count=2, groups=[1, 1, 2], allowed=[True, True, False])


@pytest.mark.parametrize("change, words", [
    ({"allowed": [False, False]}, "only 0 can be chosen"), ({"allowed": [1, 0]}, "one True or False for each of the 2"),
    ({"count": 0}, "count must be a whole number, 1 or more"), ({"count": 3}, "count asks for 3 rows and only 2"),
    ({"weights": {"x": -1.}}, "weight 'x' must be a finite number, 0 or more"),
    ({"weights": {"x": 0.}}, "every weight is 0"), ({"weights": {"y": 1.}}, "'y', which is not a feature"),
    ({"database": {"x": [[1], [np.nan]]}}, r"database 'x' must be finite, got nan at index \[1, 0\]"),
    ({"database": {"x": [[1], [2]], "y": [[1]]}, "query": {"x": [1], "y": [1]}}, "'y' has 1 rows and the first"),
    ({"query": {"x": [1, 2]}}, r"query 'x' needs an array of shape \(1,\)"),
    ({"query": {"y": [1]}}, "same feature names"),
    *(({"groups": bad}, "groups needs a whole number or a name for each of the 2 rows") for bad in (
        4, "ab", [], [1], [1, 2, 3], [[1], [2]], [None, "b"], [True, 0], np.array([True, False]), [1., 2.], ["", "b"])),
])
def test_a_search_that_cannot_be_made_says_why(change, words):
    asked = {"database": {"x": [[1], [2]]}, "query": {"x": [1]}, **change}
    with pytest.raises(ValueError, match=words):
        match(**asked)


def test_a_join_leaves_the_history_s_pose_and_reaches_the_destination():
    before = np.array([[-1., .5], [0., .5]])
    after = np.column_stack((np.arange(20.), np.zeros(20)))
    out = join(before, after, frames=8)
    np.testing.assert_array_equal(out[0], before[-1])
    np.testing.assert_array_equal(out[8:], after[8:])
    np.testing.assert_allclose(out[:, 0], after[:, 0])  # already at the same place and speed
    assert len(out) == len(after) and .45 < out[1, 1] < .5


def _turns(about, degrees):
    half = np.radians(np.asarray(degrees, dtype=float))[:, None] / 2
    return np.hstack((np.sin(half) * np.asarray(about), np.cos(half)))


def test_turns_about_one_axis_join_as_their_angles_do():
    """On one axis turns commute, so the turn between two ticks is a plain difference of angles."""
    axis = np.array([.6, 0., .8])
    before, after = np.array([-9., 0.]), 40 + 5. * np.arange(16) ** 1.1
    out = join(_turns(axis, before), _turns(axis, after), frames=10, rotations=True)
    angles = join(before[:, None], after[:, None], frames=10)[:, 0]
    np.testing.assert_allclose(out, _turns(axis, angles), atol=1e-12)


def test_a_join_that_continues_the_same_motion_changes_nothing():
    """Two turns about different axes at once. The history is the destination's own past, so there is no gap."""
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    t = np.linspace(-.2, 2, 23)
    motion = (rotation.from_rotvec(np.outer(t, [1., .4, 0.])) * rotation.from_rotvec([.3, -.8, .5])).as_quat()
    np.testing.assert_allclose(join(motion[:3], motion[2:], frames=9, rotations=True), motion[2:], atol=1e-12)


def test_the_speed_carries_over_when_the_two_motions_turn_about_different_axes():
    """The first step after the join tends to the history's last step as the rate goes up. SciPy measures it."""
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    leaving, arriving = np.array([1.5, 0., .4]), np.array([0., -2., .7])
    misses = []
    for rate in (100, 1000):
        before = (rotation.from_rotvec(np.outer([-1 / rate, 0], leaving)) * rotation.from_rotvec([.2, .9, 0])).as_quat()
        after = (rotation.from_rotvec(np.outer(np.arange(rate) / rate, arriving))
                 * rotation.from_rotvec([-.7, .1, .6])).as_quat()
        out = rotation.from_quat(join(before, after, frames=rate // 2, rotations=True))
        speed = (out[1:] * out[:-1].inv()).as_rotvec() * rate
        misses.append(np.linalg.norm(speed[0] - leaving))
        assert np.linalg.norm(speed[rate // 2 + 1] - arriving) < 1e-6
        assert np.linalg.norm(np.diff(speed, axis=0), axis=1).max() < 60 / rate  # no jump in speed anywhere
    assert misses[1] < misses[0] / 5 and misses[1] < .05


@pytest.mark.parametrize("lanes", [1, 3])
def test_signs_stay_continuous(lanes):
    before = np.stack([_turns([0, 1, 0], [-6., 0.])] * lanes, axis=1)
    after = np.stack([_turns([0, 1, 0], 14 + 6. * np.arange(18))] * lanes, axis=1)
    after[1::2] *= -1
    out = join(before, after, frames=12, rotations=True)
    assert out.shape == after.shape and ((out[1:] * out[:-1]).sum(axis=-1) > 0).all()
    np.testing.assert_allclose(np.linalg.norm(out, axis=-1), 1.)
    np.testing.assert_allclose(np.abs(out[12:]), np.abs(after[12:]))


@pytest.mark.parametrize("change, words", [
    ({"frames": 1}, "frames must be a whole number, 2 or more"), ({"frames": 3.}, "got 3.0"),
    ({"frames": 6}, "the destination ends 5 ticks after the join"),
    ({"history": np.ones((1, 3))}, "its last two ticks"),
    ({"history": np.ones((2, 4))}, r"got \(2, 4\) and \(6, 3\)"), ({"history": np.ones(3)}, "need a time axis"),
    ({"rotations": True}, "history needs unit xyzw"),
])
def test_a_join_that_cannot_be_made_says_why(change, words):
    with pytest.raises(ValueError, match=words):
        join(**{"history": np.ones((2, 3)), "destination": np.ones((6, 3)), "frames": 3, **change})
