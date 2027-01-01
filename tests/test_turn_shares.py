"""One turn shared among several bones: the weights, each bone's part of the turn, and the guide's two examples."""
import re
from pathlib import Path

import numpy as np
import pytest

from greenware.bundle.glb import quaternion
from greenware.motion import Skeleton, deform, rotate
from greenware.motion.shares import part_turn, turn_shares

GUIDE = (Path(__file__).parents[1] / "docs" / "rigging.md").read_text(encoding="utf-8")
X, Z = [1, 0, 0], [0, 0, 1]


def guide(heading):
    """A section of the guide, and what its code defines."""
    section = GUIDE.split(f"### {heading}\n")[1].split("\n### ")[0]
    names = {}
    for block in re.findall(r"^```python\n(.*?)^```", section, re.M | re.S):
        exec(compile(block, f"rigging.md, {heading}", "exec"), names)
    return section, names


@pytest.mark.parametrize("steps", [1, 2, 3, 4, 7])
def test_shares_sum_to_one_keep_the_mean_turn_and_use_three_bones(steps):
    along = np.linspace(-.2, 1.2, 2801)
    w = turn_shares(along, steps)
    assert w.shape == (2801, steps + 1) and w.min() >= 0 and (w > 0).sum(axis=1).max() <= 3
    assert np.allclose(w.sum(axis=1), 1, atol=1e-12)
    assert np.allclose(w @ np.arange(steps + 1) / steps, np.clip(along, 0, 1), atol=1e-12)
    assert abs(np.diff(w, axis=0)).max() < 1.01 * steps * .0005  # no jump where one formula takes over from the next


def test_shares_at_places_worked_out_by_hand():
    assert np.allclose(turn_shares([0, 1 / 3, .5, 1]),
                       [[1, 0, 0, 0], [1 / 8, 3 / 4, 1 / 8, 0], [0, .5, .5, 0], [0, 0, 0, 1]])
    assert np.allclose(turn_shares([.25], 1), [[.75, .25]])


@pytest.mark.parametrize("steps", [1, 2, 3, 4])
def test_the_radius_kept_is_the_cosine_of_half_a_step(steps):
    ring = np.tile([.05, 0, 0], (2001, 1))
    bones = [f"b{i}" for i in range(steps + 1)]
    rig = Skeleton(bones, (None, *["b0"] * steps), np.zeros((steps + 1, 3)))
    pose = rig.pose({f"b{i}": part_turn(rotate(Z, 150), i / steps) for i in range(1, steps + 1)})
    shares = np.zeros((2001, 4))
    near = np.zeros((2001, 4), int)
    for row, w in enumerate(turn_shares(np.linspace(0, 1, 2001), steps)):  # at most three at once, as in a bundle
        used = np.flatnonzero(w)
        near[row, :len(used)], shares[row, :len(used)] = used, w[used]
    kept = np.linalg.norm(deform(ring, near, shares, pose), axis=1) / .05
    assert kept.min() == pytest.approx(np.cos(np.radians(75 / steps)), abs=1e-5)


def test_a_share_of_a_plain_turn():
    turn = rotate(X, 90)
    assert np.allclose(part_turn(turn, .5), rotate(X, 45))
    assert np.allclose(part_turn(turn, -1) @ turn, np.eye(3))
    assert np.allclose(part_turn(turn, 0), np.eye(3)) and np.allclose(part_turn(turn, 1), turn)


def test_rows_and_matrices_give_one_answer_in_the_form_they_came_in():
    turns = np.stack([rotate(axis, angle) for axis, angle in ((X, 30), (Z, -100), ([1, 2, 3], 170), (X, 0))])
    rows = np.array([quaternion(turn) for turn in turns])
    for options in ({}, {"axis": Z}, {"axis": [0, 0, 5], "twist": -.25}):
        as_rows, as_matrices = (part_turn(given, .4, **options) for given in (rows, turns))
        assert as_rows.shape == (4, 4) and as_matrices.shape == (4, 3, 3)
        assert np.allclose(np.array([quaternion(turn) for turn in as_matrices]), as_rows, atol=1e-12)
        assert np.allclose(part_turn(-rows, .4, **options), as_rows)  # minus a quaternion is the same turn
        assert part_turn(rows[0], .4, **options).shape == (4,) and part_turn(turns[0], .4, **options).shape == (3, 3)


def test_twist_and_swing_come_apart_and_go_back_together():
    bend, roll = rotate(X, 40), rotate(Z, 80)
    hand = bend @ roll
    assert np.allclose(part_turn(hand, 0, axis=Z, twist=1), roll)
    assert np.allclose(part_turn(hand, 1, axis=Z, twist=0), bend)
    assert np.allclose(part_turn(hand, 0, axis=Z, twist=1 / 3), rotate(Z, 80 / 3))
    assert np.allclose(part_turn(hand, .5, axis=Z), rotate(X, 20) @ rotate(Z, 40))  # twist follows share unless given
    assert np.allclose(hand @ part_turn(hand, 0, axis=Z, twist=-1), bend)  # a child takes its parent's twist back


def test_any_turn_about_any_axis_is_its_swing_after_its_twist():
    rng = np.random.default_rng(4)
    turns = np.stack([rotate(way, angle) for way, angle in zip(rng.normal(size=(200, 3)), rng.uniform(-170, 170, 200))])
    axis = np.array([.3, -.2, .9])
    swing, twist = part_turn(turns, 1, axis=axis, twist=0), part_turn(turns, 0, axis=axis, twist=1)
    assert np.allclose(swing @ twist, turns)
    assert np.allclose(twist @ axis, axis) and np.allclose(swing @ axis, turns @ axis)
    square = np.cross(axis, turns @ axis)  # the shortest turn is about the line square to both directions
    assert np.allclose(np.einsum("nij,nj->ni", swing, square), square)


def test_what_part_turn_refuses():
    with pytest.raises(ValueError, match="turns row 1 swings the bone right round"):
        part_turn([rotate(X, 90), rotate(X, 180)], 0, axis=Z, twist=.5)
    half = part_turn(rotate(X, 180), .5)  # without a split it has an answer
    assert np.allclose(half @ half, rotate(X, 180))
    with pytest.raises(ValueError, match="share must be .*-1 or more and at most 1, got 2"):
        part_turn(rotate(X, 90), 2)
    with pytest.raises(ValueError, match="twist must be .*at most 1"):
        part_turn(rotate(X, 90), 1, axis=Z, twist=3)
    with pytest.raises(ValueError, match="twist needs axis"):
        part_turn(rotate(X, 90), 1, twist=.5)
    with pytest.raises(ValueError, match="axis needs a length"):
        part_turn(rotate(X, 90), 1, axis=[0, 0, 0])
    with pytest.raises(ValueError, match="turns row 1 is four zeros"):
        part_turn([[0, 0, 0, 1], [0, 0, 0, 0]], .5)
    with pytest.raises(ValueError, match=r"turns needs xyzw rows .* got shape \(2, 3\)"):
        part_turn(np.zeros((2, 3)), .5)
    with pytest.raises(ValueError):
        part_turn(2 * np.eye(3), .5)


def test_what_turn_shares_refuses():
    with pytest.raises(ValueError, match="steps must be a whole number, 1 or more, got 0"):
        turn_shares([.5], 0)
    with pytest.raises(ValueError, match="along needs an array of shape"):
        turn_shares([[.5]])


def test_the_guide_spreads_a_twist_and_its_table_holds():
    section, names = guide("Spread a twist along the limb")
    rows = re.findall(r"^\| [^|]+ \| ([\d.]+) \| ([\d.]+) \|$", section, re.M)
    places = ((.20, .25, 1), (.20, .25, 3), (.05, .23, 3))
    assert [[float(v) for v in row] for row in rows] == [list(np.round(names["taken"](*place), 2)) for place in places]
    # A point part of the way along turns that part of the twist, and the wrist's bend stays out of it.
    skin, whole = names["skin"], np.tile(range(4), (len(names["skin"]), 1))
    posed = deform(skin, whole, turn_shares(skin[:, 2] / .25), names["arm"].pose(names["rolls"]))
    line = np.flatnonzero((skin[:, 0] > .0399))
    turned = np.degrees(np.arctan2(posed[line, 1], posed[line, 0]))
    assert np.allclose(turned, 80 * skin[line, 2] / .25, atol=.15) and np.allclose(posed[:, 2], skin[:, 2])


def test_the_guide_raises_an_arm_and_keeps_the_hand_on_its_mark():
    section, names = guide("Raise an arm with its collarbone")
    rig, joint = names["LEFT"], names["JOINT"]

    def moved(name, **options):
        goal, pole = names["MOVES"][name]
        now = rig.joints(rig.pose(names["reach"](goal, pole, **options)))
        assert np.allclose(now[4], goal) and np.linalg.norm(now[2] - now[1]) == pytest.approx(.16)
        return 1000 * (now[2] - joint)

    assert moved("overhead")[2] == pytest.approx(36, abs=.5) and "rises 36 mm" in section
    assert -moved("ahead")[1] == pytest.approx(35, abs=.5) and "35 mm forward" in section
    assert np.allclose(moved("hanging"), 0) and np.allclose(moved("overhead", share=0), 0)


def test_two_points_in_one_place_with_other_shares_come_apart_as_the_guide_says():
    rig = Skeleton(("trunk", "arm"), (None, "trunk"), np.zeros((2, 3)))
    a, b = deform([[.08, 0, 0]] * 2, [[0, 1]] * 2, [[.5, .5], [.4, .6]], rig.pose({"arm": rotate(Z, 90)}))
    assert np.linalg.norm(a - b) == pytest.approx(.1 * 2 * np.sin(np.radians(45)) * .08)
    assert round(1000 * np.linalg.norm(a - b)) == 11
