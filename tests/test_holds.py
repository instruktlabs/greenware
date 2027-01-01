"""Hands on a solid object, measured on the finished pose: grips, reach, give, hand-over, and what is refused."""
import re
from pathlib import Path

import numpy as np
import pytest

from greenware import Asset
from greenware.motion import Skeleton, rotate
from greenware.motion.holds import Arm, Grip, hold, release
from greenware.motion.walk import walk

PAGE = (Path(__file__).resolve().parents[1] / "docs" / "walking-and-holding.md").read_text(encoding="utf-8")
SIDES = (("left", 1), ("right", -1))
STILL = np.array([0., 0., 0., 1.])


def porter(hang=True, scale=1., broad=1.):
    """A trunk, two arms and a bar that hangs from the hips' bone, facing -Y. The arms hang, or reach out sideways."""
    names, parents = ["hips", "chest"], [None, "hips"]
    pivots = [[0, 0, 1.], [0, .01, 1.15]]
    arms, palms = {}, {}
    for side, s in SIDES:
        along = np.array([.1 * s, 0, -1.]) if hang else np.array([1. * s, 0, 0])
        along /= np.linalg.norm(along)
        shoulder = np.array([.18 * s * broad, 0, 1.42])
        collar, upper, lower, hand = (f"{side}_{name}" for name in ("collar", "upper", "lower", "hand"))
        names += [collar, upper, lower, hand]
        parents += ["chest", collar, upper, lower]
        pivots += [[.03 * s, 0, 1.4], shoulder, shoulder + .29 * along + [0, .008, 0], shoulder + .55 * along]
        arms[side], palms[side] = Arm(upper, lower, hand), scale * (shoulder + .63 * along)
    return Skeleton([*names, "bar"], [*parents, "hips"], scale * np.array([*pivots, [0, -.4, 1.1]])), arms, palms


RIG, ARMS, PALMS = porter()
AHEAD = rotate((1, 0, 0), -90)
GRIPS = {side: Grip(PALMS[side], (.2 * s, 0, 0), AHEAD) for side, s in SIDES}


def places(points, turns=None):
    out = np.tile(np.eye(4), (len(points), 1, 1))
    out[:, :3, 3] = points
    if turns is not None:
        out[:, :3, :3] = turns
    return out


def ease(count, start=0., stop=1.):
    u = np.clip((np.linspace(0, 1, count) - start) / (stop - start), 0, 1)
    return u ** 3 * (10 - 15 * u + 6 * u ** 2)


def turns(quaternions):
    x, y, z, w = np.asarray(quaternions).T
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), axis=1).reshape(-1, 3, 3)


def posed(rig, made):
    rotations = {name: turns(q) for name, q in made.rotations.items()}
    return np.stack([rig.pose({k: v[i] for k, v in rotations.items()}, {k: v[i] for k, v in made.translations.items()})
                     for i in range(len(made.path))])


def seen(rig, poses, bone, point):
    m = poses[:, rig.names.index(bone)]
    return m[:, :3, :3] @ np.asarray(point, float) + m[:, :3, 3]


def joint(rig, poses, bone):
    return seen(rig, poses, bone, rig.pivots[rig.names.index(bone)])


def gaps(rig, made, grips, side):
    """From the finished pose and the object's own path: how far the palm is off, and how far the hand is turned off."""
    poses, grip = posed(rig, made), grips[side]
    mark = made.path[:, :3, :3] @ np.asarray(grip.at) + made.path[:, :3, 3]
    off = seen(rig, poses, f"{side}_hand", grip.palm) - mark
    want = made.path[:, :3, :3] @ (np.eye(3) if grip.turn is None else grip.turn)
    turned = poses[:, rig.names.index(f"{side}_hand"), :3, :3].swapaxes(1, 2) @ want
    return np.linalg.norm(off, axis=1), np.linalg.norm(turned - np.eye(3), axis=(1, 2))


def bends(rig, made, side):
    poses = posed(rig, made)
    shoulder, elbow, wrist = (joint(rig, poses, f"{side}_{name}") for name in ("upper", "lower", "hand"))
    a, b = elbow - shoulder, wrist - elbow
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1)))


def held(path, rig=RIG, arms=ARMS, grips=GRIPS, **more):
    return hold(rig, path, chest="chest", arms=arms, grips=grips, **more)


def swing(count):
    """A bar that is lifted from the thighs to overhead while it tips and turns."""
    s = ease(count)
    return places(np.stack((.06 * np.sin(3 * s), -.36 - .08 * np.sin(np.pi * s), .82 + 1.0 * s), axis=1),
                  [rotate((0, 1, 0), 25 * np.sin(4 * v)) @ rotate((0, 0, 1), 20 * v) for v in s])


@pytest.mark.parametrize("give", ["object", "chest"])
@pytest.mark.parametrize("hang, scale, broad", [(True, 1., 1.), (False, 1., 1.), (True, .6, .9), (True, 1.15, 1.35)])
def test_both_hands_stay_on_the_object(give, hang, scale, broad):
    rig, arms, palms = porter(hang, scale, broad)
    # With the arms out sideways at rest, the fingers already point out, so a turn about the upright brings them ahead.
    grips = {side: Grip(palms[side], (.2 * s * scale, 0, 0), AHEAD if hang else rotate((0, 0, 1), -90 * s))
             for side, s in SIDES}
    path = swing(41)
    path[:, :3, 3] *= scale
    made = held(path, rig, arms, grips, give=give, prop="bar")
    poses = posed(rig, made)
    for side, s in SIDES:
        off, turned = gaps(rig, made, grips, side)
        assert off.max() < 1e-9 and turned.max() < 1e-9 and made.error[side].max() < 1e-9
        bend = bends(rig, made, side)
        np.testing.assert_allclose(bend, made.elbows[side], atol=1e-6)
        assert bend.min() > 12
        # The object's own bone ends where the hands are.
        bar = seen(rig, poses, "bar", rig.pivots[-1] + np.asarray(grips[side].at))
        np.testing.assert_allclose(bar, seen(rig, poses, f"{side}_hand", grips[side].palm), atol=1e-9)
    assert np.array_equal(made.path[:, :3, :3], path[:, :3, :3])  # it gives way without turning
    np.testing.assert_allclose(np.linalg.norm(made.path[:, :3, 3] - path[:, :3, 3], axis=1), made.moved, atol=1e-12)


def test_the_same_measure_catches_a_hand_that_slides():
    made = held(swing(21))
    made.rotations["left_lower"] = made.rotations["left_lower"].copy()
    made.rotations["left_lower"][10] = made.rotations["left_lower"][9]
    off, _ = gaps(RIG, made, GRIPS, "left")
    assert off[10] > .003 and np.delete(off, 10).max() < 1e-9


def test_an_easy_path_is_kept_to_the_last_bit():
    path = places(np.stack((np.linspace(-.05, .05, 9), np.full(9, -.3), np.full(9, 1.1)), axis=1))
    for give in ("object", "chest"):
        made = held(path, give=give)
        assert np.array_equal(made.path, path) and not made.moved.any() and not made.lean.any()
        np.testing.assert_allclose(np.abs(made.rotations.get("chest", [STILL]) @ STILL), 1, atol=1e-15)


def reach_out(count):
    return places(np.array([0, -.3, 1.15]) + ease(count)[:, None] * [0, -.45, .05])


def fastest(rig, made):
    """The largest change of any bone's turn and of any joint's place, each from one tick to the next."""
    poses = posed(rig, made)
    places_ = np.stack([joint(rig, poses, name) for name in rig.names])
    return (np.abs(np.diff(poses[..., :3, :3], axis=0)).max(), np.abs(np.diff(places_, axis=1)).max(),
            np.abs(np.diff(places_, n=2, axis=1)).max())


def test_an_arm_that_cannot_reach_moves_the_object_without_a_jump():
    made = held(reach_out(61))
    assert made.moved[0] == 0 and made.moved[-1] > .1 and not made.lean.any()
    assert (np.diff(made.moved) >= -1e-9).all()
    for side, _ in SIDES:
        assert gaps(RIG, made, GRIPS, side)[0].max() < 1e-9 and 12 < made.elbows[side].min() < 20
    # Four times the samples. A jump would keep its size, and a corner would keep the change at a quarter.
    turn, step, change = (np.array(a) / b for a, b in zip(fastest(RIG, made), fastest(RIG, held(reach_out(241)))))
    assert turn > 3.5 and step > 3.5 and change > 6


def test_the_chest_gives_way_first_and_the_object_takes_what_is_left():
    path = reach_out(61)
    alone, leaning = held(path), held(path, give="chest")
    assert leaning.lean.max() < 25 and leaning.lean[-1] > 15 and leaning.lean[0] == 0
    assert leaning.moved[-1] < .5 * alone.moved[-1]
    partly = (leaning.lean > .5) & (leaning.moved == 0)
    assert partly.sum() > 5  # for a while the chest does it all
    poses = posed(RIG, leaning)
    tip = np.degrees(np.arccos(np.clip((np.trace(poses[:, 1, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)))
    np.testing.assert_allclose(tip, leaning.lean, atol=1e-5)
    np.testing.assert_allclose(joint(RIG, poses, "chest"), np.tile(RIG.pivots[1], (61, 1)), atol=1e-12)
    for side, _ in SIDES:
        assert gaps(RIG, leaning, GRIPS, side)[0].max() < 1e-9 and leaning.elbows[side].min() > 12
    less = held(path, give="chest", lean=8)
    assert less.lean.max() < 8 and less.moved[-1] > leaning.moved[-1]
    turn, step, _ = (a / b for a, b in zip(fastest(RIG, leaning), fastest(RIG, held(reach_out(241), give="chest"))))
    assert turn > 3.3 and step > 3.3


def test_the_object_moves_no_more_than_it_has_to():
    """One arm, straight ahead: the answer is the line to the shoulder, at a reach worked out by hand."""
    only = {"left": Grip(PALMS["left"], (0, 0, 0), AHEAD)}
    made = held(places([[.18, -2 * .42, 1.42]]), arms={"left": ARMS["left"]}, grips=only)
    shoulder, elbow, wrist = (RIG.pivots[RIG.names.index(f"left_{name}")] for name in ("upper", "lower", "hand"))
    a, b = np.linalg.norm(elbow - shoulder), np.linalg.norm(wrist - elbow)
    hand = np.linalg.norm(joint(RIG, posed(RIG, made), "left_hand") - shoulder)
    near, far = (np.sqrt(a * a + b * b + 2 * a * b * np.cos(np.radians(v))) for v in (32, 12))
    assert near < hand < far
    # Nothing but the pull towards the shoulder moved it.
    asked = np.array([.18, -.84, 1.42]) + AHEAD @ (wrist - PALMS["left"])
    way, pull = made.path[0, :3, 3] - [.18, -.84, 1.42], shoulder - asked
    np.testing.assert_allclose(np.cross(way / np.linalg.norm(way), pull / np.linalg.norm(pull)), 0, atol=1e-6)


def crossing(count):
    """The bar goes to the figure's far left while it turns, out of the right arm's reach."""
    s = ease(count, .2, .9)
    return places(np.array([0, -.36, 1.1]) + s[:, None] * [.45, 0, .1], [rotate((0, 0, 1), 50 * v) for v in s])


@pytest.mark.parametrize("give", ["object", "chest"])
def test_the_object_goes_from_two_hands_to_one_without_a_jump(give):
    def take(count, start, frames):
        return held(crossing(count), held={"right": release(count, start=start, frames=frames)}, give=give)

    made = take(91, 60, 24)  # late, when the right arm already holds the object back
    off, _ = gaps(RIG, made, GRIPS, "right")
    assert gaps(RIG, made, GRIPS, "left")[0].max() < 1e-9
    assert off[:61].max() < 1e-9 and off[-1] > .3
    np.testing.assert_allclose(off, made.error["right"], atol=1e-9)
    for name in ("upper", "lower", "hand"):  # at the end the free arm is exactly in its own motion, here rest
        np.testing.assert_allclose(made.rotations[f"right_{name}"][84:], np.tile(STILL, (7, 1)), atol=1e-12)
    alone = held(crossing(91), arms={"left": ARMS["left"]}, grips={"left": GRIPS["left"]}, give=give)
    np.testing.assert_allclose(made.path[84:], alone.path[84:], atol=1e-9)
    gave = made.moved if give == "object" else made.lean
    assert gave[60] > (.02 if give == "object" else 5) and gave[-1] < gave[60] / 10
    turn, step, change = (a / b for a, b in zip(fastest(RIG, made), fastest(RIG, take(361, 240, 96))))
    assert turn > 3.3 and step > 3.3 and change > 6


def test_a_free_hand_that_passes_half_a_turn_while_it_lets_go_does_not_jump():
    """Its own motion passes the point that faces away from the grip, where the short way round changes sides."""
    def take(count):
        half = np.radians(90 + 180 * np.linspace(0, 1, count)) / 2
        spin = np.column_stack((np.sin(half), 0 * half, 0 * half, np.cos(half)))
        return held(places(np.tile([0, -.33, 1.1], (count, 1))), rotations={"right_hand": spin},
                    held={"right": release(count, start=count // 4, frames=count // 2)})

    slow, fast = take(241), take(61)
    turn, step, _ = (a / b for a, b in zip(fastest(RIG, fast), fastest(RIG, slow)))
    assert turn > 3.3 and step > 3.3


def test_what_should_be_nothing_is_nothing():
    """A remainder of 1e-17 would differ between systems, and a clip's numbers are part of the asset's fingerprint."""
    made = held(swing(9), give="chest", prop="bar", held={"right": release(9, start=3, frames=4)})
    for rows in (*made.rotations.values(), *made.translations.values()):
        assert not ((rows != 0) & (np.abs(rows) < 1e-12)).any()


def test_a_hand_takes_hold_and_the_other_passes_it_on():
    n = 80
    gives, takes = release(n, start=45, frames=20), 1 - release(n, start=10, frames=20)
    assert (np.maximum(gives, takes) == 1).all()
    made = held(places(np.tile([0, -.33, 1.1], (n, 1))), held={"left": gives, "right": takes})
    left, right = (gaps(RIG, made, GRIPS, side)[0] for side in ("left", "right"))
    assert left[:46].max() < 1e-9 and right[30:].max() < 1e-9 and left[-1] > .2 and right[0] > .2


def test_release_eases_from_one_to_nothing():
    share = release(50, start=10, frames=20)
    assert (share[:11] == 1).all() and (share[30:] == 0).all() and share[20] == pytest.approx(.5)
    assert (np.diff(share) <= 0).all() and np.abs(np.diff(share, n=2)).max() < .016
    for ticks, start, frames in ((1, 0, 9), (9, -1, 9), (9, 0, 3)):
        with pytest.raises(ValueError, match="must be"):
            release(ticks, start=start, frames=frames)


def test_the_elbow_goes_round_with_the_arm_and_does_not_flip():
    """From hanging, ahead and up to overhead. The elbow points back, then down, then ahead."""
    angles = np.linspace(-80, 80, 81)
    shoulder = RIG.pivots[RIG.names.index("left_upper")]
    way = np.stack((0 * angles, -np.cos(np.radians(angles)), np.sin(np.radians(angles))), axis=1)
    made = held(places(shoulder + .42 * way, [rotate((1, 0, 0), -a) for a in angles]), arms={"left": ARMS["left"]},
                grips={"left": Grip(PALMS["left"], (0, 0, 0), AHEAD)})
    poses = posed(RIG, made)
    elbow, hand = (joint(RIG, poses, f"left_{name}") - shoulder for name in ("lower", "hand"))
    line = hand / np.linalg.norm(hand, axis=1, keepdims=True)
    out = elbow - (elbow * line).sum(axis=1, keepdims=True) * line
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    assert out[0, 1] > .8 and out[40, 2] < -.8 and out[-1, 1] < -.8
    assert np.degrees(np.arccos(np.clip((out[1:] * out[:-1]).sum(axis=1), -1, 1))).max() < 3


def test_wrists_and_rolls_are_told_apart():
    made = held(places([[0, -.33, 1.1]]))
    lower, hand = (posed(RIG, made)[0, RIG.names.index(f"left_{name}"), :3, :3] for name in ("lower", "hand"))
    along = RIG.pivots[RIG.names.index("left_hand")] - RIG.pivots[RIG.names.index("left_lower")]
    along /= np.linalg.norm(along)
    assert made.wrists["left"][0] == pytest.approx(np.degrees(np.arccos(hand @ along @ (lower @ along))), abs=1e-6)
    # A roll of the grip about the forearm changes the roll by that much, and leaves the bend of the wrist.
    spun = rotate(lower @ along, 15) @ hand
    wrist = joint(RIG, posed(RIG, made), "left_hand")[0]
    palm = wrist + spun @ (PALMS["left"] - RIG.pivots[RIG.names.index("left_hand")])
    again = held(places([[0, -.33, 1.1]]), grips={**GRIPS, "left": Grip(PALMS["left"], palm - [0, -.33, 1.1], spun)})
    assert again.rolls["left"][0] - made.rolls["left"][0] == pytest.approx(15, abs=1e-6)
    assert again.wrists["left"][0] == pytest.approx(made.wrists["left"][0], abs=1e-6)


def test_the_rest_of_the_body_keeps_its_motion_and_carries_the_object():
    spin = np.radians(np.linspace(0, 30, 11)) / 2
    yaw = np.column_stack((0 * spin, 0 * spin, np.sin(spin), np.cos(spin)))
    shift = np.linspace(0, .3, 11)[:, None] * [0, -1, 0]
    path = places(np.tile([0, -.33, 1.1], (11, 1)))
    made = held(path, on="chest", rotations={"hips": yaw}, translations={"hips": shift}, prop="bar")
    still = held(path[:1])
    assert np.array_equal(made.rotations["hips"], yaw) and np.array_equal(made.translations["hips"], shift)
    for name in ("left_upper", "right_lower", "left_hand"):  # seen from the chest nothing changes
        np.testing.assert_allclose(made.rotations[name], np.tile(still.rotations[name][0], (11, 1)), atol=1e-9)
    np.testing.assert_allclose(joint(RIG, posed(RIG, made), "bar"), made.path[:, :3, 3], atol=1e-9)


FAR = places(np.tile([0, -3., 1.1], (4, 1)))
EASY = places(np.tile([0, -.33, 1.1], (4, 1)))


@pytest.mark.parametrize("path, change, said", [
    (FAR, {}, r"at tick 0 the object is 2\.\d\d m out of reach"),
    (EASY, {"grips": {side: Grip(PALMS[side], (1.2 * s, 0, 0), AHEAD) for side, s in SIDES}},
     r"at tick 0 no place for the object suits both arms: they are \d\.\d+ m too short"),
    (EASY, {"held": {"left": [1, 1, .9, .8], "right": [1, .9, .8, .7]}}, "no hand fully holds the object at tick 2"),
    (EASY, {"held": {"right": [1, 1, 0, 0]}}, r"goes from 1 to 0 in one tick, after tick 1"),
    (EASY, {"held": {"right": [1, 1, 1, 2]}}, "must stay between 0 and 1"),
    (EASY, {"held": {"third": [1, 1, 1, 1]}}, "'third', which is not one of the arms"),
    (EASY, {"grips": {"left": GRIPS["left"]}}, "the same one or two names"),
    (EASY, {"on": "left_lower"}, "on 'left_lower' is part of the left arm"),
    (EASY, {"prop": "hips"}, "prop 'hips' carries the left arm"),
    (EASY, {"give": "feet"}, "give must be 'object' or 'chest'"),
    (EASY, {"bend": 0}, "bend must be a finite number, 1 or more"),
    (EASY[0], {}, r"path needs an array of shape \(n, 4, 4\)"),
    (2 * EASY, {}, "path needs proper orthogonal rotations"),
    (EASY, {"rotations": {"chest": np.zeros((4, 4))}}, "quaternion of length 0"),
    (EASY, {"rotations": {"chest": np.tile(STILL, (3, 1))}}, r"rotations 'chest' needs an array of shape \(4, 4\)"),
    (EASY, {"translations": {"tail": np.zeros((4, 3))}}, "'tail' is not a bone"),
    (EASY, {"arms": {**ARMS, "left": Arm("left_collar", "left_lower", "left_hand")}},
     "'left_lower' must be a child of 'left_collar' itself"),
    (EASY, {"arms": {**ARMS, "left": Arm("left_upper", "left_lower", "left_hand", elbow=(0, 1, 0))}},
     "the left elbow cannot point straight ahead or back")])
def test_a_hold_that_cannot_work_says_what_to_change(path, change, said):
    with pytest.raises(ValueError, match=said):
        held(path, **change)


def test_a_grip_inside_the_shoulder_is_refused():
    """An upper arm longer than the forearm cannot bring the wrist to its own shoulder."""
    pivots = RIG.pivots.copy()
    shoulder, elbow, hand = (RIG.names.index(f"left_{name}") for name in ("upper", "lower", "hand"))
    pivots[hand] = (pivots[hand] + pivots[elbow]) / 2
    short, at = Skeleton(RIG.names, RIG.parents, pivots), pivots[shoulder]
    grip = Grip(tuple(pivots[hand]), (0, 0, 0))
    with pytest.raises(ValueError, match="at tick 0 the left grip is too near its shoulder"):
        held(places([at + [0, -.05, 0]]), short, {"left": ARMS["left"]}, {"left": grip})


def test_an_arm_that_rests_straight_ahead_needs_its_hinge():
    pivots = RIG.pivots.copy()
    shoulder = pivots[RIG.names.index("left_upper")]
    for name, out in (("lower", .29), ("hand", .55)):
        pivots[RIG.names.index(f"left_{name}")] = shoulder + [0, -out, 0]
    rig = Skeleton(RIG.names, RIG.parents, pivots)
    grips = {"left": Grip(tuple(shoulder + [0, -.63, 0]), (0, 0, 0))}
    with pytest.raises(ValueError, match="Give the Arm a hinge"):
        held(EASY, rig, {"left": ARMS["left"]}, grips)
    arm = Arm("left_upper", "left_lower", "left_hand", hinge=(-1, 0, 0))  # the elbow points down at rest
    made = held(EASY, rig, {"left": arm}, grips)
    assert gaps(rig, made, grips, "left")[0].max() < 1e-9


def test_the_page_and_its_program_agree():
    blocks = re.findall(r"^```python\n(.*?)^```", PAGE, re.M | re.S)
    names = {"__name__": "porter"}
    exec(compile(blocks[0], "walking-and-holding.md, porter", "exec"), names)
    assert isinstance(names["build"]({}), Asset)
    exec(compile(next(b for b in blocks if "for ahead in" in b), "walking-and-holding.md, reach", "exec"), names)
    rig, grips = names["RIG"], names["GRIPS"]

    steps = names["stroll"]()
    carried = names["carry"](steps)
    for side, _ in SIDES:
        assert gaps(rig, carried, grips, side)[0].max() < 1e-9
    for name, rows in {**carried.rotations, **carried.translations}.items():
        assert np.array_equal(rows[0], rows[-1]), name  # the loop still closes
    for bone in ("left_shin", "right_foot", "chest"):
        assert np.array_equal(carried.rotations[bone], steps.rotations[bone])

    passed = names["hand_over"]()
    assert gaps(rig, passed, grips, "left")[0].max() < 1e-9 and gaps(rig, passed, grips, "right")[0][-1] > .5

    rows = re.findall(r"^\| (0\.\d\d) m \| (\d+) mm \| ([\d.]+) degrees \| (\d+) mm \|$", PAGE, re.M)
    assert len(rows) == 4
    for ahead, moved, lean, still in rows:
        path = names["places"]([(0, -float(ahead), 1.12)], [25])
        alone, leaning = (hold(rig, path, chest="chest", arms=names["ARMS"], grips=grips, give=give)
                          for give in ("object", "chest"))
        assert 1000 * alone.moved[0] == pytest.approx(float(moved), abs=.51)
        assert leaning.lean[0] == pytest.approx(float(lean), abs=.051)
        assert 1000 * leaning.moved[0] == pytest.approx(float(still), abs=.51)


def test_a_walk_can_carry_something_in_one_hand():
    names = {"__name__": "porter"}
    exec(compile(re.search(r"^```python\n(.*?)^```", PAGE, re.M | re.S)[1], "walking-and-holding.md", "exec"), names)
    rig = names["RIG"]
    steps = walk(rig, pelvis="hips", trunk="chest", **names["LEGS"])
    count = len(steps.times)
    made = hold(rig, places(np.tile([.2, -.3, 1.1], (count, 1))), on="chest", chest="chest",
                arms={"left": names["ARMS"]["left"]}, grips={"left": names["GRIPS"]["left"]},
                rotations=steps.rotations, translations=steps.translations)
    assert made.error["left"].max() < 1e-9 and "right_upper" not in made.rotations
