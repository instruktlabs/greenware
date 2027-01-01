"""Foot travel, catches, free fall and the walk ranges, on clips whose faults are known."""
from pathlib import Path
import re

import numpy as np
import pytest

from greenware.motion import Skeleton, rotate
from greenware.motion.interchange import Rig, performance
from greenware.motion.review import (BODY_PARTS, WALK_RANGE, Stance, beside_walk, body_centre, carried, catches,
                                     foot_travel, free_fall, from_take, joint_bend, places, rebends, touching, turns,
                                     walk_measures)
from greenware.ops.discover import discover

GUIDE = (Path(__file__).resolve().parents[1] / "docs/motion-checks.md").read_text(encoding="utf-8")
SOLE = np.array([[0, .07, 0], [0, -.12, 0], [0, -.19, 0]])  # heel, ball and tip of a foot that faces -Y


def clock(seconds, hz=60):
    return np.arange(round(seconds * hz) + 1) / hz


def planted(t, drift=0.):
    return SOLE + np.outer(t, [0, drift, 0])[:, None]


def rolled(t, drift=0.):
    """Heel down at 20 degrees, flat, then up on the tip to 40 degrees, all in one second."""
    out = []
    for s in t:
        angle, on = (-20 * (1 - s / .15), 0) if s < .15 else (0, 0) if s < .6 else (40 * (s - .6) / .4, 2)
        out.append((SOLE - SOLE[on]) @ rotate([1, 0, 0], angle).T + SOLE[on] + [0, drift * s, 0])
    return np.array(out)


# ---- Feet

def test_a_still_foot_reads_nothing_and_a_slow_drift_reads_all_of_it():
    t = clock(1)
    still, = foot_travel(t, planted(t))
    assert (still.start, still.end, still.travel_mm, still.net_mm, still.most_mm, still.fastest) == (0, 1, 0, 0, 0, 0)
    slow, = foot_travel(t, planted(t, .03))
    assert slow.fastest == pytest.approx(.03)
    assert [slow.travel_mm, slow.net_mm, slow.most_mm] == pytest.approx([30, 30, 30])


def test_a_roll_from_heel_to_toe_is_no_slide_and_hides_none():
    t = clock(1)
    plain, = foot_travel(t, rolled(t))
    assert plain.travel_mm == pytest.approx(0, abs=1e-9) and plain.most_mm < .2 and plain.unread == 0
    slid, = foot_travel(t, rolled(t, .03))
    assert slid.travel_mm == pytest.approx(30, abs=.2) and slid.net_mm == pytest.approx(30, abs=.2)
    lowest = rolled(t)[np.arange(61), rolled(t)[:, :, 2].round(9).argmin(axis=1), 1]
    assert np.ptp(lowest) == pytest.approx(.26)  # following the lowest point would call the roll 26 cm of slide


def test_a_turn_on_the_ball_is_told_from_a_foot_that_walks_sideways():
    t = clock(1)
    spun = np.array([(SOLE - SOLE[1]) @ rotate([0, 0, 1], a).T + SOLE[1] for a in np.linspace(0, 60, 61)])
    pivot, = foot_travel(t, spun)
    assert pivot.travel_mm == pytest.approx(0, abs=1e-9) and pivot.most_mm == pytest.approx(190 * np.pi / 3, rel=1e-3)
    foot, way = [SOLE], 1
    for k in range(60):  # about the heel, then about the tip, and never off the floor
        way, pin = (1, 0) if k // 5 % 2 else (-1, 2)
        foot.append((foot[-1] - foot[-1][pin]) @ rotate([0, 0, 1], 3 * way).T + foot[-1][pin])
    shuffled, = foot_travel(t, foot)
    assert shuffled.travel_mm > 300  # in every single step some point was still


def test_noise_adds_to_the_path_and_not_to_the_net():
    t = clock(1)
    shaken = planted(t) + np.where(np.arange(61) % 2, .0002, 0)[:, None, None] * [1, 0, 0]
    got, = foot_travel(t, shaken)
    assert got.travel_mm == pytest.approx(12) and got.net_mm == pytest.approx(0, abs=1e-9)


def test_stances_gaps_and_cut_ends():
    t = clock(2)
    lift = .1 * np.clip(np.sin(2 * np.pi * (t - .25)), 0, None)  # up from .25 to .75, and from 1.25 to 1.75
    feet = planted(t) + lift[:, None, None] * [0, 0, 1]
    found = foot_travel(t, feet)
    assert [s.whole for s in found] == [False, True, False]
    assert found[1].start == pytest.approx(.75) and found[1].end == pytest.approx(1.25)
    np.testing.assert_array_equal(touching(feet), (lift <= .005))
    on = (t >= .75) & (t <= 1.25)
    hung, = foot_travel(t, feet + [0, 0, .02] + np.outer(t, [0, .1, 0])[:, None], planted=on)
    assert hung.gap_mm == pytest.approx(20) and hung.sink_mm == 0
    assert hung.travel_mm == pytest.approx(50)  # a foot that slides above the floor still slides
    sunk, = foot_travel(t, feet - [0, 0, .01], planted=on)
    assert sunk.sink_mm == pytest.approx(10) and sunk.gap_mm == 0


def test_a_step_with_no_point_down_at_both_ends_is_counted():
    heel, tip = ((SOLE - SOLE[k]) @ rotate([1, 0, 0], a).T + SOLE[k] for k, a in ((0, -20), (2, 20)))
    got, = foot_travel([0, .1, .2], [heel, tip, tip])
    assert got.unread == 1 and got.travel_mm == 0


def test_floors_axes_and_a_walk_in_place():
    t = clock(1)
    steps = np.where(t < .5, 0, .17)
    stair, = foot_travel(t, planted(t) + np.outer(steps, [0, 0, 1])[:, None], floor=steps)
    assert stair.travel_mm == 0 and stair.gap_mm == 0
    back = planted(t, 1.2)  # a foot that faces -Y and moves back under a body that stays
    assert foot_travel(t, back)[0].travel_mm == pytest.approx(1200)
    assert foot_travel(t, back, velocity=[0, -1.2, 0])[0].travel_mm == pytest.approx(0, abs=1e-9)
    upright = planted(t, .03)[:, :, [0, 2, 1]] * [1, 1, -1]  # the same foot as a GLB holds it
    assert foot_travel(t, upright, up=[0, 1, 0])[0].travel_mm == pytest.approx(30)


@pytest.mark.parametrize("change, words", [
    ({"times": [0, .1, .1]}, "sample 2 is not later than sample 1"), ({"times": [0.]}, "has 1 samples and .* needs 2"),
    ({"soles": np.zeros((4, 3, 3))}, r"soles needs an array of shape \(3, n, 3\)"),
    ({"soles": np.full((3, 1, 3), np.nan)}, "soles must be finite"), ({"up": [0, 0, 0]}, "up needs a direction"),
    ({"clearance": 0}, "clearance must be a finite number, above 0"), ({"planted": [1, 1, 0]}, "True or False"),
    ({"floor": [0, 0]}, "floor needs one height, one for each of the 3 samples"),
])
def test_a_foot_that_cannot_be_read_says_why(change, words):
    with pytest.raises(ValueError, match=words):
        foot_travel(**{"times": [0, .1, .2], "soles": np.zeros((3, 2, 3)), **change})


# ---- Catches

def walking(t, false_start=0.):
    """A knee with the small bend that takes the weight and the large one of the swing. Drawn by hand."""
    def bump(at, width, size):
        return size * sum(np.exp(-((t / 1.06 % 1 - at + k) / width) ** 2) for k in (-1, 0, 1))
    return 4 + bump(.14, .07, 14) + bump(.72, .105, 55) + bump(.5, .03, false_start)


def strike(t, at=.5):
    """An elbow that gathers speed for .12 s, stops dead and eases back."""
    u = np.clip((t - at - .05) / .3, 0, 1)
    back = 100 - 100 * u ** 3 * (10 - 15 * u + 6 * u * u)
    return np.where(t <= at, 100 * np.clip((t - at + .12) / .12, 0, 1) ** 2, back)


@pytest.mark.parametrize("hz", [30, 60, 120])
def test_smooth_motion_has_no_catches(hz):
    t = clock(2, hz)
    assert catches(t, {"knee": walking(t), "still": np.zeros(len(t)), "even": 400 * t, "falling": 300 * t ** 2}) == ()


@pytest.mark.parametrize("hz", [60, 120])
def test_a_strike_is_a_snap_and_a_fault_is_a_blip_or_a_jump(hz):
    t = clock(2, hz)
    knee = walking(t)
    knee[hz // 2 + 5] += 4
    knee[3 * hz // 2:] += 5
    found = catches(t, {"elbow": strike(t), "knee": knee})
    assert [(c.name, c.kind, c.sample) for c in found] == [
        ("elbow", "snap", hz // 2), ("knee", "blip", hz // 2 + 5), ("knee", "jump", 3 * hz // 2)]
    snap, blip, jump = found
    assert snap.size == pytest.approx(200 / .12, rel=.1) and snap.unit == "deg/s"
    assert blip.size == pytest.approx(4, abs=.2) and jump.size == pytest.approx(5, abs=.3) and jump.unit == "deg"
    assert str(blip).startswith(f"knee at {t[hz // 2 + 5]:.3f} s: blip of ")
    assert [c.kind for c in catches(t, {"elbow": strike(t), "knee": knee}, leave_out=[.5])] == ["blip", "jump"]
    assert [c.kind for c in catches(t, {"knee": knee}, leave_out=[(1.4, 1.6)])] == ["blip"]


def test_turns_and_places_read_like_angles():
    t = clock(1)
    bent = np.array([rotate([0, 0, 1], 30) @ rotate([1, 0, 0], a) for a in walking(t)])
    assert catches(t, {"shin": bent}) == ()
    bent[30] = bent[30] @ rotate([0, 1, 0], 6)
    got, = catches(t, {"shin": bent})
    assert (got.sample, got.kind) == (30, "blip") and got.size == pytest.approx(6, abs=.1)
    for axis in ([0, 0, 1], [1, 1, 0], [1, -2, 3]):  # half a turn leaves no axis in the usual place
        flipped = np.tile(np.eye(3), (61, 1, 1))
        flipped[30:] = rotate(axis, 180)
        got, = catches(t, {"shin": flipped})
        assert (got.sample, got.kind) == (30, "jump") and got.size == pytest.approx(180)
    hips = np.outer(t, [0, -1.2, 0])
    assert catches(t, {"hips": hips}) == ()
    hips[20:] += [0, 0, .01]
    got, = catches(t, {"hips": hips})
    assert (got.sample, got.kind, got.unit) == (20, "jump", "mm") and got.size == pytest.approx(10)


def test_held_frames_and_even_noise():
    t = clock(2)
    held = np.repeat(walking(clock(2, 30)), 2)[:len(t)]
    assert len([c for c in catches(t, {"knee": held}) if c.kind == "blip"]) > 10
    noise = np.random.default_rng(2).normal(0, .1, (len(t),))
    assert catches(t, {"knee": walking(t) + noise}) == ()


@pytest.mark.parametrize("change, words", [
    ({"times": [0, .1, .2, .3, .4, .6]}, r"samples 4 and 5 are 0\.2 s apart"),
    ({"times": [0, 1, 2]}, "needs 6 or more"),
    ({"tracks": {}}, "tracks must map names"), ({"tracks": {"a": [1, 2]}}, r"track 'a' needs an array of shape \(6,\)"),
    ({"tracks": {"a": np.ones((6, 3, 3))}}, "track 'a' needs proper orthogonal rotations"),
    ({"leave_out": [3]}, "outside the clip's 0.000 to 0.500 s"), ({"leave_out": [(.3, .1)]}, "pairs, in seconds"),
    ({"jump_deg": 0}, "jump_deg must be a finite number, above 0"),
])
def test_tracks_that_cannot_be_read_say_why(change, words):
    with pytest.raises(ValueError, match=words):
        catches(**{"times": np.arange(6) / 10, "tracks": {"a": np.zeros(6)}, **change})


def test_a_knee_that_straightens_again_at_push_off():
    t = clock(3.5)
    steps = [Stance(1.06 * k, 1.06 * k + .64, 0, 0, 0, 0, 0, 0, 0, 0, k > 0) for k in range(4)]
    assert rebends(t, walking(t), steps) == ()  # the small bend that takes the weight is not one
    found = rebends(t, walking(t, 12), steps)
    assert len(found) == 3  # the clip ends before the fourth foot lifts
    assert all(c.kind == "rebend" and 6 < c.size < 9 and c.time == pytest.approx(1.06 * (k + .5), abs=.03)
               for k, c in enumerate(found))
    assert rebends(t, walking(t, 12), steps, least=10) == ()
    with pytest.raises(ValueError, match="bend needs an array"):
        rebends(t, walking(t)[1:], steps)


# ---- Jumps

def figure():
    names, parents, at = ["hips", "head"], [None, "hips"], [[0, 0, .95], [0, 0, 1.6]]
    for side, x in (("left", .1), ("right", -.1)):
        names += [f"{side}_{b}" for b in ("upper_leg", "lower_leg", "foot", "toes", "upper_arm", "lower_arm", "hand")]
        parents += ["hips", *(f"{side}_{b}" for b in ("upper_leg", "lower_leg", "foot")), "hips",
                    *(f"{side}_{b}" for b in ("upper_arm", "lower_arm"))]
        at += [[x, 0, .92], [x, -.01, .49], [x, .01, .08], [x, -.13, .02], [1.9 * x, 0, 1.42], [1.9 * x, 0, 1.13],
               [1.9 * x, -.02, .87]]
    return Skeleton(names, parents, at)


def tuck_jump(rig, t, hip=100, knee=110, arm=0):
    """In the air, with knees and arms drawn up and let down, moved so that the true centre falls freely."""
    def ease(u):
        u = np.clip(u, 0, 1)
        return u ** 3 * (10 - 15 * u + 6 * u * u)
    amount = ease(t / .2) * ease((t[-1] - t) / .2)
    poses = np.array([rig.pose({f"{side}_{b}": rotate([1, 0, 0], a * k) for side in ("left", "right")
                                for b, a in (("upper_leg", -hip), ("lower_leg", knee), ("upper_arm", -arm))})
                      for k in amount])
    arc = np.column_stack((0 * t, -1.5 * t, 1 + 9.81 / 2 * t * (t[-1] - t)))
    poses[:, :, :3, 3] += (arc - body_centre(places(rig, poses)))[:, None]
    return poses


@pytest.mark.parametrize("hz, seconds", [(60, .1), (60, .5), (120, .2)])
def test_a_true_arc_reads_gravity_and_a_level_one_does_not(hz, seconds):
    t = clock(seconds + .4, hz)
    air, s = (t > .2001) & (t < .1999 + seconds), np.clip(t - .2, 0, seconds)
    path = np.column_stack((.5 * t, 0 * t, 1 + 9.81 / 2 * s * (seconds - s)))
    got, = free_fall(t, path, air)
    assert got.off_mm == pytest.approx(0, abs=1e-6) and got.acceleration == pytest.approx(9.81, abs=1e-6)
    assert got.take_off == pytest.approx(.2) and got.landing == pytest.approx(.2 + seconds) and got.samples == air.sum()
    bumped = path.copy()
    bumped[air.argmax()] += [0, 0, .001]
    assert abs(free_fall(t, bumped, air)[0].acceleration - 9.81) == pytest.approx(got.per_mm, rel=1e-3)
    floaty = path.copy()
    floaty[:, 2] = 1 + 2.5 * s * (seconds - s)
    slow, = free_fall(t, floaty, air)
    assert slow.acceleration == pytest.approx(5) and slow.off_mm > 1
    assert free_fall(t, floaty, air, gravity=5)[0].off_mm == pytest.approx(0, abs=1e-6)
    shoved = path + np.outer(s * (seconds - s), [2, 0, 0])
    assert free_fall(t, shoved, air)[0].off_mm > .8  # the fall is right and the path bends to one side


def test_the_pelvis_is_no_stand_in_for_the_centre():
    rig, t = figure(), clock(.5)
    joints, air = places(rig, tuck_jump(rig, t)), np.ones(31, bool)
    centre, = free_fall(t, body_centre(joints), air)
    assert centre.off_mm == pytest.approx(0, abs=1e-6) and centre.take_off is centre.landing is None
    pelvis, = free_fall(t, joints["hips"], air)
    assert pelvis.off_mm == pytest.approx(78.5, abs=.1) and pelvis.acceleration == pytest.approx(5.49, abs=.01)


def test_the_guide_s_numbers_for_the_pelvis_are_the_ones_measured():
    rig, t, air = figure(), clock(.5), np.ones(31, bool)
    rows = re.findall(r"^\| ([^|]+) \| (\d+) mm \| ([\d.]+)(?: m/s²)? \|$", GUIDE, re.M)
    bends = [(0, 0, 170), (20, 35, 0), (45, 60, 0), (100, 110, 0), (100, 110, 170)]
    assert len(rows) == len(bends)
    for (name, off, pull), bend in zip(rows, bends):
        got, = free_fall(t, places(rig, tuck_jump(rig, t, *bend))["hips"], air)
        assert (round(got.off_mm), round(got.acceleration, 1)) == (int(off), float(pull)), name
    joints = places(rig, tuck_jump(rig, t))
    for share in (.8, 1.2):
        parts = [(m * (share if re.search("leg|foot", a[0]) else 1), a, b, c) for m, a, b, c in BODY_PARTS]
        assert 2 < free_fall(t, body_centre(joints, parts), air)[0].off_mm < 3.5


def test_short_flights_give_only_what_they_can():
    t = np.arange(12) / 30
    path, air = np.column_stack((0 * t, 0 * t, -9.81 / 2 * t ** 2)), np.zeros(12, bool)
    air[[1, 2, 4, 5, 6]] = True
    two, three = free_fall(t, path, air)
    assert (two.samples, two.off_mm, two.at, two.acceleration) == (2, None, None, None)
    assert three.samples == 3 and three.off_mm == pytest.approx(0, abs=1e-6)
    assert three.acceleration is three.per_mm is None
    with pytest.raises(ValueError, match="airborne needs True or False"):
        free_fall(t, path, air.astype(int))


def test_the_centre_of_a_body():
    rig = figure()
    still = places(rig, [rig.pose()] * 2)
    got = body_centre(still)
    assert got.shape == (2, 3) and got[0, 0] == pytest.approx(0) and .9 < got[0, 2] < 1.05
    two = [(30, ("a",), ("a",), 0), (10, ("a", "b"), ("b",), .5)]
    np.testing.assert_allclose(body_centre({"a": [[0, 0, 0]], "b": [[4, 0, 0]]}, two), [[.75, 0, 0]])
    del still["left_foot"]
    with pytest.raises(ValueError, match="joints has no 'left_foot'"):
        body_centre(still)
    with pytest.raises(ValueError, match="at least one part"):
        body_centre(still, [])


# ---- A rig, a take and the walk

def test_points_joints_and_turns_follow_the_rig():
    rig = Skeleton(("thigh", "shin", "foot"), (None, "thigh", "shin"), [[0, 0, .9], [0, 0, .5], [0, 0, .1]])
    poses = [rig.pose(), rig.pose({"thigh": rotate([1, 0, 0], 90), "shin": rotate([1, 0, 0], -30)})]
    at = places(rig, poses, {"ankle": "foot", "knee": "shin", "hip": "thigh"})
    np.testing.assert_allclose(joint_bend(at["hip"], at["knee"], at["ankle"]), [0, 30], atol=1e-9)
    np.testing.assert_allclose(turns(rig, poses)["shin"][1], rotate([1, 0, 0], -30), atol=1e-12)
    np.testing.assert_allclose(turns(rig, poses)["foot"][1], np.eye(3), atol=1e-12)
    sole = carried(rig, poses, {"foot": [[0, 0, .1], [0, 0, 0]], "shin": [[0, 0, .5]]})
    assert sole.shape == (2, 3, 3)
    np.testing.assert_allclose(sole[1, [0, 2]], [at["ankle"][1], at["knee"][1]], atol=1e-12)
    with pytest.raises(ValueError, match="'toe' is not a bone of this rig. It has thigh, shin, foot"):
        carried(rig, poses, {"toe": [[0, 0, 0]]})
    with pytest.raises(ValueError, match=r"poses needs an array of shape \(n, 3, 4, 4\)"):
        places(rig, poses[0])
    with pytest.raises(ValueError, match="three separate places"):
        joint_bend(at["hip"], at["hip"], at["ankle"])


def test_a_take_gives_the_same_shapes_whatever_order_its_joints_are_in():
    def quat(axis, degrees):
        half = np.radians(degrees) / 2
        return [*(float(a) for a in np.sin(half) * np.array(axis, float)), float(np.cos(half))]
    joints = [{"name": "tip", "parent": "stem", "translation": [0., .3, 0.], "rotation": quat([1, 0, 0], 10)},
              {"name": "stem", "parent": None, "translation": [0., 1., 0.], "rotation": quat([0, 1, 0], 20)}]
    rig = Rig.model_validate({"schema": "greenware.rig/1", "asset": "stalk", "revision": "1", "source_sha256": "0" * 64,
                              "frame": "glTF_m_Yup_Zfront_xyzw", "skin": 0, "rest_pose": "upright", "joints": joints,
                              "roles": {"root": "stem"}})
    rise = [[0, 1 + .1 * k, 0] for k in range(4)]
    nod = [quat([1, 0, 0], 10 + 9 * k) for k in range(4)]
    take = performance(rig, "grow", hz=30, center=rise, translations={"stem": rise},
                       rotations={"stem": [quat([0, 1, 0], 20)] * 4, "tip": nod})
    skeleton, times, poses = from_take(take)
    assert skeleton.names == ("stem", "tip") and skeleton.parents == (None, "stem")
    np.testing.assert_allclose(times, [0, 1 / 30, 2 / 30, 3 / 30])
    np.testing.assert_allclose(poses[0], [np.eye(4)] * 2, atol=1e-12)
    np.testing.assert_allclose(places(skeleton, poses)["tip"], np.add(rise, [0, .3, 0]), atol=1e-12)
    with pytest.raises(ValueError, match="take needs a Performance, such as read_performance"):
        from_take("walk")
    angle = np.degrees(np.arccos((np.trace(turns(skeleton, poses)["tip"], axis1=1, axis2=2) - 1) / 2))
    np.testing.assert_allclose(angle[1:], [9, 18, 27])


def steady_walk(t, in_place=False, turned=0):
    """Hips that sway 36 mm, rise 36 mm and turn 9 degrees at 1.2 m/s, and a foot that is down for 60% of a second."""
    phase, ahead = 2 * np.pi * t, np.array([0, -1.2, 0])
    middle = np.column_stack((.018 * np.sin(phase), 0 * t, .95 + .018 * np.cos(2 * phase)))
    yaw = np.radians(4.5) * np.cos(phase)
    left = .1 * np.column_stack((np.cos(yaw), np.sin(yaw), 0 * t))
    cycle, u = np.floor(t - .245), (t - .245) % 1
    swing = np.clip((u - .6) / .4, 0, 1)
    along = -1.2 * (cycle + swing ** 2 * (3 - 2 * swing))
    foot = SOLE + np.column_stack((0 * t, along, .1 * np.sin(np.pi * swing)))[:, None]
    hips = np.stack((middle + left, middle - left), axis=1) + np.outer(t, ahead)[:, None]
    if in_place:
        foot, hips = (x - np.outer(t, ahead)[:, None] for x in (foot, hips))
    spin = rotate([0, 0, 1], turned)
    return foot @ spin.T, hips @ spin.T, 5 + 55 * np.exp(-((u - .72) / .1) ** 2), spin @ ahead * in_place


@pytest.mark.parametrize("in_place, turned", [(False, 0), (True, 70)])
def test_a_walk_s_numbers_come_back_out(in_place, turned):
    t = clock(3)
    foot, hips, knee, velocity = steady_walk(t, in_place, turned)
    steps = foot_travel(t, foot, clearance=.001, velocity=velocity)
    assert max(s.travel_mm for s in steps) == pytest.approx(0, abs=1e-6)
    got = walk_measures(t, steps, knee, hips, shoulders=hips, velocity=velocity)
    assert set(got) == set(WALK_RANGE)
    want = {"stride_s": 1, "stride_m": 1.2, "speed_mps": 1.2, "hip_side_mm": 36, "hip_height_mm": 36, "hip_turn_deg": 9,
            "shoulder_turn_deg": 9}
    assert {k: got[k] for k in want} == pytest.approx(want, abs=.01)
    assert got["stance_pct"] == pytest.approx(60, abs=1.7) and got["knee_peak_pct"] == pytest.approx(72, abs=1.7)
    assert got["knee_peak_deg"] == pytest.approx(60, abs=.5)
    assert beside_walk({**got, "stance_pct": 60}) == ()
    if in_place:
        with pytest.raises(ValueError, match="Give velocity for a clip that walks in place"):
            walk_measures(t, steps, knee, hips)


def test_a_walk_outside_the_ranges_is_named_and_the_ranges_are_in_order():
    assert all(low < middle < high for low, middle, high in WALK_RANGE.values())
    line, = beside_walk({"knee_peak_deg": 41, "stride_s": 1.1})
    assert line == "knee_peak_deg 41, most people 50.7 to 65.3, middle 58.5"
    with pytest.raises(ValueError, match="'limp' has no range here"):
        beside_walk({"limp": 1})
    t = clock(1)
    with pytest.raises(ValueError, match="two landings of this foot"):
        walk_measures(t, foot_travel(t, planted(t)), 0 * t, np.zeros((61, 2, 3)))


def test_a_foot_lowered_by_time_takes_as_long_at_every_rate_and_one_lowered_by_picture_does_not():
    section = GUIDE.split("## Bring a raised foot down\n")[1].split("\n## ")[0]
    names = {"np": np, "catches": catches}
    exec(re.findall(r"```python\n(.*?)```", section, re.S)[0], names)
    rows = re.findall(r"^ *\| (\d+) \| ([\d.]+) s \| ([\d.]+) s \|$", section, re.M)
    assert [int(row[0]) for row in rows] == [20, 60, 144]
    for hz, by_picture, by_time in rows:
        fall = names["come_down"](.9, int(hz))
        assert abs(np.diff(fall)).max() * int(hz) <= 3.6 + 1e-9 and fall[-1] == 0
        assert round((len(fall) - 1) / int(hz), 2) == float(by_time)
        assert round(.9 / .06 / int(hz), 2) == float(by_picture)


@pytest.mark.parametrize("query", ["foot snaps to the floor", "foot teleports", "plant a foot"])
def test_the_words_for_a_foot_that_jumps_lead_here(query):
    assert discover(query=query).model_dump()["matches"][0]["id"] == "technique:motion-checks"


def test_the_guide_s_examples_print_what_it_says_and_its_table_is_the_one_shipped(capsys):
    names: dict = {}
    for block in re.findall(r"```python\n(.*?)```", GUIDE, re.S):
        exec(block, names)
    assert capsys.readouterr().out == "".join(re.findall(r"```text\n(.*?)```", GUIDE, re.S))
    rows = re.findall(r"^\| `(\w+)`[^|]* \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$", GUIDE, re.M)
    assert {name: tuple(map(float, row)) for name, *row in rows} == WALK_RANGE
