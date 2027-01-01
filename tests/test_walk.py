"""A walk measured on its finished poses: planted soles, the pelvis's reach, the knees, the loop and the refusals."""
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from greenware.bundle.runtime import pack_glb
from greenware.bundle.skin import matrix
from greenware.draw.bones import bone_frames
from greenware.motion import Skeleton, review
from greenware.motion.interchange import animated_glb, bind_rig
from greenware.motion.walk import Leg, joint_tracks, walk
from greenware.record import PartsRecord

PAGE = (Path(__file__).resolve().parents[1] / "docs" / "walking-and-holding.md").read_text(encoding="utf-8")
BODIES = {"short": dict(hip=.55), "tall": dict(hip=1.12), "wide": dict(hip=.85, apart=.3, splay=.05),
          "stiff feet": dict(toes=False), "toes out": dict(out=15.)}
# The page's table: step, speed, sink and deepest knee bend, for hips 0.92 m high.
TABLE = [tuple(map(float, row)) for row in
         re.findall(r"^\| (0\.\d\d) m \| (\d\.\d\d) m/s \| (\d+) mm \| (\d+) degrees \|$", PAGE, re.M)]
STEPS = [row[0] / .92 for row in TABLE]  # as shares of the height of the hips, so that they suit every figure


def figure(hip=.93, apart=.18, splay=0., toes=True, out=0.):
    """Hips, spine and two legs, facing -Y. `splay` sets the feet wider than the hips, `out` turns them out."""
    size = hip / .93
    names, parents, pivots, legs = ["hips", "spine"], [None, "hips"], [[0, 0, hip + .02], [0, 0, hip + .15]], {}
    for side, s in (("left", 1), ("right", -1)):
        top = s * apart / 2
        foot = np.array([top + s * splay, 0., 0.])
        ahead = np.array([s * np.sin(np.radians(out)), -np.cos(np.radians(out)), 0.]) * size
        thigh, shin, ankle, ball = (f"{side}_{name}" for name in ("thigh", "shin", "foot", "toes"))
        names += [thigh, shin, ankle, ball]
        parents += ["hips", thigh, shin, ankle]
        pivots += [[top, 0, hip], [(top + foot[0]) / 2, -.006, .505 * hip], foot + [0, 0, .085 * size],
                   foot + .13 * ahead + [0, 0, .02 * size]]
        legs[side] = Leg(thigh, shin, ankle, tuple(foot - .05 * ahead), tuple(foot + (.2 if toes else .13) * ahead),
                         ball if toes else None)
    return Skeleton(names, parents, pivots), legs


def turns(quaternions):
    x, y, z, w = np.asarray(quaternions).T
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), axis=1).reshape(-1, 3, 3)


def posed(rig, rotations, translations, ahead=None):
    """Every bone's matrix at every tick, moved along by `ahead`."""
    rotations = {name: turns(q) for name, q in rotations.items()}
    out = np.stack([rig.pose({k: v[i] for k, v in rotations.items()}, {k: v[i] for k, v in translations.items()})
                    for i in range(len(next(iter(rotations.values()))))])
    if ahead is not None:
        out[:, :, :3, 3] += ahead[:, None]
    return out


def seen(rig, poses, bone, point):
    m = poses[:, rig.names.index(bone)]
    return m[:, :3, :3] @ np.asarray(point, float) + m[:, :3, 3]


def joint(rig, poses, bone):
    return seen(rig, poses, bone, rig.pivots[rig.names.index(bone)])


def bends(rig, poses, leg):
    """The knee's bend in degrees, from the three joints alone."""
    hip, knee, ankle = (joint(rig, poses, name) for name in (leg.thigh, leg.shin, leg.foot))
    a, b = knee - hip, ankle - knee
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1)))


def soles(leg):
    return {"heel": (leg.foot, leg.heel), "toe": (leg.toes or leg.foot, leg.toe)}


def slip(track, down):
    """The path a point travels while it is down, in metres. Both ends of an interval must be down for it to count."""
    return np.linalg.norm(np.diff(track, axis=0), axis=1)[down[1:] & down[:-1]].sum()


def walked(rig, legs, **controls):
    made = walk(rig, pelvis="hips", trunk="spine", **legs, **controls)
    return made, posed(rig, made.rotations, made.translations, made.phase[:, None] * made.travel)


@pytest.mark.parametrize("body", BODIES)
def test_planted_soles_stay_on_their_marks(body):
    rig, legs = figure(**BODIES[body])
    made, poses = walked(rig, legs)
    for side, leg in legs.items():
        for name, (bone, point) in soles(leg).items():
            track, down = seen(rig, poses, bone, point), made.contacts[f"{side}_{name}"] == 1
            assert slip(track, down) < 1e-9
            np.testing.assert_allclose(track[down, 2], 0, atol=1e-9)
            assert track[:, 2].min() > -2e-5  # and no sole dips under the floor in the air
            assert track[~down, 2].max() > .03 * rig.pivots[0, 2]
        # The next mark of the same foot is two steps on.
        heel = seen(rig, poses, leg.foot, leg.heel)
        down = made.contacts[f"{side}_heel"] == 1
        if side == "left":
            np.testing.assert_allclose(heel[-1] - heel[0], made.travel, atol=1e-9)
        assert down[0] == (side == "left")


def test_the_same_measure_catches_a_foot_that_slides():
    rig, legs = figure()
    made, _ = walked(rig, legs)
    late = made.phase[:, None] * made.travel * 1.05  # the figure moves 5% too fast for its clip
    poses = posed(rig, made.rotations, made.translations, late)
    down = made.contacts["left_toe"] == 1
    assert slip(seen(rig, poses, *soles(legs["left"])["toe"]), down) == pytest.approx(
        .05 * np.linalg.norm(made.travel) * (down[1:] & down[:-1]).sum() / (len(down) - 1))


@pytest.mark.parametrize("body", BODIES)
def test_the_foot_rolls_from_heel_to_toe(body):
    rig, legs = figure(**BODIES[body])
    made, poses = walked(rig, legs)
    leg = legs["left"]
    heel, toe = (seen(rig, poses, *soles(leg)[name])[:-1, 2] for name in ("heel", "toe"))
    at = made.phase[:-1]
    assert heel[0] == pytest.approx(0, abs=1e-9) and toe[0] > .01 * rig.pivots[0, 2]  # the heel lands first
    flat = (at > .09) & (at < .39)
    assert np.abs(heel[flat]).max() < 1e-9 and np.abs(toe[flat]).max() < 1e-9
    leaving = (at > .42) & (at < .59)
    assert (np.diff(heel[leaving]) > 0).all() and np.abs(toe[leaving]).max() < 1e-9  # then the heel leaves first
    ball = leg.toe if leg.toes is None else rig.pivots[rig.names.index(leg.toes)]
    length = np.linalg.norm(np.subtract(ball, leg.heel))
    assert heel[at <= .6].max() == pytest.approx(length * np.sin(np.radians(56)), rel=.25)


def test_a_foot_that_turns_out_rolls_along_its_own_length():
    """Both front corners of a stiff sole stay down as the heel rises. Rolled straight ahead, one would sink."""
    rig, legs = figure(toes=False, out=20.)
    made, poses = walked(rig, legs)
    for side, leg in legs.items():
        along = np.subtract(leg.toe, leg.heel)
        beside = .04 * np.cross(along, (0, 0, 1)) / np.linalg.norm(along)
        for corner in (np.add(leg.toe, beside), np.subtract(leg.toe, beside)):
            down = made.contacts[f"{side}_toe"] == 1
            np.testing.assert_allclose(seen(rig, poses, leg.foot, corner)[down, 2], 0, atol=1e-9)


@pytest.mark.parametrize("body", BODIES)
def test_the_pelvis_stays_within_both_legs_and_no_knee_snaps(body):
    rig, legs = figure(**BODIES[body])
    made, poses = walked(rig, legs)
    for side, leg in legs.items():
        bend = bends(rig, poses, leg)
        np.testing.assert_allclose(bend, made.knees[side], atol=1e-6)
        assert bend.min() > 5.99 and 45 < bend.max() < 75
        loop = np.concatenate((bend, bend[1:3])) * len(bend) / 67  # the same measure at any pace
        assert np.abs(np.diff(loop)).max() < 8 and np.abs(np.diff(loop, n=2)).max() < 4.5
        # From push-off the knee folds once and opens once. It gives a few degrees again just before the heel lands.
        own = np.roll(bend[:-1], 0 if side == "left" else len(bend) // 2)
        most = int(own.argmax())
        folds, opens = own[int(.56 * len(own)):most + 1], own[most:]
        assert (np.maximum.accumulate(folds) - folds).max() < 1
        assert (opens - np.minimum.accumulate(opens)).max() < 4


def pitches(rig, poses, leg):
    """How far the heel is up, for the foot and for the toes, in degrees from flat. Past 90 the sole faces up."""
    ball = rig.pivots[rig.names.index(leg.toes)] if leg.toes else np.array(leg.toe)
    way = np.subtract(leg.toe, leg.heel) / np.linalg.norm(np.subtract(leg.toe, leg.heel))
    ball, out = ball * (1, 1, 0), []
    for bone, back, front in ((leg.foot, leg.heel, ball), (leg.toes or leg.foot, ball, leg.toe)):
        if np.allclose(back, front):  # a stiff foot has no toes of its own
            back = leg.heel
        line = seen(rig, poses, bone, front) - seen(rig, poses, bone, back)
        out.append(np.degrees(np.arctan2(-line[:, 2], line @ way)))
    return out


@pytest.mark.parametrize("share", STEPS)
@pytest.mark.parametrize("body", ["plain", *BODIES])
def test_the_free_foot_tips_a_little_past_its_push_off_and_then_levels(body, share):
    rig, legs = figure(**BODIES.get(body, {}))
    made, poses = walked(rig, legs, step=share * (rig.pivots[0, 2] - .02))
    foot, toes = (pitch[:-1] for pitch in pitches(rig, poses, legs["left"]))
    at, easy = made.phase[:-1], min(share / .7, 1)  # the defaults are 56 and 18 degrees, and less for a short step
    assert 56 * easy < foot.max() < 56 * easy + 20 and .6 < at[foot.argmax()] < .7
    assert 18 * easy < -foot.min() < 18 * easy + 10
    assert (foot - toes).max() < 56 * easy + 20 and np.abs(foot - toes)[at >= .8].max() < 15


@pytest.mark.parametrize("share", STEPS)
@pytest.mark.parametrize("body", ["plain", *BODIES])
def test_a_review_of_two_loops_finds_nothing(body, share):
    rig, legs = figure(**BODIES.get(body, {}))
    # Short legs step quicker. At 60 samples a second their longest step gets 25, too few to judge: single ticks of the
    # shin are listed, and none at 72, 120 or 240.
    hz = 72 if body == "short" and share == max(STEPS) else 60
    made = walk(rig, pelvis="hips", trunk="spine", **legs, step=share * (rig.pivots[0, 2] - .02), hz=hz)
    count = len(made.times) - 1
    twice = np.r_[np.arange(count), np.arange(count + 1)]
    times = np.arange(2 * count + 1) / hz
    poses = posed(rig, {k: q[twice] for k, q in made.rotations.items()},
                  {k: v[twice] for k, v in made.translations.items()})
    tracks = {**review.turns(rig, poses), **{f"{k} place": v for k, v in review.places(rig, poses).items()}}
    assert review.catches(times, tracks) == ()
    tracks["left_foot place"][count] += .01
    assert review.catches(times, tracks)  # and it does look at the seam
    for side, leg in legs.items():
        ball = rig.pivots[rig.names.index(leg.toes)] * (1, 1, 0) if leg.toes else leg.toe
        front = leg.toes or leg.foot
        sole = np.stack([seen(rig, poses, *pair) for pair in ((leg.foot, leg.heel), (front, ball), (front, leg.toe))],
                        axis=1)
        down = np.maximum(made.contacts[f"{side}_heel"], made.contacts[f"{side}_toe"])[twice] == 1
        stances = review.foot_travel(times, sole, planted=down, velocity=made.travel / made.times[-1])
        assert len(stances) >= 2 and max(stance.travel_mm for stance in stances) < .1
        assert review.rebends(times, bends(rig, poses, leg), stances) == ()


@pytest.mark.parametrize("body", ["plain", *BODIES])
def test_a_plain_walk_folds_the_free_knee_as_people_do(body):
    rig, legs = figure(**BODIES.get(body, {}))
    made, poses = walked(rig, legs)
    bend = bends(rig, poses, legs["left"])[:-1]
    assert 50 < bend.max() < 65 and .7 < bend.argmax() / len(bend) < .78


@pytest.mark.parametrize("controls", [{"strike": 0}, {"strike": 40}, {"push": 20}, {"push": 75}, {"width": .4}])
def test_an_unusual_foot_still_clears_the_floor_and_does_not_tip_over(controls):
    rig, legs = figure()
    made, poses = walked(rig, legs, **controls)
    foot, _ = pitches(rig, poses, legs["left"])
    assert -controls.get("strike", 18) - 10 < foot.min() and foot.max() < controls.get("push", 56) + 20
    assert made.knees["left"].min() > 5.99 and made.knees["left"].max() < 80
    for bone, point in soles(legs["left"]).values():
        assert seen(rig, poses, bone, point)[:, 2].min() > -2e-5


def test_a_pelvis_held_higher_would_lose_a_foot():
    """The height is the highest that works: the reach is used up at some moment, and is never passed."""
    rig, legs = figure()
    made, poses = walked(rig, legs)
    spare = []
    for leg in legs.values():
        hip, ankle = (joint(rig, poses, name) for name in (leg.thigh, leg.foot))
        a, b = (np.linalg.norm(np.subtract(*(rig.pivots[rig.names.index(n)] for n in pair)))
                for pair in ((leg.thigh, leg.shin), (leg.shin, leg.foot)))
        longest = np.sqrt(a * a + b * b + 2 * a * b * np.cos(np.radians(6)))
        spare.append(longest - np.linalg.norm(hip - ankle, axis=1))
    assert -1e-6 < np.min(spare) < 2e-4


@pytest.mark.parametrize("controls", [{}, {"step": .3, "pace": 60}, {"step": .74}, {"hz": 30}, {"width": 0.},
                                      {"bend": 15}])
def test_the_loop_closes_exactly(controls):
    rig, legs = figure()
    made, _ = walked(rig, legs, **controls)
    for tracks in (made.rotations, made.translations, made.contacts, made.knees):
        for rows in tracks.values():
            assert len(rows) == len(made.times) and np.array_equal(rows[0], rows[-1])
    for rows in (*made.rotations.values(), *made.translations.values()):  # no remainders that differ between systems
        assert not ((rows != 0) & (np.abs(rows) < 1e-12)).any()
    # The speed carries across the seam as well: no step there is out of line with its neighbours.
    hips = np.vstack((made.translations["hips"][-4:-1], made.translations["hips"][:4]))
    assert np.abs(np.diff(hips, n=3, axis=0)).max() < 3 * np.abs(np.diff(made.translations["hips"], n=3, axis=0)).max()
    assert (len(made.times) - 1) % 2 == 0 and made.phase[[0, -1]].tolist() == [0, 1]
    np.testing.assert_allclose(made.travel, [0, -2 * made.step, 0], atol=1e-12)
    assert made.speed == pytest.approx(2 * made.step / made.times[-1])


def test_the_right_leg_does_what_the_left_did_half_a_loop_before():
    rig, legs = figure()
    made, _ = walked(rig, legs)
    half = len(made.times) // 2
    np.testing.assert_allclose(np.roll(made.knees["left"][:-1], half), made.knees["right"][:-1], atol=1e-9)


def test_the_pelvis_and_chest_do_what_the_controls_say():
    rig, legs = figure()
    made, poses = walked(rig, legs, sway=.03, drop=6., turn=8., bounce=.01)
    assert np.abs(made.translations["hips"][:, 0]).max() == pytest.approx(.03, rel=.01)
    assert np.ptp(made.translations["hips"][:, 2]) == pytest.approx(.02, rel=.01)
    left, right = (joint(rig, poses, f"{s}_thigh") for s in ("left", "right"))
    quarter = len(made.times) // 4  # the left foot is loaded, so the pelvis is to the left and the right hip is down
    assert made.translations["hips"][quarter, 0] > .02
    assert np.degrees(np.arcsin((left - right)[quarter, 2] / .18)) == pytest.approx(6, abs=.1)
    assert (left - right)[0, 1] == pytest.approx(-.18 * np.sin(np.radians(8)), rel=.01)  # the left hip leads its foot
    np.testing.assert_allclose(poses[:, 1, :3, :3], np.tile(np.eye(3), (len(poses), 1, 1)), atol=1e-12)


@pytest.mark.parametrize("knee", [.3, .7])
def test_a_long_thigh_or_a_long_shin_still_gets_the_bend_it_was_planned(knee):
    rig, legs = figure()
    pivots = rig.pivots.copy()
    pivots[[rig.names.index("left_shin"), rig.names.index("right_shin")], 2] = knee
    rig = Skeleton(rig.names, rig.parents, pivots)
    made, poses = walked(rig, legs)
    for side, leg in legs.items():
        np.testing.assert_allclose(bends(rig, poses, leg), made.knees[side], atol=1e-6)
        assert made.knees[side].max() < 150


def test_between_the_samples_a_planted_sole_drifts_by_as_much_as_the_page_says():
    said = re.search(r"([\d.]+) mm at 60 samples a second and ([\d.]+) mm at 30", PAGE)
    for hz, most in zip((60, 30), map(float, said.groups())):
        found = []
        for hip in (.55, .93, 1.12):
            rig, legs = figure(hip=hip)
            made, _ = walked(rig, legs, hz=hz)
            count = len(made.times) - 1
            at = np.arange(8 * count + 1) / 8
            left = np.minimum(at.astype(int), count - 1)
            share = (at - left)[:, None]
            # A player's blend: straight for a shift, and the short way round for a turn.
            shifts = {k: v[left] * (1 - share) + v[left + 1] * share for k, v in made.translations.items()}
            spins = {}
            for name, q in made.rotations.items():
                a, b = q[left], q[left + 1]
                angle = np.arccos(np.clip((a * b).sum(axis=1, keepdims=True), -1, 1))
                near = angle < 1e-9
                size = np.where(near, 1, np.sin(angle))
                spins[name] = (np.where(near, 1 - share, np.sin((1 - share) * angle) / size) * a
                               + np.where(near, share, np.sin(share * angle) / size) * b)
            phase = at / count
            poses = posed(rig, spins, shifts, phase[:, None] * made.travel)
            for name, (bone, point) in soles(legs["left"]).items():
                track = seen(rig, poses, bone, point)
                home = track[np.argmin(np.abs(phase - .2))]
                down = phase <= .4 if name == "heel" else (phase >= .08) & (phase <= .6)
                found.append(1000 * np.linalg.norm(track[down] - home, axis=1).max())
        assert max(found) <= most and max(found) > .8 * most


def test_another_up_and_front_give_the_same_walk():
    rig, legs = figure()
    onto = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])  # +Y up, front +Z
    there = Skeleton(rig.names, rig.parents, rig.pivots @ onto.T)
    moved = {s: replace(g, heel=tuple(onto @ g.heel), toe=tuple(onto @ g.toe)) for s, g in legs.items()}
    one = walk(rig, pelvis="hips", **legs)
    two = walk(there, pelvis="hips", front=(0, 0, 1), up=(0, 1, 0), **moved)
    np.testing.assert_allclose(two.travel, onto @ one.travel, atol=1e-12)
    for name, q in one.rotations.items():
        np.testing.assert_allclose(two.rotations[name][:, :3], q[:, :3] @ onto.T, atol=1e-9)


@pytest.mark.parametrize("controls, said", [
    ({"step": 1.2}, r"Use a step of 0\.\d\d m or less"),
    ({"step": 3.}, "is a run for hips 0.93 m high"),
    ({"pace": 400}, "is a run"),
    ({"pace": 400, "step": .3, "hz": 30}, "Give hz=54 or more"),
    ({"width": 1.9}, r"at any step\. Bring width"),
    ({"step": 0}, "step must be a finite number, above 0"),
    ({"lift": .5}, r"the left knee would fold by \d+ degrees .* Lower lift"),
    ({"bend": 0}, "bend must be a finite number, 2 or more"),
    ({"strike": 60}, "strike must be a finite number"),
    ({"front": (0, 1, 0)}, "not on the figure's left"),
    ({"front": (0, 0, 1)}, "at right angles"),
    ({"trunk": "left_shin"}, "is a bone of the legs"),
    ({"trunk": "tail"}, "'tail' is not a bone of this rig")])
def test_a_walk_that_cannot_work_says_what_to_change(controls, said):
    rig, legs = figure()
    with pytest.raises(ValueError, match=said):
        walk(rig, pelvis="hips", **legs, **controls)


@pytest.mark.parametrize("change, said", [
    ({"heel": (.09, .05, .03)}, "the left sole is 30 mm off the floor"),
    ({"heel": (.09, -.3, 0)}, "must run forward from its heel"),
    ({"heel": (.09, .05)}, "left heel needs an array"),
    ({"shin": "right_shin"}, "'right_shin' does not hang from 'left_thigh'"),
    ({"foot": "left_hoof"}, "'left_hoof' is not a bone")])
def test_a_leg_that_is_described_wrongly_is_refused(change, said):
    rig, legs = figure()
    with pytest.raises(ValueError, match=said):
        walk(rig, pelvis="hips", left=replace(legs["left"], **change), right=legs["right"])


def test_a_step_too_long_for_the_legs_names_the_longest_one():
    names = {"__name__": "porter"}
    exec(compile(re.search(r"^```python\n(.*?)^```", PAGE, re.M | re.S)[1], "walking-and-holding.md", "exec"), names)
    with pytest.raises(ValueError, match=r"0\.90 m is over 0\.8 of the height .* Use a step of") as said:
        walk(names["RIG"], pelvis="hips", **names["LEGS"], step=.9)
    most = float(re.search(r"Use a step of ([\d.]+) m or less", str(said.value))[1])
    assert most == max(TABLE)[0] == float(re.search(r"the longest step is ([\d.]+) m", PAGE)[1])


def test_the_step_it_suggests_works():
    rig, legs = figure()
    with pytest.raises(ValueError) as said:
        walk(rig, pelvis="hips", **legs, step=1.2)
    most = float(re.search(r"Use a step of ([\d.]+) m", str(said.value))[1])
    assert walk(rig, pelvis="hips", **legs, step=most).step == most
    with pytest.raises(ValueError, match="Use a step of"):
        walk(rig, pelvis="hips", **legs, step=most + .02)


def tilted_glb(rig):
    """The rig as a GLB whose joints rest at odd angles, and each joint's rest place in the GLB."""
    up = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])
    rng = np.random.default_rng(4)
    nodes, rest = [], {}
    for name, parent, pivot in zip(rig.names, rig.parents, rig.pivots):
        q = rng.normal(size=4)
        rest[name] = matrix(up @ pivot, q / np.linalg.norm(q))
        local = np.linalg.inv(rest[parent]) @ rest[name] if parent else rest[name]
        w = np.sqrt(max(1 + np.trace(local[:3, :3]), 0)) / 2
        r = local[:3, :3]
        turn = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (4 * w)
        nodes.append({"name": name, "translation": local[:3, 3].tolist(), "rotation": [*turn.tolist(), float(w)]})
    for i, parent in enumerate(rig.parents):
        if parent:
            nodes[rig.names.index(parent)].setdefault("children", []).append(i)
    return pack_glb({"asset": {"version": "2.0"}, "buffers": [{"byteLength": 3}], "nodes": nodes,
                     "skins": [{"joints": list(range(len(nodes)))}]}, b"ABC"), rest, up


def test_an_exported_rig_takes_the_same_motion():
    rig, legs = figure()
    made, _ = walked(rig, legs)
    source, rest, up = tilted_glb(rig)
    bound = bind_rig(source, asset="walker", revision="1", rest_pose="standing")
    names = {"rig": bound, "steps": made}
    page = re.search(r"^```python\n(from greenware.motion.interchange.*?)^```", PAGE, re.M | re.S)[1]
    exec(compile(page, "walking-and-holding.md, exported rig", "exec"), names)
    tracks, take = names["tracks"], names["take"]
    assert animated_glb(source, take) != source
    assert take.at(0)["contacts"]["left_heel"] == 1 and take.at(0)["contacts"]["left_toe"] == 0
    still = {joint.name: joint for joint in bound.joints}
    poses = posed(rig, made.rotations, made.translations)
    for tick in (0, 9, 31):
        world = {}
        for name, parent in zip(rig.names, rig.parents):
            local = matrix(tracks["translations"].get(name, [still[name].translation] * 99)[tick],
                           tracks["rotations"].get(name, [still[name].rotation] * 99)[tick])
            world[name] = world[parent] @ local if parent else local
            # The same point of the body ends in the same place whichever way the motion is stored.
            np.testing.assert_allclose(world[name][:3, 3], up @ joint(rig, poses[[tick]], name)[0], atol=1e-6)
            np.testing.assert_allclose(world[name][:3, :3] @ rest[name][:3, :3].T,
                                       up @ poses[tick, rig.names.index(name), :3, :3] @ up.T, atol=1e-6)


def test_joint_tracks_refuses_what_it_cannot_place():
    rig, _ = figure()
    bound = bind_rig(tilted_glb(rig)[0], asset="walker", revision="1", rest_pose="standing")
    still = np.tile([0., 0., 0., 1.], (4, 1))
    assert set(joint_tracks(bound, {"spine": still})["translations"]) == {"hips"}
    with pytest.raises(ValueError, match="'tail', which is not a joint"):
        joint_tracks(bound, {"tail": still})
    with pytest.raises(ValueError, match="one value per tick"):
        joint_tracks(bound, {"spine": still, "hips": still[:3]})
    with pytest.raises(ValueError, match="quaternion of length 0"):
        joint_tracks(bound, {"spine": 0 * still})


def test_the_page_and_its_program_agree():
    blocks = re.findall(r"^```python\n(.*?)^```", PAGE, re.M | re.S)
    names = {"__name__": "porter"}
    exec(compile(blocks[0], "walking-and-holding.md, porter", "exec"), names)
    rig, legs = names["RIG"], names["LEGS"]
    record = PartsRecord.model_validate(names["build"]({}).to_record(source="porter.gw.py", params={}))
    assert [clip.name for clip in record.clips] == ["walk", "carry", "hand_over"]
    frames = bone_frames(record)  # the asset's own bones are the ones the motion was worked out on
    for name, pivot in zip(rig.names, rig.pivots):
        np.testing.assert_allclose(frames[name][:3, 3], pivot, atol=1e-9)
    assert len(TABLE) == 4
    for step, speed, sink, deepest in TABLE:
        made = walk(rig, pelvis="hips", trunk="chest", **legs, step=step)
        assert made.speed == pytest.approx(speed, abs=.0051)
        assert 1000 * made.sink == pytest.approx(sink, abs=.51)
        assert made.knees["left"].max() == pytest.approx(deepest, abs=.51)
    # Each arm swings back while the leg on its own side is ahead.
    steps = names["stroll"]()
    poses = posed(rig, steps.rotations, steps.translations)
    for side, tick in (("left", 0), ("right", len(steps.times) // 2)):
        hand, foot = (joint(rig, poses, f"{side}_{bone}") for bone in ("hand", "foot"))
        assert foot[tick, 1] < -.2 and hand[tick, 1] > .1
