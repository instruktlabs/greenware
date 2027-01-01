"""The thigh turns with its knee, the hip check reads a pose, and the guide's figures are the ones its code gives."""
import re
from pathlib import Path

import numpy as np
import pytest

from greenware.guide import skill_files
from greenware.motion import Skeleton, deform, hip_angles, past_range, rotate, trunk_angles, two_bone
from greenware.ops.discover import discover

ROOT = Path(__file__).parents[1]
GUIDE = (ROOT / "docs" / "rigging.md").read_text(encoding="utf-8")
SECTION = GUIDE.split("### Let the thigh turn with the knee\n")[1].split("\n### ")[0]
NAMES = dict(pelvis="hips", thigh="thigh", shin="shin", foot="foot")


def _leg(side=1):
    return Skeleton(("hips", "thigh", "shin", "foot"), (None, "hips", "thigh", "shin"),
                    [[0, 0, 1], [.1 * side, 0, .9], [.1 * side, -.01, .5], [.1 * side, 0, .08]])


def _angles(rig, **turns):
    return hip_angles(rig, rig.pose(turns), **NAMES)


def test_the_guide_runs_and_its_table_is_what_it_gives():
    names = {}
    exec(compile(re.findall(r"^```python\n(.*?)^```", SECTION, re.M | re.S)[0], "rigging.md, knee hinge", "exec"), names)
    rows = re.findall(r"^\| ([a-z ]+) \| (\d+) degrees \| (\d+) degrees \|$", SECTION, re.M)
    assert [row[0] for row in rows] == list(names["MOVES"])
    for move, plain, hinged in rows:
        assert round(abs(names["hip"](move, None).slack)) == int(plain)
        assert round(abs(names["hip"](move, [1, 0, 0]).slack)) == int(hinged) == 0


def test_a_hinge_rolls_both_links_with_the_bend_and_moves_no_joint():
    rng = np.random.default_rng(7)
    for root, goal, pole in rng.normal(size=(200, 3, 3)):
        joint, tip = root + [0, -.02, -.45], root + [0, .01, -.86]
        hinge = np.array([1., 0, 0])
        plain = two_bone(root, joint, tip, target=root + .5 * goal, pole=pole)
        bend = two_bone(root, joint, tip, target=root + .5 * goal, pole=pole, hinge=hinge)
        assert bend.error_m == plain.error_m and bend.fallback == plain.fallback
        for turn in (bend.upper, bend.lower):
            np.testing.assert_allclose(turn.T @ turn, np.eye(3), atol=1e-12)
            assert np.linalg.det(turn) == pytest.approx(1)
        np.testing.assert_allclose(root + bend.upper @ (joint - root), plain.joint, atol=1e-12)
        np.testing.assert_allclose(bend.joint + bend.upper @ bend.lower @ (tip - joint), plain.tip, atol=1e-12)
        # The joint only hinges, and folds back, never forward past straight.
        np.testing.assert_allclose(bend.lower @ hinge, hinge, atol=1e-9)
        assert (bend.lower @ [0, 0, -1.])[1] > -.12


def test_a_painted_line_on_the_thigh_stays_straight_only_with_the_hinge():
    rig, line = _leg(), np.column_stack((np.full(9, .1), np.full(9, -.07), np.linspace(.85, .52, 9)))
    share = np.linspace(0, 1, 9)  # the surface passes from the thigh's roll to the knee's own
    wrung, rolled = [], []
    for hinge in (None, [1, 0, 0]):
        bend = two_bone(*rig.pivots[1:], target=[.15, -.3, .3], pole=[.45, -.8, .6], hinge=hinge)
        slack = _angles(rig, thigh=bend.upper, shin=bend.lower).slack
        knee = bend.upper @ rotate(rig.pivots[2] - rig.pivots[1], slack)
        pose = np.tile(np.eye(4), (2, 1, 1))
        for m, turn in zip(pose, (bend.upper, knee)):
            m[:3, :3], m[:3, 3] = turn, rig.pivots[1] - turn @ rig.pivots[1]
        moved = (deform(line, np.tile([0, 1], (9, 1)), np.column_stack((1 - share, share)), pose) - rig.pivots[1]) @ bend.upper
        around = np.degrees(np.arctan2(moved[:, 0], -moved[:, 1]))
        wrung.append(around.max() - around.min())
        rolled.append(abs(slack))
    assert rolled[0] > 25 and wrung[0] > .8 * rolled[0]
    assert rolled[1] < 1 and wrung[1] < 1


def test_an_elbow_that_hangs_down_folds_forward_about_the_opposite_axis():
    # The guide gives -X for an arm on a figure that faces -Y.
    shoulder, elbow, wrist = np.array([.2, 0, 1.4]), np.array([.2, .01, 1.1]), np.array([.2, 0, .85])
    bend = two_bone(shoulder, elbow, wrist, target=[.2, -.3, 1.3], pole=[.5, .3, 1.1], hinge=[-1, 0, 0])
    np.testing.assert_allclose(bend.lower @ [1., 0, 0], [1, 0, 0], atol=1e-9)
    assert (bend.lower @ [0, 0, -1.])[1] < -.5 and bend.error_m < 1e-9


def test_a_hinge_along_a_link_is_refused():
    with pytest.raises(ValueError, match="across both links"):
        two_bone([0, 0, 1], [0, 0, .5], [0, 0, 0], target=[0, -.2, .3], pole=[0, -1, .5], hinge=[0, 0, 1])


@pytest.mark.parametrize("side", [1, -1])
def test_hip_angles_have_the_same_signs_on_both_legs(side):
    rig = _leg(side)
    fold = rotate([1, 0, 0], 60)
    front = _angles(rig, thigh=rotate([1, 0, 0], -50), shin=fold)
    assert front.forward == pytest.approx(50, abs=2) and abs(front.out) < 1 and abs(front.turn) < 1
    assert _angles(rig, thigh=rotate([1, 0, 0], 30), shin=fold).forward == pytest.approx(-30, abs=2)
    assert _angles(rig, thigh=rotate([0, 1, 0], -40 * side), shin=fold).out == pytest.approx(40, abs=2)
    assert _angles(rig, thigh=rotate([0, 0, 1], 25 * side), shin=fold).turn == pytest.approx(25, abs=1)
    assert _angles(rig).turn is None and _angles(rig).slack is None  # a straight leg shows no turn


# One adult's right leg at its widest in six recorded karate kicks: the thigh's turn in the pelvis as x, y, z, w,
# then the forward, out and turn that the motion lab's own software gave for that frame.
# B0367 version 1, CC0, https://doi.org/10.6084/m9.figshare.12925757.v1
RECORDED = {
    "front, pad": ([-.4706, .2154, -.0278, .8552], [59.6, 23.2, -9.7]),
    "low, pad": ([-.0347, .3561, .0948, .9290], [10.1, 40.9, -15.4]),
    "high, pad": ([-.2545, .4688, -.0188, .8457], [43.8, 53.4, -20.3]),
    "front, air": ([-.6486, .2760, -.0625, .7065], [89.6, 28.1, -17.8]),
    "low, air": ([-.3955, .3835, -.0454, .8334], [57.8, 42.5, -18.0]),
    "high, air": ([-.5096, .4642, -.1433, .7101], [85.2, 53.6, -27.1]),
}


def _turned(x, y, z, w):
    return rotate([x, y, z], 2 * np.degrees(np.arctan2(np.linalg.norm([x, y, z]), w)))


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("kick", RECORDED)
def test_hip_angles_agree_with_a_motion_lab(kick, side):
    (x, y, z, w), lab = RECORDED[kick]
    rig = Skeleton(("hips", "thigh", "shin", "foot"), (None, "hips", "thigh", "shin"),
                   [[0, 0, 1], [.1 * side, 0, .9], [.1 * side, 0, .5], [.1 * side, 0, .08]])
    # The recorded leg is the right one. Its mirror image must read the same on the left.
    thigh = _turned(x, -y * side, -z * side, w)
    read = _angles(rig, hips=rotate([1, 2, 3], 40), thigh=thigh, shin=rotate([1, 0, 0], 70))
    np.testing.assert_allclose([read.forward, read.out, read.turn], lab, atol=.1)
    assert read.slack == pytest.approx(0, abs=1e-6)


def test_a_leg_straight_out_to_the_side_reads_calmly():
    # Forward has no meaning there, so a hair's breadth either way must not swing it from front to back.
    rig, fold = _leg(), rotate([1, 0, 0], 60)
    for wide in (88, 92):
        for ahead in (-3, 3):
            read = _angles(rig, thigh=rotate([1, 0, 0], ahead) @ rotate([0, 1, 0], -wide), shin=fold)
            assert read.out > 84 and abs(read.forward) < 25 and read.turn is None
            assert [line.split()[0] for line in past_range(read)] == ["out"]


@pytest.mark.parametrize("side", [-1, 1])
def test_a_leg_raised_past_level_to_the_side_still_warns(side):
    rig, fold = _leg(side), rotate([1, 0, 0], 60)
    for raised in range(95, 171, 5):
        read = _angles(rig, thigh=rotate([0, 1, 0], -raised * side), shin=fold)
        assert read.out == pytest.approx(180 - raised, abs=2) and past_range(read), raised
    assert read.forward > 175  # out has come back into range, and forward is what gives the pose away


def test_the_pelvis_takes_part_of_a_kick_off_the_hip():
    rig = _leg()
    thigh, fold, tilt = rotate([1, 0, 0], 70), rotate([1, 0, 0], 60), rotate([1, 0, 0], 50)
    level = _angles(rig, thigh=thigh, shin=fold)
    opened = _angles(rig, hips=tilt, thigh=tilt.T @ thigh, shin=fold)
    assert [line.split()[0] for line in past_range(level)] == ["forward"]
    assert opened.forward == pytest.approx(level.forward + 50, abs=.1) and not past_range(opened)
    assert not past_range(level, {"forward": (-80, 115)})


def test_trunk_angles_read_the_chest_against_the_pelvis():
    rig = Skeleton(("hips", "chest"), (None, "hips"), [[0, 0, 1], [0, 0, 1.3]])
    hips = rotate([1, 2, 3], 40)
    turned = trunk_angles(rig, rig.pose({"hips": hips, "chest": rotate([0, 0, 1], 48)}), pelvis="hips", chest="chest")
    bent = trunk_angles(rig, rig.pose({"hips": hips, "chest": rotate([0, 1, 0], 35)}), pelvis="hips", chest="chest")
    assert turned.trunk_turn == pytest.approx(48) and turned.side == pytest.approx(0, abs=1e-6)
    assert abs(bent.side) == pytest.approx(35) and bent.trunk_turn == pytest.approx(0, abs=1e-6)
    assert past_range(turned) == ("trunk_turn 48 degrees, suggested -40 to 40",) and past_range(bent)[0].startswith("side")


@pytest.mark.parametrize("query", ["twisted thigh", "joint limits", "range of motion", "impossible pose", "leg twists in a kick"])
def test_the_words_for_the_fault_lead_to_the_pose_check(query):
    assert discover(query=query).model_dump()["matches"][0]["id"] == "technique:joint-pose"


def test_the_skills_put_the_pose_before_the_skin():
    skill = skill_files("greenware-rig-animate")["SKILL.md"]
    assert skill.index("technique:joint-pose") < skill.index("technique:helper-bones")
    motion = skill_files("greenware-humanoid")["references/motion.md"]
    assert motion.index("technique:joint-pose") < motion.index("technique:helper-bones")
