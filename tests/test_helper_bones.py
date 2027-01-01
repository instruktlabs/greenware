"""The helper bones guide: its code runs, its figures are the ones the code gives, and a search for the fault finds it."""
import re
from pathlib import Path

import numpy as np
import pytest

import greenware
from greenware.guide import skill_files
from greenware.motion import Skeleton, deform, rotate
from greenware.motion.correctives import principal_stretches
from greenware.ops.discover import discover
from greenware.retopology import audit_motion

ROOT = Path(__file__).parents[1]
GUIDE = (ROOT / "docs" / "rigging.md").read_text(encoding="utf-8")
SECTION = GUIDE.split("### Keep a deep bend full with helper bones\n")[1].split("\n### ")[0]
BLOCKS = re.findall(r"^```python\n(.*?)^```", SECTION, re.M | re.S)


@pytest.fixture(scope="module")
def shown():
    """What the guide's first block defines."""
    names = {}
    exec(compile(BLOCKS[0], "rigging.md, helper bones", "exec"), names)
    return names


def test_the_shares_sum_to_one_keep_the_mean_turn_and_use_three_bones(shown):
    t = np.linspace(0, 1, 2001)
    w = shown["four_shares"](t)
    assert w.min() >= 0 and (w > 0).sum(axis=1).max() == 3
    assert np.allclose(w.sum(axis=1), 1, atol=1e-12) and np.allclose(w @ [0, 1 / 3, 2 / 3, 1], t, atol=1e-12)
    assert abs(np.diff(w, axis=0)).max() < .002  # no jump where one formula takes over from the next


def test_the_table_holds_for_a_bend_and_for_a_twist(shown):
    rows = re.findall(r"^\| (\d+) degrees \| ([\d.]+) \| ([\d.]+) \|$", SECTION, re.M)
    assert [int(row[0]) for row in rows] == [90, 130, 160]
    for degrees, two, four in rows:
        for axis in ((1, 0, 0), (0, 0, 1)):
            assert shown["kept"](shown["two_bones"], int(degrees), axis).round(2) == float(two)
            assert shown["kept"](shown["four_shares"](shown["t"]), int(degrees), axis).round(2) == float(four)


def _posed(points, weights, degrees):
    elbow = [0, 0, .3]
    rig = Skeleton(("upper", "near", "far", "lower"), (None, "upper", "upper", "upper"), [[0, 0, 0], elbow, elbow, elbow])
    pose = rig.pose({"near": rotate([1, 0, 0], degrees / 3), "far": rotate([1, 0, 0], degrees * 2 / 3),
                     "lower": rotate([1, 0, 0], degrees)})
    return deform(points, np.tile(range(4), (len(points), 1)), weights, pose)


def _tube(rings, sides):
    z, turn = np.meshgrid(np.linspace(0, .6, rings), np.arange(sides) * 2 * np.pi / sides, indexing="ij")
    k = np.arange((rings - 1) * sides)
    side = k // sides * sides + (k + 1) % sides
    return (np.column_stack((.05 * np.cos(turn.ravel()), .05 * np.sin(turn.ravel()), z.ravel())),
            np.vstack((np.column_stack((k, side, side + sides)), np.column_stack((k, side + sides, k + sides)))))


def test_a_cuff_left_on_two_bones_sinks_into_the_sleeve_and_one_with_the_same_shares_does_not(shown):
    sleeve, faces = _tube(61, 48)
    shares, two = shown["four_shares"](shown["t"]), shown["two_bones"]
    skin = _posed(sleeve, shares, 90)
    a, b, c = skin[faces].transpose(1, 0, 2)
    normals = np.zeros_like(skin)
    for corner in faces.T:
        np.add.at(normals, corner, np.cross(b - a, c - a))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    band = abs(sleeve[:, 2] - .3) < .099
    gaps = [((_posed(sleeve * [1.1, 1.1, 1], weights, 90) - skin) * normals).sum(axis=1)[band].min()
            for weights in (two, shares)]
    assert gaps[0] == pytest.approx(-.0097, abs=2e-4) and gaps[1] > 0


def test_a_narrow_hand_over_squeezes_more_triangles_as_the_guide_admits(shown):
    sleeve, faces = _tube(31, 24)
    t = np.clip((sleeve[:, 2] - .25) / .1, 0, 1)
    squeezed = [100 * (principal_stretches(sleeve, _posed(sleeve, weights, 130), faces)[:, 0] < .5).mean()
                for weights in (shown["four_shares"](t), np.column_stack((1 - t, 0 * t, 0 * t, t)))]
    assert squeezed == pytest.approx([3.8, 3.2], abs=.05)


def test_the_program_builds_and_its_clip_drives_the_helpers(workspace):
    program = workspace / "programs" / "elbow.gw.py"
    program.parent.mkdir(exist_ok=True)
    program.write_text("\n".join(BLOCKS[:2]), encoding="utf-8")
    greenware.build(program=str(program), out=str(workspace / "out"), pictures=False)
    asset = greenware.read(str(workspace / "out" / "elbow"))
    part, elbow = asset.parts[0], np.array([0, 0, .3])

    def kept(moment, still=()):
        pose = asset.pose("bend", moment)
        for name in still:  # as in a clip that has no track for them
            pose[[bone.name for bone in asset.bones].index(name)] = np.eye(4)
        posed = deform(part.positions, part.joints, part.weights, pose)
        return (np.linalg.norm(posed - elbow, axis=1) / np.linalg.norm(part.positions - elbow, axis=1)).min()

    assert kept(.6) == pytest.approx(.93, abs=.005)
    assert kept(.45) > .93  # between two keys
    assert kept(.6, still=("near", "far")) < .5
    assert not audit_motion(asset, substeps=4).problems


def test_helpers_left_at_the_clip_s_bend_put_the_skin_out_of_place_by_what_the_guide_says():
    section = GUIDE.split("### Turn the added bones last\n")[1].split("\n### ")[0]
    names = {}
    code = re.findall(r"^```python\n(.*?)^```", section, re.M | re.S)[0]
    exec(compile(code, "rigging.md, added bones", "exec"), names)
    rows = re.findall(r"^\| (\d+) degrees \| (\d+) degrees \| (\d+) mm \|$", section, re.M)
    assert len(rows) == 3
    for clip, solved, out in (map(int, row) for row in rows):
        fresh = names["skin"](solved, solved)
        assert round(1000 * np.linalg.norm(names["skin"](solved, clip) - fresh, axis=1).max()) == out


@pytest.mark.parametrize("query", ["helper bone", "twist bone", "hip collapse", "boot clips through ankle",
                                   "thigh bent off its bone"])
def test_the_words_for_the_fault_lead_to_helper_bones(query):
    assert discover(query=query).model_dump()["matches"][0]["id"] == "technique:helper-bones"


def test_a_thigh_that_bends_backwards_leads_to_the_order_of_the_corrections():
    matches = discover(query="thigh bends backwards after a kick").model_dump()["matches"]
    assert [match["id"] for match in matches[:2]] == ["technique:joint-pose", "technique:helper-bones"]
    pose, helpers = discover(ids=["technique:joint-pose", "technique:helper-bones"]).model_dump()["entries"]
    assert "last correction of the limb" in str(pose) and "solves the limb again" in str(helpers)


def test_the_skills_put_weights_first_then_helpers_then_offsets():
    skill = skill_files("greenware-rig-animate")["SKILL.md"]
    places = [skill.index(text) for text in ("## Set up the bind", "technique:helper-bones", "references/pose-correctives.md")]
    assert places == sorted(places)
    assert "technique:helper-bones" in skill_files("greenware-humanoid")["references/motion.md"]
