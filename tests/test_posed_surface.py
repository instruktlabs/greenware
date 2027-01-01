"""What a pose does to a dressed body: volume, new crossings, inside-out cloth, drift, and the bones at fault."""
import re
from pathlib import Path

import numpy as np
import pytest

from greenware.measure import posed as posed_module
from greenware.measure.posed import cloth_drift, inside_out, new_crossings, posed_volume, pulled_apart
from greenware.motion import Skeleton, deform, rotate
from greenware.motion.correctives import principal_stretches
from greenware.motion.shares import turn_shares
from greenware.ops.discover import discover

GUIDE = (Path(__file__).parents[1] / "docs" / "pose-correctives.md").read_text(encoding="utf-8")
SIDES, RINGS = 32, 41
SECTION = SIDES / 2 * np.sin(2 * np.pi / SIDES) * .05 ** 2  # the area of a 32-sided ring of 5 cm


def box(size, at=(0, 0, 0)):
    corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return corners * size + at, faces


def together(*bodies):
    counts = np.cumsum([0] + [len(points) for points, _ in bodies])
    return np.vstack([p for p, _ in bodies]), np.vstack([f + n for (_, f), n in zip(bodies, counts)])


def limb(radius=.05):
    """An open tube from 0 to .6 m, with a ring every 15 mm."""
    z, around = np.meshgrid(np.linspace(0, .6, RINGS), np.arange(SIDES) * 2 * np.pi / SIDES, indexing="ij")
    k = np.arange((RINGS - 1) * SIDES)
    side = k // SIDES * SIDES + (k + 1) % SIDES
    return (np.column_stack((radius * np.cos(around.ravel()), radius * np.sin(around.ravel()), z.ravel())),
            np.vstack((np.column_stack((k, side, side + SIDES)), np.column_stack((k, side + SIDES, k + SIDES)))))


def elbow(points, degrees, steps, axis=(1, 0, 0)):
    """The tube bent or twisted at .3 m, handed over between .2 and .4."""
    bones = ["upper", *(f"b{i}" for i in range(1, steps + 1))]
    rig = Skeleton(bones, (None, *["upper"] * steps), [[0, 0, .3]] * (steps + 1))
    pose = rig.pose({f"b{i}": rotate(axis, degrees * i / steps) for i in range(1, steps + 1)})
    shares = turn_shares((points[:, 2] - .2) / .2, steps)
    return deform(points, np.tile(range(steps + 1), (len(points), 1)), shares, pose)


# Volume

def test_a_closed_body_keeps_what_its_scale_says_and_a_move_keeps_all():
    points, faces = box((.1, .2, .3))
    moved = posed_volume(points, points @ rotate([1, 2, 3], 50).T + [1, 2, 3], faces)
    assert moved.rest == pytest.approx(.006) and moved.kept == pytest.approx(1)
    assert (moved.cuts, moved.cut_change, moved.seam) == (0, 0, 0)
    assert posed_volume(points, points * [1, 1, .8], faces).kept == pytest.approx(.8)
    assert posed_volume(points, points * [-1, 1, 1], faces).kept == pytest.approx(-1)  # turned inside out


def test_a_region_of_an_open_limb_is_closed_at_its_rims():
    points, faces = limb()
    region = abs(points[:, 2] - .3) < .1501  # rings from .15 to .45
    still = posed_volume(points, points @ rotate([0, 1, 1], 70).T - 2, faces, region=region)
    assert still.rest == pytest.approx(SECTION * .3) and still.kept == pytest.approx(1)
    assert still.cuts == 2 and still.cut_change == pytest.approx(0, abs=1e-9)
    thin = posed_volume(points, points * [.5, .5, 1], faces, region=region)
    assert thin.kept == pytest.approx(.25) and thin.cut_change == pytest.approx(.5)  # the cut itself has changed


@pytest.mark.parametrize("steps, kept", [(1, .585), (3, .896)])
def test_a_twisted_joint_keeps_the_mean_square_of_its_radius(steps, kept):
    points, faces = limb()
    found = posed_volume(points, elbow(points, 150, steps, (0, 0, 1)), faces, region=abs(points[:, 2] - .3) < .1501)
    along = np.linspace(0, 1, 2001)  # over the 20 cm that hand over, out of 30
    radius = abs(turn_shares(along, steps) @ np.exp(1j * np.radians(150) * np.arange(steps + 1) / steps))
    assert (1 + 2 * (radius ** 2).mean()) / 3 == pytest.approx(kept, abs=.001)
    assert found.kept == pytest.approx(kept, abs=.01)  # flat triangles hold a little less than the curve
    assert found.cut_change == pytest.approx(0, abs=1e-9)


def test_a_region_half_way_round_the_limb_gives_itself_away():
    points, faces = limb()
    near = abs(points[:, 2] - .3) < .1501
    bent = elbow(points, 45, 1)
    half = posed_volume(points, bent, faces, region=near & (points[:, 1] > -.001))
    assert half.kept > 1.5 and half.cuts == 1 and half.cut_change > .1  # no such gain, and one cut where two belong
    assert posed_volume(points, bent, faces, region=near).cut_change == pytest.approx(0, abs=1e-9)
    short = posed_volume(points, bent, faces, region=abs(points[:, 2] - .3) < .0301)
    assert short.cuts == 2 and short.cut_change > .05


def test_a_seam_is_welded_at_rest_and_its_opening_is_told():
    points, faces = box((.1, .1, .1))
    split, own = points[faces].reshape(-1, 3), np.arange(36).reshape(-1, 3)
    assert posed_volume(split, split, own).kept == pytest.approx(1)
    torn = split.copy()
    torn[7] += [0, .004, .003]
    assert posed_volume(split, torn, own).seam == pytest.approx(.005)


def test_what_posed_volume_refuses():
    points, faces = limb()
    middle = abs(points[:, 2] - .3) < .15
    with pytest.raises(ValueError, match="does not close: 64 open edges.*give region="):
        posed_volume(points, points, faces)
    with pytest.raises(ValueError, match="region holds no whole triangle"):
        posed_volume(points, points, faces, region=np.zeros(len(points), bool))
    with pytest.raises(ValueError, match="no volume at rest.*face outwards"):
        posed_volume(points, points, faces[:, ::-1], region=middle)
    with pytest.raises(ValueError, match="region needs True or False"):
        posed_volume(points, points, faces, region=np.arange(len(points)))
    with pytest.raises(ValueError, match="posed needs an array of shape"):
        posed_volume(points, points[1:], faces, region=middle)


# Crossings

def sheets(shift):
    """A flat triangle, and an upright one that stands `shift` above the place where it cuts through 10 cm of it."""
    flat = [[-1, -1, 0], [1, -1, 0], [0, 1, 0]]
    upright = [[-.1, 0, shift - .1], [.1, 0, shift - .1], [0, 0, shift + .1]]
    return np.array(flat + upright), [[0, 1, 2], [3, 4, 5]]


def test_one_triangle_through_another_is_one_crossing_with_its_place_and_length():
    apart, faces = sheets(.5)
    through, _ = sheets(0)
    found = new_crossings(apart, through, faces)
    assert found.pairs.tolist() == [[0, 1]] and found.at_rest == 0
    assert np.allclose(found.at, 0, atol=1e-12) and found.length == pytest.approx([.1])
    assert found.seen == pytest.approx([1])  # nothing else is there to hide it
    was = new_crossings(through, through, faces)
    assert was.at_rest == 1 and was.pairs.shape == (0, 2) and was.at.shape == (0, 3) and was.seen.shape == (0,)
    assert new_crossings(apart, apart, faces).at_rest == 0


@pytest.mark.parametrize("lean", [30, 45, 70])
def test_a_crossing_at_a_slant_has_its_length_in_metres(lean):
    apart, faces = sheets(.5)
    through, _ = sheets(0)
    through[3:] = through[3:] @ rotate([1, 0, 0], lean).T  # about the line it shares with the flat one
    place = rotate([1, 2, 3], 40)
    found = new_crossings(apart, .3 * through @ place.T + [5, 0, 1], faces)
    assert found.length == pytest.approx([.03]) and np.allclose(found.at, [[5, 0, 1]])


def poked():
    """A box that stands 4 cm above a larger one at rest, and has sunk 4 cm into its top in the pose."""
    rest, faces = together(box((.4, .4, .2)), box((.1, .1, .1), (.03, .02, .19)))
    posed = rest.copy()
    posed[8:, 2] -= .08
    return rest, posed, faces


def test_a_step_is_open_to_a_quarter_of_the_sphere_and_nothing_shows_inside_a_closed_body():
    rest, posed, faces = poked()
    found = new_crossings(rest, posed, faces)
    assert len(found.pairs) >= 8 and np.allclose(found.at[:, 2], .1)
    assert found.seen == pytest.approx(np.full(len(found.pairs), .25), abs=.02)
    (rest, layers), (posed, _) = (together((p, faces), box((1, 1, 1))) for p in (rest, posed))
    buried = new_crossings(rest, posed, layers)
    assert np.array_equal(buried.pairs, found.pairs) and not buried.seen.any()


def test_a_camera_sees_the_near_side_and_not_the_far_one():
    rest, posed, faces = poked()
    found = new_crossings(rest, posed, faces, views=[[2, 0, 2]])
    near, far = np.isclose(found.at[:, 0], .08), np.isclose(found.at[:, 0], -.02)
    assert near.any() and far.any() and found.seen[near].all() and not found.seen[far].any()
    assert np.isnan(new_crossings(rest, posed, faces, views=0).seen).all()


def test_an_elbow_passes_through_itself_only_when_it_bends_far():
    points, faces = limb()
    assert not len(new_crossings(points, elbow(points, 60, 1), faces).pairs)
    deep = new_crossings(points, elbow(points, 140, 1), faces)
    assert len(deep.pairs) > 20 and deep.seen.max() > .1
    halfway = rotate([1, 0, 0], 140)[:, 2] + [0, 0, 1]  # the two walls meet at the plane that halves the bend
    assert abs((deep.at - [0, 0, .3]) @ halfway).max() < .001 and abs(deep.at[:, 0]).max() < .05


def test_a_surface_too_crowded_to_compare_is_refused_and_not_called_clean(monkeypatch):
    monkeypatch.setattr(posed_module, "crossing_pairs", lambda faces: None)
    with pytest.raises(ValueError, match="too many triangles lie close together at rest.*Pass a smaller area"):
        new_crossings(*sheets(.5)[:1] * 2, sheets(0)[1])


def test_what_new_crossings_refuses():
    points, faces = sheets(0)
    with pytest.raises(ValueError, match="views must be a whole number, from 0"):
        new_crossings(points, points, faces, views=-1)
    with pytest.raises(ValueError, match="views row 1 has no length"):
        new_crossings(points, points, faces, views=[[0, 0, 1], [0, 0, 0]])
    with pytest.raises(ValueError, match="triangles row 0 uses vertex 9"):
        new_crossings(points, points, [[0, 1, 9]])


# Cloth

SQUARE = np.array([[0, 0, 0], [.1, 0, 0], [.1, .1, 0], [0, .1, 0]])
HALVES = np.array([[0, 1, 2], [0, 2, 3]])


def test_a_square_shows_its_inside_to_a_camera_behind_it():
    shown = inside_out(SQUARE, HALVES, views=[[0, 0, -3], [0, 0, 1], [0, 1, -1]], cell=.002)
    assert shown.cm2[:2] == pytest.approx([100, 0]) and shown.cm2[2] == pytest.approx(100 * np.sqrt(.5), rel=.02)
    assert shown.triangles.sum() == pytest.approx(shown.cm2.mean()) and (shown.triangles > 20).all()
    assert np.allclose(shown.ways[0], [0, 0, -1])


def test_what_lies_in_front_hides_it_and_only_cloth_counts():
    points, faces = together((SQUARE, HALVES), (SQUARE * [.5, 1, 1] - [0, 0, .01], HALVES))
    cloth = np.arange(8) < 4
    assert inside_out(points, faces, cloth, views=[[0, 0, -1]], cell=.002).cm2 == pytest.approx([50])
    assert inside_out(points, faces, views=[[0, 0, -1]], cell=.002).cm2 == pytest.approx([100])
    assert not inside_out(points, faces, np.zeros(8, bool)).cm2.any()


def test_a_closed_body_never_shows_its_inside_until_a_side_is_pulled_through():
    points, faces = box((.1, .1, .1))
    assert not inside_out(points, faces).cm2.any()
    pulled = points.copy()
    pulled[points[:, 2] > 0, 2] -= .2  # the top is now below the bottom
    assert inside_out(pulled, faces).cm2.min() > 50


def test_what_inside_out_refuses():
    with pytest.raises(ValueError, match="cell 1e-06 puts .* Pass a larger cell"):
        inside_out(SQUARE, HALVES, views=[[0, 0, -1]], cell=1e-6)
    with pytest.raises(ValueError, match="cell must be a finite number, above 0"):
        inside_out(SQUARE, HALVES, cell=0)
    with pytest.raises(ValueError, match="views must be a whole number, from 1"):
        inside_out(SQUARE, HALVES, views=0)


def test_cloth_that_rides_on_the_skin_has_not_drifted():
    skin, faces = limb()
    sleeve = limb(.055)[0]
    turn = rotate([1, 2, 3], 77)
    assert cloth_drift(sleeve, sleeve @ turn.T + 1, skin, skin @ turn.T + 1, faces).worst == pytest.approx(0, abs=1e-12)
    assert cloth_drift(sleeve, elbow(sleeve, 80, 3), skin, elbow(skin, 80, 3), faces).p95 < .002
    assert cloth_drift(sleeve, sleeve, skin, elbow(skin, 80, 3), faces).worst > .1  # left behind


def test_drift_counts_a_slide_and_a_lift_and_names_the_worst_place():
    spots = SQUARE[:, :2].mean(axis=0) + np.array([[x, y] for x in (-.02, 0, .02) for y in (-.02, 0, .02)])
    cloth = np.column_stack((spots, np.full(9, .005)))
    slid = cloth_drift(cloth, cloth + [.01, 0, 0], SQUARE, SQUARE, HALVES)
    assert slid.distance == pytest.approx(np.full(9, .01)) and slid.p95 == pytest.approx(.01)
    lifted = cloth.copy()
    lifted[5, 2] += .03
    found = cloth_drift(cloth, lifted, SQUARE, SQUARE, HALVES)
    assert found.vertex == 5 and found.worst == pytest.approx(.03) and np.array_equal(found.at, lifted[5])
    assert np.count_nonzero(found.distance > 1e-9) == 1
    with pytest.raises(ValueError, match="no triangle with an area at rest"):
        cloth_drift(cloth, cloth, SQUARE * 0, SQUARE, HALVES)


# Bones at fault

def test_stretched_edges_are_put_down_to_the_two_bones_that_differ():
    joints = np.array([[0, 1], [0, 2], [0, 2], [0, 1]])  # every vertex follows the trunk most
    weights = np.array([[.6, .4]] * 4)
    posed = SQUARE + [[0, 0, 0], [.2, 0, 0], [.2, 0, 0], [0, 0, 0]]
    pulls = pulled_apart(SQUARE, posed, HALVES, joints, weights, names=("trunk", "hand", "thigh"))
    assert len(pulls) == 1 and pulls[0].bones == ("hand", "thigh") and pulls[0].edges == 3
    assert pulls[0].worst == pytest.approx(3) and pulls[0].length == pytest.approx(.3)
    assert pulls[0].at[0] == pytest.approx(.05) and pulls[0].at[2] == 0  # one of the two straight edges, at rest
    assert pulled_apart(SQUARE, posed, HALVES, joints, weights)[0].bones == (1, 2)
    assert pulled_apart(SQUARE, posed, HALVES, joints, weights, over=4) == ()
    assert pulled_apart(SQUARE, posed, HALVES, joints, weights, longer=.5) == ()
    assert pulled_apart(SQUARE, SQUARE, HALVES, joints, weights) == ()


def test_the_pair_with_the_most_edges_comes_first():
    points, faces = together((SQUARE, HALVES), (SQUARE + [1, 0, 0], HALVES[:1]))
    joints = np.array([[0], [1], [1], [0], [0], [2], [2], [0]])
    posed = points + .2 * (joints > 0) * [1, 0, 0]
    assert [(pull.bones, pull.edges) for pull in pulled_apart(points, posed, faces, joints, np.ones((8, 1)))] == [
        ((0, 1), 3), ((0, 2), 2)]


def test_what_pulled_apart_refuses():
    joints, weights = np.array([[0], [3], [3], [0]]), np.ones((4, 1))
    with pytest.raises(ValueError, match="uses bone 3, and there are 2 names"):
        pulled_apart(SQUARE, SQUARE, HALVES, joints, weights, names=("a", "b"))
    with pytest.raises(ValueError, match="joints needs whole bone numbers"):
        pulled_apart(SQUARE, SQUARE, HALVES, joints.astype(float), weights)
    with pytest.raises(ValueError, match="over must be a finite number, 1 or more"):
        pulled_apart(SQUARE, SQUARE, HALVES, joints, weights, over=.5)


# The guide

def test_the_guide_runs_and_says_what_its_code_measures():
    blocks = re.findall(r"^```python\n(.*?)^```", GUIDE, re.M | re.S)
    names = {}
    for block in blocks[:4]:
        exec(compile(block, "pose-correctives.md", "exec"), names)
    rest, bend, faces, joint = (names[key] for key in ("rest", "bend", "faces", "joint"))
    rows = re.findall(r"^\| (\d+) \| ([\d.]+) \| (\d+) \| (\d+) \|$", GUIDE, re.M)
    assert [int(row[0]) for row in rows] == [80, 100, 130]
    for degrees, kept, pairs, plain in rows:
        posed = bend(int(degrees))
        found = new_crossings(rest, posed, faces)
        assert posed_volume(rest, posed, faces, region=joint).kept == pytest.approx(float(kept), abs=.006)
        assert len(found.pairs) == pytest.approx(int(pairs), abs=2)
        assert np.count_nonzero(found.seen >= .1) == pytest.approx(int(plain), abs=2)
    assert len(new_crossings(rest, names["held"], faces, views=0).pairs) == 0
    assert np.linalg.norm(names["held"] - bend(100), axis=1).max() == pytest.approx(.009, abs=.0005)
    assert (names["drift"].p95, names["drift"].worst) == pytest.approx((.017, .021), abs=.0005)
    assert names["shows"].cm2 == pytest.approx([0, 0, 9.5], abs=.3)


def test_the_guide_s_notch_reads_a_known_hollow_and_its_table_is_what_it_gives():
    section = GUIDE.split("## Tell a fold in the cloth from the body\n")[1].split("\n## ")[0]
    names = {"np": np, "Skeleton": Skeleton, "deform": deform, "rotate": rotate}
    code = re.findall(r"^```python\n(.*?)^```", section, re.M | re.S)[0]
    exec(compile(code, "pose-correctives.md, fold", "exec"), names)
    notch = names["notch"]
    assert notch([(0, 2), (-.03, 1), (0, 0)]) == pytest.approx(.03)
    assert notch([(0, 2), (.03, 1), (0, 0)]) == notch([(0, 2), (1, 1), (2, 0)]) == 0  # neither a bulge nor a slope
    rows = re.findall(r"^\| (\d+) degrees \| (\d+) mm \| (\d+) mm \| (\d+) mm \|$", section, re.M)
    assert [int(row[0]) for row in rows] == [30, 60, 90]
    for degrees, *hollows in (map(int, row) for row in rows):
        assert [round(1000 * notch(names["worn"](degrees, sooner))) for sooner in (0, 1, 2.5)] == hollows


@pytest.mark.parametrize("query", ["shorts bulge over the thigh", "swollen thigh"])
def test_the_words_for_a_bulge_under_the_shorts_lead_here(query):
    assert discover(query=query).model_dump()["matches"][0]["id"] == "technique:posed-surface"


def test_the_guide_is_right_about_smoothing_a_wider_bend_and_a_sleeve_with_the_skins_own_shares():
    names = {}
    exec(compile(re.findall(r"^```python\n(.*?)^```", GUIDE, re.M | re.S)[0], "pose-correctives.md", "exec"), names)
    rest, bend, faces, weights, rig = (names[key] for key in ("rest", "bend", "faces", "weights", "rig"))
    region = abs(rest[:, 2] - .3) < .16

    def told(posed):
        return (len(new_crossings(rest, posed, faces, views=0).pairs), principal_stretches(rest, posed, faces).max(),
                posed_volume(rest, posed, faces, region=region).kept)

    rough = smooth = bend(110).reshape(31, 24, 3)
    for _ in range(5):  # half way to the mean of the neighbours, the two end rings held along the limb
        beside = np.roll(smooth, 1, axis=1) + np.roll(smooth, -1, axis=1)
        mean = smooth.copy()
        mean[1:-1] = (beside[1:-1] + smooth[:-2] + smooth[2:]) / 4
        smooth = smooth + .5 * (mean - smooth)
    before, after = told(rough.reshape(-1, 3)), told(smooth.reshape(-1, 3))
    assert before[:2] == (pytest.approx(34, abs=2), pytest.approx(1.71, abs=.01))
    assert after[:2] == (pytest.approx(28, abs=2), pytest.approx(1.41, abs=.01))
    assert before[2] - after[2] == pytest.approx(.12, abs=.005)

    across = rotate([1, 0, 0], 130)[:, 2] + [0, 0, 1]
    across /= np.linalg.norm(across)
    above = rest[:, 2] - .3
    short = .1 * abs(above) - np.sign(above) * ((bend(130) - [0, 0, .3]) @ across)
    held = bend(130) + (np.sign(above) * np.maximum(0, short))[:, None] * across
    assert not told(held)[0] and short.max() == pytest.approx(.026, abs=.0005)

    sleeve = rest * [1.1, 1.1, 1]
    worn = deform(sleeve, np.tile([0, 1], (len(rest), 1)), weights, rig.pose({"lower": rotate([1, 0, 0], 80)}))
    drift = cloth_drift(sleeve, worn, rest, bend(80), faces)
    assert (drift.p95, drift.worst) == pytest.approx((.002, .005), abs=.0005)


def test_the_rigging_guide_is_right_about_the_belly_and_the_belt():
    """An oval trunk 30 cm wide and 22 deep. The belt ends at .04 and the ribs begin at .24."""
    z, around = np.meshgrid(np.linspace(-.1, .46, 71), np.arange(48) * 2 * np.pi / 48, indexing="ij")
    trunk = np.column_stack((.15 * np.cos(around.ravel()), .11 * np.sin(around.ravel()), z.ravel()))
    k = np.arange(70 * 48)
    side = k // 48 * 48 + (k + 1) % 48
    faces = np.vstack((np.column_stack((k, side, side + 48)), np.column_stack((k, side + 48, k + 48))))
    rig = Skeleton(("pelvis", "chest"), (None, "pelvis"), [[0, .05, .1]] * 2)  # the belly is at y = -.11
    belly = (trunk[:, 1] < -.1) & (trunk[:, 2] > .041)

    def bent(degrees, start, end):
        posed = deform(trunk, np.tile([0, 1], (len(trunk), 1)), turn_shares((trunk[:, 2] - start) / (end - start), 1),
                       rig.pose({"chest": rotate([1, 0, 0], degrees)}))
        return 1000 * (posed[belly, 2].min() - .04), posed

    dropped, folded = bent(50, .06, .14)
    above, spread = bent(50, .04, .24)
    assert dropped == pytest.approx(-37, abs=.5) and len(new_crossings(trunk, folded, faces, views=0).pairs) > 20
    assert above > 0 and not len(new_crossings(trunk, spread, faces, views=0).pairs)
    assert principal_stretches(trunk, spread, faces).min() == pytest.approx(.25, abs=.03)
    assert bent(60, .04, .24)[0] < 0
    assert .16 * np.radians(50) == pytest.approx(.14, abs=.001)
