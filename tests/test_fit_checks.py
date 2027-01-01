"""Contact shapes against what is drawn, a moving part against its surroundings, and mass from volume."""
import math

import numpy as np
import pytest

import greenware
from greenware import box, capsule, cut, cylinder, hinge, slide, sphere
from greenware.draw.mesh import rotation
from greenware.errors import GreenwareError
from greenware.geom import merge_meshes
from greenware.measure.fit import asset_mass, collider_fit, joint_clearance, part_mass, travel_clearance
from greenware.readback import Collider, Part


def drawn(*shapes):
    made = [greenware.draw(s) for s in shapes]
    return merge_meshes(*((m.positions, m.indices) for m in made))


def piece(shape, at=(0, 0, 0), turn=(0, 0, 0), **name):
    return {"shape": shape, "at": at, "turn": turn, **name}


BLOCK = box(.4, .3, .2)


# Contact shapes -------------------------------------------------------------------------------------------------------

def test_a_shape_that_matches_reads_nothing_either_way():
    got = collider_fit([piece(BLOCK)], *drawn(BLOCK))
    assert (got.shapes[0].out, got.shapes[0].beyond, got.off, got.worst) == (0, 0, 0, 0)


@pytest.mark.parametrize("at, turn", [((0, 0, 0), (0, 0, 0)), ((3, -2, 1), (20, -35, 70))])
def test_a_box_a_centimetre_too_big_all_round_stands_out_most_at_its_corners(at, turn):
    points, faces = drawn(BLOCK)
    got = collider_fit([piece(box(.42, .32, .22), at, turn, name="body")], points @ rotation(turn).T + at, faces)
    shape = got.shapes[0]
    assert shape.name == "body"
    assert shape.out == pytest.approx(.01 * math.sqrt(3)) == shape.beyond
    np.testing.assert_allclose(np.abs((shape.place - at) @ rotation(turn)), [.21, .16, .11], atol=1e-9)
    assert got.worst == 0  # everything drawn is inside it


def test_a_box_a_centimetre_too_small_leaves_the_corners_bare():
    got = collider_fit([piece(box(.38, .28, .18), name="core")], *drawn(BLOCK))
    assert got.shapes[0].out == 0
    assert .01 <= got.off < got.worst == pytest.approx(.01 * math.sqrt(3))
    np.testing.assert_allclose(np.abs(got.place), [.2, .15, .1], atol=1e-9)
    assert got.nearest == "core"


def test_one_box_over_a_table_fills_the_room_between_its_legs():
    legs = [box(.05, .05, .71, at=(x, y, .355)) for x in (-.45, .45) for y in (-.25, .25)]
    got = collider_fit([piece(box(1, .6, .75), (0, 0, .375))], *drawn(box(1, .6, .04, at=(0, 0, .73)), *legs))
    shape = got.shapes[0]
    assert shape.out == pytest.approx(math.hypot(.425, .225), rel=1e-3)  # the middle, to the nearest leg's corner
    np.testing.assert_allclose(shape.place[:2], 0, atol=.002)
    # The hull runs straight from a leg's foot to the top's corner, so the box passes it only at the floor.
    corner, edge = np.array([.025, .025, 0]), np.array([.025, .025, .71])
    assert shape.beyond == pytest.approx(math.sqrt(corner @ corner - (corner @ edge) ** 2 / (edge @ edge)))
    assert got.worst == 0


def test_a_solid_shape_over_a_room_reads_as_far_out_as_the_rooms_middle():
    outer, inner = drawn(box(2.2, 2.2, 2.2)), drawn(box(2, 2, 2))
    room = merge_meshes(outer, (inner[0], inner[1][:, ::-1]))
    got = collider_fit([piece(box(2.2, 2.2, 2.2))], *room)
    assert got.shapes[0].out == pytest.approx(1, rel=1e-3) and got.shapes[0].beyond == 0
    np.testing.assert_allclose(got.shapes[0].place, 0, atol=.002)


def test_a_capsule_too_long_and_one_in_the_wrong_place_are_told_apart_by_name():
    ball = drawn(sphere(.1))
    fits, long, lost = collider_fit([piece(capsule(.1, .2), (0, 0, -.1)), piece(capsule(.1, .3), (0, 0, -.1)),
                                     piece(box(.1, .1, .1), (.5, 0, 0), name="lost")], *ball).shapes
    assert fits.out < .001  # a drawn ball has flat sides
    assert long.out == pytest.approx(.1, rel=1e-3) and long.beyond == pytest.approx(.1, rel=.01)
    assert lost.name == "lost" and lost.out == pytest.approx(math.hypot(.55, .05, .05) - .1, abs=.001)


def test_it_reads_the_shapes_a_bundle_stores():
    rod = drawn(capsule(.03, .2, axis="+x"))
    stored = Collider("rod", "capsule", center=np.array([.1, 0, 0]), axis=np.array([1., 0, 0]), radius=.03, length=.14)
    corners = np.array([[x, y, z] for x in (-.2, .2) for y in (-.15, .15) for z in (-.1, .1)])
    block = Collider("block", "hull", points=corners)
    same = Collider("same", "box", center=np.zeros(3), axes=np.eye(3), size=np.array([.4, .3, .2]))
    assert collider_fit([stored], *rod).shapes[0].out < .001
    hull, plain = collider_fit([block, same], *drawn(box(.38, .28, .18))).shapes
    assert hull.out == pytest.approx(.01 * math.sqrt(3)) == plain.out


def test_it_refuses_what_is_no_shape_and_no_shapes_at_all():
    surface = drawn(BLOCK)
    with pytest.raises(ValueError, match="no contact shapes to compare. Add one"):
        collider_fit([], *surface)
    with pytest.raises(ValueError, match="row 1 is no contact shape, got Shape"):
        collider_fit([piece(BLOCK), BLOCK], *surface)
    flat = Collider("flat", "hull", points=np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]))
    with pytest.raises(ValueError, match="flat is a flat hull"):
        collider_fit([flat], *surface)


# A moving part --------------------------------------------------------------------------------------------------------

def test_a_slide_toward_a_wall_ends_nearest_to_it():
    got = travel_clearance(drawn(box(.1, .1, .1)), drawn(box(.02, 1, 1, at=(.3, 0, 0))), slide("x", (0, .2)))
    assert got.gap == pytest.approx(.04) == got.bound and got.at == pytest.approx(.2)
    assert got.moving_place[0] == pytest.approx(.25) and got.fixed_place[0] == pytest.approx(.29)
    np.testing.assert_allclose(got.moving_place[1:], got.fixed_place[1:], atol=1e-12)


ARM = box(.8, .001, .02, at=(.4, 0, 0))


def pin(face, degrees):
    """A thin post whose near side is `face` from the axis."""
    turn = math.radians(degrees)
    return box(.0002, .0002, .1, at=((face + .0001) * math.cos(turn), (face + .0001) * math.sin(turn), 0),
               turn=(0, 0, degrees))


@pytest.mark.parametrize("turn, pivot", [((0, 0, 0), (0, 0, 0)), ((30, 50, -20), (2, -1, .5))])
def test_it_finds_the_post_that_a_swinging_arm_passes_between_two_steps(turn, pivot):
    frame = rotation(turn)
    arm, post = ((points @ frame.T + pivot, faces) for points, faces in (drawn(ARM), drawn(pin(.8015, 41.3))))
    got = travel_clearance(arm, post, hinge(frame[:, 2], (0, 90)), pivot=pivot)
    nearest = .8015 - math.hypot(.8, .0005)
    assert got.bound <= nearest + 1e-9 and nearest - 1e-9 <= got.gap <= got.bound + 1e-4 + 1e-12
    assert got.at == pytest.approx(41.3, abs=.2)
    # The same look at every fifth degree alone sees them centimetres apart.
    swing = hinge(frame[:, 2], (0, 90))
    steps = [travel_clearance(arm, post, swing, pivot=pivot, travel=(a, a + 1e-6)).gap for a in range(0, 90, 5)]
    assert min(steps) > .015


def test_a_post_in_the_way_reads_0_where_the_arm_first_meets_it():
    got = travel_clearance(drawn(ARM), drawn(pin(.7995, 41.3)), hinge("z", (0, 90)))
    assert (got.gap, got.bound) == (0, 0)
    assert got.at == pytest.approx(41.3 - math.degrees(.0006 / .7995), abs=.01)
    assert np.linalg.norm(got.fixed_place[:2]) == pytest.approx(.7995, abs=.0003)


def test_it_names_the_first_of_several_posts_in_the_way_on_either_side_of_rest():
    posts = drawn(pin(.7995, 7.3), pin(.79, 45), pin(.79, -20))  # one of the first looks is at 45
    got = travel_clearance(drawn(ARM), posts, hinge("z", (-90, 90)))
    assert got.gap == 0 and got.at == pytest.approx(7.3 - math.degrees(.0006 / .7995), abs=.03)
    got = travel_clearance(drawn(ARM), posts, hinge("z", (-90, 90)), travel=(-90, 5))
    assert got.gap == 0 and got.at == pytest.approx(-20 + math.degrees(.0006 / .79), abs=.03)


@pytest.mark.parametrize("moves", [hinge("z", (-180, 180)), slide("z", (-.05, .05))])
def test_a_pin_in_a_round_hole_keeps_the_same_gap_all_the_way(moves):
    got = travel_clearance(drawn(cylinder(.03, .3, at=(0, 0, -.1))),
                           drawn(cut(cylinder(.05, .1), cylinder(.031, .2, at=(0, 0, -.05)))), moves)
    assert .0005 < got.bound <= got.gap <= .001  # both are drawn with flat sides
    assert got.gap - got.bound <= 1e-4 and got.looked < 200


def test_a_part_wholly_inside_a_solid_does_not_clear_it():
    got = travel_clearance(drawn(box(.01, .01, .01)), drawn(box(.5, .5, .5)), slide("z", (-.05, .05)))
    assert (got.gap, got.bound) == (0, 0)


def test_a_lid_that_rests_on_its_rim_is_measured_from_where_it_has_lifted():
    lid, rim = drawn(box(.3, .2, .01, at=(.15, 0, .005))), drawn(box(.3, .2, .1, at=(.15, 0, -.05)))
    lifts = hinge("-y", (0, 110))
    assert travel_clearance(lid, rim, lifts, pivot=(-.01, 0, 0)).at == 0
    got = travel_clearance(lid, rim, lifts, pivot=(-.01, 0, 0), travel=(5, 110))
    assert got.gap == pytest.approx(.02 * math.sin(math.radians(2.5)), rel=1e-3) and got.at == pytest.approx(5)


def test_the_movement_is_refused_when_it_is_not_one():
    a, b = drawn(box(.1, .1, .1)), drawn(box(.1, .1, .1, at=(1, 0, 0)))
    with pytest.raises(ValueError, match="low below high"):
        travel_clearance(a, b, slide("x", (0, .1)), travel=(.1, 0))
    with pytest.raises(ValueError, match="hinge.. or a slide.., got str"):
        travel_clearance(a, b, "x")
    with pytest.raises(ValueError, match="each a pair"):
        travel_clearance(a[0], b, slide("x", (0, .1)))
    with pytest.raises(ValueError, match="tolerance"):
        travel_clearance(a, b, slide("x", (0, .1)), tolerance=0)


def test_a_built_cabinet_s_joints_and_mass(workspace):
    bundle = greenware.build(program="programs/cabinet.gw.py").bundle
    panel = joint_clearance(bundle, "panel")  # it slides 3 mm behind the back
    assert panel.gap == pytest.approx(.003, abs=1e-6) and panel.gap - panel.bound <= 1e-4
    assert (panel.moving, panel.fixed) == ("panel", "body")
    outward = joint_clearance(bundle, "door", travel=(-110, 0))  # it hangs 2 mm in front
    assert outward.gap == pytest.approx(.002, abs=1e-6) and outward.at == 0
    # Past shut, its far corner at (0.38, 0.01) meets the front, 12 mm behind the pivot.
    inward = joint_clearance(bundle, "door")
    assert inward.gap == 0 and inward.at == pytest.approx(.3016, abs=.01)
    assert (inward.moving, inward.fixed) == ("door", "body")
    with pytest.raises(GreenwareError, match="has no joint 'gate'") as refused:
        joint_clearance(bundle, "gate")
    assert "door" in refused.value.next
    with pytest.raises(GreenwareError, match="without= names 'hinges'"):
        joint_clearance(bundle, "door", without=["hinges"])
    parts = greenware.read(bundle).parts
    mass = asset_mass(parts, {"wood": 700, "metal": 7800})
    assert mass.groups["body"] == pytest.approx(.8 * .45 * .9 * 700)
    assert mass.kg == pytest.approx(sum(mass.groups.values()))


# Mass -----------------------------------------------------------------------------------------------------------------

def test_a_solid_part_weighs_its_volume_times_its_density():
    assert part_mass(*drawn(BLOCK), 500) == pytest.approx(.4 * .3 * .2 * 500)


def test_a_hollow_part_weighs_its_wall_and_never_more_than_the_solid():
    cube = drawn(box(.4, .4, .4))
    assert part_mass(*cube, 1000, wall=.01) == pytest.approx(6 * .4 ** 2 * .01 * 1000)
    assert part_mass(*cube, 1000, wall=.2) == pytest.approx(.4 ** 3 * 1000)
    points, faces = cube
    top = faces[(points[faces][:, :, 2] > .199).all(axis=1)]  # an open sheet
    assert part_mass(points, top, 1000, wall=.002) == pytest.approx(.4 ** 2 * .002 * 1000)


def part(number, group, material, mesh):
    made = greenware.draw(mesh)
    return Part(made.positions, made.indices, made.normals, made.uv0, id=number, group=group, material=material)


def test_an_assets_mass_adds_up_by_group_and_names_what_is_missing():
    parts = [part(0, "top", "oak", box(1, 1, .1)), part(1, "leg", "steel", box(.1, .1, 1)),
             part(2, "leg", "steel", box(.1, .1, 1))]
    got = asset_mass(parts, {"oak": 700, "steel": 7800}, walls={"leg": .002})
    assert got.groups == pytest.approx({"top": 70, "leg": 2 * (.02 + .4) * .002 * 7800})
    assert got.kg == pytest.approx(sum(got.groups.values()))
    with pytest.raises(ValueError, match="no number for steel"):
        asset_mass(parts, {"oak": 700})
    with pytest.raises(ValueError, match="walls names 'legs', which is none of the groups: top, leg"):
        asset_mass(parts, {"oak": 700, "steel": 7800}, walls={"legs": .002})
    parts[0].indices = parts[0].indices[1:]
    with pytest.raises(ValueError, match=r"part 0 \(top\): the surface does not close.*give its wall thickness"):
        asset_mass(parts, {"oak": 700, "steel": 7800})
    with pytest.raises(ValueError, match="no parts to weigh"):
        asset_mass([], {"oak": 700})
