"""A solid broken in two: both pieces closed, nothing lost, and each broken face the other's exact reverse."""
import hashlib
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from greenware import box, cut, cylinder, join, mesh, ribbon, sphere, sweep
from greenware.draw.collision import gameplay_table
from greenware.draw.merge import draw_level, world_transforms
from greenware.errors import Fault
from greenware.geom import breaks
from greenware.geom.breaks import break_apart
from greenware.readback import draw
from greenware.record.binary import BinaryReader
from greenware.record.schema import PartsRecord

PLANK = box(1.2, .14, .025)
SNAP = dict(at=(.1, 0, 0), along=(1, 0, 0), rough=.05, grain=(1, 0, 0), facets=10)
CUBE = np.array([(x, y, z) for x in (-.1, .1) for y in (-.1, .1) for z in (-.1, .1)])
FACES = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
                  (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
# A bar with a slot cut down into it, 2 cm past the middle. What a tall facet reaches beyond the slot comes off alone.
SLOTTED = cut(box(.4, .1, .1), box(.02, .2, .06, at=(.03, 0, .03)))

SOLIDS = {
    "a plank": (PLANK, SNAP),
    "a plank, broken at a slant": (PLANK, {**SNAP, "along": (1, .5, 0)}),
    "a stone post": (box(.3, .3, .9), dict(at=(0, 0, .1), along=(0, 0, 1), rough=.03, facets=6)),
    "a rod": (cylinder(.03, .6), dict(at=(0, 0, .25), along=(0, 0, -1), rough=.005)),
    "a ball": (sphere(.1, at=(.013, .007, .003)), dict(at=(.02, 0, 0), along=(1, 2, 3), rough=.01)),
    "a pipe": (cut(cylinder(.05, .6), cylinder(.04, 1, at=(0, 0, -.1))),
               dict(at=(0, 0, .3), along=(0, .2, 1), rough=.01, facets=10)),
    "a hollow ball": (cut(sphere(.1), sphere(.08)), dict(at=(0, 0, 0), along=(0, 0, 1), rough=.01)),
    "a bent bar": (sweep((.04, .06), [(0, 0, 0), (0, 0, .2), (.1, 0, .4)], twist=30),
                   dict(at=(0, 0, .1), along=(.1, 0, 1), rough=.02)),
    "a box, turned": (box(.3, .1, .1, turn=(10, 20, 30)), dict(at=(0, 0, 0), along=(1, .3, 0), rough=.01, facets=5)),
    "the same, broken flat": (box(.3, .1, .1, turn=(10, 20, 30)), dict(at=(0, 0, 0), along=(1, .3, 0), rough=0)),
}


def corners(shape) -> np.ndarray:
    """Each triangle's corners, as the 32-bit floats a bundle stores."""
    m = draw(shape)
    return m.positions.astype(np.float32)[m.indices]


def volume(t) -> float:
    t = t.astype(float) - t[0, 0]
    return float(np.einsum("ij,ij->", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6)


def spans(shape) -> np.ndarray:
    """Each triangle's normal, as long as its area."""
    t = corners(shape).astype(float)
    return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) / 2


def turning(triangles) -> set[tuple[bytes, ...]]:
    """Triangles by their corners in the order they run, from whichever comes first in the alphabet of bytes."""
    names = [[x.tobytes() for x in t] for t in triangles]
    return {tuple(t[(t.index(min(t)) + i) % 3] for i in range(3)) for t in names}


def open_edges(triangles) -> int:
    """Edges that do not run once each way."""
    names = [[x.tobytes() for x in t] for t in triangles]
    edges = [(t[i], t[(i + 1) % 3]) for t in names for i in range(3)]
    have = set(edges)
    return len(edges) - len(have) + sum((b, a) not in have for a, b in have)


# The pieces --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", SOLIDS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_both_pieces_are_closed_add_up_and_meet_exactly(name, seed):
    solid, how = SOLIDS[name]
    behind, ahead = break_apart(solid, seed=seed, **how)
    for piece in (behind, ahead):
        whole = corners(piece.solid)
        assert open_edges(whole) == 0
        assert turning(whole) == turning(corners(piece.outside)) | turning(corners(piece.broken))
        assert piece.volume == pytest.approx(volume(whole), rel=1e-5) and piece.volume > 0
    total = volume(corners(solid))
    assert volume(corners(behind.solid)) + volume(corners(ahead.solid)) == pytest.approx(total, rel=2e-6)
    assert turning(corners(behind.broken)) == turning(corners(ahead.broken)[:, ::-1])
    one, other = draw(behind.broken), draw(ahead.broken)
    assert np.array_equal(one.positions, other.positions) and np.array_equal(one.uv0, other.uv0)
    np.testing.assert_allclose(one.normals, -other.normals, atol=1e-7)


def test_the_first_piece_lies_behind_the_break_and_the_second_ahead():
    behind, ahead = (corners(p.solid).reshape(-1, 3)[:, 0] for p in break_apart(PLANK, **SNAP))
    assert behind.min() == pytest.approx(-.6) and ahead.max() == pytest.approx(.6)
    assert behind.max() <= .1 + .05 + 1e-6 and ahead.min() >= .1 - .05 - 1e-6


def test_a_flat_break_has_the_volumes_and_the_face_of_a_straight_cut():
    behind, ahead = break_apart(PLANK, at=(.1, 5, 5), along=(3, 0, 0), rough=0)
    assert behind.volume == pytest.approx(.7 * .14 * .025, rel=1e-5)
    assert ahead.volume == pytest.approx(.5 * .14 * .025, rel=1e-5)
    np.testing.assert_allclose(spans(behind.broken).sum(axis=0), (.14 * .025, 0, 0), atol=1e-9)
    np.testing.assert_allclose(corners(behind.broken)[:, :, 0], .1, atol=1e-7)


@pytest.mark.parametrize("seed", range(4))
def test_rough_is_how_far_the_face_stands_off_the_break(seed):
    post, how = SOLIDS["a stone post"]
    off = corners(break_apart(post, seed=seed, **how)[0].broken)[:, :, 2] - .1
    assert .02 < np.abs(off).max() <= .03 + 1e-6


def test_wood_splinters_and_stone_does_not():
    def share(solid, how, flat):
        return np.linalg.norm(spans(break_apart(solid, **how)[0].broken), axis=1).sum() / flat

    assert share(*SOLIDS["a plank"], .14 * .025) > 4
    assert 1.01 < share(*SOLIDS["a stone post"], .09) < 1.2


def test_splinters_run_along_the_grain_even_where_the_break_is_at_a_slant():
    bar = box(.1, .1, 1)
    piece, _ = break_apart(bar, at=(0, 0, 0), along=(.5, 0, 1), rough=.08, grain=(0, 0, 1), facets=10)
    t = corners(piece.broken).astype(float)
    edges = (np.roll(t, -1, axis=1) - t).reshape(-1, 3)
    size = np.linalg.norm(edges, axis=1)
    long = edges[size > np.quantile(size, .9)] / size[size > np.quantile(size, .9)][:, None]
    lengthwise = np.abs(long @ (0, 0, 1)).mean()
    assert lengthwise > .98 and lengthwise > np.abs(long @ np.array((.5, 0, 1)) / np.sqrt(1.25)).mean()


def test_what_was_the_surface_keeps_its_texture_colours_and_values():
    red = np.tile((1, 0, 0, 1), (8, 1))
    cube = mesh(CUBE, FACES, crease_deg=30, colors=red, values={"wear": np.full(8, .5), "broken": np.full(8, .25)})
    piece, _ = break_apart(cube, at=(0, 0, 0), along=(1, 0, 0), rough=.02)
    skin, whole, face = draw(piece.outside), draw(piece.solid), draw(piece.broken)
    np.testing.assert_allclose(skin.colors, np.tile((1, 0, 0, 1), (len(skin.positions), 1)), atol=1e-6)
    np.testing.assert_allclose(skin.values["wear"], .5)
    np.testing.assert_allclose(skin.values["broken"], .25)  # an author's own name is never taken for ours
    new = whole.values["wear"] < .25
    assert new.sum() == len(face.positions)
    assert (whole.colors[new] == 1).all() and (whole.values["wear"][new] == 0).all()
    assert face.colors is None and not face.values
    plank = draw(break_apart(PLANK, **SNAP)[0].outside)
    top = plank.normals[:, 2] > .99
    source = draw(PLANK)
    on = source.normals[:, 2] > .99
    fit = np.linalg.lstsq(np.column_stack([source.positions[on, :2], np.ones(on.sum())]), source.uv0[on], rcond=None)[0]
    np.testing.assert_allclose(np.column_stack([plank.positions[top, :2], np.ones(top.sum())]) @ fit, plank.uv0[top],
                               atol=1e-6)


def test_a_piece_can_be_broken_again():
    first, second = break_apart(PLANK, **SNAP)
    third, last = break_apart(second.solid, **{**SNAP, "at": (.35, 0, 0)}, seed=5)
    assert first.volume + third.volume + last.volume == pytest.approx(1.2 * .14 * .025, rel=1e-5)
    assert open_edges(corners(third.solid)) == open_edges(corners(last.solid)) == 0


# The same break everywhere -----------------------------------------------------------------------------------------

def fingerprint(pieces, exact: bool) -> str:
    """Every stored number: 32-bit floats bit for bit, or to the micrometre where the solid's own drawer takes sines."""
    digest = hashlib.sha256()
    for piece in pieces:
        for m in map(draw, (piece.solid, piece.outside, piece.broken)):
            for array in (m.positions, m.normals, m.uv0):
                held = np.asarray(array, "<f4")
                digest.update(held.tobytes() if exact else np.rint(held.astype(float) / 1e-6).astype("<i8").tobytes())
            digest.update(np.asarray(m.indices, "<u4").tobytes())
    return digest.hexdigest()[:16]


PINNED = {
    "a plank": (True, "f7a118359897a5af"),
    "a plank, broken at a slant": (True, "18ad47d6e7a3d88e"),
    "a stone post": (True, "37f4206dd921c185"),
    "a rod": (False, "7c52e595c3916d3b"),
}


@pytest.mark.parametrize("name", PINNED)
def test_a_seed_gives_the_same_pieces_on_every_machine(name):
    exact, expected = PINNED[name]
    solid, how = SOLIDS[name]
    assert fingerprint(break_apart(solid, seed=7, **how), exact) == expected


def test_a_last_bit_in_the_solid_does_not_move_the_break():
    solid, how = SOLIDS["a rod"]
    m = draw(solid)
    at, w = np.array(how["at"], float), np.array((0., 0., -1.))
    noise = np.random.default_rng(3).uniform(-1e-16, 1e-16, m.positions.shape)
    one, other = (breaks._sheet(p, m.indices, at, w, w, .005, False, 8, 0) for p in (m.positions, m.positions + noise))
    assert np.array_equal(one, other)


def test_another_seed_gives_another_break():
    one, same, other = (corners(break_apart(PLANK, seed=s, **SNAP)[0].solid) for s in (1, 1, 2))
    assert np.array_equal(one, same) and not (one.shape == other.shape and np.array_equal(one, other))


@pytest.mark.parametrize("extra_in_the_face", [False, True])
def test_a_corner_one_side_left_out_of_a_straight_edge_is_put_back(extra_in_the_face):
    """`cut` and `intersect` each drop corners they do not need. Here one of the two has dropped the one at x = .5."""
    ring = np.array([(0, 0, 0), (.5, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], float)
    few = [0, 2, 3, 4]

    def side(points, triangles):
        rows = np.zeros((len(points), 8))
        rows[:, :3], rows[:, 6] = points, np.asarray(points)[:, 0]  # U is x
        return breaks._Side(rows, np.array(triangles))

    def cone(loop, height):
        k = len(loop)
        edges = [(i, (i + 1) % k) for i in range(k)]
        return side(np.vstack([ring[loop], [(.5, .5, height)]]), [(*(e if height > 0 else e[::-1]), k) for e in edges])

    full = [0, 1, 2, 3, 4]
    ours, theirs = (full, few) if extra_in_the_face else (few, full)
    fan = [(0, i, i + 1) for i in range(1, len(ours) - 1)] if ours is few else [(1, 2, 3), (1, 3, 4), (1, 4, 0)]
    behind, face, ahead = cone(ours, -1), side(ring[ours], fan), cone(theirs, 1)
    breaks._match(behind, face, ahead)
    assert open_edges(np.concatenate([behind.corners, face.corners])) == 0
    assert open_edges(np.concatenate([ahead.corners, face.corners[:, ::-1]])) == 0
    for s in (behind, face, ahead):
        one, two = s.corners[:, 1] - s.corners[:, 0], s.corners[:, 2] - s.corners[:, 0]
        assert (np.linalg.norm(np.cross(one, two), axis=1) > .1).all()
        np.testing.assert_allclose(s.rows[:, 6], s.rows[:, 0])


# Refusals, each with a step that works -----------------------------------------------------------------------------

def refused(solid, **how) -> Fault:
    with pytest.raises(Fault) as e:
        break_apart(solid, **how)
    assert e.value.next
    return e.value


def test_an_open_solid_is_refused_with_the_place():
    how = dict(at=(0, 0, 0), along=(1, 0, 0), rough=.01)
    assert "3 open edges, the first near (-0.1, -0.1, 0)" in str(refused(mesh(CUBE, FACES[1:]), **how))
    assert "closed solid" in str(refused(ribbon(.3, .1), **how))
    assert "face inwards" in str(refused(mesh(CUBE, FACES[:, ::-1]), **how))


def test_a_break_that_misses_is_refused_with_a_place_that_does_not():
    for x in (.8, -.6, .6):  # past the end, and exactly at each
        fault = refused(PLANK, **{**SNAP, "at": (x, 0, 0)})
        assert "misses the solid" in str(fault) and "at=(0, 0, 0)" in fault.next
    break_apart(PLANK, **{**SNAP, "at": (0, 0, 0)})


def test_a_rough_face_that_would_run_past_the_end_is_refused():
    fault = refused(PLANK, **{**SNAP, "at": (.57, 0, 0)})
    assert "ends 0.03 m from the break" in str(fault) and "rough=0.015" in fault.next
    assert break_apart(PLANK, **{**SNAP, "at": (.57, 0, 0), "rough": .015})[1].volume < 2e-4


@pytest.mark.parametrize("seed", range(4))
def test_a_face_rough_enough_to_cut_off_a_third_piece_is_refused(seed):
    how = dict(at=(0, 0, 0), along=(1, 0, 0), facets=5, seed=seed)
    fault = refused(SLOTTED, rough=.09, **how)
    assert re.search(r"rough=0.09 breaks the solid into [34] pieces", str(fault))
    less = float(re.search(r"use rough=([\d.]+), which leaves two", fault.next)[1])
    assert sum(p.volume for p in break_apart(SLOTTED, rough=less, **how)) == pytest.approx(.0039, rel=1e-5)


def test_a_break_that_crosses_the_solid_twice_is_refused():
    fork = cut(box(.3, .1, .3), box(.1, .2, .3, at=(0, 0, .1)))
    fault = refused(fork, at=(0, 0, .05), along=(0, 0, 1), rough=.01)
    assert "leaves 3 pieces" in str(fault) and "smoother one would too" in str(fault)
    break_apart(fork, at=(0, 0, 0), along=(1, 0, 0), rough=.01)


def test_a_flat_break_in_one_of_the_solids_own_faces_is_refused():
    stool = join(box(.3, .3, .1), box(.1, .1, .3, at=(0, 0, .2)))
    try:
        pieces = break_apart(stool, at=(0, 0, .05), along=(0, 0, 1), rough=0)
    except Fault as fault:
        assert "own faces may lie in the break" in str(fault) and "0.001 m" in fault.next
    else:  # which shape keeps a shared plane is manifold3d's choice
        assert sum(p.volume for p in pieces) == pytest.approx(.009 + .003, rel=1e-5)
    assert break_apart(stool, at=(0, 0, .051), along=(0, 0, 1), rough=0)[0].volume == pytest.approx(.00901, rel=1e-5)


def test_other_slips_are_refused_plainly():
    how = dict(at=(0, 0, 0), along=(1, 0, 0), rough=.01)
    assert "2 separate ones" in str(refused(join(box(.1, .1, .1), box(.1, .1, .1, at=(.3, 0, 0))), **how))
    assert "60 degrees" in str(refused(PLANK, grain=(0, 1, 0), **how))
    assert "weights" in str(refused(mesh(CUBE, FACES, weights={"hips": np.ones(8)}), **how))
    for change, words in [({"along": (0, 0, 0)}, "other than"), ({"rough": -1}, "0 or more"),
                          ({"facets": 1}, "from 2 to 64"), ({"at": (0, 0)}, "shape"),
                          ({"rough": float("nan")}, "finite")]:
        with pytest.raises(ValueError, match=words):
            break_apart(PLANK, **{**how, **change})
    with pytest.raises(TypeError, match="takes a shape"):
        break_apart([PLANK], **how)
    with pytest.raises(TypeError, match="whole-number seed"):
        break_apart(PLANK, seed=1.5, **how)


# The guide ---------------------------------------------------------------------------------------------------------

def test_the_guides_program_gives_each_piece_its_group_materials_collider_and_mass():
    guide = (Path(__file__).resolve().parents[1] / "docs" / "broken-pieces.md").read_text(encoding="utf-8")
    made = {}
    exec(re.search(r"```python\n(.*?)```", guide, re.S)[1], made)

    def built(show):
        asset = made["build"](SimpleNamespace(**{**made["PARAMS"], "show": show}))
        record = PartsRecord.model_validate(asset.to_record(source="plank", params={}))
        blob = asset.binary_bytes()
        level = draw_level(record, 0, binary=BinaryReader(blob) if blob else None)
        return {p.material for p in level.primitives}, gameplay_table(record, level, world_transforms(record))

    whole, snapped, left, right = (built(show) for show in ("whole", "snapped", "left", "right"))
    assert whole[0] == {"old_wood"} and snapped[0] == left[0] == right[0] == {"old_wood", "fresh_wood"}
    assert [len(x[1]["collision"]) for x in (whole, snapped, left, right)] == [1, 2, 1, 1]
    ends = [x[1]["collision"][0] for x in (left, right)]
    assert ends[0]["center"][0] + ends[0]["size"][0] / 2 == pytest.approx(ends[1]["center"][0] - ends[1]["size"][0] / 2)
    assert left[1]["mass_kg"] + right[1]["mass_kg"] == pytest.approx(whole[1]["mass_kg"], rel=1e-5)


def test_a_damage_state_cannot_have_a_collider_of_its_own():
    """What the guide says: states share one collision, which stands on no state's group."""
    from greenware import Asset

    def plank(collide):
        a = Asset("plank")
        a.part(PLANK, group="whole", material="old_wood")
        for name, piece in zip(("left", "right"), break_apart(PLANK, **SNAP)):
            a.part(piece.solid, group=name, material="old_wood")
        a.gameplay(damage={"whole": ["whole"], "snapped": ["left", "right"]})
        collide(a)
        return PartsRecord.model_validate(a.to_record(source="plank", params={}))

    with pytest.raises(ValueError, match="collision and sockets stay shared across damage states"):
        plank(lambda a: a.collision(["left", "right"], shape="hull"))
    assert plank(lambda a: a.collider(box(1.2, .14, .025), name="body")).gameplay.damage[1].groups == ["left", "right"]
