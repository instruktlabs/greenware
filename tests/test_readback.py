"""MS-13: what Greenware draws, read back as NumPy arrays: `greenware.draw(shape)` and `greenware.read(bundle)`.

Held here:
- every catalogue kind through `draw`, at full detail and far levels, as copies;
- `draw` gives what the build writes: against the GLB of a one-part asset of that shape, at every far level it holds;
- a program that draws its own bevelled box and checks its bounds before returning (the catalogue's example), and a
  refusal from `draw` inside build(p) that keeps its own next step;
- `read` against the decoded GLB at every far level, in the asset's frame; a hinged asset against numbers worked by
  hand; a skinned one against the GLB's inverse bind matrices; a merged 401-part asset split back per part; the
  rifle's colliders and attachment points as the bundle and `measure` give them, and a gap in NumPy equal to
  `measure`'s (the catalogue's example);
- copies, the name `greenware.draw` beside the package `greenware.draw`, and the refusals."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import greenware
from greenware import (bevel, box, capsule, cut, cylinder, ellipsoid, intersect, join, loft, mesh, revolve, ribbon,
                       sphere, stem, sweep, tube)
from greenware.bundle.frame import TO_GLTF, from_gltf
from greenware.errors import GreenwareError
from greenware.guide.catalog import entries_by_id
from helpers.three_ways import sdk

_TETRA = ("np.array([(0, 0, 0), (0.3, 0, 0), (0, 0.3, 0), (0, 0, 0.3)], float)",
          "np.array([(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)])")
# One of every kind the catalogue lists, as a program writes it; the Boolean results and bevels as well.
SHAPES = {
    "box": "box(0.4, 0.3, 0.2)",
    "rounded box": "box(0.4, 0.3, 0.2, radius=0.03)",
    "cylinder": "cylinder(0.1, 0.5, axis='+x')",
    "loft": "loft([(0.3, 0.2), (0.2, 0.1)], length=0.4)",
    "panel": "panel((0.3, 0.2))",
    "sphere": "sphere(0.2)",
    "ellipsoid": "ellipsoid(0.3, 0.2, 0.1)",
    "capsule": "capsule(0.1, 0.5)",
    "sweep": "sweep([(-0.05, -0.05), (0.05, -0.05), (0.05, 0.05), (-0.05, 0.05)], "
             "[(0, 0, 0), (0, 0, 0.3), (0.2, 0, 0.5)])",
    "revolve": "revolve([(0.0, 0.0), (0.2, 0.0), (0.15, 0.3), (0.0, 0.35)])",
    "cut": "cut(box(0.4, 0.4, 0.4), cylinder(0.1, 1.0, at=(0, 0, -0.5)))",
    "join": "join(box(0.4, 0.2, 0.2), box(0.2, 0.4, 0.2, at=(0.05, 0, 0.05)))",
    "intersect": "intersect(box(0.4, 0.4, 0.4), sphere(0.25))",
    "bevel": "bevel(box(0.4, 0.3, 0.2, at=(0, 0, 0.1)), 0.02, segments=3)",
    "bevelled cut": "bevel(cut(box(0.4, 0.4, 0.4), box(0.2, 0.2, 0.6, at=(0.2, 0.2, 0))), 0.01)",
    "mesh": f"mesh({_TETRA[0]}, {_TETRA[1]}, crease_deg=30, values={{'wet': np.arange(4.0) / 3}}, "
            "colors=np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)], float))",
    "stem": "stem(0.6, (0.03, 0.01), sides='round', bend=40)",
    "tube": "tube(0.5, 0.04, bend=30)",
    "ribbon": "ribbon(0.3, 0.1, bend=20)",
    "placed": "cylinder(0.1, 0.3, at=(1, 2, 3), turn=(0, 90, 30))",
}


def made(expression: str):
    return eval(expression, {"np": np, **{k: getattr(greenware, k) for k in greenware.__all__}})


def test_every_catalogue_kind_has_a_shape_here():
    kinds = {e.split(":", 1)[1] for e in entries_by_id() if e.startswith("kind:")}
    drawn = {made(x).kind for x in SHAPES.values()} | {"ellipsoid"}
    assert kinds <= drawn, kinds - drawn


@pytest.mark.parametrize("name", SHAPES)
def test_every_kind_draws_as_plain_arrays_and_copies(name):
    shape = made(SHAPES[name])
    for level in (0, 1, 3):
        d = greenware.draw(shape, level=level)
        n = len(d.positions)
        assert d.positions.shape == (n, 3) and d.normals.shape == (n, 3) and d.uv0.shape == (n, 2)
        assert d.indices.ndim == 2 and d.indices.shape[1] == 3 and d.triangles == len(d.indices) > 0
        assert d.positions.dtype == d.normals.dtype == d.uv0.dtype == np.float64 and d.indices.dtype == np.int64
        assert 0 <= d.indices.min() and d.indices.max() < n
        assert np.allclose(np.linalg.norm(d.normals, axis=1), 1.0)
        assert np.array_equal(d.bounds[0], d.positions.min(axis=0))
        assert "array(" in repr(d)
        # Copies: everything changed in place, then the same shape drawn again comes back as it was before.
        kept = {k: getattr(d, k).copy() for k in ("positions", "normals", "uv0", "indices")}
        kept.update({f"values {k}": v.copy() for k, v in d.values.items()})
        if d.colors is not None:
            kept["colors"] = d.colors.copy()
        for a in (d.positions, d.normals, d.uv0, *d.values.values(), *([d.colors] if d.colors is not None else [])):
            a[...] = 7.0
        d.indices[...] = 0
        again = greenware.draw(shape, level=level)
        for key, was in kept.items():
            now = again.values[key[7:]] if key.startswith("values ") else getattr(again, key)
            assert np.array_equal(now, was), (name, level, key)
    if name == "mesh":
        d = greenware.draw(shape)
        assert set(d.values) == {"wet"} and d.colors.shape == (len(d.positions), 4)
        # The arrays go straight back into mesh(), which draws the same triangles again.
        back = greenware.draw(mesh(d.positions, d.indices, normals=d.normals, uv0=d.uv0, values=d.values,
                                   colors=d.colors))
        assert np.allclose(back.positions, d.positions) and np.array_equal(back.indices, d.indices)


def test_a_far_level_draws_coarser_and_a_bevel_loses_its_strips():
    assert greenware.draw(made(SHAPES["cylinder"]), level=2).triangles < greenware.draw(made(SHAPES["cylinder"])).triangles
    plain = greenware.draw(box(0.4, 0.3, 0.2)).triangles
    strips = [greenware.draw(made(SHAPES["bevel"]), level=k).triangles for k in range(5)]
    assert strips[0] > strips[1] > strips[2] > strips[3] == strips[4] == plain, strips


def test_a_shape_keeps_its_own_place():
    lo, hi = greenware.draw(box(0.2, 0.2, 0.2, at=(1, 0, 0), turn=(0, 0, 45))).bounds
    r = 0.1 * np.sqrt(2)
    assert np.allclose(lo, (1 - r, -r, -0.1)) and np.allclose(hi, (1 + r, r, 0.1))
    foot = greenware.draw(stem(0.5, 0.02)).positions  # a stalk grows from its own origin; along= is a part's
    assert np.isclose(foot[:, 2].min(), 0.0) and np.isclose(foot[:, 2].max(), 0.5)


# --- draw gives what the build writes ----------------------------------------------------------------------------

ONE_PART = '''import numpy as np
from greenware import *


def build(p):
    a = Asset("{name}")
    a.part({shape}, group="body", material="body")
    # A thinned group in another material, so the bundle holds far levels and the body keeps a primitive alone.
    a.parts(stem(0.2, 0.01), group="twig", material="twig", at=[(1 + 0.1 * i, 0, 0) for i in range(8)])
    a.levels(count=6, twig="thin")
    return a
'''


@pytest.mark.parametrize("name", SHAPES)
def test_draw_gives_what_the_build_writes_at_every_far_level(workspace, name):
    from greenware.bundle.read import read_bundle

    asset = "one" + "".join(c for c in name if c.isalpha())
    (workspace / "programs" / f"{asset}.gw.py").write_text(ONE_PART.format(name=asset, shape=SHAPES[name]),
                                                            encoding="utf-8")
    built = sdk("build", program=f"programs/{asset}.gw.py")
    assert "error" not in built, built
    stored = read_bundle(built["bundle"])
    assert len(stored.levels) >= 4, len(stored.levels)
    shape = made(SHAPES[name])
    for level, (_, prims) in enumerate(stored.levels):
        (prim,) = [p for p in prims if p.material == "body"]
        d = greenware.draw(shape, level=level)
        # The GLB holds 32-bit floats in its own frame (Y up, front +Z); its root node is the asset's.
        assert np.array_equal(from_gltf(prim.positions.astype(np.float64)), d.positions.astype(np.float32)), level
        assert np.array_equal(from_gltf(prim.normals.astype(np.float64)), d.normals.astype(np.float32)), level
        assert np.array_equal(prim.uv0, d.uv0.astype(np.float32)), level
        assert np.array_equal(prim.indices.astype(np.int64), d.indices), level
        if name == "mesh":
            assert prim.colors is not None and np.array_equal(prim.colors, d.colors.astype(np.float32))
        # read answers the same arrays, part by part.
        body = greenware.read(built["bundle"], level=level).part("body")
        assert np.allclose(body.positions, d.positions, atol=1e-6) and np.array_equal(body.indices, d.indices)
        assert np.allclose(body.normals, d.normals, atol=1e-6) and np.allclose(body.uv0, d.uv0, atol=1e-6)
        if name == "mesh":
            assert np.allclose(body.values["wet"], d.values["wet"], atol=1e-7)
            assert np.allclose(body.colors, d.colors, atol=1e-7)


# --- draw inside a program -----------------------------------------------------------------------------------------

def test_a_program_checks_its_own_bevelled_box_before_returning(workspace):
    """The catalogue's example: the program draws its bevelled box and checks the bounds itself."""
    example = entries_by_id()["api:draw"]["example"]
    (workspace / "programs" / "plinth.gw.py").write_text(example + "\n", encoding="utf-8")
    built = sdk("build", program="programs/plinth.gw.py")
    assert "error" not in built, built
    # The same check fails the build when the program finds its bounds are not what it wants.
    wrong = example.replace("(0.2, 0.15, 0.2)", "(0.2, 0.15, 0.25)")
    (workspace / "programs" / "plinth.gw.py").write_text(wrong + "\n", encoding="utf-8")
    refused = sdk("build", program="programs/plinth.gw.py")["error"]
    assert refused["code"] == "PROGRAM_FAILED" and "the bevel moved the bounds" in refused["message"], refused


def test_a_refusal_from_draw_inside_a_program_keeps_its_own_step(workspace):
    (workspace / "programs" / "wide.gw.py").write_text('''from greenware import Asset, bevel, box, draw


def build(p):
    a = Asset("wide")
    shape = bevel(box(0.1, 0.1, 0.1), 0.2)
    draw(shape)
    a.part(shape, group="body", material="body")
    return a
''', encoding="utf-8")
    refused = sdk("build", program="programs/wide.gw.py")["error"]
    with pytest.raises(GreenwareError) as direct:
        greenware.draw(bevel(box(0.1, 0.1, 0.1), 0.2))
    assert direct.value.code == "BAD_GEOMETRY" and direct.value.next
    assert refused["code"] == "PROGRAM_FAILED", refused
    assert refused["next"] == direct.value.next, refused
    assert refused["message"].startswith(direct.value.message) and "wide.gw.py line 7" in refused["message"]


# --- read ----------------------------------------------------------------------------------------------------------

def test_read_gives_what_a_parts_function_gave_at_every_far_level(workspace):
    """M2-06 meets MS-13: a value and a colour that a function gives are read back per part, for the vertices that
    level draws, so an author's own check can hold them against the function."""
    from test_vertex_functions import HEIGHT, SLEEVE, SLEEVE_WORLD, local

    Path("programs/sleeve.gw.py").write_text(SLEEVE, encoding="utf-8")
    built = sdk("build", program="programs/sleeve.gw.py")
    assert "error" not in built, built
    counts = []
    for level in range(3):
        part = greenware.read(built["bundle"], level=level).part("sleeve")
        up = local(part.positions, SLEEVE_WORLD)[:, 2] / HEIGHT
        np.testing.assert_allclose(part.values["wet"], up, atol=3e-6)
        np.testing.assert_allclose(part.values["dry"], 0.2, atol=1e-6)
        stain = np.column_stack([0.25 + 0.5 * up, np.full(len(up), 0.3), 0.75 - 0.5 * up])
        np.testing.assert_allclose(part.colors[:, :3], stain, atol=5e-3)
        counts.append(len(part.positions))
    assert len(set(counts)) > 1, counts  # the far levels draw other vertices, and each carries its own answers


@pytest.fixture
def rifle(workspace):
    built = sdk("build", program="programs/rifle.gw.py")
    assert "error" not in built, built
    return built["bundle"]


def test_a_script_reads_the_rifle_and_measures_a_gap_as_measure_does(rifle):
    """The catalogue's example: the receiver's front face and the bumper's back are apart along Y alone."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(entries_by_id()["api:read"]["example"], {})
    mine, theirs = (float(x) for x in out.getvalue().split())
    assert theirs > 0.25 and abs(mine - theirs) < 1e-6, (mine, theirs)
    assert abs(mine - 5.9 * 0.05) < 1e-6  # worked by hand from the program: the bumper sits 5.9 tiles out


def test_read_matches_the_decoded_glb_at_every_level_in_the_assets_frame(rifle):
    from greenware.bundle.read import node_rest, read_bundle

    stored = read_bundle(rifle)
    record = json.loads((Path(rifle) / "rifle.parts.json").read_text(encoding="utf-8"))
    assert len(stored.levels) >= 2
    for level, (doc, prims) in enumerate(stored.levels):
        got = greenware.read(rifle, level=level)
        assert (got.level, got.levels, got.asset) == (level, len(stored.levels), "rifle")
        assert [p.id for p in got.parts] == sorted(p.id for p in got.parts)
        assert sum(p.triangles for p in got.parts) == sum(len(p.indices) for p in prims)
        rest = node_rest(doc)
        for prim in prims:
            m = rest[prim.node]
            want = from_gltf(prim.positions.astype(np.float64) @ m[:3, :3].T + m[:3, 3])
            mine = [p for p in got.parts if p.material == prim.material and p.node == prim.node]
            # Every triangle of the primitive, at rest in the asset's frame, is one of its parts' triangles.
            theirs = np.sort(want[prim.indices].reshape(len(prim.indices), -1), axis=0)
            ours = np.sort(np.concatenate([p.positions[p.indices].reshape(len(p.indices), -1) for p in mine]), axis=0)
            assert np.allclose(theirs, ours, atol=1e-9), (level, prim.material, prim.node)
        for part in got.parts:
            rec = record["parts"][part.id]
            assert (part.group, part.material) == (rec["group"], rec["material"])
    assert "bolt" in {p.group for p in greenware.read(rifle).parts}
    assert "bolt" not in {p.group for p in greenware.read(rifle, level=1).parts}  # bolt=drop(from_level=1)


def test_the_rifles_colliders_and_attachment_points_are_the_bundles_and_measures(rifle):
    got = greenware.read(rifle)
    sidecar = json.loads((Path(rifle) / "rifle.gw.json").read_text(encoding="utf-8"))
    stored = sidecar["gameplay"]["collision"]
    assert [(c.group, c.shape) for c in got.colliders] == [(c["group"], c["shape"]) for c in stored]
    for mine, theirs in zip(got.colliders, stored):
        assert np.array_equal(mine.center, theirs["center"]) and np.array_equal(mine.axis, theirs["axis"])
        assert (mine.radius, mine.length) == (theirs["radius"], theirs["length"])
    full = sdk("measure", bundle=rifle, detail="full")
    measured = full["attachments"]
    assert [a.name for a in got.attachments] == [a["name"] for a in measured] == ["muzzle", "grip", "cheek"]
    for mine, theirs in zip(got.attachments, measured):
        assert (mine.part, mine.group, mine.node) == (theirs["part"], theirs["group"], theirs["node"])
        for key, field in (("position_m", "position"), ("front", "front"), ("up", "up"), ("right", "right"),
                           ("turn_deg", "turn")):
            assert np.array_equal(getattr(mine, field), theirs[key]), (mine.name, key)
    # Each group's bounds as measure reports them, from the parts read back.
    for row in full["groups"]:
        pos = np.concatenate([p.positions for p in got.parts if p.group == row["group"]])
        # measure rounds a group's bounds to 0.1 mm
        assert np.allclose(pos.min(axis=0), row["min"], atol=5e-5) and np.allclose(pos.max(axis=0), row["max"], atol=5e-5)


def test_a_hinged_asset_is_read_at_rest_where_the_program_put_it(workspace):
    built = sdk("build", program="programs/cabinet.gw.py")
    assert "error" not in built, built
    got = greenware.read(built["bundle"])
    door = got.part("door")
    assert door.node is not None  # it rides in its own moving node in the GLB
    # Worked by hand from the program: the door's box, off-centre in the part, on the body turned 25 degrees about Z.
    w, d = 0.8, 0.45
    corners = np.array([(x, y, z) for x in (0, 0.38) for y in (-0.01, 0.01) for z in (0, 0.5)])
    t = np.radians(25)
    rz = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    want = (corners + (-w / 2, -d / 2 - 0.012, 0.05)) @ rz.T
    assert np.allclose(door.bounds[0], want.min(axis=0), atol=1e-6)
    assert np.allclose(door.bounds[1], want.max(axis=0), atol=1e-6)
    # Its normals turn with its node: the door's front face (its own -Y) faces the body's turned -Y.
    front = -rz[:, 1]
    facing = door.normals @ front > 0.999
    assert facing.sum() >= 4 and np.allclose(door.normals[facing], front, atol=1e-6)
    # The flap rides on the lid, which rides on the body: a node in a node, still at rest in the asset.
    flap = got.part("flap")
    assert flap.node is not None and flap.node != got.part("lid").node
    assert np.isclose(flap.bounds[1][2], 0.9 + 0.02 + 0.012, atol=1e-6)


def test_a_skinned_asset_gives_its_bones_joints_and_weights(workspace):
    from greenware.bundle.read import read_bundle

    built = sdk("build", program="programs/figure.gw.py")
    assert "error" not in built, built
    got = greenware.read(built["bundle"])
    skin = read_bundle(built["bundle"]).skin
    assert [b.name for b in got.bones] == [n.name for n in skin.bones]
    by_name = {b.name: i for i, b in enumerate(got.bones)}
    # Each rest frame is the GLB's own: its inverse bind matrix, inverted and turned into the asset's frame.
    c = np.eye(4)
    c[:3, :3] = TO_GLTF
    for bone, ibm in zip(got.bones, skin.ibm):
        glb_rest = np.linalg.inv(ibm.astype(np.float64))
        assert np.allclose(c.T @ glb_rest @ c, bone.rest, atol=1e-5), bone.name  # a change of frame: conjugation
        assert np.allclose(bone.rest[:3, :3].T @ bone.rest[:3, :3], np.eye(3))
    assert got.bones[by_name["shin_l"]].parent == "thigh_l" and got.bones[by_name["hips"]].parent is None
    for part in got.parts:
        assert part.joints.shape == (len(part.positions), 4) and part.joints.dtype == np.int64
        assert part.joints.max() < len(got.bones)
        assert np.allclose(part.weights.sum(axis=1), 1.0, atol=1e-6)
    # The joints name the bones the parts were placed on: the head's corners follow the head bone most.
    head = got.part("head")
    first = head.joints[np.arange(len(head.joints)), head.weights.argmax(axis=1)]
    assert np.mean(first == by_name["head"]) > 0.5
    # Posed: the shin and foot turned a quarter about the knee's own X. Corners held wholly by the head stay, and
    # corners held wholly by the foot turn about the knee.
    shin = got.bones[by_name["shin_l"]].rest
    turn = np.eye(4)
    turn[:3, :3] = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    about_knee = shin @ turn @ np.linalg.inv(shin)
    posed = {b.name: (about_knee @ b.rest if b.name in ("shin_l", "foot_l") else b.rest) for b in got.bones}
    skinning = np.stack([posed[b.name] @ np.linalg.inv(b.rest) for b in got.bones])
    foot = got.part("foot")
    held = foot.weights.max(axis=1) > 0.999
    assert held.any()
    corners = np.column_stack([foot.positions, np.ones(len(foot.positions))])
    moved = np.einsum("nk,nkij,nj->ni", foot.weights, skinning[foot.joints], corners)[:, :3]
    assert np.allclose(moved[held], (corners[held] @ about_knee.T)[:, :3], atol=1e-9)
    assert not np.allclose(moved[held], foot.positions[held], atol=1e-3)


def test_a_merged_many_part_asset_is_split_back_per_part(workspace):
    built = sdk("build", program="programs/bush.gw.py")
    assert "error" not in built, built
    got = greenware.read(built["bundle"])
    record = json.loads((Path(built["bundle"]) / "bush.parts.json").read_text(encoding="utf-8"))
    assert [p.id for p in got.parts] == list(range(401))
    leaf = greenware.draw(ribbon(length=0.08, width=0.04))
    for part in got.parts[1:]:
        assert part.group == "leaf" and part.material == "leaf"
        assert part.triangles == leaf.triangles and len(part.positions) == len(leaf.positions)
        assert np.array_equal(part.indices, leaf.indices)
        assert np.allclose(part.values["dry"], record["parts"][part.id]["values"]["dry"], atol=1e-7)
    assert got.parts[0].group == "culm"
    assert "part" not in got.parts[0].values  # the id says it


def test_the_arrays_read_are_copies(rifle):
    files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(rifle).iterdir() if f.is_file()}
    first = greenware.read(rifle)
    for part in first.parts:
        for a in (part.positions, part.normals, part.uv0, *part.values.values()):
            a[...] = 9.0
        part.indices[...] = 0
    first.colliders[0].center[...] = 9.0
    first.attachments[0].position[...] = 9.0
    again = greenware.read(rifle)
    assert not np.allclose(again.parts[0].positions, 9.0) and again.parts[0].indices.any()
    assert not np.allclose(again.colliders[0].center, 9.0)
    assert not np.allclose(again.attachments[0].position, 9.0)
    assert files == {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(rifle).iterdir() if f.is_file()}


# --- the name, and refusals ----------------------------------------------------------------------------------------

def test_the_function_and_the_drawing_package_share_the_name():
    code = ("import greenware.draw.bevel, greenware.draw.kinds\n"
            "from greenware.draw.kinds import draw_shape\n"
            "import greenware\n"
            "from greenware import box\n"
            "assert callable(greenware.draw) and greenware.draw.__module__ == 'greenware.readback'\n"
            "print(greenware.draw(box(1, 1, 1)).triangles)\n"
            "import greenware.draw.curved\n"
            "from greenware import draw\n"
            "print(draw(box(1, 1, 1)).triangles, 'draw' in greenware.__all__, 'read' in dir(greenware))\n")
    ran = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.split() == ["12", "12", "True", "True"], ran.stdout


@pytest.mark.parametrize("level", [-1, 6, 1.0, True, "0", None])
def test_draw_refuses_a_bad_level(level):
    with pytest.raises(GreenwareError) as e:
        greenware.draw(box(1, 1, 1), level=level)
    assert e.value.code == "BAD_ARGUMENT" and "level" in e.value.message and e.value.next


@pytest.mark.parametrize("given", ["box", None, {"kind": "box"}, greenware.Asset("x")])
def test_draw_refuses_what_is_not_a_shape(given):
    with pytest.raises(GreenwareError) as e:
        greenware.draw(given)
    assert e.value.code == "BAD_ARGUMENT" and "shape" in e.value.message and "box()" in e.value.next


def test_read_refuses_a_missing_bundle_as_measure_does(workspace):
    with pytest.raises(GreenwareError) as e:
        greenware.read("out/nothing_here")
    assert sdk("measure", bundle="out/nothing_here")["error"]["code"] == e.value.code
    assert e.value.next


@pytest.mark.parametrize("level", [-1, 2, 99, 1.0, True])
def test_read_refuses_a_level_the_bundle_lacks(rifle, level):
    with pytest.raises(GreenwareError) as e:
        greenware.read(rifle, level=level)
    assert e.value.code == "BAD_ARGUMENT" and "level" in e.value.message and e.value.next


def test_a_built_part_is_found_by_id_or_group_or_refused(rifle):
    got = greenware.read(rifle)
    assert got.part(0).group == "receiver" and got.part("barrel").id == 1
    with pytest.raises(GreenwareError) as e:
        got.part("wheel")
    assert e.value.code == "BAD_ARGUMENT"


def test_group_slots_keep_each_parts_own_material(workspace):
    built = sdk("build", program="programs/rifle.gw.py", merge="group")
    assert "error" not in built, built
    record = json.loads((Path(built["bundle"]) / "rifle.parts.json").read_text(encoding="utf-8"))
    for part in greenware.read(built["bundle"]).parts:
        assert (part.group, part.material) == (record["parts"][part.id]["group"], record["parts"][part.id]["material"])


COLLIDERS = '''from greenware import Asset, box, cylinder


def build(p):
    a = Asset("guarded")
    a.part(box(0.4, 0.3, 0.2, at=(0, 0, 0.1)), group="crate", material="wood")
    a.part(cylinder(0.1, 0.3, sides=8, at=(1, 0, 0)), group="drum", material="metal")
    a.collision(groups=["crate"], shape="box")
    a.collision(groups=["drum"], shape="hull")
    a.collider(box(0.2, 0.2, 0.2), name="guard", at=(0, 1, 0.1))
    return a
'''


def test_box_hull_and_placed_colliders_are_the_bundles(workspace):
    (workspace / "programs" / "guarded.gw.py").write_text(COLLIDERS, encoding="utf-8")
    built = sdk("build", program="programs/guarded.gw.py")
    assert "error" not in built, built
    stored = json.loads((Path(built["bundle"]) / "guarded.gw.json").read_text(encoding="utf-8"))["gameplay"]["collision"]
    got = greenware.read(built["bundle"]).colliders
    assert [(c.group, c.shape) for c in got] == [(c["group"], c["shape"]) for c in stored]
    assert [c.shape for c in got] == ["box", "hull", "box"]
    crate, drum, guard = got
    assert np.array_equal(crate.size, stored[0]["size"]) and np.array_equal(crate.axes, stored[0]["axes"])
    assert np.allclose(crate.center, (0, 0, 0.1)) and np.allclose(crate.size, (0.4, 0.3, 0.2), atol=2e-6)
    assert drum.points.shape == (len(stored[1]["points"]), 3) and np.array_equal(drum.points, stored[1]["points"])
    assert np.allclose(guard.center, (0, 1, 0.1)) and np.allclose(guard.size, (0.2, 0.2, 0.2))



def test_a_part_is_named_as_measure_names_it(workspace):
    built = sdk("build", program="programs/bush.gw.py")
    got = greenware.read(built["bundle"])
    assert got.part("0").group == "culm" and got.part(5) is got.part("5")
    with pytest.raises(GreenwareError) as e:
        got.part("leaf")  # 400 parts: refused, with their numbers and the way to take them all
    assert e.value.code == "BAD_ARGUMENT" and "400 parts" in e.value.message and "1, 2, 3" in e.value.message
    assert "group('leaf')" in e.value.next and "asset.parts" not in e.value.next
    assert sdk("measure", bundle=built["bundle"], gap=["leaf", "culm"])["error"]["code"] == e.value.code
    leaves = got.group("leaf")
    assert [p.id for p in leaves] == list(range(1, 401))
    for wrong in ("wheel", 999, 1.5, None):
        with pytest.raises(GreenwareError) as e:
            got.part(wrong)
        assert e.value.code == "BAD_ARGUMENT" and "for p in" not in e.value.next
    with pytest.raises(GreenwareError) as e:
        got.group("wheel")
    assert e.value.code == "BAD_ARGUMENT" and "culm, leaf" in e.value.next
    with pytest.raises(GreenwareError) as e:
        got.group(3)
    assert e.value.code == "BAD_ARGUMENT" and "not 3" in e.value.message and "part()" in e.value.next


@pytest.mark.parametrize("call", [
    lambda: greenware.read(42), lambda: greenware.read(None), lambda: greenware.read(["out/rifle"]),
    lambda: greenware.read("out/rifle", level="0"), lambda: greenware.read("out/rifle", level=None),
    lambda: greenware.draw(42), lambda: greenware.draw(box(1, 1, 1), level=[0]),
])
def test_a_wrong_type_is_refused_as_a_greenware_error(workspace, call):
    with pytest.raises(GreenwareError) as e:
        call()
    assert e.value.code == "BAD_ARGUMENT" and e.value.next


def test_the_catalogue_says_draw_checks_a_bevel_at_the_level_drawn():
    said = " ".join(entries_by_id()["api:draw"]["limitations"])
    assert "only at the level it draws" in said and "draw those levels too" in said


@pytest.mark.parametrize("query, first", [("draw", "api:draw"), ("read back", "api:read"),
                                          ("read back arrays", "api:read"), ("own check", "api:draw")])
def test_the_two_entries_are_found_for_reading_arrays_back(query, first):
    assert greenware.discover(query=query, limit=3).matches[0]["id"] == first


@pytest.mark.parametrize("query", ["inside", "inside out mesh", "collider", "build", "rotate a mesh",
                                   "does the server answer", "cover by band", "which way does the socket face"])
def test_the_two_entries_stay_out_of_other_searches(query):
    ids = [m["id"] for m in greenware.discover(query=query, limit=12).matches]
    assert "api:draw" not in ids and "api:read" not in ids, (query, ids)
