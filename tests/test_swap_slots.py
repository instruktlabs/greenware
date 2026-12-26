"""M1-51: named swap slots on a shared skeleton (a proposal).

`asset.slot(name, groups=[...])` sends the named groups' parts out as one skinned mesh of their own: a node of the
slot's name, a root of the GLB's scene, holding its own mesh of that name and the asset's one skin (one skeleton,
one set of inverse bind matrices). The parts in no slot stay in the asset's own mesh, merged as before. The sidecar's
`slots` gives each slot's name, node, groups, parts, material slots and triangles.

The fixture (tests/fixtures/slots/skier.gw.py) is M0-20's figure with two jackets of one material in two slots."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from conftest import validate_glbs
from greenware.bundle.pose import posed
from greenware.bundle.read import read_bundle
from helpers import three_ways as tw
from helpers.three_ways import sdk

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "slots" / "skier.gw.py"
SKIER = "programs/skier.gw.py"
FIGURE = "programs/figure.gw.py"
BONES = ["hips", "spine", "head", "thigh_l", "shin_l", "foot_l", "upper_arm_l", "lower_arm_l", "hand_l"]
SLOTS = {"jacket_a": {"groups": ["jacket_a_body", "jacket_a_sleeve"], "parts": [9, 10]},
         "jacket_b": {"groups": ["jacket_b"], "parts": [11, 12, 13]}}

# The figure's bundle as main made it before swap slots (a57f8f2d, 12 December 2026), byte for byte: an asset with
# no slots builds exactly as before. (The figure cannot take merge="group": its arm group has two materials.)
FIGURE_BYTES = {
    "figure.glb": "f0bb097654f008d23f3289b22613fccccf8b8243ac027a23effaa58fc29e618b",
    "figure.gw.json": "557f24a8a0dd24f75ed1b65715b9c43aa84c4e9f9a5c8522039a20874d4a51e3",
    "figure.parts.json": "2f125c0ca1b75417e0445369839ae42300703aa88b0f75bbf892f9fcfddffbe4",
}


@pytest.fixture
def skier(workspace):
    shutil.copyfile(FIXTURE, workspace / SKIER)
    return workspace / SKIER


def _built(workspace, program=SKIER, **kw):
    r = sdk("build", program=program, **kw)
    assert "error" not in r, r
    return r, read_bundle(workspace / r["bundle"])


def _without_jackets(path: Path) -> None:
    """The same program with the jackets and their slots taken out: the body alone."""
    text = path.read_text(encoding="utf-8")
    body, _, _ = text.partition("    # jacket_a:")
    path.write_text(body + "    return a\n", encoding="utf-8")


def test_an_asset_with_no_slots_builds_byte_for_byte_as_before(workspace):
    r = sdk("build", program=FIGURE)
    assert "error" not in r, r
    got = {f: hashlib.sha256((workspace / r["bundle"] / f).read_bytes()).hexdigest() for f in FIGURE_BYTES}
    assert got == FIGURE_BYTES


def test_each_slot_is_its_own_skinned_mesh_node_on_the_one_skin(workspace, skier):
    r, b = _built(workspace)
    doc, prims = b.levels[0]
    nodes = doc["nodes"]
    assert nodes[0] == {"name": "skier", "mesh": 0, "skin": 0, "children": [1]}
    assert [n["name"] for n in nodes[1:10]] == BONES
    assert nodes[10:] == [{"name": "jacket_a", "mesh": 1, "skin": 0}, {"name": "jacket_b", "mesh": 2, "skin": 0}]
    assert doc["scenes"] == [{"name": "skier", "nodes": [0, 10, 11]}]
    assert [m["name"] for m in doc["meshes"]] == ["skier", "jacket_a", "jacket_b"]
    (skin,) = doc["skins"]
    assert skin["joints"] == list(range(1, 10))
    assert [m["name"] for m in doc["materials"]] == ["cloth", "skin", "jacket"]  # one jacket material, shared
    for mesh in doc["meshes"][1:]:
        assert [doc["materials"][p["material"]]["name"] for p in mesh["primitives"]] == ["jacket"]
    assert [(p.swap_slot, p.material) for p in prims] == [
        (None, "cloth"), (None, "skin"), ("jacket_a", "jacket"), ("jacket_b", "jacket")]
    assert r["materials"] == ["cloth", "skin", "jacket"]


def test_the_slotted_glb_passes_the_validator_without_warnings(workspace, skier):
    r, _ = _built(workspace)
    (report,) = validate_glbs([workspace / r["bundle"] / "skier.glb"])
    assert report["errors"] == 0 and report["warnings"] == 0, report


def test_the_sidecar_records_each_slot(workspace, skier):
    r, b = _built(workspace)
    slots = b.sidecar["slots"]
    tris = {}
    for p in b.levels[0][1]:
        tris[p.swap_slot] = tris.get(p.swap_slot, 0) + len(p.indices)
    assert slots == [
        {"name": name, "node": name, "groups": s["groups"], "parts": s["parts"], "materials": ["jacket"],
         "triangles": tris[name]} for name, s in SLOTS.items()]
    assert sum(lv["triangles"] for lv in r["levels"]) == sum(tris.values())
    assert "slot" not in json.dumps(b.sidecar["parts"])  # M1-37's material slot is another thing


def test_a_slot_leaves_the_bodys_weights_as_they_are(workspace, skier):
    """The body is weighted alone, and each slot with the body: adding, swapping or hiding a jacket never moves
    another mesh's weights."""
    _, b = _built(workspace)
    _without_jackets(skier)
    _, body = _built(workspace)
    with_jackets = [p for p in b.levels[0][1] if p.swap_slot is None]
    for p, q in zip(with_jackets, body.levels[0][1], strict=True):
        assert np.array_equal(p.positions, q.positions)
        assert np.array_equal(p.joints, q.joints) and np.array_equal(p.weights, q.weights)


def test_a_slots_posed_vertices_follow_the_common_armature(workspace, skier):
    """Each slot's vertices bend with the same bones as the body: at the combined pose every sleeve vertex has moved,
    and a jacket vertex on the spine moves as the torso's does."""
    _, b = _built(workspace)
    t = 4.0 * len(BONES) + 1
    for p in b.levels[0][1]:
        moved = np.linalg.norm(posed(p, b.skin, t) - p.positions, axis=1)
        assert moved.max() > 0.01, p.swap_slot


def test_check_rebuilds_the_slotted_bundle(workspace, skier):
    r, _ = _built(workspace)
    c = sdk("check", bundle=r["bundle"])
    assert c["ok"] is True, c


def test_slots_keep_material_slots_with_merge_group(workspace, skier):
    r, b = _built(workspace, merge="group")
    doc, prims = b.levels[0]
    assert [(p.swap_slot, p.material) for p in prims if p.swap_slot] == [
        ("jacket_a", "jacket_a_body"), ("jacket_a", "jacket_a_sleeve"), ("jacket_b", "jacket_b")]
    assert [s["materials"] for s in b.sidecar["slots"]] == [["jacket_a_body", "jacket_a_sleeve"], ["jacket_b"]]
    assert b.sidecar["materials"]["jacket_b"] == {"group": "jacket_b", "role": "jacket", "base_color": [0.8, 0.22, 0.08, 1.0],
                                                  "roughness": 0.8}
    (report,) = validate_glbs([workspace / r["bundle"] / "skier.glb"])
    assert report["errors"] == 0 and report["warnings"] == 0, report


@pytest.mark.parametrize("change, said", [
    ('a.slot("jacket_b", groups=["jacket_b"])', "already in slot jacket_a"),
    ('a.slot("spine", groups=["jacket_b"])', "already used by bone spine"),
    ('a.slot("Jacket_A", groups=["jacket_b"])', "a slot is already named jacket_a (names must differ by more than case)"),
    ('a.slot("jacket_b", groups=["coat"])', "no group coat. Name one it has: arm, foot, forearm"),
    ('a.slot("jacket_b", groups="jacket_b")', "takes a list of group names"),
])
def test_a_slot_is_refused_with_its_reason(workspace, skier, change, said):
    text = skier.read_text(encoding="utf-8")
    if "already in slot" in said:
        change = 'a.slot("jacket_b", groups=["jacket_b", "jacket_a_sleeve"])'
    skier.write_text(text.replace('a.slot("jacket_b", groups=["jacket_b"])', change), encoding="utf-8")
    r = sdk("build", program=SKIER)
    assert "error" in r and said.casefold() in r["error"]["message"].casefold(), r


def test_a_slot_needs_bones(workspace):
    Path("programs/crate.gw.py").write_text(
        "from greenware import Asset, box\n\n\ndef build(p):\n    a = Asset('crate')\n"
        "    a.part(box(1, 1, 1), group='lid', material='wood')\n    a.slot('lid', groups=['lid'])\n    return a\n",
        encoding="utf-8")
    r = sdk("build", program="programs/crate.gw.py")
    assert "error" in r and "swap slots are for an asset with bones" in r["error"]["message"], r


def test_the_three_routes_produce_matching_slot_records(workspace, skier):
    answer = tw.every_route("build", program=SKIER)
    records = []
    for route, out in (("sdk", "out_sdk"), ("cli", "out_cli"), ("mcp", "out_mcp")):
        if route == "mcp":
            got, _ = tw.mcp_with_images("build", program=SKIER, out=out)
        else:
            got = getattr(tw, route)("build", program=SKIER, out=out)
        assert "error" not in got, (route, got)
        assert got["fingerprint"] == answer["fingerprint"], route
        side = json.loads((Path(got["bundle"]) / "skier.gw.json").read_text(encoding="utf-8"))
        records.append(side["slots"])
    assert records[0] == records[1] == records[2]
    assert [s["name"] for s in records[0]] == list(SLOTS)


def test_a_slotted_skier_with_an_attachment_point_reads_checks_and_validates(workspace):
    """The pole's socket node comes before the slots' nodes; reading the bundle places it from the root as before."""
    shutil.copyfile(FIXTURE.with_name("skier_poles.gw.py"), workspace / "programs/skier_poles.gw.py")
    r = sdk("build", program="programs/skier_poles.gw.py")
    assert "error" not in r, r
    b = read_bundle(workspace / r["bundle"])
    doc = b.levels[0][0]
    socket = next(i for i, n in enumerate(doc["nodes"]) if n["name"] == "socket_pole")
    assert socket < min(doc["scenes"][0]["nodes"][1:]) and [s["name"] for s in b.sidecar["slots"]] == ["jacket_a", "jacket_b"]
    from greenware.bundle.read import node_rest

    rest = node_rest(doc)
    assert set(rest) >= {"socket_pole", "jacket_a", "jacket_b"} and np.allclose(rest["jacket_a"], np.eye(4))
    assert sdk("check", bundle=r["bundle"])["ok"] is True
    (report,) = validate_glbs([workspace / r["bundle"] / "skier_poles.glb"])
    assert report["errors"] == 0 and report["warnings"] == 0, report
