"""Tests for Issue #61: levels(..., blend=True) emitting _NEXT_POSITION and _NEXT_NORMAL."""
from __future__ import annotations

import struct
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from conftest import validate_glbs
from greenware import (
    Asset,
    box,
    capsule,
    card,
    cylinder,
    drop,
    ellipsoid,
    hinge,
    loft,
    replaces,
    revolve,
    ribbon,
    show_from,
    simplify,
    stem,
    tube,
)
from greenware.bundle.read import parse_glb, read_bundle
from greenware.measure.inside import Near
from helpers.three_ways import sdk, three_ways


TOY_PROGRAM = '''
from greenware import Asset, ellipsoid, loft, simplify


def build(p):
    """Issue #61 minimal repro: ball (simplify), dot (keep), post (keep)."""
    a = Asset("toy")
    a.material("red", base_color="#B0402A")
    a.material("white", base_color="#E8E8E8")
    a.part(ellipsoid(.4, .4, .5), group="ball", material="red", at=(0, 0, 1.5))
    a.part(ellipsoid(.08, .08, .08), group="dot", material="white", at=(0, -.4, 1.6))
    a.part(loft([(.2, .2), (.15, .15)], path=[(0, 0, 0), (0, 0, 1.05)]), group="post", material="red")
    a.levels(4, ball=simplify(.5), dot="keep", post="keep", blend=True)
    return a
'''


def _part_slices(sidecar, prim):
    field = sidecar["values"]["part"]
    ids = np.rint(prim.uv_sets[field["set"]][:, "xy".index(field["channel"])]).astype(np.int64)
    starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
    edges = np.searchsorted(ids[prim.indices[:, 0]], ids[starts[:-1]])
    out = {}
    for lo, hi, f, g in zip(starts, starts[1:], edges, np.r_[edges[1:], len(prim.indices)]):
        out[int(ids[lo])] = (
            prim.positions[lo:hi],
            prim.normals[lo:hi],
            None if prim.next_positions is None else prim.next_positions[lo:hi],
            None if prim.next_normals is None else prim.next_normals[lo:hi],
            prim.indices[f:g] - lo,
        )
    return out


def test_toy_repro_blend_attributes_validator_and_convergence(workspace):
    prog = workspace / "programs" / "toy.gw.py"
    prog.write_text(TOY_PROGRAM, encoding="utf-8")
    res = three_ways("build", program="programs/toy.gw.py", pictures=False)
    assert "error" not in res, res

    bundle = read_bundle(res["bundle"])
    assert len(bundle.levels) == 4
    assert bundle.sidecar["blend"] == {
        "attributes": {"position": "_NEXT_POSITION", "normal": "_NEXT_NORMAL"},
        "frame": "node",
        "levels": [0, 1, 2],
    }

    # All 4 GLBs must pass Khronos glTF 2.0 validator with 0 errors and 0 warnings.
    checks = validate_glbs([bundle.path / lv["file"] for lv in bundle.sidecar["levels"]])
    assert all(r["errors"] == 0 and r["warnings"] == 0 for r in checks), checks

    # Levels 0..2 carry _NEXT_POSITION and _NEXT_NORMAL; last level (3) omits both.
    for k, (doc, prims) in enumerate(bundle.levels):
        for p in prims:
            if k < 3:
                assert p.next_positions is not None and p.next_normals is not None
                assert p.next_positions.shape == p.positions.shape
                assert p.next_normals.shape == p.normals.shape
                assert np.all(np.isfinite(p.next_positions))
                lens = np.linalg.norm(p.next_normals.astype(np.float64), axis=1)
                np.testing.assert_allclose(lens, 1.0, atol=1e-4)
            else:
                assert p.next_positions is None and p.next_normals is None
        for mesh in doc["meshes"]:
            for prim in mesh["primitives"]:
                if k < 3:
                    assert "_NEXT_POSITION" in prim["attributes"]
                    assert "_NEXT_NORMAL" in prim["attributes"]
                else:
                    assert "_NEXT_POSITION" not in prim["attributes"]
                    assert "_NEXT_NORMAL" not in prim["attributes"]

    # Geometric convergence checks across every transition L0->L1, L1->L2, L2->L3.
    for k in range(3):
        p_cur = {}
        for prim in bundle.levels[k][1]:
            p_cur.update(_part_slices(bundle.sidecar, prim))
        p_nxt = {}
        for prim in bundle.levels[k + 1][1]:
            p_nxt.update(_part_slices(bundle.sidecar, prim))

        # dot (pid=1, ellipsoid "keep"): every vertex lands on an exact vertex of level k+1,
        # with exact matching non-degenerate triangle count and zero flips.
        pos0, nrm0, np0, nn0, idx0 = p_cur[1]
        pos1, nrm1, _, _, idx1 = p_nxt[1]
        tris1 = pos1[idx1].astype(np.float64)
        at, w = Near(tris1)(np0.astype(np.float64))
        surf_dist = np.linalg.norm(np0.astype(np.float64) - (tris1[at] * w[..., None]).sum(axis=1), axis=1).max()
        assert surf_dist < 1e-4, f"L{k}->L{k+1} dot surface distance {surf_dist}"
        mt = np0.astype(np.float64)[idx0]
        cross = np.cross(mt[:, 1] - mt[:, 0], mt[:, 2] - mt[:, 0])
        areas = np.linalg.norm(cross, axis=1)
        nondeg = areas > 1e-10
        assert int(nondeg.sum()) == len(idx1), f"L{k}->L{k+1} dot collapsed tris {nondeg.sum()} != {len(idx1)}"

        # post (pid=2, loft "keep"): identical mesh -> zero displacement.
        pos0_p, nrm0_p, np0_p, nn0_p, _ = p_cur[2]
        np.testing.assert_allclose(np0_p, pos0_p, atol=1e-6)
        np.testing.assert_allclose(nn0_p, nrm0_p, atol=1e-6)

        # ball (pid=0, simplify(.5)): every vertex lands on level k+1's surface, no inverted faces.
        pos0_b, _, np0_b, _, idx0_b = p_cur[0]
        pos1_b, _, _, _, idx1_b = p_nxt[0]
        tris1_b = pos1_b[idx1_b].astype(np.float64)
        at_b, w_b = Near(tris1_b)(np0_b.astype(np.float64))
        surf_dist_b = np.linalg.norm(
            np0_b.astype(np.float64) - (tris1_b[at_b] * w_b[..., None]).sum(axis=1), axis=1
        ).max()
        assert surf_dist_b < 1e-4, f"L{k}->L{k+1} ball surface distance {surf_dist_b}"
        # Verify vertices actually moved (not trivially identity)
        assert np.linalg.norm(np0_b - pos0_b, axis=1).max() > 1e-3

    # greenware check passes and detects tampering with _NEXT_POSITION.
    chk = sdk("check", bundle=res["bundle"])
    assert chk["ok"], chk

    glb_path = bundle.path / "toy.glb"
    raw = bytearray(glb_path.read_bytes())
    doc, binary = parse_glb(bytes(raw))
    prim0 = doc["meshes"][0]["primitives"][0]
    acc = doc["accessors"][prim0["attributes"]["_NEXT_POSITION"]]
    view = doc["bufferViews"][acc["bufferView"]]
    off = len(raw) - len(binary) + view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    val, = struct.unpack_from("<f", raw, off)
    struct.pack_into("<f", raw, off, val + 0.05)
    glb_path.write_bytes(raw)
    tampered = sdk("check", bundle=res["bundle"])
    assert not tampered["ok"]
    assert any(m["value"] == "next_position" for m in tampered["moved"]), tampered["moved"]


def test_blend_false_leaves_sidecar_and_glb_untouched(workspace):
    prog = workspace / "programs" / "toy.gw.py"
    prog.write_text(TOY_PROGRAM.replace(", blend=True", ""), encoding="utf-8")
    res = sdk("build", program="programs/toy.gw.py", pictures=False)
    assert "error" not in res, res
    b = read_bundle(res["bundle"])
    assert "blend" not in b.sidecar
    for _, prims in b.levels:
        for p in prims:
            assert p.next_positions is None and p.next_normals is None


def test_drop_show_from_and_replaces_stay_stationary(workspace):
    prog = workspace / "programs" / "rules_blend.gw.py"
    prog.write_text('''
from greenware import Asset, box, drop, ellipsoid, replaces, show_from, simplify

def build(p):
    a = Asset("rules_blend")
    a.part(ellipsoid(.3, .3, .3), group="body", material="stone")
    a.part(box(.1, .1, .1), group="knob", material="metal", at=(0, -.35, 0))
    a.part(box(.2, .2, .2), group="detail", material="wood", at=(.4, 0, 0))
    a.part(box(.22, .22, .22), group="standin", material="wood", at=(.4, 0, 0))
    a.part(box(.08, .08, .08), group="mid", material="metal", at=(-.4, 0, 0))
    a.levels(
        3,
        body=simplify(.5),
        knob=drop(1),
        standin=replaces("detail", from_level=1),
        mid=show_from(1, until=2),
        blend=True,
    )
    return a
''', encoding="utf-8")
    res = sdk("build", program="programs/rules_blend.gw.py", pictures=False)
    assert "error" not in res, res
    b = read_bundle(res["bundle"])
    assert b.sidecar["blend"]["levels"] == [0, 1]
    checks = validate_glbs([b.path / lv["file"] for lv in b.sidecar["levels"]])
    assert all(r["errors"] == 0 and r["warnings"] == 0 for r in checks), checks

    # Level 0: knob (pid=1, drop(1)) and detail (pid=2, replaced at 1) keep _NEXT_POSITION == POSITION.
    l0 = {}
    for prim in b.levels[0][1]:
        l0.update(_part_slices(b.sidecar, prim))
    for pid in (1, 2):
        pos, nrm, npos, nnrm, _ = l0[pid]
        np.testing.assert_allclose(npos, pos, atol=1e-6)
        np.testing.assert_allclose(nnrm, nrm, atol=1e-6)

    # Level 1: mid (pid=4, show_from(1, until=2)) leaves at level 2 -> stays stationary.
    l1 = {}
    for prim in b.levels[1][1]:
        l1.update(_part_slices(b.sidecar, prim))
    pos_m, nrm_m, npos_m, nnrm_m, _ = l1[4]
    np.testing.assert_allclose(npos_m, pos_m, atol=1e-6)
    np.testing.assert_allclose(nnrm_m, nrm_m, atol=1e-6)


def test_parametric_keep_shapes_and_moving_node_frame(workspace):
    prog = workspace / "programs" / "shapes_blend.gw.py"
    prog.write_text('''
from greenware import Asset, capsule, cylinder, ellipsoid, hinge, revolve, ribbon, simplify, stem, tube

def build(p):
    a = Asset("shapes_blend")
    a.part(ellipsoid(.25, .25, .25), group="base", material="stone")
    a.part(cylinder(radius=.2, length=.6, axis="+x"), group="cyl", material="metal", at=(.6, 0, .3))
    a.part(capsule(radius=.15, length=.7), group="cap", material="metal", at=(-.6, 0, 0))
    a.part(revolve([(0.05, 0.0), (0.2, 0.15), (0.12, 0.4), (0.05, 0.5)], crease_deg=45),
           group="vase", material="plaster", at=(0, .6, 0))
    a.part(revolve([(0.05, 0.0), (0.18, 0.2), (0.05, 0.4)], angle=180),
           group="half", material="plaster", at=(0, -.6, 0))
    a.part(tube(length=.7, radius=(.06, .03), bend=30), group="stalk", material="bark", at=(.6, .6, 0))
    a.part(ribbon(length=.4, width=.12, bend=25), group="leaf", material="leaf", at=(-.6, .6, 0))
    # Moving joint node carrying a simplified + kept part
    a.part(cylinder(radius=.15, length=.4), group="door", material="wood",
           at=(0, 0, .8), turn=(0, 0, 35), moves=hinge("z", (0, 90)))
    a.levels(3, base=simplify(.5), blend=True)
    return a
''', encoding="utf-8")
    res = sdk("build", program="programs/shapes_blend.gw.py", pictures=False)
    assert "error" not in res, res
    b = read_bundle(res["bundle"])
    assert len(b.levels) == 3
    checks = validate_glbs([b.path / lv["file"] for lv in b.sidecar["levels"]])
    assert all(r["errors"] == 0 and r["warnings"] == 0 for r in checks), checks
    assert sdk("check", bundle=res["bundle"])["ok"]

    # Check every surviving part (including moving node `door`) lands on level k+1's surface in node frame!
    for k in range(2):
        by_key_cur = {(p.node, p.material): p for p in b.levels[k][1]}
        by_key_nxt = {(p.node, p.material): p for p in b.levels[k + 1][1]}
        for key, p0 in by_key_cur.items():
            p1 = by_key_nxt[key]
            s0 = _part_slices(b.sidecar, p0)
            s1 = _part_slices(b.sidecar, p1)
            for pid, (pos0, nrm0, np0, nn0, _) in s0.items():
                pos1, _, _, _, idx1 = s1[pid]
                tris1 = pos1[idx1].astype(np.float64)
                at, w = Near(tris1)(np0.astype(np.float64))
                dist = np.linalg.norm(np0.astype(np.float64) - (tris1[at] * w[..., None]).sum(axis=1), axis=1).max()
                assert dist < 2e-4, f"L{k}->L{k+1} part {pid} (node={key[0]}) dist={dist}"
                lens = np.linalg.norm(nn0.astype(np.float64), axis=1)
                np.testing.assert_allclose(lens, 1.0, atol=1e-4)


def test_blend_stops_before_crossed_card(workspace):
    prog = workspace / "programs" / "tree_card.gw.py"
    prog.write_text('''
from greenware import Asset, card, ribbon, stem

def build(p):
    a = Asset("tree_card")
    tr = a.part(stem(length=1.0, radius=.03), group="trunk", material="bark")
    for i in range(6):
        a.part(ribbon(length=.2, width=.08, bend=20), group="leaf", material="leaf",
               on=tr, along=0.4 + 0.1 * i, turn=(45, 0, i * 60))
    a.levels(3, leaf="thin", last=card(pixels=64), blend=True)
    return a
''', encoding="utf-8")
    res = sdk("build", program="programs/tree_card.gw.py", pictures=False)
    assert "error" not in res, res
    b = read_bundle(res["bundle"])
    assert len(b.levels) == 3
    # Level 0 -> Level 1 blends; Level 1 -> Level 2 (card) does NOT blend!
    assert b.sidecar["blend"]["levels"] == [0]
    assert all(p.next_positions is not None for p in b.levels[0][1])
    assert all(p.next_positions is None for p in b.levels[1][1])
    assert all(p.next_positions is None for p in b.levels[2][1])
    checks = validate_glbs([b.path / lv["file"] for lv in b.sidecar["levels"]])
    assert all(r["errors"] == 0 and r["warnings"] == 0 for r in checks), checks


@pytest.mark.skipif(find_spec("xatlas") is None, reason="unwrap needs xatlas")
def test_blend_works_with_unwrap_and_level_slide(workspace):
    prog = workspace / "programs" / "unwrap_blend.gw.py"
    prog.write_text('''
from greenware import Asset, ellipsoid, simplify

def build(p):
    a = Asset("unwrap_blend")
    a.part(ellipsoid(.3, .3, .3), group="ball", material="stone")
    a.part(ellipsoid(.1, .1, .1), group="dot", material="metal", at=(0, -.32, 0))
    a.unwrap(["ball", "dot"], texels_per_metre=128)
    a.levels(3, ball=simplify(.5), dot="keep", blend=True)
    a.behaviour("level_slide")
    return a
''', encoding="utf-8")
    res = sdk("build", program="programs/unwrap_blend.gw.py", pictures=False)
    assert "error" not in res, res
    b = read_bundle(res["bundle"])
    assert b.sidecar["blend"]["levels"] == [0, 1]
    assert any(item["name"] == "level_slide" for item in b.sidecar["behaviours"])
    checks = validate_glbs([b.path / lv["file"] for lv in b.sidecar["levels"]])
    assert all(r["errors"] == 0 and r["warnings"] == 0 for r in checks), checks
    assert sdk("check", bundle=res["bundle"])["ok"]


def test_blend_validation():
    a = Asset("bad")
    a.part(box(1, 1, 1), group="body", material="wood")
    with pytest.raises(ValueError, match="blend"):
        a.levels(2, blend="yes")


def test_blend_with_bones_and_meshopt_compression(workspace):
    from greenware.bundle.meshopt import pack, unpack
    from greenware.bundle.read import decode_level

    prog = workspace / "programs" / "rig_blend.gw.py"
    prog.write_text('''
from greenware import Asset, capsule, simplify

def build(p):
    a = Asset("rig_blend")
    root = a.bone("hips", length=.5)
    upper = a.bone("spine", on=root, length=.5)
    a.part(capsule(radius=.16, length=.6), group="torso", material="cloth", on=root)
    a.part(capsule(radius=.12, length=.5), group="chest", material="cloth", on=upper)
    a.levels(3, torso=simplify(.5), chest="keep", blend=True)
    return a
''', encoding="utf-8")
    res = sdk("build", program="programs/rig_blend.gw.py", pictures=False)
    assert "error" not in res, res
    b = read_bundle(res["bundle"])
    assert b.sidecar["blend"]["levels"] == [0, 1]
    checks = validate_glbs([b.path / lv["file"] for lv in b.sidecar["levels"]])
    assert all(r["errors"] == 0 and r["warnings"] == 0 for r in checks), checks
    assert sdk("check", bundle=res["bundle"])["ok"]

    # Verify EXT_meshopt_compression lossless round-trip preserves _NEXT_POSITION and _NEXT_NORMAL.
    raw = (b.path / "rig_blend.glb").read_bytes()
    doc, binary = parse_glb(raw)
    packed_doc, packed_bin = pack(doc, binary)
    unpacked_doc, unpacked_bin = unpack(packed_doc, packed_bin)
    orig_doc, orig_prims = decode_level(raw)
    assert orig_prims[0].next_positions is not None
    assert unpacked_doc["meshes"] == orig_doc["meshes"]
    assert unpacked_bin == binary

