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


def _parts(bundle, level):
    out = {}
    for prim in bundle.levels[level][1]:
        out.update(_part_slices(bundle.sidecar, prim))
    return out


def _texture(bundle, level, pid):
    """A part's texture coordinates, and the ones it slides to."""
    for prim in bundle.levels[level][1]:
        field = bundle.sidecar["values"]["part"]
        mine = np.rint(prim.uv_sets[field["set"]][:, "xy".index(field["channel"])]).astype(np.int64) == pid
        if mine.any():
            return prim.uv0[mine], None if prim.next_uv0 is None else prim.next_uv0[mine]


def _live(corners, faces):
    """The triangles that still have an area."""
    tris = corners.astype(np.float64)[faces]
    size = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    return size > 1e-10


def _named(corners, values=None):
    """Each triangle by where its corners are, whichever it starts from, in order. With `values`, those at its corners
    instead, in the same order: positions alone decide it, so a rounded value cannot swap two triangles."""
    where = np.round(corners.astype(np.float64), 4) + 0.
    turned = [min((tuple(np.roll(t, -k, axis=0).ravel()), k) for k in range(3)) for t in where]
    order = sorted(range(len(where)), key=lambda i: turned[i][0])
    if values is None:
        return [turned[i][0] for i in order]
    return np.array([np.roll(values[i], -turned[i][1], axis=0) for i in order], dtype=np.float64)


def _finished_blend_is_the_next_level(bundle, k, pid):
    """The same triangles, facing the same way, with the same normals at their corners. Nothing extra or missing."""
    _, _, pos, nrm, faces = _parts(bundle, k)[pid]
    next_pos, next_nrm, _, _, next_faces = _parts(bundle, k + 1)[pid]
    faces = faces[_live(pos, faces)]
    assert _named(pos[faces]) == _named(next_pos[next_faces]), (k, pid)
    np.testing.assert_allclose(_named(pos[faces], nrm[faces]), _named(next_pos[next_faces], next_nrm[next_faces]),
                               atol=2e-3, err_msg=f"normals of part {pid} at level {k}")
    tex, next_tex = _texture(bundle, k, pid)[1], _texture(bundle, k + 1, pid)[0]
    np.testing.assert_allclose(_named(pos[faces], tex[faces]), _named(next_pos[next_faces], next_tex[next_faces]),
                               atol=2e-3, err_msg=f"texture of part {pid} at level {k}")


def _finished_blend_lies_on_the_next_level(bundle, k, pid):
    """For a ribbon, which slides along the next level's steps: the same surface cut finer, with the texture and the
    normal that the next level has at each spot."""
    pos, nrm = _parts(bundle, k)[pid][2:4]
    next_pos, next_nrm, _, _, next_faces = _parts(bundle, k + 1)[pid]
    tex, next_tex = _texture(bundle, k, pid)[1], _texture(bundle, k + 1, pid)[0]
    at, w = Near(next_pos[next_faces].astype(np.float64))(pos.astype(np.float64))

    def there(values):
        return (values[next_faces[at]] * w[..., None]).sum(axis=1)

    np.testing.assert_allclose(pos, there(next_pos), atol=2e-5)
    np.testing.assert_allclose(tex, there(next_tex), atol=2e-3)
    facing = there(next_nrm) / np.linalg.norm(there(next_nrm), axis=1, keepdims=True)
    np.testing.assert_allclose(nrm, facing, atol=2e-2)
    assert _apart(bundle, k, pid) < 2e-5


def _apart(bundle, k, pid):
    """The most either surface lies off the other, in metres."""
    _, _, pos, _, faces = _parts(bundle, k)[pid]
    next_pos, _, _, _, next_faces = _parts(bundle, k + 1)[pid]
    ours, theirs = pos[faces[_live(pos, faces)]].astype(np.float64), next_pos[next_faces].astype(np.float64)
    most = 0.
    for surface, other in ((ours, theirs), (theirs, ours)):
        spots = np.concatenate([other.reshape(-1, 3), other.mean(axis=1)])
        at, w = Near(surface)(spots)
        most = max(most, np.linalg.norm((surface[at] * w[..., None]).sum(axis=1) - spots, axis=1).max())
    return most


def test_toy_repro_blend_attributes_validator_and_convergence(workspace):
    prog = workspace / "programs" / "toy.gw.py"
    prog.write_text(TOY_PROGRAM, encoding="utf-8")
    res = three_ways("build", program="programs/toy.gw.py", pictures=False)
    assert "error" not in res, res

    bundle = read_bundle(res["bundle"])
    assert len(bundle.levels) == 4
    assert bundle.sidecar["blend"] == {
        "attributes": {"position": "_NEXT_POSITION", "normal": "_NEXT_NORMAL", "texcoord_0": "_NEXT_TEXCOORD_0"},
        "frame": "node",
        "levels": [0, 1, 2],
        "gap_m": [0., 0., 0.],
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
        # And the other way: nothing of level k+1 is left uncovered.
        for pid in (0, 1, 2):
            _finished_blend_is_the_next_level(bundle, k, pid)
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


HARD_PROGRAM = '''
import numpy as np
from greenware import Asset, mesh, simplify


def grid(n, m):
    a = (np.arange(n)[:, None] * (m + 1) + np.arange(m)).ravel()
    return np.concatenate([np.c_[a, a + m + 1, a + m + 2], np.c_[a, a + m + 2, a + 1]])


def build(p):
    a = Asset("hard")
    n = 16
    t, f = np.meshgrid(np.linspace(0, np.pi, n + 1), np.linspace(0, 2 * np.pi, 2 * n + 1), indexing="ij")
    f[:, -1] = 0
    u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, 2 * n + 1), indexing="ij")
    r = .3 * (1 + .04 * np.sin(5 * f) * np.sin(4 * t) ** 2)
    ball = np.stack([r * np.sin(t) * np.cos(f), r * np.sin(t) * np.sin(f), r * np.cos(t)], -1)
    ball[0], ball[-1] = (0, 0, .3), (0, 0, -.3)
    faces = grid(n, 2 * n)
    row = faces // (2 * n + 1)
    faces = faces[~(((row == 0).sum(1) == 2) | ((row == n).sum(1) == 2))]
    ball = ball.reshape(-1, 3)
    a.part(mesh(ball, faces, uv0=np.stack([v, u], -1).reshape(-1, 2)), group="seam", material="stone")
    x, y = np.meshgrid(np.linspace(-.4, .4, n + 1), np.linspace(-.4, .4, n + 1), indexing="ij")
    z = .06 * np.sin(9 * x) * np.cos(7 * y)
    a.part(mesh(np.stack([x, y, z], -1).reshape(-1, 3), grid(n, n)), group="open", material="cloth", at=(1, 0, 0))
    points, triangles, normals = [], [], []
    s, w = np.meshgrid(np.linspace(-1, 1, 11), np.linspace(-1, 1, 11), indexing="ij")
    for axis in range(3):
        for sign in (-1, 1):
            c, g = np.zeros((11, 11, 3)), np.zeros((11, 11, 3))
            c[..., axis] = sign * (1 + .15 * (1 - s ** 2) * (1 - w ** 2))
            c[..., (axis + 1) % 3], c[..., (axis + 2) % 3] = s * sign, w
            g[..., axis] = sign
            triangles.append(grid(10, 10) + 121 * len(points))
            points.append(c.reshape(-1, 3) * .25)
            normals.append(g.reshape(-1, 3))
    a.part(mesh(np.concatenate(points), np.concatenate(triangles), normals=np.concatenate(normals)),
           group="crease", material="metal", at=(2, 0, 0))
    a.part(mesh(np.concatenate([ball * .5, ball * .4 + [.35, 0, 0]]), np.concatenate([faces, faces + len(ball)])),
           group="pair", material="wood", at=(3, 0, 0))
    half = simplify(.5, error=.05)
    a.levels(3, seam=half, open=half, crease=half, pair=half, blend=True)
    return a
'''


def test_reduced_meshes_close_exactly_into_the_next_level(workspace):
    """A seam with poles, an open edge, hard creases and a part in two pieces."""
    (workspace / "programs" / "hard.gw.py").write_text(HARD_PROGRAM, encoding="utf-8")
    res = sdk("build", program="programs/hard.gw.py", pictures=False)
    assert "error" not in res, res
    b = read_bundle(res["bundle"])
    assert b.sidecar["blend"]["gap_m"] == [0., 0.]
    for k in range(2):
        for pid in range(4):
            assert len(_parts(b, k + 1)[pid][4]) < .9 * len(_parts(b, k)[pid][4]), (k, pid)
            _finished_blend_is_the_next_level(b, k, pid)


def test_a_map_that_cannot_be_exact_says_so():
    from greenware.levels.collapse import collapse

    side = np.linspace(0., 1., 5)
    x, y = np.meshgrid(side, side, indexing="ij")
    points = np.stack([x, y, 0. * x], -1).reshape(-1, 3)
    a = (np.arange(4)[:, None] * 5 + np.arange(4)).ravel()
    faces = np.concatenate([np.c_[a, a + 5, a + 6], np.c_[a, a + 6, a + 1]])
    corners = [0, 20, 24, 4]
    square, half = np.array([(0, 1, 2), (0, 2, 3)]), np.array([(0, 1, 2)])
    to, rows, exact = collapse(points, faces, points[corners], square)
    assert exact
    np.testing.assert_array_equal(to[corners], points[corners])
    np.testing.assert_array_equal(to[rows >= 0], points[corners][rows[rows >= 0]])
    live = faces[_live(to, faces)]  # what is left is the square, each corner with its vertex
    assert sorted(min(tuple(np.roll(t, -k)) for k in range(3)) for t in rows[live]) == [(0, 1, 2), (0, 2, 3)]
    # The same square cannot close into a triangle of it that turns the other way, nor onto a corner it never had.
    assert not collapse(points, faces, points[corners], half[:, ::-1])[2]
    assert collapse(points, faces, points[corners] + [0, 0, .1], square) is None


def test_blend_needs_no_scipy(workspace, monkeypatch):
    """A plain install has no scipy. `check` draws and blends every level again in this process."""
    import sys

    (workspace / "programs" / "round.gw.py").write_text('''
from greenware import Asset, cylinder, ellipsoid, revolve, simplify, tube


def build(p):
    a = Asset("round")
    a.part(ellipsoid(.2, .2, .2), group="ball", material="stone")
    a.part(cylinder(radius=.2, length=.6), group="can", material="metal", at=(.6, 0, 0))
    a.part(revolve([(.05, 0), (.2, .15), (.05, .5)]), group="vase", material="plaster", at=(0, .6, 0))
    a.part(tube(length=.7, radius=(.06, .03), bend=30), group="stalk", material="bark", at=(.6, .6, 0))
    a.levels(2, ball=simplify(.5), blend=True)
    return a
''', encoding="utf-8")
    res = sdk("build", program="programs/round.gw.py", pictures=False)
    assert "error" not in res, res
    for name in [n for n in sys.modules if n.split(".")[0] == "scipy"] + ["scipy", "scipy.spatial"]:
        monkeypatch.setitem(sys.modules, name, None)
    assert sdk("check", bundle=res["bundle"])["ok"]


def test_parts_that_leave_close_into_the_surface_they_sit_on(workspace):
    prog = workspace / "programs" / "rules_blend.gw.py"
    prog.write_text('''
from greenware import Asset, box, drop, ellipsoid, hinge, replaces, show_from, simplify

def build(p):
    a = Asset("rules_blend")
    body = a.part(ellipsoid(.3, .3, .3), group="body", material="stone")
    a.part(box(.1, .1, .1), group="knob", material="metal", at=(0, -.35, 0))
    a.part(box(.2, .2, .2), group="detail", material="wood", at=(.4, 0, 0))
    a.part(box(.22, .22, .22), group="standin", material="wood", at=(.4, 0, 0))
    a.part(box(.08, .08, .08), group="mid", material="metal", at=(-.4, 0, 0))
    door = a.part(box(.4, .03, .5), group="door", material="wood", at=(0, .8, 0), moves=hinge("z", (0, 90)))
    # Nearer to the body than to its own door, which it still has to stay on.
    a.part(box(.03, .3, .03), group="handle", material="metal", on=door, at=(0, -.16, 0))
    a.levels(
        3,
        body=simplify(.5),
        knob=drop(1),
        handle=drop(1),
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
    assert sdk("check", bundle=res["bundle"])["ok"]

    body, knob, detail, standin, mid, door, handle = range(7)
    first, second, last = (_parts(b, k) for k in range(3))
    for parts, after, pid, seat in ((first, second, knob, body), (first, second, handle, door), (second, last, mid, body)):
        assert pid not in after
        pos, nrm, npos, nnrm, _ = parts[pid]
        assert np.ptp(npos, axis=0).max() < 1e-6, pid  # no area left, so nothing to see when it goes
        tris = after[seat][0][after[seat][4]].astype(np.float64)
        at, w = Near(tris)(npos[:1].astype(np.float64))
        assert np.linalg.norm((tris[at] * w[..., None]).sum(axis=1) - npos[:1]) < 1e-5, pid
        np.testing.assert_allclose(nnrm, nrm, atol=1e-6)
    # The part a stand-in replaces ends on the stand-in, which is 1 cm larger all round.
    pos, _, npos, _, _ = first[detail]
    np.testing.assert_allclose(np.abs(npos - pos).max(axis=1), .01, atol=1e-5)
    assert b.sidecar["blend"]["gap_m"][0] >= .01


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
    a.part(revolve([(0, 0), (.15, .2), (0, .5)]), group="tip", material="plaster", at=(.6, -.6, 0))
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

    assert b.sidecar["blend"]["gap_m"] == pytest.approx([0., 0.], abs=2e-6)
    for k in range(2):
        for pid in range(9):
            leaf = pid == 7
            (_finished_blend_lies_on_the_next_level if leaf else _finished_blend_is_the_next_level)(b, k, pid)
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
                assert _apart(b, k, pid) < 2e-4, (k, pid)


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


def test_files_with_one_level_leave_the_blend_out(workspace):
    """A web copy and a scene's own GLB have no next level to slide into."""
    from greenware.bundle.read import accessor, parse_glb
    from greenware.optimize import optimize

    (workspace / "programs" / "pebble.gw.py").write_text('''
from greenware import Asset, ellipsoid, simplify


def build(p):
    a = Asset("pebble")
    a.part(ellipsoid(.3, .2, .2), group="body", material="stone")
    a.levels(2, body=simplify(.5), blend=True)
    return a
''', encoding="utf-8")
    (workspace / "programs" / "beach.scene.gw.py").write_text('''
from greenware import Scene


def build(p):
    s = Scene("beach")
    pebble = s.asset("pebble.gw.py")
    s.place(pebble, at=(0, 0, 0))
    s.place(pebble, at=(1, 0, 0), turn=40)
    return s
''', encoding="utf-8")
    scene = sdk("build", program="programs/beach.scene.gw.py", pictures=False)
    assert "error" not in scene, scene
    assert sdk("check", bundle=scene["bundle"])["ok"]
    alone = sdk("build", program="programs/pebble.gw.py", pictures=False)
    optimize(bundle=alone["bundle"], out="web", profile="exact", meshopt=False)

    def drawn(path):
        doc, binary = parse_glb(path.read_bytes())
        (row,) = [p["attributes"] for m in doc["meshes"] for p in m["primitives"]]
        assert len(doc["accessors"]) == len({*row.values()}) + 1 + sum(len(a["samplers"]) * 2 for a in doc.get("animations", []))
        return set(row), accessor(doc, binary, row["POSITION"])

    names, place = drawn(workspace / alone["bundle"] / "pebble.glb")
    blend = {"_NEXT_POSITION", "_NEXT_NORMAL", "_NEXT_TEXCOORD_0"}
    assert blend < names
    for path in (workspace / "web" / "pebble.glb", workspace / scene["bundle"] / "beach.scene.glb"):
        left, same = drawn(path)
        assert left == names - blend, path
        np.testing.assert_array_equal(same, place)
