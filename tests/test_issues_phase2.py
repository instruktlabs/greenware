"""Regression tests for Phase 2 LOD issues (#52, #56, #51, #54)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import greenware as gw
from greenware.bundle.read import open_bundle, parse_glb
from greenware.errors import GreenwareError
from greenware.matrix.compare import switch_distances


def _write(tmp_path: Path, name: str, code: str) -> str:
    p = tmp_path / name
    p.write_text(code, encoding="utf-8")
    return str(p)


# Issue #52: weighted far-level stand-in on bones -------------------------------------------------------

BENDING_ARM = """import numpy as np
from greenware import Asset, drop, mesh, show_from

PARAMS = {"weighted": 1}


def tube(sides, rings, radius=0.03, length=0.6):
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    z = np.repeat(np.linspace(0, length, rings), sides)
    p = np.stack([radius * np.cos(np.tile(a, rings)), radius * np.sin(np.tile(a, rings)), z], 1)
    i = np.arange((rings - 1) * sides).reshape(-1, sides)
    j = np.roll(i, -1, 1)
    return p, np.concatenate([
        np.stack([i, j, j + sides], -1).reshape(-1, 3),
        np.stack([i, j + sides, i + sides], -1).reshape(-1, 3),
    ]), z / length


def build(p):
    a = Asset("bending_arm")
    root = a.bone("root", at=(0, 0, 0))
    a.bone("tip", on=root, at=(0, 0, 0.3))
    for name, sides, rings, level in (("arm", 24, 24, None), ("arm_far", 5, 4, 1)):
        q, t, up = tube(sides, rings)
        share = np.clip((up - 0.3) / 0.4, 0, 1)
        weights = {"root": 1 - share, "tip": share} if level is None or p.weighted else None
        a.part(mesh(q, t, weights=weights), group=name, on=root, material="cloth")
    a.levels(2, arm=drop(1), arm_far=show_from(1))
    return a
"""


def test_weighted_standin_on_bones_builds_and_unweighted_refuses_helpfully(tmp_path):
    """Issue #52: show_from on bones builds with mesh(..., weights=...) and refuses clearly without weights."""
    prog = _write(tmp_path, "bending_arm.gw.py", BENDING_ARM)
    res = gw.build(program=prog, params={"weighted": 1}, out=str(tmp_path / "out_ok"), pictures=False)
    assert len(res.levels) == 2
    assert res.levels[1].triangles < res.levels[0].triangles

    with pytest.raises(GreenwareError) as exc:
        gw.build(program=prog, params={"weighted": 0}, out=str(tmp_path / "out_bad"), pictures=False)
    assert "weights" in exc.value.message


# Issue #56: replaces() stand-in switch distance --------------------------------------------------------

BUOY = """from greenware import Asset, replaces, sphere

PARAMS = {}


def build(p):
    asset = Asset("buoy")
    asset.part(sphere(0.3, rings=24, segments=48), group="near", material="metal")
    asset.part(sphere(0.3, rings=12, segments=24), group="far", material="metal")
    asset.levels(2, far=replaces("near", from_level=1))
    return asset
"""


def test_replaces_standin_switches_by_surface_distance(tmp_path):
    """Issue #56: replaces() pairs near/far automatically and switches near ~3 m instead of ~374 m."""
    prog = _write(tmp_path, "buoy.gw.py", BUOY)
    res = gw.build(program=prog, out=str(tmp_path / "out"), pictures=False)
    assert len(res.levels) == 2
    assert res.levels[1].triangles < res.levels[0].triangles
    side = json.loads((Path(res.bundle) / "buoy.gw.json").read_text(encoding="utf-8"))
    dists = switch_distances(side)
    assert len(dists) == 1
    assert 1.5 <= dists[0] <= 10.0, f"expected ~3 m switch distance, got {dists[0]}"


# Issue #51: simplify() fallback fraction search --------------------------------------------------------

HANGING_ROPE = """import numpy as np
from greenware import Asset, mesh, simplify

PARAMS = {"laid": 1, "bend": 1.0, "keep": 0.35}


def build(p):
    rings, sides, radius, lay = 110, 9, 0.0085, 0.034
    t = np.linspace(0, 1, rings)
    path = np.stack([
        0.16 * p.bend * np.sin(2.6 * t),
        0.05 * p.bend * np.sin(5 * t),
        -0.55 * t + 0.10 * p.bend * np.sin(np.pi * t),
    ], 1)
    along = np.gradient(path, axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    side = np.cross(along, [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, along)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)[None]
    r = radius * (0.80 + 0.22 * np.abs(np.cos(1.5 * (a - 2 * np.pi * s[:, None] / lay))))
    pts = path[:, None] + r[..., None] * (np.cos(a)[..., None] * side[:, None] + np.sin(a)[..., None] * up[:, None])
    i = np.arange((rings - 1) * sides).reshape(-1, sides)
    j = np.roll(i, -1, 1)
    tri = np.concatenate([
        np.stack([i, i + sides, j + sides], -1).reshape(-1, 3),
        np.stack([i, j + sides, j], -1).reshape(-1, 3),
    ])
    asset = Asset("hanging_rope")
    asset.part(mesh(pts.reshape(-1, 3), tri), group="rope", material="cloth")
    asset.levels(2, rope=simplify(p.keep, error=0.10))
    return asset
"""

BEACH_BALL = """import numpy as np
from greenware import Asset, mesh, simplify

PARAMS = {"keep": 0.5}


def build(p):
    g = (1 + 5 ** 0.5) / 2
    pos = np.array([
        (-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g),
        (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1),
    ])
    tri = np.array([
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ])
    for _ in range(2):
        edges = np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        edge, back = np.unique(edges, axis=0, return_inverse=True)
        m = len(pos) + back.reshape(-1, 3)
        pos = np.vstack([pos, pos[edge].mean(1)])
        tri = np.concatenate([
            np.c_[tri[:, 0], m[:, 0], m[:, 2]],
            np.c_[tri[:, 1], m[:, 1], m[:, 0]],
            np.c_[tri[:, 2], m[:, 2], m[:, 1]],
            m,
        ])
    pos = 0.2 * pos / np.linalg.norm(pos, axis=1, keepdims=True)
    asset = Asset("beach_ball")
    asset.part(mesh(pos + (0, 0, 0.2), tri, crease_deg=180), group="ball", material="cloth")
    asset.levels(2, ball=simplify(p.keep, error=0.10))
    return asset
"""


def test_simplify_fallback_succeeds_on_hanging_rope_and_beach_ball(tmp_path):
    """Issue #51: both hanging_rope (0.35) and beach_ball (0.5) find a passing fallback reduction."""
    rope_prog = _write(tmp_path, "hanging_rope.gw.py", HANGING_ROPE)
    rope = gw.build(program=rope_prog, out=str(tmp_path / "out_rope"), pictures=False)
    assert len(rope.levels) == 2
    assert rope.levels[1].triangles < rope.levels[0].triangles
    assert any("fallback" in w for w in rope.warnings)

    ball_prog = _write(tmp_path, "beach_ball.gw.py", BEACH_BALL)
    ball = gw.build(program=ball_prog, out=str(tmp_path / "out_ball"), pictures=False)
    assert len(ball.levels) == 2
    assert ball.levels[1].triangles < ball.levels[0].triangles
    assert any("fallback" in w for w in ball.warnings)


# Issue #54: far levels duplicate embedded images -------------------------------------------------------

PAINTED_POST = """import numpy as np
from greenware import Asset, cylinder, simplify

PARAMS = {"shared": 0}


def build(p):
    rng = np.random.default_rng(1)
    asset = Asset("painted_post")
    asset.material("paint", base_map=rng.integers(0, 256, (256, 256, 3), dtype=np.uint8), roughness=0.6, metallic=0.0)
    asset.part(cylinder(0.05, 1.0, sides=96), group="post", material="paint")
    asset.levels(3, shared_images=bool(p.shared), post=simplify(0.4, error=0.05))
    return asset
"""


def test_shared_images_removes_far_level_image_copies_and_reports_cost(tmp_path):
    """Issue #54: default reports duplicate image bytes; shared_images=True omits far-level images and check passes."""
    prog = _write(tmp_path, "painted_post.gw.py", PAINTED_POST)
    dup = gw.build(program=prog, params={"shared": 0}, out=str(tmp_path / "out_dup"), pictures=False)
    assert dup.duplicate_image_bytes > 100_000
    assert "shared_images=True" in dup.text()

    shared = gw.build(program=prog, params={"shared": 1}, out=str(tmp_path / "out_shared"), pictures=False)
    assert shared.duplicate_image_bytes == 0
    bdir = Path(shared.bundle)
    l0_size = (bdir / "painted_post.glb").stat().st_size
    l1_size = (bdir / "painted_post.1.glb").stat().st_size
    l2_size = (bdir / "painted_post.2.glb").stat().st_size
    assert l1_size < l0_size / 5
    assert l2_size < l0_size / 5

    doc1, _ = parse_glb((bdir / "painted_post.1.glb").read_bytes())
    assert "images" not in doc1 and "textures" not in doc1
    assert [m["name"] for m in doc1["materials"]] == ["paint"]

    # Reading bundle propagates level-0 images to far levels for Greenware's own viewer, and check passes.
    with open_bundle(bdir) as opened:
        assert opened.sidecar.get("shared_images") is True
        assert opened.levels[1][1][0].base_image is not None
    chk = gw.check(bundle=shared.bundle)
    assert chk.ok
