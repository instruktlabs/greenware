"""Regression tests for Phase 3 issues (#47, #48, #53, #45)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

import greenware as gw
from greenware import Asset, box, draw, ellipsoid, geom, panel


def _write(tmp_path: Path, name: str, code: str) -> str:
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(code, encoding="utf-8")
    return str(p)


# Issue #47: panel() and geom.fill() one-sided filled polygon -------------------------------------------

def test_panel_and_geom_fill_concave_star_uses_n_minus_2_triangles(tmp_path):
    """Issue #47: a 10-corner concave star draws 8 one-sided triangles instead of 36 from loft."""
    ring = [
        ((0.5 if i % 2 == 0 else 0.2) * math.cos(math.pi / 2 + math.pi * i / 5),
         (0.5 if i % 2 == 0 else 0.2) * math.sin(math.pi / 2 + math.pi * i / 5))
        for i in range(10)
    ]
    pos, idx = geom.fill(ring, axis="-y")
    assert pos.shape == (10, 3)
    assert idx.shape == (8, 3)

    drawn = draw(panel(ring, axis="-y"))
    assert len(drawn.indices) == 8
    # Facing -y means every vertex normal is (0, -1, 0)
    assert np.allclose(drawn.normals, [0.0, -1.0, 0.0], atol=1e-6)

    prog = _write(
        tmp_path,
        "star.gw.py",
        "from math import cos, pi, sin\n"
        "from greenware import Asset, panel\n\n"
        "def build(p):\n"
        "    a = Asset('star')\n"
        "    a.material('gold', base_color='#FFB438')\n"
        "    ring = [((.5 if i % 2 == 0 else .2)*cos(pi/2 + pi*i/5), "
        "(.5 if i % 2 == 0 else .2)*sin(pi/2 + pi*i/5)) for i in range(10)]\n"
        "    a.part(panel(ring, axis='-y'), group='badge', material='gold', at=(0, 0, .5))\n"
        "    return a\n",
    )
    res = gw.build(program=prog, out=str(tmp_path / "out"), pictures=False)
    assert res.levels[0].triangles == 8


# Issue #48: geom.surface() ray query and measure --gap closest points ----------------------------------

def test_geom_surface_places_badge_flush_on_ellipsoid(tmp_path):
    """Issue #48: geom.surface returns exact point, outward normal, and turn to place a part flush."""
    body = ellipsoid(0.2, 0.15, 0.3, at=(0, 0, 0.3))
    hit = geom.surface(body, (0.1, -1.0, 0.4), (0, 1, 0))
    assert hit is not None
    assert hit["normal"][1] < -0.5  # outward normal points toward -y
    # Placing a cylinder with axis='+z', at=hit['point'], turn=hit['turn'] aligns its +z with hit['normal']
    from greenware.draw.mesh import rotation

    rot = rotation(hit["turn"])
    assert np.allclose(rot[:, 2], hit["normal"], atol=1e-4)

    # Miss returns None
    assert geom.surface(body, (5.0, -1.0, 0.4), (0, 1, 0)) is None

    # End-to-end badge program sits flush (gap ~ 0) and measure --gap returns point_a / point_b
    prog = _write(
        tmp_path,
        "badge.gw.py",
        "from greenware import Asset, cylinder, ellipsoid, geom\n\n"
        "PARAMS = {'offset': 0.0}\n\n"
        "def build(p):\n"
        "    a = Asset('badge')\n"
        "    body_shape = ellipsoid(0.2, 0.15, 0.3)\n"
        "    body = a.part(body_shape, group='body', material='cloth', at=(0, 0, 0.3))\n"
        "    hit = geom.surface(body_shape, (0.1, -1.0, 0.1), (0, 1, 0))\n"
        "    pt = tuple(c + p.offset * n for c, n in zip(hit['point'], hit['normal']))\n"
        "    a.part(cylinder(0.03, 0.01, axis='+z'), group='badge', material='metal', on=body, at=pt, turn=hit['turn'])\n"
        "    return a\n",
    )
    flush = gw.build(program=prog, params={"offset": 0.0}, out=str(tmp_path / "out_flush"), pictures=False)
    m_flush = gw.measure(bundle=flush.bundle, gap=["badge", "body"])
    assert m_flush.gap["metres"] < 0.002
    assert "point_a" in m_flush.gap and "point_b" in m_flush.gap
    assert "nearest" in m_flush.text()

    gapped = gw.build(program=prog, params={"offset": 0.05}, out=str(tmp_path / "out_gap"), pictures=False)
    m_gap = gw.measure(bundle=gapped.bundle, gap=["badge", "body"])
    assert 0.04 < m_gap.gap["metres"] < 0.06


# Issue #53: unwrap() deduplication makes repeated beveled shapes fast ----------------------------------

def test_unwrap_deduplicates_repeated_curved_regions(tmp_path):
    """Issue #53: 100 identical beveled boxes (10,800 tris) unwrap quickly via canonical deduplication."""
    pytest.importorskip("xatlas")
    prog = _write(
        tmp_path,
        "unwrap_time.gw.py",
        "from greenware import Asset, bevel, box\n\n"
        "def build(p):\n"
        "    a = Asset('unwrap_time')\n"
        "    a.material('m', base_color='#808080')\n"
        "    for i in range(100):\n"
        "        a.part(bevel(box(0.3, 0.2, 0.1), 0.01), group='g', material='m', "
        "at=(0.5 * (i % 10), 0.5 * (i // 10), 0.05))\n"
        "    a.unwrap(['g'], texels_per_metre=30, size=2048)\n"
        "    return a\n",
    )
    t0 = time.perf_counter()
    res = gw.build(program=prog, out=str(tmp_path / "out"), pictures=False)
    elapsed = time.perf_counter() - t0
    assert res.levels[0].triangles >= 4_000
    assert elapsed < 15.0, f"expected deduplicated unwrap under 15 s, took {elapsed:.2f} s"


# Issue #45: workspace shared helper folders ------------------------------------------------------------

def test_workspace_shared_helper_folder_recorded_bundled_and_checked(tmp_path):
    """Issue #45: declared workspace helper folder imports cleanly, hashes into recipe/source, and checks ok."""
    ws = tmp_path / "studio"
    gw.init(path=str(ws))
    ws_json = ws / ".greenware" / "workspace.json"
    meta = json.loads(ws_json.read_text(encoding="utf-8"))
    meta["helpers"] = ["programs"]
    ws_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    kit = ws / "programs" / "kit.py"
    kit.write_text('RED = "#C03020"\n', encoding="utf-8")
    lamp = _write(
        ws / "programs" / "street",
        "lamp.gw.py",
        "from greenware import Asset, box\n"
        "from kit import RED\n\n"
        "def build(p):\n"
        "    a = Asset('lamp')\n"
        "    a.material('red', base_color=RED)\n"
        "    a.part(box(0.1, 0.1, 1.0), group='post', material='red', at=(0, 0, 0.5))\n"
        "    return a\n",
    )
    b1 = gw.build(program=lamp, out=str(ws / "out"), pictures=False)
    assert not [w for w in b1.warnings if "outside the program" in w]
    recipe1 = json.loads((Path(b1.bundle) / "lamp.recipe.json").read_text(encoding="utf-8"))
    assert "_helpers/kit.py" in recipe1["files"]
    assert "kit" not in recipe1["unresolved_modules"]
    assert (Path(b1.bundle) / "_helpers" / "kit.py").is_file()
    assert gw.check(bundle=b1.bundle).ok

    # Editing the shared helper updates source, recipe_id, and fingerprint.
    kit.write_text('RED = "#20C030"\n', encoding="utf-8")
    b2 = gw.build(program=lamp, out=str(ws / "out"), pictures=False)
    assert b2.source != b1.source
    assert b2.recipe_id != b1.recipe_id
    assert b2.fingerprint != b1.fingerprint
    assert gw.check(bundle=b2.bundle).ok
