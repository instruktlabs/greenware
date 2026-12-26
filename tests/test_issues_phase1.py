"""Regression tests for Phase 1 issues (#58, #50, #49, #59, #57)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import greenware as gw
from greenware import Asset, box, cylinder, draw, drop, loft, revolve, sweep
from greenware.errors import GreenwareError


def _write(tmp_path: Path, name: str, code: str) -> str:
    p = tmp_path / name
    p.write_text(code, encoding="utf-8")
    return str(p)


# Issue #58: targets(closed=[]) -------------------------------------------------------------------------

def test_targets_accepts_empty_closed_list(tmp_path):
    """Issue #58: targets(triangles=..., closed=[]) means no group has to be closed."""
    prog = _write(
        tmp_path,
        "plain.gw.py",
        "from greenware import Asset, box\n\n"
        "def build(p):\n"
        "    a = Asset('plain')\n"
        "    a.part(box(0.4, 0.4, 0.4), group='box', material='wood')\n"
        "    a.targets(triangles={0: 100}, closed=[])\n"
        "    return a\n",
    )
    res = gw.build(program=prog, out=str(tmp_path / "out"), pictures=False)
    assert res.asset == "plain"


def test_targets_only_empty_closed_list_still_requires_a_target():
    a = Asset("empty")
    a.part(box(0.4, 0.4, 0.4), group="box", material="wood")
    with pytest.raises(ValueError, match="targets\\(\\) needs"):
        a.targets(closed=[])


# Issue #50: build text report shows bundle_generation --------------------------------------------------

def test_build_text_report_prints_bundle_generation(tmp_path):
    """Issue #50: build.text() shows the exact bundle_generation that greenware save requires."""
    prog = _write(
        tmp_path,
        "post.gw.py",
        "from greenware import Asset, box\n\n"
        "def build(p):\n"
        "    a = Asset('post')\n"
        "    a.part(box(0.4, 0.4, 0.4), group='post', material='wood')\n"
        "    return a\n",
    )
    res = gw.build(program=prog, out=str(tmp_path / "out"), pictures=False)
    text = res.text()
    assert f"generation {res.bundle_generation}" in text


# Issue #49: non-empty far level warns when a kept child hangs from a dropped parent --------------------

def test_non_empty_far_level_warns_when_kept_child_lost_with_dropped_parent(tmp_path):
    """Issue #49 follow-up: non-empty far level still warns when a kept group disappears with its parent."""
    prog = _write(
        tmp_path,
        "sign.gw.py",
        "from greenware import Asset, box, cylinder, drop\n\n"
        "def build(p):\n"
        "    a = Asset('sign')\n"
        "    a.part(box(0.2, 0.2, 1.0), group='post', material='wood')\n"
        "    hook = a.part(cylinder(0.01, 0.05), group='hook', material='metal', at=(0.1, 0, 0.8))\n"
        "    a.part(box(0.4, 0.02, 0.3, at=(0, 0, -0.2)), group='board', material='wood', on=hook)\n"
        "    a.levels(2, post='keep', hook=drop(1), board='keep')\n"
        "    return a\n",
    )
    res = gw.build(program=prog, out=str(tmp_path / "out"), pictures=False)
    assert any("board" in w and "hook" in w and "level 1" in w for w in res.warnings)


# Issue #59: revolve() crease_deg -----------------------------------------------------------------------

def _max_side_normal_deviation_deg(shape) -> float:
    m = draw(shape)
    pos = np.asarray(m.positions, dtype=np.float64)
    nrm = np.asarray(m.normals, dtype=np.float64)
    idx = np.asarray(m.indices, dtype=np.int64).reshape(-1, 3)
    worst = 0.0
    for tri in idx:
        p0, p1, p2 = pos[tri]
        fn = np.cross(p1 - p0, p2 - p0)
        fn /= np.linalg.norm(fn)
        if abs(fn[2]) > 0.5:  # skip top/bottom caps
            continue
        for v in tri:
            dot = float(np.clip(np.dot(nrm[v], fn), -1.0, 1.0))
            worst = max(worst, math.degrees(math.acos(dot)))
    return worst


def test_revolve_crease_deg_flat_vs_smooth():
    """Issue #59: default revolve stays smooth; crease_deg=0/59 shades hex sides flat, crease_deg=65 matches loft."""
    default_hex = revolve([(0.5, 0.0), (0.5, 1.0)], sides=6)
    flat_hex = revolve([(0.5, 0.0), (0.5, 1.0)], sides=6, crease_deg=0)
    below_hex = revolve([(0.5, 0.0), (0.5, 1.0)], sides=6, crease_deg=59)
    smooth_hex = revolve([(0.5, 0.0), (0.5, 1.0)], sides=6, crease_deg=65)
    ring = [(0.5 * math.cos(math.tau * k / 6), 0.5 * math.sin(math.tau * k / 6)) for k in range(6)]
    smooth_loft = loft([ring, ring], length=1.0, crease_deg=65)

    assert _max_side_normal_deviation_deg(default_hex) == pytest.approx(30.0, abs=0.1)
    assert _max_side_normal_deviation_deg(flat_hex) == pytest.approx(0.0, abs=1e-4)
    assert _max_side_normal_deviation_deg(below_hex) == pytest.approx(0.0, abs=1e-4)
    assert _max_side_normal_deviation_deg(smooth_hex) == pytest.approx(
        _max_side_normal_deviation_deg(smooth_loft), abs=1e-3
    )


def test_revolve_crease_deg_builds_end_to_end(tmp_path):
    prog = _write(
        tmp_path,
        "nut.gw.py",
        "from greenware import Asset, revolve\n\n"
        "def build(p):\n"
        "    a = Asset('nut')\n"
        "    a.part(revolve([(0.5, 0.0), (0.5, 1.0)], sides=6, crease_deg=0), group='nut', material='metal')\n"
        "    return a\n",
    )
    res = gw.build(program=prog, out=str(tmp_path / "out"), pictures=False)
    assert res.levels[0].triangles > 0


# Issue #57: loft() and sweep() explicit up= and near-upright warning -----------------------------------

def test_loft_and_sweep_explicit_up_prevents_quarter_turn():
    """Issue #57: with up=(0, 1, 0), leaning from 0.00 to 0.20 m keeps width on X and depth on Y with no flip."""
    for kind in ("loft", "sweep"):
        extents = []
        for lean in (0.0, 0.04, 0.05, 0.20):
            path = [(0, 0, 0), (lean, 0, 1)]
            shape = (
                loft([(0.6, 0.2), (0.6, 0.2)], path=path, up=(0, 1, 0))
                if kind == "loft"
                else sweep((0.6, 0.2), path, up=(0, 1, 0))
            )
            pos = np.asarray(draw(shape).positions, dtype=np.float64)
            dx, dy, dz = np.ptp(pos, axis=0)
            extents.append((dx, dy, dz))
        # Y depth stays 0.20 m throughout (never jumps to 0.60 m!)
        for dx, dy, _ in extents:
            assert dy == pytest.approx(0.2, abs=1e-4)
            assert dx >= 0.59


def test_loft_up_validation():
    with pytest.raises(ValueError, match="leave out up"):
        loft([(0.4, 0.2)], 1.0, up=(0, 1, 0))
    with pytest.raises(ValueError, match="non-zero"):
        loft([(0.4, 0.2), (0.4, 0.2)], path=[(0, 0, 0), (0, 0, 1)], up=(0, 0, 0))
    with pytest.raises(GreenwareError, match="starting direction"):
        draw(loft([(0.4, 0.2), (0.4, 0.2)], path=[(0, 0, 0), (0, 0, 1)], up=(0, 0, 1)))


def test_leaning_loft_with_explicit_up_builds_cleanly(tmp_path):
    """Issue #57: passing up=(0, 1, 0) builds cleanly with consistent orientation across the 2.56-degree lean."""
    prog = _write(
        tmp_path,
        "post.gw.py",
        "from greenware import Asset, loft\n\n"
        "PARAMS = {'lean': 0.05}\n\n"
        "def build(p):\n"
        "    a = Asset('post')\n"
        "    a.part(loft([(0.6, 0.2), (0.6, 0.2)], path=[(0, 0, 0), (p.lean, 0, 1)], up=(0, 1, 0)), "
        "group='post', material='wood')\n"
        "    return a\n",
    )
    b1 = gw.build(program=prog, params={"lean": 0.04}, out=str(tmp_path / "out1"), pictures=False)
    b2 = gw.build(program=prog, params={"lean": 0.05}, out=str(tmp_path / "out2"), pictures=False)
    assert b1.warnings == [] and b2.warnings == []
    # Y depth stays 0.20 m at both lean=0.04 and lean=0.05 (no 90-degree flip!)
    assert (b1.bounds.max[1] - b1.bounds.min[1]) == pytest.approx(0.2, abs=1e-3)
    assert (b2.bounds.max[1] - b2.bounds.min[1]) == pytest.approx(0.2, abs=1e-3)
