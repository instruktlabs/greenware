"""Parity and isolation tests for the perf/fast-test-suite optimizations."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import greenware as gw
from greenware.errors import GreenwareError
from greenware.measure.inside import Near
from greenware.ops import cli as gw_cli
from greenware.run import native as gw_native


def _write_program(folder: Path, name: str, body: str) -> Path:
    path = folder / name
    path.write_text(body, encoding="utf-8")
    return path


def test_near_super_box_matches_brute_force_on_large_mesh():
    """Near switches to a 2-level super-box hierarchy when len(starts) > 64 (>1024 faces)."""
    rng = np.random.default_rng(7)
    n_tris = 1400  # > 64 * 16 = 1024 triggers use_super=True
    base = rng.uniform(-2.0, 2.0, size=(n_tris, 3))
    offsets = rng.uniform(-0.08, 0.08, size=(n_tris, 2, 3))
    faces = np.stack([base, base + offsets[:, 0], base + offsets[:, 1]], axis=1)
    spots = rng.uniform(-2.2, 2.2, size=(120, 3))

    near = Near(faces)
    assert len(near.starts) > 64
    tri_idx, weights = near(spots)

    # Compare against exact point-to-triangle distance on every face (brute force).
    pts_hit = (
        weights[:, 0:1] * faces[tri_idx, 0]
        + weights[:, 1:2] * faces[tri_idx, 1]
        + weights[:, 2:3] * faces[tri_idx, 2]
    )
    got_d2 = np.sum((spots - pts_hit) ** 2, axis=1)

    from greenware.measure.inside import closest

    best_d2 = np.full(len(spots), np.inf)
    for i in range(len(spots)):
        p = np.broadcast_to(spots[i], (n_tris, 3))
        w = closest(p, faces[:, 0], faces[:, 1], faces[:, 2])
        q = w[:, 0:1] * faces[:, 0] + w[:, 1:2] * faces[:, 1] + w[:, 2:3] * faces[:, 2]
        best_d2[i] = float(np.min(np.sum((p - q) ** 2, axis=1)))
    assert np.allclose(got_d2, best_d2, atol=1e-11, rtol=1e-9)


def test_cli_app_for_matches_full_app_for_subcommands_and_unknown():
    """Lazy single-subcommand app caching handles known ops, extra commands, flags, and unknown commands."""
    assert gw_cli._app_for(["--version"]) is gw_cli._cached_app()
    assert gw_cli._app_for([]) is gw_cli._cached_app()
    a1 = gw_cli._app_for(["discover", "--capabilities"])
    a2 = gw_cli._app_for(["discover", "--help"])
    assert a1 is a2
    assert gw_cli._app_for(["not-a-real-command"]) is gw_cli._cached_app()


def test_standby_and_reuse_match_cold_child(tmp_path, monkeypatch):
    """Cold, standby, and reuse runners produce identical records, modules, and external lists."""
    (tmp_path / "helper.py").write_text("SIZE = 0.5\n", encoding="utf-8")
    prog = _write_program(
        tmp_path,
        "boxer.gw.py",
        "from greenware import Asset, box\n"
        "from helper import SIZE\n\n"
        "def build(p):\n"
        "    print('noisy stdout should not break protocol')\n"
        "    a = Asset('boxer')\n"
        "    a.part(box(SIZE, SIZE, SIZE), group='body', material='wood')\n"
        "    return a\n",
    )

    monkeypatch.setenv("GREENWARE_NO_STANDBY", "1")
    monkeypatch.delenv("GREENWARE_TEST_REUSE_CHILD", raising=False)
    cold = gw_native.run_program(prog, {})

    monkeypatch.delenv("GREENWARE_NO_STANDBY", raising=False)
    gw_native._close_standby()
    # First call primes _SEEN_STANDBY; second call spawns standby; third call consumes standby.
    _ = gw_native.run_program(prog, {})
    _ = gw_native.run_program(prog, {})
    standby_res = gw_native.run_program(prog, {})
    gw_native._close_standby()

    monkeypatch.setenv("GREENWARE_TEST_REUSE_CHILD", "1")
    reuse_1 = gw_native.run_program(prog, {})
    reuse_2 = gw_native.run_program(prog, {})
    gw_native._close_standby()

    for res in (standby_res, reuse_1, reuse_2):
        assert res["asset"] == cold["asset"]
        assert res["parts"] == cold["parts"]
        assert res["_modules"] == cold["_modules"] == ["helper.py"]
        assert res["_external"] == cold["_external"]
        assert res["_observed"] == cold["_observed"]


def test_reuse_child_recovers_after_dirty_exit_and_timeout(tmp_path, monkeypatch):
    """Dirty env mutation triggers clean worker exit, and timeout kills and replaces the worker."""
    dirty_prog = _write_program(
        tmp_path,
        "dirty.gw.py",
        "import os\nfrom greenware import Asset, box\n\n"
        "def build(p):\n"
        "    os.environ['GW_DIRTY_MARKER'] = '1'\n"
        "    a = Asset('dirty')\n"
        "    a.part(box(0.4, 0.4, 0.4), group='b', material='wood')\n"
        "    return a\n",
    )
    clean_prog = _write_program(
        tmp_path,
        "clean.gw.py",
        "import os\nfrom greenware import Asset, box\n\n"
        "def build(p):\n"
        "    assert 'GW_DIRTY_MARKER' not in os.environ\n"
        "    a = Asset('clean')\n"
        "    a.part(box(0.4, 0.4, 0.4), group='b', material='wood')\n"
        "    return a\n",
    )
    slow_prog = _write_program(
        tmp_path,
        "slow.gw.py",
        "import time\nfrom greenware import Asset, box\n\n"
        "def build(p):\n"
        "    time.sleep(5)\n"
        "    a = Asset('slow')\n"
        "    a.part(box(0.4, 0.4, 0.4), group='b', material='wood')\n"
        "    return a\n",
    )

    monkeypatch.delenv("GREENWARE_NO_STANDBY", raising=False)
    monkeypatch.setenv("GREENWARE_TEST_REUSE_CHILD", "1")
    gw_native._close_standby()
    try:
        gw_native.run_program(dirty_prog, {})
        assert gw_native._REUSE is None  # dirty worker exited cleanly
        gw_native.run_program(clean_prog, {})
        assert gw_native._REUSE is not None

        monkeypatch.setattr(gw_native, "TIMEOUT_S", 0.5)
        with pytest.raises(GreenwareError) as exc:
            gw_native.run_program(slow_prog, {})
        assert exc.value.code == "PROGRAM_TIMEOUT"
        assert gw_native._REUSE is None

        monkeypatch.setattr(gw_native, "TIMEOUT_S", 30.0)
        res = gw_native.run_program(clean_prog, {})
        assert res["asset"] == "clean"
    finally:
        gw_native._close_standby()


MIXED = {
    "plain": "from greenware import Asset, box\n",
    "geometry": "from greenware import Asset, box\nfrom greenware import geom\n",
    "helper": "from greenware import Asset, box\nfrom mixed_helper import SIZE\n",
    "random": "from greenware import Asset, box\nimport numpy as np\nnp.random.default_rng(1).random()\n",
    "pictures": "from greenware import Asset, box\nfrom PIL import Image\n",
}


@pytest.mark.parametrize("order", [list(MIXED), list(reversed(MIXED))], ids=["forward", "backward"])
def test_a_held_worker_records_what_a_cold_child_does_whatever_ran_before(tmp_path, monkeypatch, order):
    """What one program loaded never shows in the next one's record, and only a new package or a compiled module
    retires the worker."""
    (tmp_path / "mixed_helper.py").write_text("SIZE = 0.5\n", encoding="utf-8")
    programs = {name: _write_program(
        tmp_path, f"{name}.gw.py", head + f"\n\ndef build(p):\n    a = Asset('{name}')\n"
        "    a.part(box(0.4, 0.4, 0.4), group='b', material='wood')\n    return a\n") for name, head in MIXED.items()}
    monkeypatch.setenv("GREENWARE_NO_STANDBY", "1")
    monkeypatch.delenv("GREENWARE_TEST_REUSE_CHILD", raising=False)
    cold = {name: gw_native.run_program(program, {}) for name, program in programs.items()}
    assert "PIL" in cold["pictures"]["_external"] and "PIL" not in cold["geometry"]["_external"]

    monkeypatch.delenv("GREENWARE_NO_STANDBY")
    monkeypatch.setenv("GREENWARE_TEST_REUSE_CHILD", "1")
    gw_native._close_standby()
    try:
        held = {}
        for name in [*order, *order]:
            assert gw_native.run_program(programs[name], {}) == cold[name], name
            held[name] = gw_native._REUSE is not None
        assert held == {"plain": True, "geometry": True, "helper": True, "random": False, "pictures": False}
    finally:
        gw_native._close_standby()
