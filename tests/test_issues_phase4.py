"""Regression tests for Phase 4 Roblox target issues (#44, #16, #43)."""
from __future__ import annotations

import json
from pathlib import Path

import greenware as gw


def _write(tmp_path: Path, name: str, code: str) -> str:
    p = tmp_path / name
    p.write_text(code, encoding="utf-8")
    return str(p)


MUG_PROGRAM = """from greenware import Asset, box

PARAMS = {}


def build(p):
    a = Asset("mug")
    colors = ["#E2382A", "#FFB438", "#F6DFC0", "#182838", "#237073", "#AC6746", "#FFF0CC", "#879BA9"]
    for i, c in enumerate(colors):
        a.material(f"m{i}", base_color=c, roughness=0.76)
        a.part(box(0.1, 0.1, 0.1), group="body", material=f"m{i}", at=(0, 0, 0.05 + 0.1 * i))
    a.material("lamp", base_color="#FFFFFF", glow="#FFEEAA", glow_strength=2.0)
    a.part(box(0.05, 0.05, 0.05), group="light", material="lamp", at=(0, 0, 0.9))
    a.material("glass", base_color="#88CCFF66", alpha_mode="BLEND")
    a.part(box(0.05, 0.05, 0.05), group="window", material="glass", at=(0.2, 0, 0.1))
    return a
"""


# Issue #44: --combine-flat + --keep-separate -----------------------------------------------------------

def test_roblox_combine_flat_merges_opaque_flat_materials_and_respects_keep_separate(tmp_path):
    """Issue #44: 8 flat opaque materials collapse into 1 MeshPart; glow, blend, and keep_separate stay apart."""
    prog = _write(tmp_path, "mug.gw.py", MUG_PROGRAM)
    built = gw.build(program=prog, out=str(tmp_path / "out"), pictures=False)

    plain = gw.roblox(bundle=built.bundle, editable=True)
    assert plain.mesh_parts == 10  # 8 flat + 1 glow + 1 transparent

    merged = gw.roblox(bundle=built.bundle, editable=True, combine_flat=True)
    assert merged.mesh_parts_before == 10
    assert merged.mesh_parts == 3  # 1 combined flat + 1 glow + 1 transparent
    assert merged.triangles == plain.triangles
    assert "combined from 10" in merged.text()

    kept = gw.roblox(bundle=built.bundle, editable=True, combine_flat=True, keep_separate=["m0", "m1"])
    assert kept.mesh_parts == 5  # 1 combined (m2..m7) + m0 + m1 + glow + transparent


# Issue #16: shared Rojo loader module & multi-chunk splitting ------------------------------------------

TILE_PROGRAM = """from greenware import Asset, box

PARAMS = {}


def build(p):
    a = Asset("tile")
    a.material("body", base_color="#415B6B")
    body = a.part(box(1.12, 1.12, 0.14), group="pad", material="body")
    a.attach("grip", on=body, at=(0, 0, 0.07))
    return a
"""


def test_rojo_shared_loader_shrinks_prop_module_dramatically(tmp_path):
    """Issue #16: shared_loader extracts greenware_loader.luau so tile rojo.luau is ~4 KB instead of ~45 KB."""
    prog = _write(tmp_path, "tile.gw.py", TILE_PROGRAM)
    built = gw.build(program=prog, out=str(tmp_path / "out"), pictures=False)

    standalone = gw.roblox(bundle=built.bundle, rojo=True)
    standalone_size = Path(standalone.script).stat().st_size
    assert standalone_size > 35_000

    shared = gw.roblox(bundle=built.bundle, rojo=True, shared_loader=True)
    assert shared.loader is not None and Path(shared.loader).is_file()
    shared_size = Path(shared.script).stat().st_size
    assert shared_size < 10_000
    assert 'WaitForChild("greenware_loader")' in Path(shared.script).read_text(encoding="utf-8")


def test_rojo_shared_loader_chunks_large_prop_beyond_195kb(tmp_path):
    """Issue #16: large prop exceeding 195 KB splits deterministically into chunk modules with shared_loader."""
    prog = _write(
        tmp_path,
        "big_grid.gw.py",
        "from greenware import Asset, sphere\n\n"
        "def build(p):\n"
        "    a = Asset('big_grid')\n"
        "    a.part(sphere(0.5, rings=28, segments=48), group='ball', material='stone', at=(0, 0, 0.5))\n"
        "    return a\n",
    )
    built = gw.build(program=prog, out=str(tmp_path / "out"), pictures=False)
    res = gw.roblox(bundle=built.bundle, rojo=True, shared_loader=True)
    assert len(res.chunks) >= 2
    for chunk in res.chunks:
        assert Path(chunk).is_file()
        assert Path(chunk).stat().st_size <= 195_000
    assert Path(res.script).stat().st_size <= 195_000


# Issue #43: hosted mesh manifest + published-game Luau export ------------------------------------------

def test_roblox_hosted_manifest_digest_stability_and_published_export(tmp_path):
    """Issue #43: manifest digests survive unrelated rebuilds; hosted export emits published Luau + missing list."""
    prog = _write(
        tmp_path,
        "tile_prop.gw.py",
        "from greenware import Asset, box\n\n"
        "PARAMS = {'extra': 0}\n\n"
        "def build(p):\n"
        "    a = Asset('tile_prop')\n"
        "    a.material('body', base_color='#415B6B')\n"
        "    a.material('glow_mat', base_color='#FFFFFF', glow='#FFAA44', glow_strength=2.0)\n"
        "    body = a.part(box(1.12, 1.12, 0.14), group='pad', material='body')\n"
        "    a.attach('grip', on=body, at=(0, 0, 0.07))\n"
        "    if p.extra:\n"
        "        a.part(box(0.2, 0.2, 0.2), group='lamp', material='glow_mat', at=(0, 0, 0.5))\n"
        "    return a\n",
    )
    b1 = gw.build(program=prog, params={"extra": 0}, out=str(tmp_path / "out1"), pictures=False)
    m1 = gw.roblox(bundle=b1.bundle, manifest=True)
    assert m1.manifest is not None
    data1 = json.loads(Path(m1.manifest).read_text(encoding="utf-8"))
    assert len(data1["meshes"]) == 1
    body_digest = data1["meshes"][0]["digest"]
    assert (Path(b1.bundle) / data1["meshes"][0]["glb"]).is_file()

    # Rebuild with an extra unrelated part: body's mesh digest must stay identical!
    b2 = gw.build(program=prog, params={"extra": 1}, out=str(tmp_path / "out2"), pictures=False)
    m2 = gw.roblox(bundle=b2.bundle, manifest=True)
    data2 = json.loads(Path(m2.manifest).read_text(encoding="utf-8"))
    digests2 = {row["material"]: row["digest"] for row in data2["meshes"]}
    assert digests2["body"] == body_digest
    assert "glow_mat" in digests2

    # Export published-game Luau with only body mapped: glow_mat is reported in missing_digests!
    id_map = tmp_path / "ids.json"
    id_map.write_text(json.dumps({body_digest: "rbxassetid://987654321"}), encoding="utf-8")
    hosted = gw.roblox(bundle=b2.bundle, hosted=str(id_map))
    assert hosted.missing_digests == [digests2["glow_mat"]]
    luau = Path(hosted.script).read_text(encoding="utf-8")
    assert "rbxassetid://987654321" in luau
    assert "PlaceId == 0" not in luau  # published games allowed!
    assert "socket_grip" in luau
    assert "Enum.Material.Neon" in luau
