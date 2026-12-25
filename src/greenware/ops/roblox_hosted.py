"""Hosted Roblox mesh manifest and published-game Luau export (Issue #43)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from greenware.errors import GreenwareError
from greenware.ops.roblox import METRES_PER_STUD, _literal

_TAG = b"-- Greenware Hosted Prop v1 "


def _primitive_canonical(p: dict) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """Canonical mesh digest (invariant across unrelated rebuilds), centered positions, center_m, and size_m."""
    pos = np.asarray(p["positions_m"], dtype=np.float64)
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    center = (lo + hi) * 0.5
    size = hi - lo
    centered = pos - center
    nrm = np.asarray(p["normals"], dtype=np.float64)
    uv0 = np.asarray(p["uv0"], dtype=np.float64)
    idx = np.asarray(p["indices"], dtype=np.uint32)
    h = hashlib.sha256(b"greenware-roblox-mesh-1\0")
    h.update(np.ascontiguousarray(np.round(centered, 6), dtype="<f4").tobytes())
    h.update(np.ascontiguousarray(np.round(nrm, 5), dtype="<f4").tobytes())
    h.update(np.ascontiguousarray(np.round(uv0, 5), dtype="<f4").tobytes())
    h.update(np.ascontiguousarray(idx, dtype="<u4").tobytes())
    if p.get("colors") is not None:
        cols = np.asarray(p["colors"], dtype=np.float32)
        h.update(b"C" + np.ascontiguousarray(np.round(cols, 4), dtype="<f4").tobytes())
    h.update(b"2" if p.get("two_sided") else b"1")
    return h.hexdigest(), centered, center, size


def _write_centered_glb(p: dict, centered: np.ndarray, dest: Path) -> None:
    """Write a standalone centered single-mesh GLB suitable for Roblox Studio or Open Cloud upload."""
    from greenware.bundle.glb import GlbPrimitive, write_glb

    prim = GlbPrimitive(
        material=p["material"],
        positions=centered.astype(np.float32),
        normals=np.asarray(p["normals"], dtype=np.float32),
        uv0=np.asarray(p["uv0"], dtype=np.float32),
        uv_sets={},
        indices=np.asarray(p["indices"], dtype=np.uint32).reshape(-1, 3),
        colors=None if p.get("colors") is None else np.asarray(p["colors"], dtype=np.float32),
    )
    two_sided = frozenset({p["material"]}) if p.get("two_sided") else frozenset()
    data = write_glb(p["material"], [prim], {}, two_sided=two_sided)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.read_bytes() == data:
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        staged = Path(temp) / "mesh.glb"
        staged.write_bytes(data)
        os.replace(staged, dest)


def _normalize_asset_id(raw) -> str:
    if isinstance(raw, dict):
        raw = raw.get("id") or raw.get("asset_id") or raw.get("mesh_id")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return f"rbxassetid://{raw}"
    if isinstance(raw, str) and raw.strip():
        s = raw.strip()
        return s if s.startswith("rbxassetid://") else f"rbxassetid://{s}"
    raise GreenwareError("BAD_ARGUMENT", f"invalid Roblox asset id {raw!r} in digest map",
                         "map each mesh digest to a numeric id or 'rbxassetid://<id>'")


def _build_manifest_data(plan: dict, folder: Path, *, write_glbs: bool = True) -> dict:
    from greenware.bundle.storage import relative_file

    meshes_dir = relative_file(folder, "roblox/meshes")
    entries = []
    seen_glbs: set[str] = set()
    for lv in plan["levels"]:
        level_idx = int(lv["level"])
        for p in lv["primitives"]:
            digest, centered, center_m, size_m = _primitive_canonical(p)
            glb_rel = f"roblox/meshes/{digest[:16]}.glb"
            if write_glbs and digest not in seen_glbs:
                _write_centered_glb(p, centered, meshes_dir / f"{digest[:16]}.glb")
                seen_glbs.add(digest)
            entries.append({
                "digest": digest,
                "level": level_idx,
                "key": p.get("key", f"{level_idx}/{p['material']}"),
                "material": p["material"],
                "role": p.get("role", p["material"]),
                "node": p.get("node"),
                "outfit": p.get("outfit"),
                "color": p.get("color", [1.0, 1.0, 1.0]),
                "opacity": float(p.get("opacity", 1.0)),
                "neon": bool(p.get("neon", False)),
                "two_sided": bool(p.get("two_sided", False)),
                "triangles": len(p["indices"]) // 3,
                "vertices": len(p["positions_m"]),
                "center_m": [round(float(c), 6) + 0.0 for c in center_m],
                "size_m": [round(float(c), 6) + 0.0 for c in size_m],
                "center_studs": [round(float(c / METRES_PER_STUD), 6) + 0.0 for c in center_m],
                "size_studs": [round(float(c / METRES_PER_STUD), 6) + 0.0 for c in size_m],
                "glb": glb_rel,
            })
    return {
        "schema": "greenware-roblox-manifest-1",
        "asset": plan["asset"],
        "bundle_generation": plan["generation"],
        "metres_per_stud": METRES_PER_STUD,
        "joints": plan.get("joints", []),
        "sockets": plan.get("sockets", []),
        "collision": plan.get("collision", []),
        "meshes": entries,
    }


def _write_json(folder: Path, rel_path: str, payload: dict) -> Path:
    from greenware.bundle.storage import relative_file

    path = relative_file(folder, rel_path)
    raw = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == raw:
        return path
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "manifest.json"
        staged.write_bytes(raw)
        os.replace(staged, path)
    return path


def _hosted_luau(manifest_data: dict, id_map: dict[str, str], missing: list[str]) -> bytes:
    """Emit a deterministic published-game Luau ModuleScript using hosted rbxassetid URIs."""
    records = []
    for entry in manifest_data["meshes"]:
        records.append({
            **entry,
            "asset_id": id_map.get(entry["digest"]),
        })
    runtime_plan = {
        "schema": "greenware-roblox-hosted-1",
        "asset": manifest_data["asset"],
        "bundle_generation": manifest_data["bundle_generation"],
        "joints": manifest_data["joints"],
        "sockets": manifest_data["sockets"],
        "collision": manifest_data["collision"],
        "meshes": records,
        "missing_digests": missing,
    }
    data = json.dumps(runtime_plan, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    digest = hashlib.sha256(data.encode("ascii")).hexdigest()
    script = (
        "-- Published-game loader using hosted Roblox mesh IDs (no Studio-only restriction).\n"
        'local HttpService = game:GetService("HttpService")\n'
        'local AssetService = game:GetService("AssetService")\n'
        f"local payload = {_literal(data)}\n"
        f'local expected = "{digest}"\n'
        "local spec = HttpService:JSONDecode(payload)\n"
        "local function cframe(f)\n"
        "\treturn CFrame.new(f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11], f[12])\n"
        "end\n"
        "local function build(levelIndex)\n"
        "\tlocal targetLevel = levelIndex or 0\n"
        "\tlocal model = Instance.new(\"Model\")\n"
        "\tmodel.Name = spec.asset\n"
        "\tmodel:SetAttribute(\"GreenwareGeneration\", spec.bundle_generation)\n"
        "\tmodel:SetAttribute(\"GreenwareHostedHash\", expected)\n"
        "\tlocal nodes = {[spec.asset] = model}\n"
        "\tfor _, j in ipairs(spec.joints) do\n"
        "\t\tlocal anchor = Instance.new(\"Part\")\n"
        "\t\tanchor.Name = j.node\n"
        "\t\tanchor.Anchored = true\n"
        "\t\tanchor.CanCollide = false\n"
        "\t\tanchor.Transparency = 1\n"
        "\t\tanchor.Size = Vector3.new(0.05, 0.05, 0.05)\n"
        "\t\tanchor.CFrame = cframe(j.frame)\n"
        "\t\tanchor.Parent = nodes[j.parent] or model\n"
        "\t\tnodes[j.node] = anchor\n"
        "\tend\n"
        "\tlocal rootPart = nil\n"
        "\tfor _, m in ipairs(spec.meshes) do\n"
        "\t\tif m.level ~= targetLevel then continue end\n"
        "\t\tassert(m.asset_id, \"Missing hosted asset id for mesh digest \" .. m.digest)\n"
        "\t\tlocal part = AssetService:CreateMeshPartAsync(Content.fromUri(m.asset_id))\n"
        "\t\tpart.Name = m.material .. \"_\" .. tostring(m.level)\n"
        "\t\tpart.Anchored = true\n"
        "\t\tpart.Size = Vector3.new(m.size_studs[1], m.size_studs[2], m.size_studs[3])\n"
        "\t\tpart.DoubleSided = m.two_sided\n"
        "\t\tpart.Color = Color3.new(m.color[1], m.color[2], m.color[3])\n"
        "\t\tpart.Transparency = 1 - m.opacity\n"
        "\t\tpart.Material = if m.neon then Enum.Material.Neon else Enum.Material.SmoothPlastic\n"
        "\t\tlocal parentNode = if m.node then (nodes[m.node] or model) else model\n"
        "\t\tlocal baseCF = if parentNode:IsA(\"BasePart\") then parentNode.CFrame else CFrame.identity\n"
        "\t\tpart.CFrame = baseCF * CFrame.new(m.center_studs[1], m.center_studs[2], m.center_studs[3])\n"
        "\t\tpart:SetAttribute(\"GreenwareMeshDigest\", m.digest)\n"
        "\t\tpart:SetAttribute(\"GreenwareRole\", m.role)\n"
        "\t\tpart.Parent = parentNode\n"
        "\t\tif not rootPart then rootPart = part end\n"
        "\tend\n"
        "\tfor _, s in ipairs(spec.sockets) do\n"
        "\t\tlocal host = nodes[s.parent] or rootPart\n"
        "\t\tif host and host:IsA(\"BasePart\") then\n"
        "\t\t\tlocal att = Instance.new(\"Attachment\")\n"
        "\t\t\tatt.Name = s.name\n"
        "\t\t\tatt.CFrame = host.CFrame:ToObjectSpace(cframe(s.frame))\n"
        "\t\t\tatt.Parent = host\n"
        "\t\tend\n"
        "\tend\n"
        "\treturn model\n"
        "end\n"
        "return table.freeze({version = 1, sha256 = expected, spec = spec, build = build})\n"
    )
    return script.encode("utf-8")


def prepare_manifest(bundle: str, *, combine_flat: bool = False, keep_separate: list[str] | None = None):
    from greenware.bundle.read import open_bundle
    from greenware.ops.paths import shown
    from greenware.ops.roblox import RobloxPreview
    from greenware.ops.roblox_asset import asset_plan, combine_flat_plan

    with open_bundle(bundle, runtime=True) as stored:
        plan = asset_plan(stored)
        before_parts = None
        if combine_flat:
            before_parts, _ = combine_flat_plan(plan, keep_separate=set(keep_separate or ()))
        manifest_data = _build_manifest_data(plan, stored.path, write_glbs=True)
        manifest_path = _write_json(stored.path, "roblox/meshes.manifest.json", manifest_data)
        levels = plan["levels"]
        return RobloxPreview(
            asset=stored.asset,
            bundle_generation=stored.generation,
            level=0,
            levels=len(levels),
            mesh_parts=sum(row["mesh_parts"] for row in levels),
            mesh_parts_before=before_parts,
            triangles=sum(len(p["indices"]) // 3 for row in levels for p in row["primitives"]),
            script=shown(manifest_path),
            manifest=shown(manifest_path),
            skipped=plan["skipped"],
        )


def prepare_hosted(bundle: str, digest_map: str, *, combine_flat: bool = False,
                   keep_separate: list[str] | None = None):
    from greenware.bundle.read import open_bundle
    from greenware.ops.paths import resolve, shown
    from greenware.ops.roblox import RobloxPreview
    from greenware.ops.roblox_asset import asset_plan, combine_flat_plan
    from greenware.ops.rojo import _write_tagged

    map_path = resolve(digest_map)
    if not map_path.is_file():
        raise GreenwareError("BAD_ARGUMENT", f"digest map file not found: {digest_map}",
                             "provide a JSON file mapping mesh digests to Roblox asset IDs")
    try:
        raw_map = json.loads(map_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GreenwareError("BAD_ARGUMENT", f"cannot read digest map {digest_map}: {exc}",
                             "provide a valid JSON object mapping mesh SHA-256 digests to rbxassetid strings") from None
    if not isinstance(raw_map, dict):
        raise GreenwareError("BAD_ARGUMENT", "digest map must be a JSON object mapping digest -> asset id",
                             "provide a JSON object mapping mesh SHA-256 digests to rbxassetid strings")
    id_map = {str(k): _normalize_asset_id(v) for k, v in raw_map.items()}

    with open_bundle(bundle, runtime=True) as stored:
        plan = asset_plan(stored)
        before_parts = None
        if combine_flat:
            before_parts, _ = combine_flat_plan(plan, keep_separate=set(keep_separate or ()))
        manifest_data = _build_manifest_data(plan, stored.path, write_glbs=True)
        manifest_path = _write_json(stored.path, "roblox/meshes.manifest.json", manifest_data)
        unique_digests = list(dict.fromkeys(m["digest"] for m in manifest_data["meshes"]))
        missing = [d for d in unique_digests if d not in id_map]
        luau_bytes = _hosted_luau(manifest_data, id_map, missing)
        hosted_path = _write_tagged(stored.path, "roblox/hosted.luau", luau_bytes, enforce_limit=False)
        levels = plan["levels"]
        return RobloxPreview(
            asset=stored.asset,
            bundle_generation=stored.generation,
            level=0,
            levels=len(levels),
            mesh_parts=sum(row["mesh_parts"] for row in levels),
            mesh_parts_before=before_parts,
            triangles=sum(len(p["indices"]) // 3 for row in levels for p in row["primitives"]),
            script=shown(hosted_path),
            manifest=shown(manifest_path),
            missing_digests=missing,
            skipped=plan["skipped"],
        )
