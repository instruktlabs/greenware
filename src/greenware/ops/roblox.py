"""Prepare a preview or a revisable model in a local Studio place."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from importlib.resources import files
from pathlib import Path

from pydantic import BaseModel, Field

from greenware.errors import GreenwareError
from greenware.ops.paths import shown
from greenware.ops.table import operation

METRES_PER_STUD = 0.28
POSITION_TOLERANCE_M = 0.0001
# The Studio script measures these maxima over the native vertices and face corners.
MAX_ERRORS = {"max_position_error_m": POSITION_TOLERANCE_M, "max_normal_error": 0.001, "max_uv0_error": 0.0001}


class RobloxPreview(BaseModel):
    asset: str
    bundle_generation: str
    level: int
    mesh_parts: int
    triangles: int
    script: str
    skipped: list[str]
    native_receipt: str = ""
    studio_version: str = ""
    editable: bool = False
    levels: int = 1
    model: str = ""
    rojo_sha256: str | None = Field(default=None, exclude_if=lambda v: v is None)
    mesh_parts_before: int | None = Field(default=None, exclude_if=lambda v: v is None)
    loader: str | None = Field(default=None, exclude_if=lambda v: v is None)
    chunks: list[str] = Field(default_factory=list, exclude_if=lambda v: not v)
    manifest: str | None = Field(default=None, exclude_if=lambda v: v is None)
    missing_digests: list[str] = Field(default_factory=list, exclude_if=lambda v: not v)

    def text(self) -> str:
        combined = (f" (combined from {self.mesh_parts_before} mesh parts)"
                    if self.mesh_parts_before is not None else "")
        if self.manifest:
            head = (f"{self.asset}, hosted module {self.script}" if self.script != self.manifest
                    else f"{self.asset}, mesh manifest {self.manifest}")
            lines = [f"{head}: {self.mesh_parts} mesh parts{combined}, {self.triangles} triangles"]
            if self.script != self.manifest:
                lines.append(f"Manifest: {self.manifest}")
                lines.append(f"Missing hosted IDs: {len(self.missing_digests)}"
                             + (f" ({', '.join(d[:12] for d in self.missing_digests[:6])})"
                                if self.missing_digests else " (all meshes mapped)"))
            return "\n".join(lines)
        if self.rojo_sha256:
            extra = f"\nShared loader: {self.loader}" if self.loader else ""
            if self.chunks:
                extra += f"\nChunks: {len(self.chunks)}"
            return (f"{self.asset}, local Rojo server module {self.script}{combined}\nSHA-256 {self.rojo_sha256}{extra}\n"
                    f"Unpublished Play only. Omits {', '.join(self.skipped)}")
        summary = f"{self.asset}, level {self.level}: {self.mesh_parts} mesh parts{combined}, {self.triangles} triangles"
        if self.editable:
            summary = f"{self.asset}, {self.levels} levels in all, {self.mesh_parts} mesh parts{combined}, {self.triangles} triangles"
        text = f"{summary}\nStudio script: {self.script}\n{'Model' if self.editable else 'Preview'} omits: {', '.join(self.skipped)}"
        if self.native_receipt:
            text += f"\nStudio {self.studio_version}: {self.native_receipt}"
        if self.model:
            text += f"\nStudio model: {self.model}"
        if self.editable:
            text += "\nAfter reopening, run local m = workspace:FindFirstChild(" + json.dumps(self.asset) + ") require(m.Greenware).restore(m)"
        return text


def _skipped(side: dict, meshes) -> list[str]:
    skipped = ["project material bindings and PBR shading", "collision"]
    if any(mesh.base_image is not None for mesh in meshes):
        skipped.append("base colour maps (use --editable for opaque textures)")
    if any("glow" in m for m in side.get("materials", {}).values()):
        skipped.append("material glow (set a project light or Neon material in Studio)")
    if len(side["levels"]) > 1:
        skipped.append("automatic far-level switching")
    if side.get("values"):
        skipped.append("named vertex values (" + ", ".join(sorted(side["values"])) + ")")
    for key in ("joints", "attachments", "behaviours", "gameplay"):
        if side.get(key):
            skipped.append(key)
    return skipped


def _srgb(linear: float) -> float:
    return 12.92 * linear if linear <= 0.0031308 else 1.055 * linear ** (1 / 2.4) - 0.055


def _plan(bundle, level: int, *, rig: bool = False) -> dict:
    import numpy as np

    from greenware.bundle.storage import bad_bundle

    if not 0 <= level < len(bundle.levels):
        raise GreenwareError("BAD_ARGUMENT", f"the bundle has no level {level}",
                             f"give a level from 0 through {len(bundle.levels) - 1}")
    doc, meshes = bundle.levels[level]
    if bundle.sidecar.get("gameplay", {}).get("damage"):
        raise GreenwareError("ROBLOX_UNSUPPORTED", "Studio would show all damage meshes at once",
                             "build just one state's parts without damage=, then import that bundle into Studio")
    if (doc.get("skins") or doc.get("animations")) and not rig:
        raise GreenwareError("ROBLOX_UNSUPPORTED", "skinned or animated GLBs need the editable Studio rig adapter",
                             "use editable=True (--editable) for the rig, or preview a static mesh")
    materials = {m["name"]: m for m in doc["materials"]}
    primitives, lows, highs = [], [], []
    for primitive, positions, normals in bundle.at_rest(level):
        if (not len(positions) or not len(primitive.indices) or len(normals) != len(positions)
                or len(primitive.uv0) != len(positions) or primitive.indices.min() < 0
                or primitive.indices.max() >= len(positions)
                or not all(np.isfinite(a).all() for a in (positions, normals, primitive.uv0))):
            raise bad_bundle("a mesh has invalid vertex data or triangle indices")
        low, high = positions.min(axis=0), positions.max(axis=0)
        if (len(positions) > 60_000 or len(primitive.indices) > 20_000
                or np.any((high - low) / METRES_PER_STUD > 2048 + 0.0001)):
            raise GreenwareError("ROBLOX_MESH_LIMIT", f"mesh for {primitive.material} exceeds Studio's limits",
                                 "split the mesh or use a smaller level (60,000 vertices, 20,000 triangles, "
                                 "2,048 studs per axis per mesh part)")
        material = materials[primitive.material]
        rgba = material.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1])
        if len(rgba) != 4 or not all(isinstance(c, (int, float)) and 0 <= c <= 1 for c in rgba):
            raise bad_bundle("a material has an invalid base colour")
        primitives.append({
            "material": primitive.material, "positions_m": positions.tolist(), "normals": normals.tolist(),
            "uv0": primitive.uv0.tolist(), "indices": primitive.indices.ravel().tolist(),
            "color": [_srgb(c) for c in rgba[:3]], "opacity": rgba[3],
            "two_sided": material.get("doubleSided", False),
        })
        lows.append(low)
        highs.append(high)
    if not primitives:
        raise bad_bundle("the selected level has no mesh primitives")
    filename = bundle.sidecar["levels"][level]["file"]
    with (bundle.path / filename).open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    size = (np.max(highs, axis=0) - np.min(lows, axis=0)) / METRES_PER_STUD
    return {
        "schema": "greenware-roblox-1", "asset": bundle.asset, "bundle_generation": bundle.generation,
        "file": filename, "glb_sha256": digest, "level": level, "primitives": primitives,
        "mesh_parts": len(primitives), "metres_per_stud": METRES_PER_STUD, "size_studs": size.tolist(),
        "skipped": _skipped(bundle.sidecar, meshes),
    }


def _literal(payload: str) -> str:
    # Use a Luau long string whose closing delimiter cannot occur in the data or across its end.
    fence = "="
    while f"]{fence}]" in payload + f"]{fence}":
        fence += "="
    return f"[{fence}[{payload}]{fence}]"


def _script(plan: dict) -> bytes:
    payload = json.dumps(plan, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    adapter = files("greenware.ops").joinpath("roblox_import.luau").read_text(encoding="utf-8")
    return (adapter + f"\nlocal payload = {_literal(payload)}\n"
            'local json = game:GetService("HttpService")\n'
            'local _, receipt = importGreenware(json:JSONDecode(payload))\n'
            'print("GREENWARE_ROBLOX_RECEIPT " .. json:JSONEncode(receipt))\n').encode("utf-8")


def _write_script(folder: Path, level: int, script: bytes) -> Path:
    from greenware.bundle.storage import relative_file

    digest = hashlib.sha256(script).hexdigest()
    target = relative_file(folder, f"roblox/level-{level}-{digest[:16]}.luau")
    try:
        target.parent.mkdir(exist_ok=True)
        if target.is_file():
            if target.read_bytes() != script:
                raise GreenwareError("BUNDLE_FILE_CONFLICT", "the generated Studio script was edited",
                                     "move the edited script aside before preparing it again")
        else:
            # Bundle preparation holds the writer lock; publish the complete script in one rename.
            with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
                pending = Path(scratch) / "preview.luau"
                pending.write_bytes(script)
                os.replace(pending, target)
    except OSError:
        raise GreenwareError("BUNDLE_WRITE_FAILED", "could not write the Studio script",
                             "check access to the bundle's roblox folder and retry") from None
    return target


def _verify_bounds(record: dict, low_m, high_m, label: str, *, check_size: bool = False) -> None:
    vectors = {"min_studs": low_m, "max_studs": high_m}
    if check_size:
        vectors["size_studs"] = high_m - low_m
    for field, metres in vectors.items():
        measured = record.get(field)
        expected = (metres / METRES_PER_STUD).tolist()
        tolerance = POSITION_TOLERANCE_M / METRES_PER_STUD
        if field == "size_studs":
            tolerance *= 2  # The Luau extent check allows the position error at both ends.
        valid = (isinstance(measured, list) and len(measured) == 3
                 and all(type(v) in (float, int) and e - tolerance <= v <= e + tolerance
                         for v, e in zip(measured, expected)))
        if valid and field == "size_studs":
            valid = min(measured) >= 0 and math.dist(measured, expected) <= tolerance
        if not valid:
            raise GreenwareError("ENGINE_FAILED", f"Studio's {label} {field} differs from the source geometry",
                                 "inspect Studio Output for this asset")
    if any(low > high for low, high in zip(record["min_studs"], record["max_studs"])):
        raise GreenwareError("ENGINE_FAILED", f"Studio's {label} min_studs exceeds max_studs",
                             "inspect Studio Output for this asset")


def _verify_receipt(plan: dict, receipt: dict) -> None:
    import numpy as np

    expected = {k: plan[k] for k in ("asset", "level", "bundle_generation", "glb_sha256", "mesh_parts")}
    expected["schema"] = "greenware-roblox-receipt-1"
    if (not isinstance(receipt, dict) or any(receipt.get(k) != v for k, v in expected.items())
            or not isinstance(receipt.get("engine_version"), str) or not receipt["engine_version"].strip()):
        raise GreenwareError("ENGINE_FAILED", "Studio's receipt does not identify this preview",
                             "run the generated script in a fresh local place and inspect Studio Output")
    measured = receipt.get("parts")
    if not isinstance(measured, list) or len(measured) != plan["mesh_parts"]:
        raise GreenwareError("ENGINE_FAILED", "Studio returned an incomplete list of mesh parts",
                             "inspect Studio Output for this asset")
    low_m = np.full(3, np.inf)
    high_m = np.full(3, -np.inf)
    for source, part in zip(plan["primitives"], measured):
        if (not isinstance(part, dict) or part.get("material") != source["material"]
                or part.get("triangles") != len(source["indices"]) // 3
                or part.get("vertices") != len(source["positions_m"])):
            raise GreenwareError("ENGINE_FAILED", "Studio returned unexpected mesh topology or material roles",
                                 "inspect Studio Output for this asset")
        material = source["material"]
        for field, limit in MAX_ERRORS.items():
            error = part.get(field)
            if type(error) not in (float, int) or not 0 <= error <= limit:
                raise GreenwareError("ENGINE_FAILED", f"Studio's {material} {field} must be between 0 and {limit:g}",
                                     "inspect Studio Output for this asset")
        positions = np.asarray(source["positions_m"])
        lo, hi = positions.min(axis=0), positions.max(axis=0)
        _verify_bounds(part, lo, hi, material)
        low_m = np.minimum(low_m, lo)
        high_m = np.maximum(high_m, hi)
    _verify_bounds(receipt, low_m, high_m, "model", check_size=True)


@operation("roblox", targets=("roblox",))
def roblox(bundle: str, level: int = 0, run: bool = False, editable: bool = False,
           rojo: bool = False, shared_loader: bool = False, combine_flat: bool = False,
           keep_separate: list[str] | None = None, manifest: bool = False,
           hosted: str | None = None) -> RobloxPreview:
    """Make a Studio preview, editable model, local Play Rojo module, or hosted-mesh export.

    Args:
        bundle: the bundle folder returned by build.
        level: which level to preview, starting at 0 for the nearest.
        run: measure in a fresh unpublished place, also save an editable model when requested.
        editable: include all levels and a saved-place restore and update helper.
        rojo: generate a server module for rigid props in unpublished local Play.
        shared_loader: with rojo, emit a reusable greenware_loader.luau and chunk large props.
        combine_flat: merge opaque flat materials per rigid island into vertex colors.
        keep_separate: material names to keep apart when combine_flat is set.
        manifest: write roblox/meshes.manifest.json and centered per-mesh GLBs for uploading.
        hosted: path to a digest-to-asset-id JSON map to emit a published-game Luau module.
    """
    from greenware.bundle.read import open_bundle

    if hosted is not None:
        if level or run or editable or rojo or shared_loader or manifest:
            raise GreenwareError("BAD_ARGUMENT", "hosted export builds a published-game module for every level",
                                 "pass bundle, hosted, and optional combine_flat/keep_separate")
        from greenware.ops.roblox_hosted import prepare_hosted

        return prepare_hosted(bundle, hosted, combine_flat=combine_flat, keep_separate=keep_separate)
    if manifest:
        if level or run or editable or rojo or shared_loader:
            raise GreenwareError("BAD_ARGUMENT", "manifest writes per-mesh upload GLBs for every level",
                                 "pass bundle, manifest, and optional combine_flat/keep_separate")
        from greenware.ops.roblox_hosted import prepare_manifest

        return prepare_manifest(bundle, combine_flat=combine_flat, keep_separate=keep_separate)
    if shared_loader and not rojo:
        raise GreenwareError("BAD_ARGUMENT", "shared_loader applies to local Rojo modules",
                             "pass rojo=True (--rojo) alongside shared_loader=True")
    if rojo:
        from greenware.ops.rojo import prepare as prepare_rojo

        if level or run or editable:
            raise GreenwareError("BAD_ARGUMENT", "local Rojo generates a server module for every level",
                                 "pass only bundle, rojo, and optional shared_loader/combine_flat/keep_separate")
        return prepare_rojo(bundle, shared_loader=shared_loader, combine_flat=combine_flat,
                            keep_separate=keep_separate)
    if editable:
        if level:
            raise GreenwareError("BAD_ARGUMENT", "editable Studio models include every level",
                                 "omit level, then use require(model.Greenware).level(model, " + str(max(0, level)) + ") for a level present in the model")
        from greenware.ops.roblox_native import prepare

        return prepare(bundle, run, combine_flat=combine_flat, keep_separate=keep_separate)
    with open_bundle(bundle, runtime=True) as current:
        plan = _plan(current, level)
        before_parts = None
        if combine_flat:
            from greenware.ops.roblox_asset import combine_flat_level

            before_parts, _ = combine_flat_level(plan, keep_separate=set(keep_separate or ()))
        path = _write_script(current.path, level, _script(plan))
        triangles = sum(len(p["indices"]) // 3 for p in plan["primitives"])
        result = RobloxPreview(asset=current.asset, bundle_generation=current.generation, level=level,
                               mesh_parts=plan["mesh_parts"], mesh_parts_before=before_parts, triangles=triangles,
                               script=shown(path), skipped=plan["skipped"])
    if run:
        from greenware.ops.roblox_studio import run_studio
        from greenware.ops.roblox_studio_path import studio_path

        receipt = run_studio(studio_path(), path)
        _verify_receipt(plan, receipt)
        # A fresh filename ties every successful result to one Studio process, including repeated runs.
        try:
            with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
                work = Path(scratch)
                out = path.with_name(f"{path.stem}-{work.name}.receipt.json")
                pending = work / "receipt.json"
                pending.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                pending.replace(out)
        except OSError:
            raise GreenwareError("BUNDLE_WRITE_FAILED", "could not save the Studio receipt",
                                 "check access to the bundle's roblox folder and retry") from None
        result.native_receipt = shown(out)
        result.studio_version = receipt["engine_version"]
    return result
