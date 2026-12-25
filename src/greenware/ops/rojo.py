"""Deterministic server ModuleScript for rigid props in unpublished local Play."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

from greenware.errors import GreenwareError

_TAG = b"-- Greenware Local Play v1 "
_CHUNK_BYTES = 170_000  # Leave headroom under Roblox's 195,000 UTF-8 byte script limit.


def _shared_constructor() -> str:
    from greenware.ops.roblox_asset import core

    shared, sep, _ = core().partition("function GW.restore(model)")
    if not sep:
        raise RuntimeError("Studio importer no longer provides the local constructor")
    return shared


def shared_loader_module() -> bytes:
    """Reusable local Play loader module shared across many prop data modules."""
    shared = _shared_constructor()
    body = (
        shared
        + "\n-- Shared Greenware Local Play loader v1 (server only).\n"
        "local Loader = {}\n"
        "local function bake(model)\n"
        "\tfor _, part in model:GetDescendants() do\n"
        "\t\tif not part:IsA(\"MeshPart\") then continue end\n"
        "\t\tlocal editable = assert(part.MeshContent.Object, \"Expected a temporary mesh\")\n"
        "\t\tlocal status, content = AssetService:CreateDataModelContentAsync(Content.fromObject(editable))\n"
        "\t\tassert(status == Enum.CreateContentResult.Success and typeof(content) == \"Content\", "
        "\"Session mesh creation failed: \" .. tostring(status))\n"
        "\t\tlocal saved = AssetService:CreateMeshPartAsync(content, {\n"
        "\t\t\tCollisionFidelity = part.CollisionFidelity, RenderFidelity = part.RenderFidelity})\n"
        "\t\tlocal size, two = part.Size, part.DoubleSided\n"
        "\t\tpart:ApplyMesh(saved)\n"
        "\t\tpart.Size, part.DoubleSided = size, two\n"
        "\t\tsaved:Destroy()\n"
        "\t\teditable:Destroy()\n"
        "\t\tassert(part.MeshContent == content, \"Studio did not bind the session mesh\")\n"
        "\tend\n"
        "end\n"
        "function Loader.new(payload, expected)\n"
        "\tlocal prototype, busy = nil, false\n"
        "\tlocal function buildPrototype()\n"
        "\t\tassert(digest(payload) == expected, \"Greenware prop data changed. Regenerate the Rojo module.\")\n"
        "\t\tlocal model = prepare(payload, game:GetService(\"ReplicatedStorage\"):FindFirstChild(\"GreenwareRoles\"))\n"
        "\t\tlocal ok, why = pcall(bake, model)\n"
        "\t\tif not ok then\n"
        "\t\t\tfor _, part in model:GetDescendants() do\n"
        "\t\t\t\tif part:IsA(\"MeshPart\") and part.MeshContent.Object then part.MeshContent.Object:Destroy() end\n"
        "\t\t\tend\n"
        "\t\t\tmodel:Destroy()\n"
        "\t\t\terror(why, 0)\n"
        "\t\tend\n"
        "\t\tmodel:SetAttribute(\"GreenwarePlanHash\", expected)\n"
        "\t\treturn model\n"
        "\tend\n"
        "\tlocal function clone()\n"
        "\t\tlocalPlace()\n"
        "\t\tlocal run = game:GetService(\"RunService\")\n"
        "\t\tassert(run:IsServer() and run:IsRunning(), \"Require this prop from the local Play server\")\n"
        "\t\twhile busy do task.wait() end\n"
        "\t\tif not prototype then\n"
        "\t\t\tbusy = true\n"
        "\t\t\tlocal ok, result = pcall(buildPrototype)\n"
        "\t\t\tbusy = false\n"
        "\t\t\tif not ok then error(result, 0) end\n"
        "\t\t\tprototype = result\n"
        "\t\tend\n"
        "\t\treturn prototype:Clone()\n"
        "\tend\n"
        "\treturn table.freeze({version = 1, sha256 = expected, clone = clone, move = GW.move, level = GW.level})\n"
        "end\n"
        "return table.freeze(Loader)\n"
    )
    return body.encode("utf-8")


def _check_rigid(plan) -> tuple[str, str]:
    if plan.get("bones") or plan.get("base_maps"):
        raise GreenwareError("ROBLOX_UNSUPPORTED", "local Rojo supports rigid props without base maps",
                             "use editable for skinning or base maps, or use flat materials and vertex paint")
    data = json.dumps(plan, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    digest = hashlib.sha256(data.encode("ascii")).hexdigest()
    return data, digest


def module(plan):
    from greenware.ops.roblox import _literal
    from greenware.ops.roblox_asset import source

    data, digest = _check_rigid(plan)
    shared = _shared_constructor()
    script = (shared + "\nlocal payload = " + _literal(data) + '\nlocal expected = "' + digest + '"\n'
              + source("rojo_loader.luau"))
    return script.encode("utf-8")


def _shared_modules(plan) -> tuple[bytes, list[tuple[str, bytes]]]:
    """Return `(main_data_module, [(chunk_rel_name, chunk_bytes), ...])` referencing `greenware_loader`."""
    from greenware.ops.roblox import _literal

    data, digest = _check_rigid(plan)
    if len(data) <= _CHUNK_BYTES:
        script = (
            'local Loader = require(script.Parent:WaitForChild("greenware_loader"))\n'
            f"local payload = {_literal(data)}\n"
            f'local expected = "{digest}"\n'
            "return Loader.new(payload, expected)\n"
        )
        return script.encode("utf-8"), []

    chunks: list[tuple[str, bytes]] = []
    requires: list[str] = []
    for idx, start in enumerate(range(0, len(data), _CHUNK_BYTES), start=1):
        part = data[start:start + _CHUNK_BYTES]
        chunk_name = f"rojo.chunk{idx}"
        chunks.append((f"roblox/{chunk_name}.luau", f"return {_literal(part)}\n".encode("utf-8")))
        requires.append(f'require(script.Parent:WaitForChild("{chunk_name}"))')
    joined = "table.concat({\n\t" + ",\n\t".join(requires) + "\n})"
    script = (
        'local Loader = require(script.Parent:WaitForChild("greenware_loader"))\n'
        f"local payload = {joined}\n"
        f'local expected = "{digest}"\n'
        "return Loader.new(payload, expected)\n"
    )
    return script.encode("utf-8"), chunks


def _write_tagged(folder, rel_path: str, script: bytes, *, enforce_limit: bool = True) -> Path:
    from greenware.bundle.storage import relative_file

    path = relative_file(folder, rel_path)
    content = _TAG + hashlib.sha256(script).hexdigest().encode("ascii") + b"\n" + script
    if enforce_limit and len(content) > 195_000:
        raise GreenwareError(
            "ROBLOX_UNSUPPORTED",
            f"rigid prop exceeds the prototype's single-module size limit ({len(content):,} bytes, limit 195,000)",
            "use shared_loader=True (--shared-loader), simplify or drop far-level geometry, use --combine-flat, or use the editable Studio import",
        )
    try:
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            last = path.read_bytes()
            if last == content:
                return path
            header, newline, body = last.partition(b"\n")
            if not newline or header != _TAG + hashlib.sha256(body).hexdigest().encode("ascii"):
                raise GreenwareError("BUNDLE_FILE_CONFLICT", f"the generated Rojo file {rel_path} was edited",
                                     "save your changes elsewhere and move the file before trying again")
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            staged = Path(temp) / "pending.tmp"
            staged.write_bytes(content)
            os.replace(staged, path)
    except OSError as exc:
        raise GreenwareError("BUNDLE_WRITE_FAILED", "could not write the Rojo module",
                             "check access to the bundle's roblox folder and retry") from exc
    return path


def _write(folder, script):
    return _write_tagged(folder, "roblox/rojo.luau", script, enforce_limit=True)


def prepare(bundle, *, shared_loader: bool = False, combine_flat: bool = False,
            keep_separate: list[str] | None = None):
    from greenware.bundle.read import open_bundle
    from greenware.ops.paths import shown
    from greenware.ops.roblox import RobloxPreview
    from greenware.ops.roblox_asset import asset_plan, combine_flat_plan

    with open_bundle(bundle, runtime=True) as stored:
        plan = asset_plan(stored)
        before_parts = None
        if combine_flat:
            before_parts, _ = combine_flat_plan(plan, keep_separate=set(keep_separate or ()))
        levels = plan["levels"]
        if any(p["values"] for row in levels for p in row["primitives"]):
            plan["skipped"].append("named vertex values in local Play")
        for field in json.loads(plan["gameplay_json"]):
            plan["skipped"].append(f"gameplay metadata in local Play: {field}")
        loader_path = None
        chunk_paths: list[str] = []
        if shared_loader:
            loader_file = _write_tagged(stored.path, "roblox/greenware_loader.luau", shared_loader_module())
            loader_path = shown(loader_file)
            main_bytes, chunks = _shared_modules(plan)
            for rel, cbytes in chunks:
                chunk_paths.append(shown(_write_tagged(stored.path, rel, cbytes)))
            path = _write_tagged(stored.path, "roblox/rojo.luau", main_bytes)
        else:
            path = _write(stored.path, module(plan))
        return RobloxPreview(
            asset=stored.asset, bundle_generation=stored.generation, level=0, script=shown(path),
            mesh_parts=sum(row["mesh_parts"] for row in levels),
            mesh_parts_before=before_parts,
            levels=len(levels),
            triangles=sum(len(p["indices"]) // 3 for row in levels for p in row["primitives"]),
            skipped=plan["skipped"],
            rojo_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            loader=loader_path,
            chunks=chunk_paths,
        )
