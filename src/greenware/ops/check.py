"""`check`: rebuild an asset and compare it with the fingerprint its bundle records."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from pydantic import BaseModel, Field, model_serializer

from greenware.bundle.name_contract import compare_names, describe_name_change, name_contract
from greenware.ops.scene_ops import SceneCheckResult
from greenware.ops.table import operation


class Moved(BaseModel):
    level: int
    node: str | None = Field(None, description="the moving part's or attachment point's node; none for the "
                                               "asset's root")
    material: str | None = None
    value: str = Field(description="position, normal, uv0, color0, index, vertices, material or level, or a named value's "
                                   "name (then `named` is true); for a node itself (a node and no material), "
                                   "place, turn or node")
    named: bool = Field(False, description="the value is one the program named; given only when true")
    moved: int = Field(0, description="how many vertices (or indices) moved")
    of: int = Field(0, description="how many there are")
    largest: float | None = Field(None, description="the largest move: metres for positions and a node's place, "
                                                    "degrees for a node's turn, the value's own units otherwise")
    first: int | None = Field(None, description="the first vertex (or index) that moved")
    parts: list[int] = Field(default_factory=list, description="the parts whose vertices moved")
    detail: str = ""

    @model_serializer(mode="wrap")
    def _root_names_no_node(self, handler):
        """An entry for the asset's root has no `node`, as before nodes were named; and only a named value's
        entry says `named`."""
        out = handler(self)
        if out.get("node") is None:
            out.pop("node", None)
        if not out.get("named"):
            out.pop("named", None)
        return out


class SidecarChange(BaseModel):
    field: str
    bundle: Any = None
    rebuilt: Any = None


class MaterialChange(BaseModel):
    level: int
    material: str
    bundle: dict | None
    rebuilt: dict | None


class NameChange(BaseModel):
    kind: Literal["group", "attachment", "joint", "material_role", "collider", "damage"]
    change: Literal["added", "removed", "renamed"]
    name: str
    breaking: bool
    new_name: str | None = Field(default=None, exclude_if=lambda v: v is None)
    inferred: bool = Field(default=False, exclude_if=lambda v: not v)
    possible_renames: list[str] = Field(default_factory=list, exclude_if=lambda v: not v)


class CheckResult(BaseModel):
    asset: str
    ok: bool = Field(description="the bundle's files, its recorded fingerprint and a fresh build all agree")
    bundle: str
    program: str
    recorded: str = Field(description="the fingerprint the sidecar records")
    files: str = Field(description="the fingerprint of the bundle's files as they are now")
    rebuilt: str = Field(description="the fingerprint of a fresh build")
    source_recorded: str
    source_rebuilt: str
    bundle_generation: str
    integrity: Literal["match", "changed"]
    changed_files: list[str]
    output_recorded: str | None
    output_files: str
    output_rebuilt: str
    recipe_recorded: str | None
    recipe_rebuilt: str
    materials: list[MaterialChange]
    moved: list[Moved] = Field(default_factory=list, description="values that differ between the bundle's "
                                                                 "files and the fresh build")
    sidecar: list[SidecarChange] = Field(default_factory=list)
    name_changes: list[NameChange] | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="contract names compared with an earlier bundle or rebuilt from a supplied program")
    links: list[str] = Field(default_factory=list, description="GLBs whose sidecar hash does not match")
    groups: dict[str, str] = Field(default_factory=dict, description="the group of each part named in "
                                                                       "moved, by part id")

    def text(self) -> str:
        def fp(x: str) -> str:
            return x[:4] + ".."

        head = "check passed" if self.ok else "check failed"
        lines = [
            f"{self.asset:<11} {head}",
            f"{'fingerprint':<11} recorded {fp(self.recorded)}   files {fp(self.files)}   rebuilt {fp(self.rebuilt)}",
            f"{'source':<11} recorded {fp(self.source_recorded)}   rebuilt {fp(self.source_rebuilt)}",
            f"{'integrity':<11} {self.integrity}" + ("   " + ", ".join(self.changed_files) if self.changed_files else ""),
            f"{'output':<11} files {fp(self.output_files)}   rebuilt {fp(self.output_rebuilt)}",
        ]
        if self.recipe_recorded is None:
            lines.append(f"{'recipe':<11} this bundle has no recorded recipe")
        elif self.recipe_recorded != self.recipe_rebuilt:
            lines.append(f"{'recipe':<11} recorded {fp(self.recipe_recorded)}   rebuilt {fp(self.recipe_rebuilt)}")
        for name_change in self.name_changes or []:
            lines.append(f"{'name':<11} {describe_name_change(name_change.model_dump())}")
        for change in self.materials:
            lines.append(f"{'material':<11} level {change.level}  {change.material}  definition changed")
        for m in self.moved:
            label = f"value {m.value}" if m.named else m.value
            where = (f"level {m.level}" + (f"  {m.node}" if m.node else "") + (f"  {m.material}" if m.material else "")
                     + f"  {label}")
            if m.material is None:
                if m.node is not None and m.value == "place" and m.largest is not None:
                    lines.append(f"{'moved':<11} {where}: moved {m.largest * 1000:.3g} mm")
                elif m.node is not None and m.value == "turn" and m.largest is not None:
                    lines.append(f"{'moved':<11} {where}: turned {m.largest:.3g} degrees")
                else:
                    lines.append(f"{'moved':<11} {where}: {m.detail}")
                continue
            if not m.named and m.value in ("material", "vertices", "COLOR_0 stream", "TANGENT stream",
                                           "_NEXT_POSITION stream", "_NEXT_NORMAL stream"):
                lines.append(f"{'moved':<11} {where}: {m.detail}")
                continue
            index = not m.named and m.value == "index"
            what = f"{m.moved} of {m.of}" + (" indices" if index else " vertices")
            if m.largest is not None:
                big = f"{m.largest * 1000:.3g} mm" if not m.named and m.value in ("position", "next_position") else f"{m.largest:.3g}"
                what += f", largest {big}"
            if m.first is not None:
                what += f", first {'index' if index else 'vertex'} {m.first}"
            if m.parts:
                shown = [f"{p} ({self.groups[str(p)]})" if str(p) in self.groups else str(p) for p in m.parts[:6]]
                what += ", parts " + ", ".join(shown) + (" .." if len(m.parts) > 6 else "")
            lines.append(f"{'moved':<11} {where}: {what}")
        def short(v) -> str:
            if isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v):
                return fp(v)  # a hash
            text = json.dumps(v, ensure_ascii=False)
            return text if len(text) <= 60 else text[:57] + "..."

        for s in self.sidecar:
            lines.append(f"{'sidecar':<11} {s.field}: {short(s.bundle)} -> {short(s.rebuilt)}")
        lines += [f"{'link':<11} {x}" for x in self.links]
        lines.append(f"{'bundle':<11} {self.bundle}/")
        return "\n".join(lines)


def _verified_recipe(found, snapshot: Path, *, inputs=None, inventory=None):
    """Stage only inventoried inputs for a trusted local program. Caller holds the bundle lock."""
    from greenware.bundle.storage import bad_bundle, file_inventory, relative_file
    from greenware.errors import GreenwareError

    side = found.sidecar
    folder = found.path
    name = side["asset"]
    entry = f"{name}.gw.py"
    if inventory is None:
        inventory, generation = file_inventory(folder, side["files"], name, inputs=inputs)
        if generation != found.generation:
            raise bad_bundle("the file inventory changed during the check")
    text, held, recorded_params, recipe_id, merge = verified_inputs(folder, side, inventory, inputs)
    try:
        (snapshot / entry).write_bytes(text)
        for filename, data in held.items():
            target = relative_file(snapshot, filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    except OSError as exc:
        raise GreenwareError("WORKSPACE_WRITE_FAILED", "could not stage a temporary copy of the program",
                             "check free space and write access in the temporary folder, then retry") from exc
    return entry, recorded_params, recipe_id, merge


def verified_inputs(folder: Path, side: dict, inventory: dict, inputs):
    """Read a single recipe and verify its inputs and values without staging or running them."""
    import hashlib

    from greenware.bundle.storage import bad_bundle, relative_file
    from greenware.run.recipe import recipe_matches, source_of

    name = side["asset"]
    entry = f"{name}.gw.py"

    def read_input(filename: str) -> bytes:
        member = relative_file(folder, filename)
        if filename not in inventory:
            raise bad_bundle(f"{filename} is missing from the file inventory")
        data = inputs.read(member) if inputs else member.read_bytes()
        if hashlib.sha256(data).hexdigest() != inventory.get(filename):
            raise bad_bundle(f"{filename} differs from the file inventory")
        return data

    try:
        merge = side.get("merge", "material")
        if merge not in ("material", "group"):
            raise bad_bundle("the recorded merge mode is invalid")
        record = json.loads(read_input(f"{name}.parts.json"))
        if record.get("greenware") != "parts-2":
            raise bad_bundle("unsupported parts format for a program review")
        recorded_params = record["params"]
        if not isinstance(recorded_params, dict):
            raise bad_bundle("the recorded parameters are invalid")
        text = read_input(entry)
        recipe = None
        if "recipe" in side:
            if side["recipe"] != f"{name}.recipe.json":
                raise bad_bundle("the recipe has the wrong filename")
            recipe = json.loads(read_input(side["recipe"]))
            if (not recipe_matches(recipe, entry=entry, source=side.get("source"), merge=merge)
                    or recipe.get("params") != recorded_params or not isinstance(recipe.get("files"), dict)
                    or any(digest != inventory.get(filename) for filename, digest in recipe["files"].items())):
                raise bad_bundle("the recipe identity or entry does not match the bundle")
        held = {filename: read_input(filename) for filename in recipe["files"]} if recipe else {}
        if source_of(entry, text, recorded_params, held) != side.get("source"):
            raise bad_bundle("the source inputs and parameters do not match the recorded source ID")
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
        raise bad_bundle("the recorded recipe, program or parameters are incomplete") from exc

    return text, held, recorded_params, recipe["id"] if recipe else None, merge


def _check_directory():
    from greenware.scratch import _restricted_windows_process, restricted_check_directory

    if _restricted_windows_process():
        return restricted_check_directory()
    return TemporaryDirectory(prefix="gw-check-")


@operation("check")
def check(bundle: str, program: str | None = None, params: dict | None = None,
          require_same_recipe: bool = False, against: str | None = None,
          trust: bool = False) -> CheckResult | SceneCheckResult:
    """Rebuild a trusted local asset and compare its geometry, materials, recipe and file integrity.
    On a mismatch, say which level and value moved, and by how much.

    A scene's folder, `out/<scene>`, is rebuilt from its own program and compared: its files against its files
    list, its fingerprint, its GLB and each asset's bundle.

    Args:
        bundle: the bundle's folder, `out/<asset>`, or a scene's, `out/<scene>`.
        program: the program to rebuild; the bundle's own copy, <asset>.gw.py, if not given.
        params: values that replace the recorded parameters, by name; the recorded ones if not given.
        require_same_recipe: also require an identical recorded native toolchain and recipe.
        against: an earlier bundle for the same asset. Report its groups, attachment points, joints,
                 material roles and collider names alongside the integrity check.
        trust: run the bundle's program though this workspace has not built it, once you have read it.
    """
    from greenware.bundle.diff import material_changes, moved, moved_nodes, sidecar_changes
    from greenware.bundle.glb import doc_material_identities
    from greenware.bundle.ids import fingerprint, output_id
    from greenware.bundle.read import decode_level, doc_nodes, inspect_changed_geometry, read_bundle
    from greenware.bundle.storage import bad_bundle
    from greenware.errors import GreenwareError
    from greenware.ops.build import build_bundle
    from greenware.ops.paths import resolve, shown
    from greenware.ops.trust import require_source

    from greenware.ops.scene_ops import check_scene, scene_of

    folder = resolve(bundle)
    if (scene := scene_of(folder)) is not None:
        given = [name for name, value in (("program", program), ("params", params), ("against", against),
                                          ("require_same_recipe", require_same_recipe or None)) if value is not None]
        if given:
            raise GreenwareError("BAD_ARGUMENT", f"check of a scene rebuilds it from its own program and recorded "
                                 f"parameters, and was given {', '.join(given)}",
                                 f"leave {', '.join(given)} out to check the scene. To try other values, build the "
                                 "scene's program with them")
        return check_scene(folder, scene, trust)
    if not folder.is_dir():
        raise GreenwareError("NO_BUNDLE", f"no bundle folder at {shown(folder)}", "give the folder build wrote, out/<asset>")
    with _check_directory() as tmp:
        # Match the resolved program path even when the system temp root is an alias (/var on macOS).
        snapshot = Path(tmp).resolve()
        from greenware.record.received import Inputs
        with inspect_changed_geometry(folder, inputs=None if trust else Inputs()) as (found, changed):
            entry, recorded_params, stored_recipe, merge = _verified_recipe(
                found, snapshot, inputs=None if trust else Inputs())
        original = folder / entry
        program_path = resolve(program) if program else original
        own = program is None or program_path == original
        selected = snapshot / entry if own else program_path
        execution = require_source(found.sidecar["source"], original, trust, snapshot) if own else None
        try:
            record, _, rebuilt = build_bundle(str(selected), {**recorded_params, **(params or {})}, merge=merge,
                                              trust=own or trust, what="check", execution=execution)
        except GreenwareError as e:
            unknown = set(e.message.removeprefix("unknown parameters: ").split(", "))
            if e.code != "UNKNOWN_PARAM" or program_path == original or not unknown <= set(recorded_params) - set(params or {}):
                raise
            # The names come from the bundle's record, not from the author: no params they give remove them.
            raise GreenwareError(
                "UNKNOWN_PARAM", f"{e.message}: the bundle recorded them, and {shown(program_path)} does not take them",
                "check the bundle against the program that built it: leave program out to use the bundle's own copy. "
                "To try another program, build it on its own") from None
    side = found.sidecar
    name = side["asset"]
    earlier = read_bundle(resolve(against)).sidecar if against is not None else side
    if earlier["asset"] != name:
        raise GreenwareError("BAD_ARGUMENT", f"the earlier bundle is for {earlier['asset']!r}, expected {name!r}",
                             "give an earlier bundle for the same asset")
    stored_levels = [prims for _, prims in found.levels]
    received_materials = [doc_material_identities(doc, prims) for doc, prims in found.levels]
    new_side = rebuilt["sidecar"]
    new_materials = [doc_material_identities(*decode_level(rebuilt["files"][lv["file"]])) for lv in new_side["levels"]]
    stored_nodes = doc_nodes(found.levels[0][0]) if found.levels else []
    stored_skin, rebuilt_skin = found.skin, rebuilt.get("glb_skin")
    files_fp = fingerprint(stored_levels, side, nodes=stored_nodes, skin=stored_skin)
    if not changed and side["fingerprint"] != files_fp:
        # Every file is as it was published, so the bundle was published with a fingerprint of another form.
        raise bad_bundle("the recorded fingerprint is not the one this Greenware gives the bundle's files")
    rebuilt_fp = fingerprint(rebuilt["glb_levels"], new_side, nodes=rebuilt["glb_nodes"], skin=rebuilt_skin)
    files_output = output_id(stored_levels, side, received_materials, nodes=stored_nodes, skin=stored_skin)
    rebuilt_output = output_id(rebuilt["glb_levels"], new_side, new_materials, nodes=rebuilt["glb_nodes"],
                               skin=rebuilt_skin)
    rebuilt_recipe = rebuilt["recipe"]["id"]
    integrity = "changed" if changed else "match"
    changes = sidecar_changes(side, new_side)
    bones_a = stored_skin.bones if stored_skin is not None else []
    bones_b = rebuilt_skin.bones if rebuilt_skin is not None else []
    diffs = (moved_nodes(stored_nodes + bones_a, rebuilt["glb_nodes"] + bones_b)
             + moved(stored_levels, rebuilt["glb_levels"], side.get("values", {})))
    touched = {p for m in diffs for p in m.get("parts", [])}
    groups = {str(p["id"]): p["group"] for p in new_side["parts"] if p["id"] in touched}
    ok = (side["fingerprint"] == files_fp == rebuilt_fp
          and side.get("output_id", files_output) == files_output == rebuilt_output
          and not changed and (not require_same_recipe or stored_recipe == rebuilt_recipe))
    return CheckResult(
        asset=name, ok=ok, bundle=shown(folder), program=shown(program_path),
        recorded=side["fingerprint"], files=files_fp, rebuilt=rebuilt_fp,
        source_recorded=side.get("source", ""), source_rebuilt=record.source,
        moved=[Moved(**m) for m in diffs], sidecar=[SidecarChange(**c) for c in changes],
        bundle_generation=found.generation, integrity=integrity, changed_files=list(changed),
        output_recorded=side.get("output_id"), output_files=files_output, output_rebuilt=rebuilt_output,
        recipe_recorded=stored_recipe, recipe_rebuilt=rebuilt_recipe,
        materials=[MaterialChange(**m) for m in material_changes(received_materials, new_materials)],
        groups=groups,
        name_changes=([NameChange(**row) for row in compare_names(name_contract(earlier), name_contract(new_side))]
                      if against is not None or program is not None or params is not None else None),
    )
