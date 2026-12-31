"""Write a bundle: GLB per level, sidecar, program, parts record."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from greenware.bundle.frame import TO_GLTF
from greenware.bundle.glb import (
    GlbNode,
    level_materials,
    material_identities,
    quaternion,
    to_glb_primitive,
    write_glb,
)
from greenware.bundle.ids import fingerprint, output_id
from greenware.bundle.skin import make_skin, skeleton_table
from greenware.bundle.storage import bad_bundle, bundle_session, file_inventory, publish
from greenware.bundle.values import KINDS, layout
from greenware.draw.bones import bone_frames
from greenware.draw.collision import gameplay_table
from greenware.draw.merge import Level, world_transforms
from greenware.draw.nodes import part_keys
from greenware.errors import GreenwareError
from greenware.record.schema import PartsRecord


def sheet_materials(record) -> frozenset[str]:
    """Materials drawn two-sided: ribbons, two-sided meshes, or authored double_sided materials."""
    out = {
        p.material for p in record.parts
        if p.shape.kind == "ribbon" or (p.shape.kind == "mesh" and p.shape.params.get("two_sided"))
    }
    for name, mat in (record.materials or {}).items():
        if mat.double_sided:
            out.add(name)
    return frozenset(out)


def level_file(name: str, i: int) -> str:
    return f"{name}.glb" if i == 0 else f"{name}.{i}.glb"


def _surface_gap(faces_a: np.ndarray, faces_b: np.ndarray) -> float:
    """Deterministic bidirectional surface-to-surface max distance (metres) between two triangle meshes."""
    from greenware.measure.inside import Near

    def _one_way(src: np.ndarray, dst: np.ndarray) -> float:
        verts = np.unique(src.reshape(-1, 3), axis=0)
        centers = src.mean(axis=1)
        pts = np.vstack([verts, centers])
        near = Near(dst)
        tri_idx, w = near(pts)
        hit = (
            w[:, 0:1] * dst[tri_idx, 0]
            + w[:, 1:2] * dst[tri_idx, 1]
            + w[:, 2:3] * dst[tri_idx, 2]
        )
        return float(np.sqrt(np.max(np.sum((pts - hit) ** 2, axis=1))))

    return max(_one_way(faces_a, faces_b), _one_way(faces_b, faces_a), 1e-5)


def levels_table(record, levels) -> list[dict]:
    """Each level's file and triangles; with far levels, each but the last also gives the detail its switch is
    measured by (levels/rules.py), so one level shows until that detail would draw under 1.5 pixels."""
    from greenware.levels.rules import details, replacement_pairs

    out = [{"file": level_file(record.asset, lv.index), "triangles": lv.triangles} for lv in levels]
    card = levels[-1].card if levels else None
    real = levels[:-1] if card else levels
    reductions = [lv.reduction_m for lv in real]
    replacements = [0.0] * len(real)
    for k in range(len(real) - 1):
        for old_group, new_group in replacement_pairs(record, k + 1):
            fa = real[k].group_faces.get(old_group)
            fb = real[k + 1].group_faces.get(new_group)
            if fa is not None and fb is not None and len(fa) and len(fb):
                replacements[k + 1] = max(replacements[k + 1], _surface_gap(fa, fb))
    if any(reductions) or any(replacements):
        # Unity caps relative transition height at 1. Delay the switch on every
        # target until the whole longest side fits the 1080-line reference view.
        meshes = [p.mesh.positions for p in real[0].primitives]
        lower = np.min([v.min(axis=0) for v in meshes], axis=0)
        upper = np.max([v.max(axis=0) for v in meshes], axis=0)
        floor_m = float(np.ceil(float((upper - lower).max()) * 1.5e6 / 1080) / 1.e6)
        reductions = [max(r, floor_m) if r else 0. for r in reductions]
        replacements = [max(r, floor_m) if r else 0. for r in replacements]
    for entry, d in zip(out, details(record, [lv.sizes for lv in real], reductions, replacements)):
        entry["detail_m"] = d
    if card:
        from greenware.levels.card import SWITCH_PIXELS
        from greenware.levels.rules import DETAIL_DIGITS, IN_ORDER

        longest = float(np.ptp(levels[-1].primitives[0].mesh.positions, axis=0).max())
        previous = out[-3]["detail_m"] if len(out) > 2 else 0.
        out[-2]["detail_m"] = round(max(longest * 1.5 / SWITCH_PIXELS, previous / IN_ORDER, 1.e-6),
                                     DETAIL_DIGITS)
        out[-1]["card"] = {"pixels": record.levels.card, "material": levels[-1].primitives[0].material}
    settled = record.levels.calibrated if record.levels is not None else None
    if settled is not None and settled.changes is not None:  # calibrated to a cover target (M1-13)
        from greenware.author.targets import cover_limit

        for k, change in enumerate(settled.changes, start=1):
            out[k]["cover"] = {"limit": cover_limit(record.targets, k), "change": change}
    return out


def glb_nodes(nodes, sockets=(), *, bones=None) -> list[GlbNode]:
    """Each moving part's node, then each attachment point's, in glTF's frame, relative to its parent node at
    rest."""
    worlds = {**(bones or {}), **{n.name: n.world for n in nodes}}
    c = np.eye(4)
    c[:3, :3] = TO_GLTF
    out = []
    for n in [*nodes, *sockets]:
        local = np.linalg.inv(worlds[n.parent]) @ n.world if n.parent else n.world
        g = c @ local @ c.T
        out.append(GlbNode(n.name, n.parent, [float(x) + 0.0 for x in g[:3, 3]], quaternion(g[:3, :3])))
    return out


def _in_node(p, worlds: dict) -> tuple:
    """A primitive's positions and normals in its node's frame (the root's is the asset's)."""
    if p.node is None:
        return p.mesh.positions, p.mesh.normals
    inv = np.linalg.inv(worlds[p.node])
    pos = np.asarray(p.mesh.positions, dtype=np.float64) @ inv[:3, :3].T + inv[:3, 3]
    normals = np.asarray(p.mesh.normals, dtype=np.float64) @ inv[:3, :3].T
    # Undoing a moving node's rotation can leave axis-aligned unit normals a few
    # machine epsilons off zero. Different BLAS implementations then write different GLBs.
    normals[np.abs(normals) < 1e-15] = 0.0
    return pos, normals


def _in_node_next(p, worlds: dict) -> tuple[np.ndarray | None, np.ndarray | None]:
    """A primitive's blend target positions and normals in its node's frame, or (None, None)."""
    if p.mesh.next_positions is None:
        return None, None
    if p.node is None:
        return p.mesh.next_positions, p.mesh.next_normals
    inv = np.linalg.inv(worlds[p.node])
    pos = np.asarray(p.mesh.next_positions, dtype=np.float64) @ inv[:3, :3].T + inv[:3, 3]
    normals = np.asarray(p.mesh.next_normals, dtype=np.float64) @ inv[:3, :3].T
    normals[np.abs(normals) < 1e-15] = 0.0
    return pos, normals


def attachments_table(record: PartsRecord, sockets) -> list[dict]:
    """The sidecar's attachment points: each one's node, its part's number and key, role (its name), the node it
    rides in, and its place in the asset at rest, to the micrometre."""
    keys = part_keys(record)
    return [{
        "name": s.attachment, "node": s.name, "part": s.part, "key": keys[s.part], "role": s.attachment,
        "parent": s.parent or record.asset,
        "position": [round(float(x), 6) + 0.0 for x in s.world[:3, 3]],
    } for s in sockets]


def joints_table(record: PartsRecord, nodes) -> list[dict]:
    """The sidecar's joints: each moving part's number and key, its node, its parent node, its axis (the part's
    frame) and limits, and its pivot in the asset at rest, to the micrometre."""
    keys = part_keys(record)
    return [{
        "part": n.part, "key": keys[n.part], "node": n.name, "parent": n.parent or record.asset, "kind": n.moves.kind,
        "axis": [float(a) for a in n.moves.axis], "limits": [float(x) for x in n.moves.limits],
        "pivot": [round(float(x), 6) + 0.0 for x in n.world[:3, 3]],
    } for n in nodes]


def slots_table(record: PartsRecord, level: Level) -> list[dict]:
    """The sidecar's swap slots (M1-51): each one's name, its node in the GLB (which holds its own skinned mesh, of
    the same name, on the asset's one skin), its groups, its parts' numbers, its material slots and its triangles."""
    swap_of = record.slot_of_groups()
    out = []
    for s in record.slots or []:
        prims = [p for p in level.primitives if p.swap_slot == s.name]
        out.append({"name": s.name, "node": s.name, "groups": list(s.groups),
                    "parts": [p.id for p in record.parts if swap_of.get(p.group) == s.name],
                    "materials": list(dict.fromkeys(p.slot or p.material for p in prims)),
                    "triangles": sum(p.mesh.triangles for p in prims)})
    return out


def make_bundle(record: PartsRecord, levels: list[Level], program_text: str, *,
                recipe: dict | None = None, inputs: dict[str, bytes] | None = None,
                binary=None, binary_bytes: bytes | None = None, failed: list[dict] | None = None,
                parameters: dict | None = None, inherited: list[dict] | None = None) -> dict:
    """Everything the bundle holds, in memory: {'files': {name: bytes}, 'sidecar': dict, ...}. `failed` is given
    only for a build that missed its targets (MS-14): each target missed, as {"target", "message"}. It goes in the
    sidecar, which every GLB pins by its hash and the fingerprint covers, so no copy of the folder passes for good.
    `parameters` is what declared PARAMS list (MS-16)."""
    from greenware.levels.blend import prepare as prepare_blend
    from greenware.levels.slide import prepare

    prepare(record, levels)
    blended = prepare_blend(record, levels)
    name = record.asset
    names = set()
    for lv in levels:
        for p in lv.primitives:
            names |= set(p.mesh.values)
    vlayout = layout(names)
    nodes = levels[0].nodes if levels else []
    points = levels[0].sockets if levels else []
    worlds = {n.name: n.world for n in nodes}
    states = record.damage_nodes()
    pieces = [GlbNode(s.node, None, [0., 0., 0.], [0., 0., 0., 1.]) for s in record.damage_states()]
    worlds.update({n.name: np.eye(4) for n in pieces})
    slot_roles = {p.slot: p.material for lv in levels for p in lv.primitives if p.slot is not None}
    glb_levels = []
    for lv in levels:
        prims = [
            to_glb_primitive(p.slot or p.material, *_in_node(p, worlds), p.mesh.uv0, p.mesh.values, vlayout,
                             p.mesh.indices, p.node, p.mesh.joints, p.mesh.weights, p.mesh.colors, p.swap_slot,
                             *_in_node_next(p, worlds), p.mesh.next_uv0)
            for p in lv.primitives
        ]
        # Every batch of a coloured glTF mesh needs the same colour stream. Otherwise
        # some skeletal importers fill its uncoloured batches with arbitrary colours.
        colored_nodes = {(p.node, p.swap_slot) for p in prims if p.colors is not None}
        for p in prims:
            if (p.node, p.swap_slot) in colored_nodes and p.colors is None:
                p.colors = np.ones((len(p.positions), 4), dtype=np.float32)
        glb_levels.append(prims)
    tree = glb_nodes(nodes, points, bones=bone_frames(record))
    tree[len(nodes):len(nodes)] = pieces
    skin = make_skin(record) if record.bones else None
    if skin and record.clips:
        from greenware.bundle.clips import performances
        skin.clips = performances(record, skin, binary)
    rides = {p.id: (p.id if p.moves is not None else None) for p in record.parts}
    for p in record.parts:
        if p.moves is None and p.on is not None:
            rides[p.id] = rides[p.on]
    node_of = {n.part: n.name for n in nodes}
    values = {}
    for n, where in vlayout.items():
        # Use the values stored in the GLB, including zeros where a primitive omits a value.
        stored = [p.mesh.values[n].astype(np.float32) if n in p.mesh.values else None
                  for lv in levels for p in lv.primitives]
        lows = [float(s.min()) if s is not None else 0.0 for s in stored]
        highs = [float(s.max()) if s is not None else 0.0 for s in stored]
        values[n] = {**where, "range": [min(lows), max(highs)]}
        if n == "kind":
            values[n]["table"] = list(KINDS)  # each stored number's name, by index (a proposal)
    materials = {}
    for lv in levels:
        for p in lv.primitives:
            entry = materials.setdefault(p.slot or p.material, {"role": p.material})
            if p.slot is not None:
                entry["group"] = p.slot
    two_sided = sheet_materials(record)
    for entry in materials.values():
        role = entry["role"]
        if role in two_sided:
            entry["two_sided"] = True
        authored = (record.materials or {}).get(role)
        if authored is None:
            continue
        if authored.base_color is not None:
            entry["base_color"] = [float(c) for c in authored.base_color]
        if authored.glow is not None:
            entry["glow"] = list(authored.glow)
            entry["glow_strength"] = 1. if authored.glow_strength is None else authored.glow_strength
        if authored.metallic is not None:
            entry["metallic"] = float(authored.metallic)
        if authored.roughness is not None:
            entry["roughness"] = float(authored.roughness)
        if authored.alpha_mode is not None:
            entry["alpha_mode"] = authored.alpha_mode
        if authored.alpha_cutoff is not None:
            entry["alpha_cutoff"] = float(authored.alpha_cutoff)
        if authored.base_map is not None:
            entry["base_map_sha256"] = authored.base_map.sha256
        if authored.mr_map is not None:
            entry["mr_map_sha256"] = authored.mr_map.sha256
        if authored.normal_map is not None:
            entry["normal_map_sha256"] = authored.normal_map.sha256
            entry["normal_scale"] = 1. if authored.normal_scale is None else authored.normal_scale
        if authored.occlusion_map is not None:
            entry["occlusion_map_sha256"] = authored.occlusion_map.sha256
            entry["occlusion_strength"] = 1. if authored.occlusion_strength is None else authored.occlusion_strength
    authored_materials = record.materials
    if levels and levels[-1].card:
        image = levels[-1].card
        role = levels[-1].primitives[0].material
        two_sided = two_sided | {role}
        settings = {"alpha_mode": "MASK", "alpha_cutoff": .5, "metallic": 0., "roughness": 1.}
        materials[role].update(settings, two_sided=True, base_map_sha256=hashlib.sha256(image).hexdigest())
        authored_materials = {**(record.materials or {}), role: {**settings, "base_map": image}}
    sidecar = {
        "greenware": "sidecar-1",
        "asset": name,
        "fingerprint": "",
        "source": record.source,
        "frame": {"units": "m", "up": "+z", "front": "-y"},
        "look": "look-1",
        "levels": levels_table(record, levels),
        "switch": {"detail_px": 1.5},
        "values": values,
        "materials": materials,
        "behaviours": [b.model_dump(exclude_none=True) for b in record.behaviours or []],
        "parts": [
            {k: v for k, v in {"id": p.id, "group": p.group, "material": p.material, "on": p.on,
                               "bone": p.bone, "node": states.get(p.group, node_of.get(rides[p.id])), "region": p.region,
                               "slot": p.group if slot_roles else None}.items()
             if v is not None}
            for p in record.parts
        ],
        "attachments": attachments_table(record, points),
        "gameplay": gameplay_table(record, levels[0], world_transforms(record, 0)) if levels else {},
        "licence": "NOASSERTION",
        "authors": [],
        "remixed_from": inherited or [],
    }
    from greenware.run import remix

    if parent := remix.origin(program_text, inputs or {}):
        sidecar["remixed_from"] = remix.parents(parent, name)
    if slot_roles:
        sidecar["merge"] = "group"
    if levels and levels[0].wind_anchors is not None:
        sidecar["wind_anchors"] = levels[0].wind_anchors
    for item in sidecar["behaviours"]:
        if item["name"] == "colour_ramp":
            # One frame for the whole asset, including when a far level loses its tallest tip.
            bottom = min(float(p.mesh.positions[:, 2].min()) for p in levels[0].primitives)
            top = max(float(p.mesh.positions[:, 2].max()) for p in levels[0].primitives)
            item.setdefault("root_height", bottom)
            item.setdefault("reference_height", max(top - bottom, 1.e-6))
            # Ordinary import and the review use the same linear rest colours.
            # Retain alpha and record whether a shader can replace the ramp live.
            painted = any(p.mesh.colors is not None for lv in levels for p in lv.primitives)
            item["vertex_colour"] = "paint_times_tint" if painted else "tint"
            for lv, emitted in zip(levels, glb_levels, strict=True):
                for p, glb in zip(lv.primitives, emitted, strict=True):
                    z = p.mesh.positions[:, 2:3].astype(float)
                    t = np.clip((z - item["root_height"]) / item["reference_height"], 0., 1.)
                    colour = np.ones((len(z), 4), dtype=np.float32) if glb.colors is None else glb.colors.copy()
                    colour[:, :3] *= (1 - t) * item["root"] + t * item["tip"]
                    glb.colors = colour
    # Split mirrored tangent seams after the last per-vertex colour operation.
    from greenware.bundle.tangents import with_tangents

    for prims in glb_levels:
        for i, prim in enumerate(prims):
            role = slot_roles.get(prim.material, prim.material)
            author = (record.materials or {}).get(role)
            if author is not None and author.normal_map is not None:
                prims[i] = with_tangents(prim)
    atlases = {name: mat.atlas.model_dump() for name, mat in (record.materials or {}).items() if mat.atlas}
    if atlases:
        sidecar["atlases"] = atlases
    if record.palette:
        sidecar["palette"] = {key: slot.model_dump(mode="json") for key, slot in record.palette.items()}
    if record.unwrap:  # how the UVs were made, only when a program asks for unwrapping
        from greenware.draw.unwrap import xatlas_version

        sidecar["uvs"] = {"made_by": "xatlas", "xatlas": xatlas_version(), "sets": 1, "images": [
            {"groups": list(u.groups), "texels_per_metre": u.texels_per_metre, **image}
            for u, image in zip(record.unwrap, levels[0].images if levels else [])]}
    feet = {str(lv.index): lv.feet for lv in levels if lv.feet}
    if feet:
        sidecar.setdefault("uvs", {"made_by": "atlas", "sets": 1, "images": []})["feet"] = feet
    if parameters:  # declared PARAMS and the families taken (MS-16): a program with plain values writes neither
        sidecar.update(parameters)
    inventory_name = f"{name}.files.json"
    sidecar["files"] = inventory_name
    if recipe is not None:
        sidecar["recipe"] = f"{name}.recipe.json"
    if nodes:
        sidecar["joints"] = joints_table(record, nodes)
    if skin is not None:
        sidecar["skeleton"] = skeleton_table(record, levels[0].skin_notes if levels else None)
        if skin.clips:
            sidecar["skeleton"]["clips"] = [clip.describe(skin.bones) for clip in skin.clips]
    if record.slots:
        sidecar["slots"] = slots_table(record, levels[0])
    if failed is not None:
        sidecar["failed"] = failed
    shared_images = bool(record.levels and record.levels.shared_images and len(levels) > 1)
    if shared_images:
        sidecar["shared_images"] = True
    if blended:
        sidecar["blend"] = {
            "attributes": {"position": "_NEXT_POSITION", "normal": "_NEXT_NORMAL",
                           "texcoord_0": "_NEXT_TEXCOORD_0"},
            "frame": "node",
            "levels": [row["level"] for row in blended],
            "gap_m": [row["gap_m"] for row in blended],
        }
    # As each GLB lists them: once each, in order of first use (a material can be in several nodes' meshes).
    materials_by_level = [
        material_identities(*level_materials(
            prims, two_sided=two_sided, authored_materials=authored_materials, binary=binary, slot_roles=slot_roles,
            omit_images=(shared_images and i > 0 and not levels[i].card),
        ))
        for i, prims in enumerate(glb_levels)
    ]
    sidecar["output_id"] = output_id(glb_levels, sidecar, materials_by_level, nodes=tree, skin=skin)
    sidecar["fingerprint"] = fingerprint(glb_levels, sidecar, nodes=tree, skin=skin)
    sidecar_bytes = (json.dumps(sidecar, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    side_name = f"{name}.gw.json"
    extras = {"greenware": {"sidecar": side_name, "sha256": hashlib.sha256(sidecar_bytes).hexdigest()}}
    far_tree = glb_nodes(nodes) + pieces  # attachment points live in level 0's GLB only
    files = {
        level_file(name, i): write_glb(
            name, prims, extras, two_sided, tree if i == 0 else far_tree,
            skin, authored_materials=authored_materials, binary=binary, slot_roles=slot_roles,
            omit_images=(shared_images and i > 0 and not levels[i].card),
        )
        for i, prims in enumerate(glb_levels)
    }
    files[side_name] = sidecar_bytes
    files[f"{name}.gw.py"] = program_text.encode("utf-8")
    files[f"{name}.parts.json"] = (
        json.dumps(record.model_dump(mode="json", exclude_none=True), indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    if record.binary is not None and binary_bytes is not None:
        files[record.binary.file] = binary_bytes
    if recipe is not None:
        files[sidecar["recipe"]] = _json_bytes(recipe)
    reserved = {filename.casefold() for filename in (*files, inventory_name, "sheet.png", "values.png", "wind.png")}
    for filename, data in (inputs or {}).items():
        if filename.casefold() in reserved or ("/" not in filename and filename.casefold().endswith(".gw.json")):
            raise bad_bundle("a recipe input collides with another bundle file")
        reserved.add(filename.casefold())
        files[filename] = data
    files[inventory_name] = _json_bytes({
        "greenware": "files-1", "asset": name,
        "files": {filename: hashlib.sha256(data).hexdigest() for filename, data in files.items()},
    })
    return {
        "files": files, "sidecar": sidecar, "glb_levels": glb_levels, "glb_nodes": tree, "glb_skin": skin,
        "recipe": recipe,
        "generation": hashlib.sha256(files[inventory_name]).hexdigest(),
    }


def add_pictures(bundle: dict, pictures: dict[str, bytes]) -> None:
    files = bundle["files"]
    name = bundle["sidecar"]["files"]
    inventory = json.loads(files[name])
    files.update(pictures)
    inventory["files"].update({p: hashlib.sha256(raw).hexdigest() for p, raw in pictures.items()})
    files[name] = _json_bytes(inventory)
    bundle["generation"] = hashlib.sha256(files[name]).hexdigest()


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def write_bundle(bundle: dict, out_dir: Path) -> list[str]:
    from greenware.bundle.history import protect_destination

    files = bundle["files"]
    with bundle_session(out_dir) as folder:
        asset = bundle["sidecar"]["asset"]
        protect_destination(folder, f"{asset}.gw.json", bundle["sidecar"])
        # An asset's own bundle may hold an input of that name; a scene's folder holds no asset's sidecar.
        if (folder / f"{asset}.scene.json").exists() and not (folder / f"{asset}.gw.json").exists():
            raise GreenwareError("BUNDLE_FILE_CONFLICT", f"the out folder's {asset} holds the record of a scene named {asset}",
                                 "give the asset another name, or another out folder")
        inventory_name = bundle["sidecar"]["files"]
        prior = folder / inventory_name
        previous_files = {}
        if prior.is_file():
            try:
                previous_files, _ = file_inventory(folder, inventory_name, bundle["sidecar"]["asset"])
            except GreenwareError:
                # A rebuild can repair a damaged inventory. Its obsolete paths are unknowable.
                pass
        try:
            publish(folder, files, previous_files, bundle["sidecar"]["asset"])
        except OSError as exc:
            raise GreenwareError("BUNDLE_WRITE_FAILED", "could not publish the bundle",
                                 "close any file in use, check the output folder, and retry") from exc
    return sorted(files, key=lambda n: (not n.endswith(".gw.json"), n))
