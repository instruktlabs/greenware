"""The durable Studio importer. One checked bundle, all levels, no access to a game or network."""
from __future__ import annotations

import json
from importlib.resources import files

from greenware.errors import GreenwareError
from greenware.ops.roblox import METRES_PER_STUD, _literal, _plan


def _frame(matrix):
    """CFrame uses a translation in studs followed by nine row-major rotation entries."""
    return (matrix[:3, 3] / METRES_PER_STUD).tolist() + matrix[:3, :3].ravel().tolist()


def _collider(shape):
    import numpy as np
    from greenware.bundle.frame import to_gltf

    def v(x):
        return to_gltf(np.asarray(x, dtype=float)).tolist()

    data = dict(shape)
    if shape["shape"] == "hull":
        import manifold3d

        hull = manifold3d.Manifold.hull_points(to_gltf(np.asarray(shape["points"])))
        if hull.is_empty():
            raise GreenwareError("BAD_BUNDLE", "empty collision hull", "rebuild the asset's collision")
        mesh = hull.to_mesh64()
        data["points"] = np.asarray(mesh.vert_properties)[:, :3].tolist()
        data["triangles"] = np.asarray(mesh.tri_verts).ravel().tolist()
    else:
        data["center"] = v(shape["center"])
        if shape["shape"] == "box":
            data["axes"] = v(shape["axes"])
        else:
            data["axis"] = v(shape["axis"])
    return data


def _base_map(image: bytes, material: dict, maps: dict, omitted: list[str]) -> str | None:
    """Keep the decoded pixels Studio can reproduce. Never fetch a texture by URI."""
    import base64
    import hashlib
    from io import BytesIO

    from PIL import Image
    from greenware.bundle.storage import bad_bundle

    name = material["name"]
    if material.get("alphaMode", "OPAQUE") != "OPAQUE":
        omitted.append(f"{name} base colour map (use an opaque variant or a Studio material for transparency)")
        return None
    try:
        with Image.open(BytesIO(image), formats=["PNG"]) as source:
            width, height = source.size
            if max(width, height) > 2048:
                omitted.append(f"{name} base colour map ({width} by {height}, use at most 2048 pixels per side)")
                return None
            # glTF OPAQUE ignores image alpha, including transparent padding in an atlas.
            pixels = source.convert("RGB").convert("RGBA").tobytes()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise bad_bundle(f"cannot read the base colour map for {name}") from exc
    key = f"{width}x{height}/" + hashlib.sha256(pixels).hexdigest()
    if key not in maps:
        maps[key] = {"width": width, "height": height, "rgba": base64.b64encode(pixels).decode("ascii")}
    return key


def _neon(material, mesh, part, omitted):
    """A constant glow fits one native Neon swatch. Keep textured or painted bases intact."""
    import numpy as np

    from greenware.bundle.glb import read_glow
    from greenware.bundle.storage import bad_bundle
    from greenware.ops.roblox import _srgb

    try:
        light = read_glow(material)
    except AttributeError as exc:
        raise bad_bundle("invalid emissive extension for Studio") from exc
    if not light:
        return
    rgb, strength = light["glow"], light["glow_strength"]
    if (not isinstance(rgb, list) or len(rgb) != 3
            or not all(type(v) in (float, int) and 0 <= v <= 1 for v in rgb)
            or type(strength) not in (float, int) or not 0 <= strength <= float(np.finfo(np.float32).max)):
        raise bad_bundle("invalid emissive colour or strength for Studio")
    if not strength or not any(rgb):
        return
    if (mesh.base_image is not None or (mesh.colors is not None and (mesh.colors != 1).any())
            or part.get("opacity", 1) < 1 or material.get("alphaMode", "OPAQUE") != "OPAQUE"
            or "emissiveTexture" in material):
        reason = f"{mesh.material} glow (use a project material for a textured, painted or transparent emitter)"
    else:
        # At unit illumination add emission in linear light, then compress the
        # result into one sRGB Color3 with the sheet's Khronos PBR Neutral curve.
        base = material.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1])
        colour = [c + strength * e for c, e in zip(base[:3], rgb, strict=True)]
        low = min(colour)
        offset = low - 6.25 * low * low if low < .08 else .04
        colour = [c - offset for c in colour]
        peak = max(colour)
        if peak > .76:
            shoulder = 1 - .0576 / (peak - .52)
            colour = [shoulder + (c / peak * shoulder - shoulder) / (1 + .15 * (peak - shoulder))
                      for c in colour]
        part.update(neon=True, color=[_srgb(c) for c in colour])
        reason = "physical emission and scene lighting (solid glow uses a Neon tint)"
    if reason not in omitted:
        omitted.append(reason)


def _part_key(level, mesh):
    return "/".join((str(level), mesh.node or "", mesh.swap_slot or "", mesh.material))


def _flat_eligible(p: dict, keep_separate: set[str]) -> bool:
    """Whether a primitive can merge into a flat vertex-colored MeshPart on its rigid island."""
    if p.get("material") in keep_separate or p.get("role") in keep_separate:
        return False
    if p.get("neon") or p.get("base_map") or p.get("joints") is not None:
        return False
    if float(p.get("opacity", 1.0)) < 1.0 - 1e-6:
        return False
    return True


def _merge_flat_bucket(level_idx: int, island_key: tuple, bucket_idx: int, items: list[dict]) -> dict:
    """Merge a bucket of flat-color primitives on one rigid island into a single vertex-colored primitive."""
    node, outfit, two_sided = island_key
    positions, normals, uv0, indices, colors = [], [], [], [], []
    value_names = sorted({k for p in items for k in (p.get("values") or {})})
    merged_values: dict[str, list[float]] = {k: [] for k in value_names}
    offset = 0
    for p in items:
        pos = p["positions_m"]
        n = len(pos)
        positions.extend(pos)
        normals.extend(p["normals"])
        uv0.extend(p["uv0"])
        indices.extend(i + offset for i in p["indices"])
        r, g, b = p.get("color", [1.0, 1.0, 1.0])
        if p.get("colors") is not None:
            for c in p["colors"]:
                a = c[3] if len(c) > 3 else 1.0
                colors.append([c[0] * r, c[1] * g, c[2] * b, a])
        else:
            rgba = [float(r), float(g), float(b), 1.0]
            colors.extend([rgba] * n)
        pvals = p.get("values") or {}
        for k in value_names:
            merged_values[k].extend(pvals[k] if k in pvals else [0.0] * n)
        offset += n
    suffix = f"_{bucket_idx}" if bucket_idx else ""
    mat_name = f"flat_combined{suffix}"
    out = {
        "material": mat_name,
        "positions_m": positions,
        "normals": normals,
        "uv0": uv0,
        "indices": indices,
        "color": [1.0, 1.0, 1.0],
        "opacity": 1.0,
        "two_sided": bool(two_sided),
        "colors": colors,
    }
    if "key" in items[0]:
        out.update(
            key=f"{level_idx}/{node or ''}/{outfit or ''}/{mat_name}",
            role=mat_name,
            node=node,
            outfit=outfit,
            values=merged_values,
        )
    return out


def combine_flat_level(level: dict, *, keep_separate: set[str] = frozenset()) -> tuple[int, int]:
    """Combine eligible opaque flat-color primitives per rigid island into vertex-colored MeshParts.

    Returns `(mesh_parts_before, mesh_parts_after)` and updates `level` in place.
    """
    prims = level["primitives"]
    before = len(prims)
    level_idx = int(level.get("level", 0))
    grouped: dict[tuple, list[dict]] = {}
    passthrough: list[dict] = []
    for p in prims:
        if _flat_eligible(p, keep_separate):
            key = (p.get("node"), p.get("outfit"), bool(p.get("two_sided", False)))
            grouped.setdefault(key, []).append(p)
        else:
            passthrough.append(p)

    merged: list[dict] = []
    for island_key, items in grouped.items():
        if len(items) == 1:
            merged.append(items[0])
            continue
        # Respect Roblox Studio's 60,000-vertex and 20,000-triangle per-MeshPart limits.
        buckets: list[list[dict]] = []
        cur: list[dict] = []
        cur_v, cur_t = 0, 0
        for p in items:
            nv, nt = len(p["positions_m"]), len(p["indices"]) // 3
            if cur and (cur_v + nv > 60_000 or cur_t + nt > 20_000):
                buckets.append(cur)
                cur, cur_v, cur_t = [], 0, 0
            cur.append(p)
            cur_v += nv
            cur_t += nt
        if cur:
            buckets.append(cur)
        for b_idx, bucket in enumerate(buckets):
            if len(bucket) == 1:
                merged.append(bucket[0])
            else:
                merged.append(_merge_flat_bucket(level_idx, island_key, b_idx, bucket))

    merged.extend(passthrough)
    level["primitives"] = merged
    level["mesh_parts"] = len(merged)
    return before, len(merged)


def combine_flat_plan(plan: dict, *, keep_separate: set[str] = frozenset()) -> tuple[int, int]:
    """Apply `combine_flat_level` across every level in a multi-level Studio plan."""
    before_total = after_total = 0
    for lv in plan["levels"]:
        b, a = combine_flat_level(lv, keep_separate=keep_separate)
        before_total += b
        after_total += a
    return before_total, after_total


def asset_plan(bundle) -> dict:
    """Take everything needed for import while open_bundle still pins the revision."""
    return _asset_plan(bundle)


def _asset_plan(bundle, piece_keys=None) -> dict:
    import numpy as np
    from greenware.bundle.frame import to_gltf
    from greenware.bundle.read import node_rest
    from greenware.bundle.skin import worlds
    from greenware.matrix.compare import slot_role_names

    side = bundle.sidecar
    if "scene" in side:
        raise GreenwareError("ROBLOX_UNSUPPORTED", "Studio takes one asset at a time",
                             "give one of the bundle folders under the scene's assets folder")
    frames = node_rest(bundle.levels[0][0])
    frames[bundle.asset] = frames[None]
    joints, sockets, bones = [], [], []
    for j in side.get("joints", []):
        joints.append({**j, "frame": _frame(frames[j["node"]]), "axis": to_gltf(np.asarray(j["axis"])).tolist()})
    for a in side.get("attachments", []):
        sockets.append({"name": a["node"], "parent": a["parent"], "frame": _frame(frames[a["node"]])})
    if bundle.skin:
        for node, world in zip(bundle.skin.bones, worlds(bundle.skin.bones)):
            bones.append({"name": node.name, "parent": node.parent, "frame": _frame(world)})
    slots = slot_role_names(bundle)
    levels = []
    base_maps, decoded = {}, {}
    omitted = ["full PBR shading and non-colour maps", "editor viewport shading and layered transparency"]
    if bones:
        omitted += ["playback of animation clips", "measurement of deformed skin vertices"]
    if joints:
        omitted.append("dynamic simulation (joints are anchored and driven explicitly)")
    if len(bundle.levels) > 1:
        omitted.append("render-loop timing (far levels checked at specified distances)")
    if side.get("behaviours"):
        omitted.append("live shader behaviours (the rest gradient is in vertex paint)")
    gameplay = side.get("gameplay", {})
    metadata = {k: gameplay[k] for k in ("surface", "mass_kg", "project") if k in gameplay}
    # Keep this JSON inside a string. A Luau table round trip would lose nulls,
    # large integers and the distinction between empty objects and arrays.
    gameplay_json = json.dumps(metadata, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"))
    omitted.extend(f"project:{ns}" for ns in sorted(gameplay.get("project", {})))
    omitted.extend(f"gameplay field {key}" for key in sorted(gameplay.keys() - metadata.keys() - {"collision"}))
    for index, (document, meshes) in enumerate(bundle.levels):
        materials = {m["name"]: m for m in document["materials"]}
        level = _plan(bundle, index, rig=True)
        level["skipped"] = omitted
        level["detail_m"] = side["levels"][index].get("detail_m")
        used = set()
        for i, (p, mesh) in enumerate(zip(level["primitives"], meshes, strict=True)):
            key = _part_key(index, mesh) if piece_keys is None else piece_keys[index][i]
            if key in used:
                raise GreenwareError("ROBLOX_UNSUPPORTED", f"several batches would share Studio identity {key}",
                                     "build with merge='group' or give each batch a separate material")
            used.add(key)
            p.update(key=key, role=slots[mesh.material], node=mesh.node, outfit=mesh.swap_slot)
            material = materials[mesh.material]
            _neon(material, mesh, p, omitted)
            if mesh.base_image is not None:
                source = mesh.material, material.get("alphaMode"), mesh.base_image
                if source not in decoded:
                    decoded[source] = _base_map(mesh.base_image, material, base_maps, omitted)
                if decoded[source] is not None:
                    p["base_map"] = decoded[source]
            p["values"] = {name: mesh.uv_sets[loc["set"]][:, "xy".index(loc["channel"])].tolist()
                           for name, loc in side["values"].items()}
            if mesh.colors is not None:
                p["colors"] = mesh.colors.tolist()
            if mesh.joints is not None:
                p["joints"] = mesh.joints.tolist()
                p["weights"] = mesh.weights.tolist()
        levels.append(level)
    return {"schema": "greenware-studio-1", "asset": bundle.asset, "generation": bundle.generation,
            "levels": levels, "joints": joints, "sockets": sockets, "bones": bones,
            "collision": [_collider(c) for c in gameplay.get("collision", [])], "gameplay_json": gameplay_json,
            "detail_px": side["switch"]["detail_px"], "skipped": omitted, "base_maps": base_maps}


def source(name: str) -> str:
    return files("greenware.ops").joinpath(name).read_text(encoding="utf-8")


def core() -> str:
    shared = source("roblox_import.luau").partition("local function importGreenware(")[0]
    return shared + source("roblox_asset.luau")


def importer(plan: dict, *, name: str = "asset") -> str:
    """Only the package supplies code. The plan is a quoted, inert JSON string."""
    payload = json.dumps(plan, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    engine = core()
    return (f"local GW = (function()\n{engine}\nend)()\n"
            f"local payload = {_literal(payload)}\n"
            f"local source = {_literal(engine)}\n"
            f"local {name}, receipt = GW.import(payload, source)\n")


def _refuse(what):
    raise GreenwareError("ENGINE_FAILED", f"Studio did not reproduce {what}",
                         "keep the original placement and check the generated script in a fresh local place")


def _vector(got, expected, label, tolerance=1e-5):
    if (not isinstance(got, list) or len(got) != len(expected)
            or not all(type(a) in (int, float) and abs(a - b) <= tolerance for a, b in zip(got, expected))):
        _refuse(label)


def _rows(report, key, expected):
    rows = report.get(key)
    if not isinstance(rows, list) or len(rows) != len(expected):
        _refuse(key)
    return zip(expected, rows, strict=True)


def verify(plan, report, roles=None):
    """Check the native observations against the pinned source. No report from a different run can qualify."""
    import hashlib
    import math

    import numpy as np

    from greenware.ops.roblox import _verify_receipt

    roles = roles or {}
    payload = json.dumps(plan, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode()
    if (not isinstance(report, dict) or report.get("schema") != "greenware-studio-receipt-1"
            or report.get("bundle_generation") != plan["generation"] or report.get("asset") != plan["asset"]
            or not report.get("engine_version") or not report.get("placement") or report.get("skipped") != plan["skipped"]
            or report.get("plan_sha256") != hashlib.sha256(payload).hexdigest()):
        _refuse("the supplied asset generation")
    if report.get("gameplay_sha256") != hashlib.sha256(plan["gameplay_json"].encode()).hexdigest():
        _refuse("the saved gameplay data")
    worst = 0.
    images = set()
    listed = report.get("role_list")
    if listed != roles and not (listed == [] and not roles):
        _refuse("the project's role list")
    for level, observed in _rows(report, "levels", plan["levels"]):
        _verify_receipt(level, observed)
        for p, row in zip(level["primitives"], observed["parts"]):
            label = p["key"]
            if (row.get("parent") != (p["node"] or plan["asset"]) or row.get("outfit") != p["outfit"]
                    or row.get("name") != f'{p["material"]}_{level["level"]}'):
                _refuse(f"{label}'s name, parent or outfit")
            if row.get("key") != label or row.get("role") != p["role"]:
                _refuse(f"{label}'s material role")
            project = roles.get(p["role"])
            expected = None if project else p.get("base_map")
            origin = "project" if project else "generated" if expected else None
            if row.get("base_map") != expected or row.get("base_map_source") != origin:
                _refuse(f"{label}'s base colour map")
            if expected:
                images.add(expected)
            if project:
                if (row.get("project") != "ReplicatedStorage.GreenwareRoles." + p["role"]
                        or row.get("surface") != project):
                    _refuse(f"{label}'s project material")
            else:
                surface = "Neon" if p.get("neon") else "SmoothPlastic"
                if row.get("project") or row.get("surface") != surface:
                    _refuse(f"{label}'s native material")
                _vector(row.get("color"), p["color"], f"{label}'s colour", 1 / 255)
                _vector([row.get("opacity")], [p["opacity"]], f"{label}'s opacity")
            if row.get("two_sided") is not p["two_sided"] or row.get("paint_count") != len(p.get("colors", [])):
                _refuse(f"{label}'s vertex paint or two-sided flag")
            if row.get("bones") != (len(plan["bones"]) if "joints" in p else 0):
                _refuse(f"{label}'s bones")
            error = row.get("max_weight_error")
            if type(error) not in (float, int) or not 0 <= error < 1e-5:
                _refuse(f"{label}'s weights")
            values = {key: hashlib.sha256(np.asarray(v, dtype="<f4").tobytes()).hexdigest()
                      for key, v in p["values"].items()}
            if row.get("values") != values:
                _refuse(f"{label}'s named vertex values")
            worst = max(worst, row["max_position_error_m"])
    for i, (level, observed) in enumerate(_rows(report, "switches", plan["levels"][:-1])):
        distance = level["detail_m"] * 540 / math.tan(math.radians(30)) / plan["detail_px"]
        _vector(observed, [distance, i, i+1], f"the switch from level {i}", 1e-4)
    for s, row in _rows(report, "sockets", plan["sockets"]):
        if row.get("name") != s["name"] or row.get("parent") != s["parent"]:
            _refuse(f"the parent of {s['name']}")
        _vector(row.get("frame"), s["frame"], f"the attachment {s['name']}")
    for j, row in _rows(report, "joints", plan["joints"]):
        if any(row.get(k) != j[k] for k in ("node", "kind", "parent")):
            _refuse(f"the moving part {j['node']}")
        _vector(row.get("limits"), j["limits"], f"{j['node']}'s limits")
        _vector(row.get("frame"), j["frame"], f"{j['node']}'s pivot")
        _check_travel(plan, j, row)
    for c, row in _rows(report, "collision", plan["collision"]):
        label = c.get("name", c["group"])
        if (row.get("name") != label or not row.get("hidden") or not row.get("collidable")
                or row.get("parent") != (c.get("node") or plan["asset"]) or row.get("bone") != c.get("bone")
                or row.get("group") != c["group"] or row.get("shape") != c["shape"]
                or row.get("form") != {"hull": "Hull", "capsule": "Cylinder", "box": "Block"}[c["shape"]]):
            _refuse(f"collision {label}")
        frame = row.get("frame", [])
        if c["shape"] == "hull":
            low, high = np.min(c["points"], axis=0), np.max(c["points"], axis=0)
            center, size = (high + low) / 2, high - low
        elif c["shape"] == "box":
            center, size = c["center"], c["size"]
            _vector(frame[3:], np.asarray(c["axes"]).T.ravel().tolist(), f"{label}'s axes")
        else:
            center, size = c["center"], [c["length"], 2*c["radius"], 2*c["radius"]]
            _vector(frame[3::3], c["axis"], f"{label}'s axis")
            for sign, cap in _rows(row, "caps", [-1, 1]):
                if (cap.get("form") != "Ball" or not cap.get("hidden") or not cap.get("collidable")
                        or cap.get("parent") != row["parent"]):
                    _refuse(f"{label}'s capsule ends")
                point = np.asarray(center) + sign * np.asarray(c["axis"]) * c["length"] / 2
                _vector(cap.get("center"), point/METRES_PER_STUD, f"{label}'s end", .0001/METRES_PER_STUD)
                _vector(cap.get("size"), np.full(3, 2*c["radius"]/METRES_PER_STUD),
                        f"{label}'s diameter", .0001/METRES_PER_STUD)
        _vector(frame[:3], np.asarray(center)/METRES_PER_STUD, f"{label}'s centre", .0001/METRES_PER_STUD)
        _vector(row.get("size"), np.asarray(size)/METRES_PER_STUD, f"{label}'s size", .0001/METRES_PER_STUD)
    return {"levels": len(plan["levels"]), "position_worst_mm": round(1000*worst, 6), "base_maps": len(images),
            "sockets": len(plan["sockets"]), "joints": len(plan["joints"]), "bones": len(plan["bones"]),
            "collision": len(plan["collision"]), "loaded_plan_sha256": report["plan_sha256"],
            "gameplay_sha256": report["gameplay_sha256"]}


def _check_travel(plan, joint, report):
    """Measure the travelled pivots, attached surfaces and sockets at both limits, independently of Luau."""
    import math

    import numpy as np

    def matrix(frame):
        m = np.eye(4)
        m[:3, :3] = np.reshape(frame[3:], (3, 3))
        m[:3, 3] = frame[:3]
        return m

    inside = {joint["node"]}
    expected = {}
    for j in plan["joints"]:
        if j["parent"] in inside:
            inside.add(j["node"])
        if j["node"] in inside:
            expected["joint/" + j["node"] + "/pivot"] = matrix(j["frame"])
    for s in plan["sockets"]:
        if s["parent"] in inside:
            expected["socket/" + s["name"]] = matrix(s["frame"])
    for level in plan["levels"]:
        for p in level["primitives"]:
            if p["node"] in inside:
                x = np.asarray(p["positions_m"])
                m = np.eye(4)
                m[:3, 3] = (x.min(axis=0) + x.max(axis=0)) / (2 * METRES_PER_STUD)
                expected["mesh/" + p["key"]] = m
    frame = matrix(joint["frame"])
    for limit, moved in _rows(report, "moved", joint["limits"]):
        local = np.eye(4)
        if joint["kind"] == "hinge":
            x, y, z = joint["axis"]
            skew = np.asarray([[0,-z,y], [z,0,-x], [-y,x,0]])
            angle = math.radians(limit)
            local[:3, :3] += math.sin(angle)*skew + (1-math.cos(angle))*(skew @ skew)
        else:
            local[:3, 3] = np.asarray(joint["axis"]) * (limit / METRES_PER_STUD)
        move = frame @ local @ np.linalg.inv(frame)
        for key, start in expected.items():
            stop = move @ start
            _vector(moved.get(key), [*stop[:3, 3], *stop[:3, :3].ravel()], f"travel of {key} at {limit}", 3e-5)


def cameras(bundle):
    from greenware.matrix.sheet import views

    result = []
    for view in views(bundle):
        v = {k: view[k] for k in ("name", "up")}
        for k in ("eye", "target", "height", "radius"):
            vals = view[k]
            v[k] = [x / METRES_PER_STUD for x in vals] if isinstance(vals, list) else vals / METRES_PER_STUD
        result.append(v)
    return result
