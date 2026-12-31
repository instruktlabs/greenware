"""A scene's bundle (MS-02): one GLB in which each placement is a node sharing its asset's mesh, and the scene's sidecar.

The GLB is put together from each asset's own level-0 GLB, as its bundle holds it: every mesh, accessor, material and
texture of an asset is stored once, and each placement adds only nodes. An asset with moving parts or attachment
points brings its tree of nodes to each placement; a skinned one brings its skin too, with that placement's bones, and
leaves its test clip behind, with the data only the clip read. No EXT_mesh_gpu_instancing is written: no importer has been shown to read it yet."""
from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

from greenware.bundle.glb import EMISSIVE_STRENGTH, GENERATOR
from greenware.bundle.ids import canonical_json
from greenware.bundle.read import parse_glb

# What an asset's GLB may hold, as bundle.glb writes it. Anything else is a GLB this module does not know how to
# share, and is refused rather than dropped.
_KNOWN = {"asset", "scene", "scenes", "nodes", "meshes", "materials", "accessors", "bufferViews", "buffers", "images",
          "textures", "samplers", "skins", "animations", "extensionsUsed"}


def glb_name(scene: str) -> str:
    return f"{scene}.scene.glb"


def sidecar_name(scene: str) -> str:
    return f"{scene}.scene.gw.json"


def record_name(scene: str) -> str:
    return f"{scene}.scene.json"


def inventory_name(scene: str) -> str:
    return f"{scene}.scene.files.json"


def program_name(scene: str) -> str:
    return f"{scene}.scene.gw.py"


def products(scene: str) -> list[str]:
    """The scene's own files, in the order the build's answer lists them."""
    return [sidecar_name(scene), glb_name(scene), record_name(scene), inventory_name(scene), program_name(scene)]


def asset_folders(names: list[str]) -> list[str]:
    """Each distinct asset's bundle folder, under assets/: its name, and from the second asset of one name on (one
    program with other parameters), its name and its count, assets/lamp.2. No asset's name holds a dot. Names that
    differ only in case are counted as one, as Windows keeps their folders."""
    seen: dict[str, int] = {}
    out = []
    for name in names:
        n = seen[name.casefold()] = seen.get(name.casefold(), 0) + 1
        out.append(f"assets/{name}" if n == 1 else f"assets/{name}.{n}")
    return out


def asset_paths(folder: Path, rows: list[dict]) -> list[Path]:
    """A sidecar may only address the immediate asset folders this scene would have written."""
    import re

    from greenware.bundle.storage import bad_bundle, relative_file
    from greenware.record.schema import NamePattern

    names = [row["asset"] for row in rows]
    if not all(isinstance(name, str) and re.fullmatch(NamePattern, name) for name in names):
        raise bad_bundle("invalid asset name in the scene's sidecar")
    paths = []
    for row, wanted in zip(rows, asset_folders(names)):
        if row.get("bundle") != wanted:
            raise bad_bundle(f"the scene's bundle for {row['asset']} must be {wanted}")
        paths.append(relative_file(folder, wanted))
    return paths


def placement_rotation(turn) -> list[float]:
    """The unit quaternion (x, y, z, w), w >= 0, in glTF's frame, of a turn in degrees about X, then Y, then Z in the
    program's frame (draw.mesh.rotation's order). Worked from the half angles, so a turn of 0 is exactly (0, 0, 0, 1),
    and each figure is rounded to 1e-12 so the last bit of a sine does not reach the file."""
    def about(axis: int, degrees: float):
        half = math.radians(degrees) / 2
        q = [0.0, 0.0, 0.0, math.cos(half)]
        q[axis] = math.sin(half)
        return q

    def times(a, b):
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]

    x, y, z, w = times(times(about(2, turn[2]), about(1, turn[1])), about(0, turn[0]))
    q = [x, z, -y, w]  # program (x, y, z) is glTF (x, z, -y)
    norm = math.sqrt(sum(c * c for c in q))
    q = [c / norm for c in q]
    if q[3] < 0:
        q = [-c for c in q]
    return [round(c, 12) + 0.0 for c in q]


def placement_translation(at) -> list[float]:
    return [float(at[0]) + 0.0, float(at[2]) + 0.0, -float(at[1]) + 0.0]


def _drawn(primitive: dict) -> dict:
    """A scene's own GLB is full detail only, so it leaves out what each vertex becomes at the next level."""
    return {k: v for k, v in primitive["attributes"].items() if not k.startswith("_NEXT_")}


def scene_glb(scene: str, assets: list[bytes], placements: list[tuple[int, list, list]], names: list[str],
              *, atlases: list[set[str]] | None = None):
    """The scene's GLB, from each distinct asset's level-0 GLB and each placement (asset, at, turn); `names` are the
    placements' node names. Returns each placement's node; for a skinned asset, the node that holds its mesh (else
    None); and its swap slots' nodes by slot (M1-51, empty without slots); and a function that packs the GLB given its asset.extras: the sidecar names the nodes, and the GLB
    names the sidecar's digest."""
    out = {"nodes": [], "meshes": [], "materials": [], "accessors": [], "bufferViews": [], "images": [],
           "textures": [], "samplers": [], "skins": [], "animations": []}
    data = bytearray()
    shared = []
    tables = {key: {} for key in ("images", "textures", "materials", "samplers")}
    held_images = {}

    def put(table, value, reuse):
        """Ordinary assets keep their own bindings. Family atlases share only byte-identical data."""
        index = len(out[table])
        if reuse:
            index = tables[table].setdefault(canonical_json(value), index)
        if index == len(out[table]):
            out[table].append(value)
        return index

    for number, raw in enumerate(assets):
        doc, binary = parse_glb(raw)
        unknown = set(doc) - _KNOWN
        unknown.update(set(doc.get("extensionsUsed", [])) - {EMISSIVE_STRENGTH})
        if unknown or len(doc.get("scenes", [])) != 1:
            raise ValueError(f"an asset's GLB holds what a scene cannot share: {sorted(unknown)}")
        base = {"meshes": len(out["meshes"])}
        roles = atlases[number] if atlases else set()
        family = {i for i, mat in enumerate(doc.get("materials", []))
                  if mat.get("extras", {}).get("greenware_role", mat["name"]) in roles}
        maps = {info["index"] for i in family
                for section in (doc["materials"][i], doc["materials"][i]["pbrMetallicRoughness"])
                for key, info in section.items() if key.endswith("Texture")}
        sources = {doc["textures"][i]["source"] for i in maps}
        sampling = {doc["textures"][i].get("sampler") for i in maps}
        atlas_views = {doc["images"][i]["bufferView"] for i in sources}
        # Leave the diagnostic sweep behind. Share authored sampling data across placements. Each view's
        # bytes are laid down in order, each from a 4-byte boundary, as the asset's own GLB lays them.
        read = sorted({i for m in doc.get("meshes", []) for p in m["primitives"]
                       for i in [p["indices"], *_drawn(p).values()]}
                      | {s["inverseBindMatrices"] for s in doc.get("skins", [])}
                      | {s[key] for c in doc.get("animations", [])[1:] for s in c["samplers"]
                         for key in ("input", "output")})
        accessors = {old: len(out["accessors"]) + new for new, old in enumerate(read)}
        held = sorted({doc["accessors"][i]["bufferView"] for i in read}
                      | {image["bufferView"] for image in doc.get("images", [])})
        views = {}
        for old in held:
            view = doc["bufferViews"][old]
            start = view.get("byteOffset", 0)
            block = binary[start:start + view["byteLength"]]
            views[old] = len(out["bufferViews"])
            if old in atlas_views:
                views[old] = held_images.setdefault(hashlib.sha256(block).digest(), views[old])
                if views[old] != len(out["bufferViews"]):
                    continue
            while len(data) % 4:
                data.append(0)
            out["bufferViews"].append({**view, "buffer": 0, "byteOffset": len(data)})
            data += block
        for old in read:
            out["accessors"].append({**doc["accessors"][old], "bufferView": views[doc["accessors"][old]["bufferView"]]})
        images = [put("images", {**image, "bufferView": views[image["bufferView"]]}, i in sources)
                  for i, image in enumerate(doc.get("images", []))]
        samplers = [put("samplers", sampler, i in sampling) for i, sampler in enumerate(doc.get("samplers", []))]
        textures = []
        for i, tex in enumerate(doc.get("textures", [])):
            moved = {**tex, "source": images[tex["source"]]}
            if "sampler" in tex:
                moved["sampler"] = samplers[tex["sampler"]]
            textures.append(put("textures", moved, i in maps))
        materials = [put("materials", _textures_moved(mat, textures), i in family)
                     for i, mat in enumerate(doc.get("materials", []))]
        for mesh in doc.get("meshes", []):
            prims = []
            for p in mesh["primitives"]:
                moved = {**p, "attributes": {k: accessors[v] for k, v in _drawn(p).items()},
                         "indices": accessors[p["indices"]]}
                if "material" in p:
                    moved["material"] = materials[p["material"]]
                prims.append(moved)
            out["meshes"].append({**mesh, "primitives": prims})
        shared.append((doc, base, accessors))

    roots, placed = [], []
    for (asset, at, turn), name in zip(placements, names):
        doc, base, accessors = shared[asset]
        # A slotted asset (M1-51) has a root for each swap slot after its own: a skinned node with no transform.
        root, *slot_roots = doc["scenes"][0]["nodes"]
        first = len(out["nodes"])  # the asset's nodes keep their order, from here
        for clip in doc.get("animations", [])[1:]:
            # Indices are local to this rig. Naming every action for its
            # placement lets different copies play different performances.
            samplers = [{**s, "input": accessors[s["input"]], "output": accessors[s["output"]]}
                        for s in clip["samplers"]]
            channels = [{**c, "target": {**c["target"], "node": c["target"]["node"] + first}}
                        for c in clip["channels"]]
            out["animations"].append({"name": f"{name}.{clip['name']}", "samplers": samplers,
                                      "channels": channels})
        skins = []
        for skin in doc.get("skins", []):
            skins.append(len(out["skins"]))
            moved = {**skin, "joints": [j + first for j in skin["joints"]],
                     "inverseBindMatrices": accessors[skin["inverseBindMatrices"]]}
            if "skeleton" in skin:
                moved["skeleton"] = skin["skeleton"] + first
            out["skins"].append(moved)
        for i, node in enumerate(doc["nodes"]):
            moved = dict(node)
            if "mesh" in node:
                moved["mesh"] = node["mesh"] + base["meshes"]
            if "skin" in node:
                moved["skin"] = skins[node["skin"]]
            if "children" in node:
                moved["children"] = [c + first for c in node["children"]]
            if i == root:
                moved.update(name=name, translation=placement_translation(at), rotation=placement_rotation(turn))
            elif i in slot_roots:
                # The body's separate root is already named <placement>.mesh.
                prefix = "slot." if node["name"].casefold() == "mesh" else ""
                moved["name"] = f"{name}.{prefix}{node['name']}"
            out["nodes"].append(moved)
        holder = None
        if "skin" in out["nodes"][first + root]:
            # glTF moves a skinned mesh by its bones alone, and a transform on the node that holds it is ignored, so
            # the validator warns of it. The placing node keeps the transform and the bones; the mesh and its skin
            # go to a node of their own at the scene's root.
            placing = out["nodes"][first + root]
            holder = len(out["nodes"])
            out["nodes"].append({"name": f"{name}.mesh", "mesh": placing.pop("mesh"), "skin": placing.pop("skin")})
        slots = {doc["nodes"][r]["name"]: first + r for r in slot_roots}
        roots += [first + root] + ([holder] if holder is not None else []) + list(slots.values())
        placed.append((first + root, holder, slots))

    while len(data) % 4:
        data.append(0)

    def pack(extras: dict) -> bytes:
        gltf = {
            "asset": {"version": "2.0", "generator": GENERATOR, "extras": extras},
            "scene": 0,
            "scenes": [{"name": scene, "nodes": roots}],
            **{k: v for k, v in out.items() if v},
            "buffers": [{"byteLength": len(data)}],
        }
        if any(EMISSIVE_STRENGTH in m.get("extensions", {}) for m in gltf.get("materials", [])):
            gltf["extensionsUsed"] = [EMISSIVE_STRENGTH]
        js = json.dumps(gltf, separators=(",", ":"), sort_keys=True).encode("utf-8")
        js += b" " * (-len(js) % 4)
        total = 12 + 8 + len(js) + 8 + len(data)
        return (struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                + struct.pack("<II", len(data), 0x004E4942) + bytes(data))

    return placed, pack


def _textures_moved(value, by: list[int]):
    """Remap each texture index to the shared scene table."""
    if isinstance(value, dict):
        return {k: ({**_textures_moved(v, by), "index": by[v["index"]]}
                    if k.endswith("Texture") and isinstance(v, dict) and "index" in v else _textures_moved(v, by))
                for k, v in value.items()}
    if isinstance(value, list):
        return [_textures_moved(v, by) for v in value]
    return value


def scene_fingerprint(sidecar: dict) -> str:
    """The scene's fingerprint: its sidecar's canonical form, fingerprint left blank. The sidecar holds each asset's
    own fingerprint (its rounded geometry and its sidecar) and each placement's place and turn, as the program gave
    them, so it covers what the scene's GLB is put together from, and nothing of the machine or the hour."""
    h = hashlib.sha256(b"greenware-scene-fingerprint-1\0")
    h.update(canonical_json({**sidecar, "fingerprint": ""}))
    return h.hexdigest()


def generation(header: bytes, children: list[str]) -> str:
    """Bind a review to the exact root inventory and to every distinct bundle in placement order."""
    digest = hashlib.sha256(b"greenware-scene-review-1\0")
    digest.update(hashlib.sha256(header).digest())
    for child in children:
        digest.update(bytes.fromhex(child))
    return digest.hexdigest()
