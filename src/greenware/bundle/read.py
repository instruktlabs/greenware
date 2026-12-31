"""Read a bundle back: the sidecar and each level's GLB, decoded with NumPy. Self-contained GLBs only."""
from __future__ import annotations

import hashlib
import json
import re
from contextlib import contextmanager
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from greenware.bundle.frame import from_gltf
from greenware.bundle.storage import bad_bundle, bundle_session, file_inventory, relative_file
from greenware.errors import GreenwareError

_DTYPES = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass
class ReadPrimitive:
    material: str
    positions: np.ndarray  # float32, glTF frame, in its node's frame (the root's is the asset's)
    normals: np.ndarray
    uv0: np.ndarray
    uv_sets: dict[int, np.ndarray]
    indices: np.ndarray  # (m, 3)
    node: str | None = None  # the moving part's node that holds it; None for the asset's root
    joints: np.ndarray | None = None  # (n, 4) uint8, with bones (M0-20)
    weights: np.ndarray | None = None  # (n, 4) float32
    base_image: bytes | None = None
    mr_image: bytes | None = None
    colors: np.ndarray | None = None  # (n, 4) or (n, 3) float32, COLOR_0 if present
    swap_slot: str | None = None  # the swap slot whose own skinned mesh holds it (M1-51), in the asset's frame
    normal_image: bytes | None = None
    occlusion_image: bytes | None = None
    tangents: np.ndarray | None = None  # (n, 4) float32. XYZ in the same frame as normals, W is handedness.
    next_positions: np.ndarray | None = None  # (n, 3) float32, _NEXT_POSITION if present
    next_normals: np.ndarray | None = None  # (n, 3) float32, _NEXT_NORMAL if present
    next_uv0: np.ndarray | None = None  # (n, 2) float32, _NEXT_TEXCOORD_0 if present


def parse_glb(data: bytes) -> tuple[dict, bytes]:
    if len(data) < 12:
        raise GreenwareError("BAD_GLB", "the GLB header is incomplete", "rebuild the bundle")
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2 or length != len(data):
        raise GreenwareError("BAD_GLB", "not a glTF 2.0 binary of the length its header gives", "rebuild the bundle")
    off, doc, binary = 12, None, b""
    while off < length:
        if length - off < 8:
            raise GreenwareError("BAD_GLB", "the GLB chunk header is incomplete", "rebuild the bundle")
        n, kind = struct.unpack_from("<II", data, off)
        if n > length - off - 8:
            raise GreenwareError("BAD_GLB", "the GLB chunk is incomplete", "rebuild the bundle")
        body = data[off + 8:off + 8 + n]
        if kind == 0x4E4F534A:
            doc = json.loads(body)
        elif kind == 0x004E4942:
            binary = body
        off += 8 + n
    if doc is None or any("uri" in b for b in doc.get("buffers", []) + doc.get("images", [])):
        raise GreenwareError("BAD_GLB", "the GLB has no JSON or points outside itself", "rebuild the bundle")
    return doc, binary


def accessor(doc: dict, binary: bytes, i: int) -> np.ndarray:
    acc = doc["accessors"][i]
    view = doc["bufferViews"][acc["bufferView"]]
    width = _WIDTH[acc["type"]]
    dt = np.dtype(_DTYPES[acc["componentType"]])
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = view.get("byteStride")
    if stride and stride != dt.itemsize * width:
        rows = np.frombuffer(binary, np.uint8, acc["count"] * stride, start).reshape(acc["count"], stride)
        arr = rows[:, : dt.itemsize * width].copy().view(dt)
    else:
        arr = np.frombuffer(binary, dt, acc["count"] * width, start).copy()
    return arr.reshape(-1, width) if width > 1 else arr


def read_level(path: Path, expected_sha256: str | None = None, *, changed_levels: list[str] | None = None,
               skins: list | None = None, compressed: bool | None = None, inputs=None) -> tuple[dict, list[ReadPrimitive]]:
    """The level's glTF and its primitives; with `skins`, its skeleton (doc_skin) is appended to it."""
    raw = inputs.read(Path(path)) if inputs else Path(path).read_bytes()
    if expected_sha256 and hashlib.sha256(raw).hexdigest() != expected_sha256:
        if changed_levels is None:
            raise bad_bundle(f"{path.name} differs from the file inventory")
        changed_levels.append(path.name)
    return decode_level(raw, skins=skins, compressed=compressed)


def decode_level(raw: bytes, *, skins: list | None = None, compressed: bool | None = None) -> tuple[dict, list[ReadPrimitive]]:
    """Decode the emitted level, whether it is about to be published or was read from disk."""
    doc, binary = parse_glb(raw)
    doc, binary = expand_buffers(doc, binary, compressed=compressed)
    images = {}

    def embedded(texture):
        if texture is None:
            return None
        source = doc["textures"][texture["index"]]["source"]
        view = doc["bufferViews"][doc["images"][source]["bufferView"]]
        start = view.get("byteOffset", 0)
        if source not in images:
            images[source] = binary[start:start + view["byteLength"]]
        return images[source]

    prims = []
    for owner, p, swap_slot in _mesh_primitives(doc):
        gl = doc["materials"][p["material"]]
        material = gl.get("pbrMetallicRoughness", {})
        a = p["attributes"]
        sets = {int(k.split("_")[1]): accessor(doc, binary, v) for k, v in a.items()
                if k.startswith("TEXCOORD_") and k != "TEXCOORD_0"}
        prims.append(ReadPrimitive(
            doc["materials"][p["material"]]["name"],
            accessor(doc, binary, a["POSITION"]),
            accessor(doc, binary, a["NORMAL"]),
            accessor(doc, binary, a["TEXCOORD_0"]),
            sets,
            accessor(doc, binary, p["indices"]).reshape(-1, 3),
            owner,
            accessor(doc, binary, a["JOINTS_0"]) if "JOINTS_0" in a else None,
            accessor(doc, binary, a["WEIGHTS_0"]) if "WEIGHTS_0" in a else None,
            embedded(material.get("baseColorTexture")), embedded(material.get("metallicRoughnessTexture")),
            accessor(doc, binary, a["COLOR_0"]) if "COLOR_0" in a else None,
            swap_slot,
            embedded(gl.get("normalTexture")), embedded(gl.get("occlusionTexture")),
            accessor(doc, binary, a["TANGENT"]) if "TANGENT" in a else None,
            accessor(doc, binary, a["_NEXT_POSITION"]) if "_NEXT_POSITION" in a else None,
            accessor(doc, binary, a["_NEXT_NORMAL"]) if "_NEXT_NORMAL" in a else None,
            accessor(doc, binary, a["_NEXT_TEXCOORD_0"]) if "_NEXT_TEXCOORD_0" in a else None,
        ))
    if skins is not None:
        skins.append(doc_skin(doc, binary))
    return doc, prims


def doc_skin(doc: dict, binary: bytes):
    """The level's skeleton as the writer made it (bundle.skin.GlbSkin): the bones in the skin's order, each
    relative to its parent bone, the inverse bind matrices and the test clip; None without a skin."""
    from greenware.bundle.glb import GlbNode
    from greenware.bundle.skin import GlbSkin

    if not doc.get("skins"):
        return None
    nodes = doc["nodes"]
    skin = doc["skins"][0]
    joints = skin["joints"]
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    bones = [GlbNode(nodes[j]["name"], None if parent.get(j, 0) == 0 else nodes[parent[j]]["name"],
                     [float(x) for x in nodes[j].get("translation", [0, 0, 0])],
                     [float(x) for x in nodes[j].get("rotation", [0, 0, 0, 1])]) for j in joints]
    ibm = accessor(doc, binary, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    clip = (doc.get("animations") or [{}])[0]
    by_node = {ch["target"]["node"]: clip["samplers"][ch["sampler"]] for ch in clip.get("channels", [])
               if ch["target"]["path"] == "rotation"}
    times = accessor(doc, binary, clip["samplers"][0]["input"]) if clip.get("samplers") else np.zeros(0, "<f4")
    rotations = np.stack([accessor(doc, binary, by_node[j]["output"]) if j in by_node
                          else np.zeros((len(times), 4), "<f4") for j in joints])
    from greenware.bundle.clips import read_clips
    return GlbSkin(bones, np.ascontiguousarray(ibm), times.reshape(-1), rotations, clip.get("name", ""),
                   read_clips(doc, binary, joints))


def _mesh_primitives(doc: dict):
    """(node, primitive, swap slot) for every mesh in node order: node 0 is the asset's root (None), then each
    moving part's node by name. A skinned mesh's node past node 0 is a swap slot's (M1-51): its vertices are in the
    asset's frame, as the root's are, so its node is None and its slot is the node's name."""
    nodes = doc.get("nodes") or []
    if not nodes:
        raise bad_bundle("a level has no nodes")
    for i, node in enumerate(nodes):
        if "mesh" in node:
            slot = node["name"] if i and "skin" in node else None
            for p in doc["meshes"][node["mesh"]]["primitives"]:
                yield (None if i == 0 or slot else node["name"]), p, slot


def _quat_matrix(q) -> np.ndarray:
    x, y, z, w = (float(c) for c in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def doc_nodes(doc: dict) -> list:
    """Every node but the root as a level stores them (glb.GlbNode): moving parts' and attachment points', for its
    identities. Empty without any."""
    from greenware.bundle.glb import GlbNode

    nodes = doc.get("nodes") or []
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    bones = {j for s in doc.get("skins") or [] for j in s.get("joints", [])}  # doc_skin's
    return [GlbNode(n["name"], None if parent.get(i, 0) == 0 else nodes[parent[i]]["name"],
                    [float(x) for x in n.get("translation", [0, 0, 0])],
                    [float(x) for x in n.get("rotation", [0, 0, 0, 1])])
            for i, n in enumerate(nodes) if i > 0 and i not in bones and "skin" not in n]  # nor a swap slot's


def node_rest(doc: dict) -> dict[str | None, np.ndarray]:
    """Each node's frame in the asset at rest, as a 4x4 in glTF's frame: the root (None) is the identity."""
    nodes = doc["nodes"]
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    # A swap slot's node (M1-51) is a root of the scene, skinned, with no transform: it stands where the root does.
    parent.update({i: 0 for i, n in enumerate(nodes) if i > 0 and i not in parent and "skin" in n})
    out: dict[int, np.ndarray] = {0: np.eye(4)}
    for i in range(1, len(nodes)):
        if parent.get(i, len(nodes)) >= i:
            raise bad_bundle("a level's nodes must each follow their parent")
        m = np.eye(4)
        m[:3, :3] = _quat_matrix(nodes[i].get("rotation", [0, 0, 0, 1]))
        m[:3, 3] = nodes[i].get("translation", [0, 0, 0])
        out[i] = out[parent[i]] @ m
    return {(None if i == 0 else nodes[i]["name"]): m for i, m in out.items()}


@dataclass
class Bundle:
    path: Path
    sidecar: dict
    levels: list[tuple[dict, list[ReadPrimitive]]]
    generation: str
    skin: object = None  # level 0's skeleton, bundle.skin.GlbSkin, with bones (M0-20)
    binary: object = None  # <asset>.parts.bin as a record.binary.BinaryReader, when the bundle has one
    history: list[dict] | None = None

    @property
    def asset(self) -> str:
        return self.sidecar["asset"]

    def at_rest(self, level: int = 0) -> list[tuple[ReadPrimitive, np.ndarray, np.ndarray]]:
        """Each primitive with its positions and normals in the asset at rest, in glTF's frame (float64)."""
        doc, prims = self.levels[level]
        rest = node_rest(doc) if any(p.node for p in prims) else {None: np.eye(4)}
        out = []
        for p in prims:
            m = rest[p.node]
            pos = np.asarray(p.positions, dtype=np.float64) @ m[:3, :3].T + m[:3, 3]
            out.append((p, pos, np.asarray(p.normals, dtype=np.float64) @ m[:3, :3].T))
        return out

    def bounds(self, level: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Bounds in the program frame (metres, Z up), at rest."""
        pos = from_gltf(np.concatenate([pos for _, pos, _ in self.at_rest(level)]))
        return pos.min(axis=0), pos.max(axis=0)


def missed_targets(side: dict) -> list[str]:
    """What a failed build's sidecar says it missed: each target's message. A marker of another shape is refused as
    a damaged bundle, so it never names a target as None."""
    rows = side.get("failed")
    if (not isinstance(rows, list) or not rows
            or not all(isinstance(r, dict) and isinstance(r.get("target"), str) and isinstance(r.get("message"), str)
                       and r["target"] and r["message"] for r in rows)):
        raise bad_bundle("the sidecar says the build failed, but does not list the targets it missed as a failed build "
                         "writes them")
    return [r["message"] for r in rows]


def look_step(where: str) -> str:
    """How to look at a failed build's folder, in Python and on the command line: an operation cannot tell which
    route called it, so both forms are given."""
    from greenware.ops.table import shell_command

    return (f"picture(bundle={where!r}) or {shell_command('picture', {'bundle': where})} to draw it, "
            f"measure(bundle={where!r}) or {shell_command('measure', {'bundle': where})} to measure it, and "
            f"greenware.read({where!r}) in Python for its arrays")


def failed_bundle(path: Path, side: dict) -> GreenwareError:
    """The refusal of a folder a build that missed its targets wrote (MS-14): it is for looking at, never a bundle."""
    from greenware.ops.paths import shown

    where = shown(path)
    return GreenwareError(
        "FAILED_BUNDLE",
        f"{where} is what a build drew when it missed its targets: {'; '.join(missed_targets(side))}",
        f"it can be looked at with {look_step(where)}. A bundle to check, place or run in an engine comes from a "
        "build that meets its targets")


def _a_scene(path: Path) -> GreenwareError:
    """A scene's folder given where one asset's bundle is needed, such as a saved scene or the review sheet.
    The step names a real asset's folder in it."""
    from greenware.ops.paths import shown

    try:
        (side,) = path.glob("*.scene.gw.json")
        first = json.loads(side.read_bytes())["assets"][0]["bundle"]
        if not isinstance(first, str) or not first.startswith("assets/"):
            raise ValueError
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        first = "assets/<asset>"
    return GreenwareError(
        "NO_BUNDLE", f"{path.name} holds a scene, and this takes one asset's bundle. For the whole scene use picture, "
        "measure, check or matrix with engines=['three', 'blender']",
        f"give the bundle of one of the scene's assets, such as {shown(path / first)}; each is under "
        f"{shown(path)}/assets/")


def expand_buffers(doc, binary, *, compressed):
    encoded = "EXT_meshopt_compression" in doc.get("extensionsRequired", [])
    if (compressed is not None and encoded != compressed) or not encoded and len(doc.get("buffers", [])) > 1:
        raise bad_bundle("the GLB compression differs from its sidecar")
    if encoded:
        from greenware.bundle.meshopt import unpack

        return unpack(doc, binary)
    return doc, binary


def uses_meshopt(side):
    if "compression" not in side:
        return False
    if side["compression"] != "meshopt" or side.get("runtime") != "runtime-1":
        raise bad_bundle("unknown compression in the game copy")
    return True


@dataclass(frozen=True)
class _Header:
    path: Path
    sidecar: dict
    generation: str
    inventory: dict | None
    side_hash: str


def header(path: Path, *, older=False, looking=False, inputs=None):
    """Read the index and sidecar under the caller's bundle lock. Never load a mesh for a source review."""
    sides = sorted(p for p in path.glob("*.gw.json") if not p.name.endswith(".scene.gw.json"))  # a scene's sidecar
    if not sides and any(path.glob("*.scene.json")):
        raise _a_scene(path)
    if len(sides) != 1:
        raise GreenwareError("NO_BUNDLE", f"no single sidecar (*.gw.json) in {path.name}",
                             "give the folder build wrote, out/<asset>")
    side_name = sides[0].name
    member = relative_file(path, side_name)
    raw = inputs.read(member) if inputs else member.read_bytes()
    side = json.loads(raw)
    asset = side["asset"]
    if (not isinstance(asset, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", asset)
            or side_name != f"{asset}.gw.json" or side.get("greenware") != "sidecar-1"):
        raise bad_bundle("the sidecar name, asset or format is invalid")
    if "failed" in side:
        missed_targets(side)  # a marker of another shape is refused, looking or not
        if not looking:
            raise failed_bundle(path, side)
    side_hash = hashlib.sha256(raw).hexdigest()
    inventory = None
    generation = side_hash
    if not older or "files" in side or "recipe" in side or (path / f"{asset}.files.json").exists():
        if "files" not in side:
            raise bad_bundle("the bundle has no file inventory, which says what each of its files must hold")
        inventory, generation = file_inventory(path, side.get("files"), asset, inputs=inputs)
        if inventory.get(side_name) != side_hash:
            raise bad_bundle("the sidecar differs from the file inventory")

    return _Header(path, side, generation, inventory, side_hash)


def _read_locked(path: Path, changed_levels: list[str] | None, older: bool, looking: bool = False,
                 runtime: bool = False, *, inputs=None) -> Bundle:
    found = header(path, older=older, looking=looking, inputs=inputs)
    side, generation, inventory, side_hash = found.sidecar, found.generation, found.inventory, found.side_hash
    asset = side["asset"]
    side_name = f"{asset}.gw.json"
    checked = {side_name}
    levels = []
    skins: list = []
    for i, lv in enumerate(side["levels"]):
        filename = f"{asset}.glb" if i == 0 else f"{asset}.{i}.glb"
        if lv["file"] != filename:
            raise bad_bundle(f"level {i} has the wrong filename")
        level_path = relative_file(path, filename)
        if not level_path.is_file():
            raise GreenwareError("MISSING_LEVEL", f"the bundle lacks {filename}", "rebuild the bundle")
        if inventory is not None and filename not in inventory:
            raise bad_bundle(f"{filename} is missing from the file inventory")
        doc, prims = read_level(level_path, inventory[filename] if inventory is not None else None,
                                changed_levels=changed_levels, skins=skins, compressed=uses_meshopt(side), inputs=inputs)
        declared = (side.get("skeleton") or {}).get("clips", [])
        actual = [clip.describe(skins[i].bones) for clip in skins[i].clips] if skins[i] else []
        if actual != declared:
            raise bad_bundle(f"{filename} does not match the authored clips in the sidecar")
        if i and (skins[0] is not None or skins[i] is not None):
            first, other = skins[0], skins[i]
            if first and other and not all(a.same(b) for a, b in zip(first.clips, other.clips, strict=True)):
                raise bad_bundle(f"{filename} must use the full-detail motion clips")
            if (first is None or other is None or first.bones != other.bones or first.clip != other.clip
                    or not all(np.array_equal(getattr(first, k), getattr(other, k))
                               for k in ("ibm", "rotations", "times"))
                    or len(doc["skins"]) != 1 or any(n.get("skin") != 0 for n in doc["nodes"] if "mesh" in n)
                    or any(p.joints is None or p.weights is None or np.any(p.joints >= len(first.bones))
                           or not np.allclose(p.weights.sum(axis=1), 1., atol=1e-6) for p in prims)):
                raise bad_bundle(f"{filename} must use the full-detail skin and test clip")
        pointer = doc.get("asset", {}).get("extras", {}).get("greenware", {})
        if pointer.get("sidecar") != side_name or pointer.get("sha256") != side_hash:
            raise bad_bundle(f"{filename} points to a different sidecar generation")
        levels.append((doc, prims))
        checked.add(filename)
    if side.get("shared_images") and len(levels) > 1:
        # Far levels omit duplicate embedded image buffers; reuse level 0's decoded images by material name.
        base_imgs = {
            p.material: (p.base_image, p.mr_image, p.normal_image, p.occlusion_image)
            for p in levels[0][1]
        }
        for _, prims in levels[1:]:
            for p in prims:
                if p.material in base_imgs and p.base_image is None and p.mr_image is None and p.normal_image is None and p.occlusion_image is None:
                    p.base_image, p.mr_image, p.normal_image, p.occlusion_image = base_imgs[p.material]
    if not levels:
        raise bad_bundle("the sidecar lists no levels")
    if "runtime" in side:
        from greenware.bundle.runtime import verified

        history = verified(side, inventory, checked, allowed=runtime)
        return Bundle(path, side, levels, generation, skins[0] if skins else None, history=history)

    rows = None
    if inventory is not None:
        from greenware.bundle.history import read as read_history

        required = {f"{asset}.gw.py", f"{asset}.parts.json"}
        if "recipe" in side:
            if side["recipe"] != f"{asset}.recipe.json":
                raise bad_bundle("the recipe has the wrong filename")
            required.add(side["recipe"])
        if not required.issubset(inventory):
            raise bad_bundle("a required bundle member is missing from the file inventory")
        rows = read_history(path, side, inventory, budget=inputs)
        for filename in inventory.keys() - checked:
            with relative_file(path, filename).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != inventory[filename]:
                    raise bad_bundle(f"{filename} differs from the file inventory")
        def read(name):
            member = relative_file(path, name)
            return inputs.read(member) if inputs else member.read_bytes()

        if "recipe" in side:
            recipe = json.loads(read(side["recipe"]))
            for filename, digest in recipe["files"].items():
                if inventory.get(filename) != digest:
                    raise bad_bundle("the recipe and file inventory disagree about an input")
        if not older:
            record = json.loads(read(f"{asset}.parts.json"))
            if record.get("greenware") != "parts-2":
                raise bad_bundle(f"the parts record is in the format {record.get('greenware')}, and this Greenware "
                                 "reads parts-2")
            if "recipe" in side:
                from greenware.run.recipe import source_of

                entry = f"{asset}.gw.py"
                held = {name: read(name) for name in recipe["files"]}
                if source_of(entry, read(entry), record["params"], held) != side.get("source"):
                    raise bad_bundle("the recorded source ID is not the one this Greenware gives the bundle's program, "
                                     "so an older Greenware wrote the bundle, or it was changed by hand")
    binary = None
    stored = f"{asset}.parts.bin"
    if inventory is not None and stored in inventory:  # its digest was checked with the other members above
        from greenware.record.binary import BinaryReader

        binary = BinaryReader(read(stored))
    return Bundle(path, side, levels, generation, skins[0] if skins else None, binary, rows)


@contextmanager
def _open_bundle(path: str | Path, changed_levels: list[str] | None, older: bool = False, looking: bool = False,
                 runtime: bool = False, *, inputs=None, recover=True):
    with bundle_session(Path(path), recover=recover and changed_levels is None) as folder:
        try:
            bundle = _read_locked(folder, changed_levels, older, looking, runtime, inputs=inputs)
        except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError, RecursionError, struct.error):
            raise _of_a_scene(folder, bad_bundle("the bundle is incomplete or malformed")) from None
        except GreenwareError as e:
            raise _of_a_scene(folder, e) from None
        yield bundle


def _of_a_scene(folder: Path, error: GreenwareError) -> GreenwareError:
    """A damaged or missing asset bundle in a scene's assets/ folder: the scene's build writes it, so building the
    scene again mends it. Building the asset's own program would write out/<asset> instead."""
    if error.code not in ("BAD_BUNDLE", "MISSING_LEVEL", "NO_BUNDLE", "BAD_GLB") or folder.parent.name != "assets":
        return error
    scenes = sorted(folder.parent.parent.glob("*.scene.json"))
    if not scenes:
        return error
    from greenware.ops.paths import shown

    program = scenes[0].name.removesuffix(".scene.json") + ".scene.gw.py"
    return GreenwareError(error.code, error.message,
                          f"it is one of the assets of the scene in {shown(folder.parent.parent)}: build the scene "
                          f"again from its program, {program}, which writes every one of its assets' folders")


def open_bundle(path: str | Path, *, older: bool = False, looking: bool = False, runtime: bool = False,
                recover: bool = True):
    """Pin a verified generation while a consumer reads paths from its folder. With `older`, a bundle in an older
    format is read too: only for the original of a copy placed in a saved scene. A folder a build that missed its
    targets wrote (its sidecar says `failed`) is refused with FAILED_BUNDLE, unless `looking`: only for what draws
    or measures it, picture and measure. Read-only inspection uses recover=False to leave a journal alone."""
    return _open_bundle(path, None, older, looking, runtime, recover=recover)


@contextmanager
def inspect_changed_geometry(path: str | Path, *, inputs=None):
    """For offline diagnostics only. Decodes data and never executes source or invokes engines.

    A changed GLB must still parse and point at this exact sidecar. All non-GLB files
    pass normal verification.
    """
    changed: list[str] = []
    with _open_bundle(path, changed, inputs=inputs) as bundle:
        yield bundle, tuple(changed)


def read_bundle(path: str | Path, *, looking: bool = False, runtime: bool = False, recover: bool = True) -> Bundle:
    """Read one coherent generation into memory. `looking` as open_bundle has it."""
    with open_bundle(path, looking=looking, runtime=runtime, recover=recover) as bundle:
        return bundle
