"""Read any GLB as one still thing to draw, whoever made it. A rig stands as the file leaves it, before any clip."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from greenware.bundle.meshopt import EXT
from greenware.bundle.read import Bundle, ReadPrimitive, _quat_matrix, accessor, expand_buffers, parse_glb
from greenware.errors import Fault, GreenwareError

__all__ = ["Placed", "read_still"]

_READ = {EXT, "KHR_mesh_quantization", "KHR_materials_emissive_strength"}
_PLAIN = "Export the GLB again with plain triangles and without mesh compression."
_MAPS = {"baseColorTexture": "color", "metallicRoughnessTexture": "metal and roughness", "normalTexture": "normal",
         "occlusionTexture": "occlusion"}


@dataclass(frozen=True)
class Placed:
    """Where one drawn primitive comes from, in the file's own numbers."""

    name: str  # its node's name, else its mesh's
    node: int
    mesh: int
    primitive: int
    material: int | None
    material_name: str
    mirrored: bool  # its triangles were turned over, so that their fronts stay out
    has_uv0: bool


def read_still(raw: bytes, *, hide=()) -> tuple[Bundle, list[Placed], list[str]]:
    """What the file's default scene shows, ready for the renderer: a bundle with one level, one `Placed` for each of
    its primitives, and notes on what the picture leaves out.

    Transforms, mirrored parts and quantized numbers are resolved. A skinned mesh takes the joints' transforms in the
    file. Clips and shape keys are not played. `hide` names materials to leave out, such as a shadow proxy.
    """
    try:
        doc, binary = parse_glb(raw)
        if unknown := sorted(set(doc.get("extensionsRequired", [])) - _READ):
            raise Fault(f"the GLB needs {', '.join(unknown)} to be read", _PLAIN)
        # Greenware's own game copies unpack. Other tools add filters that its decoder does not know.
        if EXT in doc.get("extensionsUsed", []):
            try:
                doc, binary = expand_buffers(doc, binary, compressed=None)
            except GreenwareError as exc:
                if exc.code != "BAD_BUNDLE":
                    raise
                raise Fault("the GLB's mesh compression is not as Greenware writes it", _PLAIN) from None
        return _still(doc, binary, sha256(raw).hexdigest(), tuple(hide))
    except (Fault, GreenwareError):
        raise
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        raise Fault(f"the GLB is not valid glTF ({type(exc).__name__}: {exc})",
                    "Run the Khronos glTF validator on it and mend what that lists.") from None


def _still(doc, binary, digest, hide):
    names = [material.get("name", "") for material in doc.get("materials", [])]
    if missing := [name for name in hide if name not in names]:
        raise Fault(f"no material is named {missing[0]!r}",
                    f"The GLB has: {', '.join(repr(n) for n in names if n) or 'no named materials'}.")
    worlds, notes = _worlds(doc), _notes(doc)
    prims, materials, placed = [], [], []
    for index, world in worlds.items():
        node = doc["nodes"][index]
        if "mesh" not in node:
            continue
        mesh = doc["meshes"][node["mesh"]]
        name = str(node.get("name") or mesh.get("name") or f"node {index}")
        if any(node.get("weights", mesh.get("weights", []))):
            raise Fault(f"{name!r} opens with a shape key at work", "Set its weights to 0, then export it again.")
        for number, primitive in enumerate(mesh["primitives"]):
            material = primitive.get("material")
            called = "" if material is None else names[material]
            if called and called in hide:
                continue
            if primitive.get("mode", 4) in (0, 1, 2, 3):
                notes.append(f"{name}: points and lines are not drawn")
                continue
            if primitive.get("mode", 4) != 4:
                raise Fault(f"{name!r} holds triangle strips or fans", _PLAIN)
            drawn, mirrored = _primitive(doc, binary, primitive, world, _joints(doc, binary, node, worlds), name)
            settings = dict(doc["materials"][material]) if material is not None else {}
            settings["name"] = drawn.material = str(len(materials))  # the renderer finds a material by its name
            _paint(doc, binary, settings, drawn)
            materials.append(settings)
            prims.append(drawn)
            placed.append(Placed(name, index, node["mesh"], number, material, called, mirrored,
                                 "TEXCOORD_0" in primitive["attributes"]))
    if not prims:
        raise Fault("the GLB's default scene shows no triangles", "Export the scene that holds the mesh.")
    bundle = Bundle(Path("."), {"asset": "still", "parts": [], "values": {}}, [({"materials": materials}, prims)], digest)
    return bundle, placed, list(dict.fromkeys(notes))


def _worlds(doc) -> dict[int, np.ndarray]:
    """Every node of the default scene, parents first, with its transform in the scene."""
    nodes, worlds = doc["nodes"], {}
    todo = [(i, np.eye(4)) for i in reversed(doc["scenes"][doc.get("scene", 0)]["nodes"])]
    while todo:
        i, above = todo.pop()
        if i in worlds:
            raise ValueError(f"node {i} has two parents")
        node, local = nodes[i], np.eye(4)
        if "EXT_mesh_gpu_instancing" in node.get("extensions", {}):
            raise Fault(f"node {i} draws many copies with EXT_mesh_gpu_instancing", "Export one copy, or real ones.")
        if "matrix" in node:
            local = np.reshape(node["matrix"], (4, 4)).T.astype(float)
        else:
            local[:3, :3] = _quat_matrix(node.get("rotation", (0, 0, 0, 1))) * node.get("scale", (1, 1, 1))
            local[:3, 3] = node.get("translation", (0, 0, 0))
        worlds[i] = above @ local
        todo += [(child, worlds[i]) for child in reversed(node.get("children", []))]
    return worlds


def _joints(doc, binary, node, worlds) -> np.ndarray | None:
    """What each joint of the node's skin does to a vertex, as (joints, 4, 4). glTF ignores the node's own place."""
    if "skin" not in node:
        return None
    skin = doc["skins"][node["skin"]]
    joints = np.array([worlds[j] for j in skin["joints"]])
    if "inverseBindMatrices" not in skin:
        return joints
    inverse = accessor(doc, binary, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    if len(inverse) < len(joints):
        raise ValueError(f"a skin has {len(joints)} joints and {len(inverse)} inverse bind matrices")
    return joints @ inverse[:len(joints)]


def _numbers(doc, binary, index) -> np.ndarray:
    row = doc["accessors"][index]
    if "sparse" in row or "bufferView" not in row:
        raise Fault("the GLB stores a mesh as sparse data", _PLAIN)
    raw = accessor(doc, binary, index)
    out = raw.astype(float)
    if row.get("normalized"):
        out = np.maximum(out / np.iinfo(raw.dtype).max, -1.)
    if not np.isfinite(out).all():
        raise ValueError(f"accessor {index} holds a number that is not finite")
    return out


def _unit(vectors, otherwise) -> np.ndarray:
    size = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, size, out=np.array(otherwise, dtype=float), where=size > 1e-20)


def _primitive(doc, binary, primitive, world, joints, name) -> tuple[ReadPrimitive, bool]:
    at = primitive["attributes"]

    def read(key):
        return _numbers(doc, binary, at[key]) if key in at else None

    points, normals, tangents = read("POSITION"), read("NORMAL"), read("TANGENT")
    uv, colors = read("TEXCOORD_0"), read("COLOR_0")
    faces = np.arange(len(points)) if "indices" not in primitive else accessor(doc, binary, primitive["indices"])
    faces = faces.reshape(-1, 3).astype(np.uint32)
    if len(faces) and faces.max() >= len(points):
        raise ValueError(f"a triangle of {name!r} names vertex {faces.max()} of {len(points)}")
    if joints is None:
        turn, shift = world[:3, :3], world[:3, 3]
        sides = turn.T
        # The cofactors turn a normal as the inverse transpose does, and also when a part is scaled flat.
        across = np.cross(sides[[1, 2, 0]], sides[[2, 0, 1]])
    else:
        if "JOINTS_1" in at:
            raise Fault(f"{name!r} has more than four joints to a vertex", "Limit it to four, then export it again.")
        ids, share = accessor(doc, binary, at["JOINTS_0"]), read("WEIGHTS_0")
        blend = np.einsum("vj,vjab->vab", share, joints[ids])
        turn, shift, sides = blend[:, :3, :3], blend[:, :3, 3], blend[:, :3, :3].transpose(0, 2, 1)
        across = sides
    mirrored = bool(np.linalg.det(turn if joints is None else turn[0]) < 0)
    points = (points[:, None] @ sides)[:, 0] + shift
    if mirrored:
        faces = faces[:, ::-1]
    if normals is None:  # glTF asks for flat shading, so each triangle needs its own corners
        corners = faces.ravel()
        points = points[corners]
        uv, colors = (None if v is None else v[corners] for v in (uv, colors))
        a, b, c = points.reshape(-1, 3, 3).transpose(1, 0, 2)
        normals = np.repeat(np.cross(b - a, c - a), 3, axis=0)
        normals, tangents = _unit(normals, np.broadcast_to([0., 1., 0.], normals.shape)), None
        faces = np.arange(len(points), dtype=np.uint32).reshape(-1, 3)
    else:
        flip = -1. if mirrored and joints is None else 1.  # cofactors carry the mirror's sign
        normals = _unit(flip * (normals[:, None] @ across)[:, 0], normals)
        if tangents is not None:
            tangents[:, :3] = _unit((tangents[:, None, :3] @ sides)[:, 0], tangents[:, :3])
            tangents[:, 3] *= -1. if mirrored else 1.
    return ReadPrimitive("", points, normals, np.zeros((len(points), 2)) if uv is None else uv, {}, faces,
                         colors=colors, tangents=tangents), mirrored


def _paint(doc, binary, material, primitive) -> None:
    """Give the primitive the pictures of its material."""
    def picture(info):
        if info is None or "source" not in doc["textures"][info["index"]]:
            return None
        view = doc["bufferViews"][doc["images"][doc["textures"][info["index"]]["source"]]["bufferView"]]
        start = view.get("byteOffset", 0)
        return bytes(binary[start:start + view["byteLength"]])

    pbr = material.get("pbrMetallicRoughness", {})
    primitive.base_image = picture(pbr.get("baseColorTexture"))
    primitive.mr_image = picture(pbr.get("metallicRoughnessTexture"))
    primitive.normal_image = picture(material.get("normalTexture"))
    primitive.occlusion_image = picture(material.get("occlusionTexture"))


def _notes(doc) -> list[str]:
    """What the look of this file has that the picture does not."""
    out: list[str] = []
    for i, material in enumerate(doc.get("materials", [])):
        name = material.get("name") or f"material {i}"
        maps: dict[str, Any] = {**material.get("pbrMetallicRoughness", {}), **material}
        if "emissiveTexture" in material:
            out.append(f"{name}: the glow map is not drawn")
        out += [f"{name}: {extension} is not drawn" for extension in sorted(material.get("extensions", {}))
                if extension not in _READ]
        for key, label in _MAPS.items():
            info = maps.get(key)
            if info is None:
                continue
            texture = doc["textures"][info["index"]]
            sampler = doc["samplers"][texture["sampler"]] if "sampler" in texture else {}
            if info.get("texCoord", 0) or info.get("extensions"):
                out.append(f"{name}: the {label} map is drawn on the first UV set, without its offset or scale")
            if "source" not in texture:
                out.append(f"{name}: the {label} map is not a PNG or JPEG, so it is not drawn")
            if any(sampler.get(k, 10497) != 10497 for k in ("wrapS", "wrapT")) or sampler.get("magFilter", 9729) != 9729:
                out.append(f"{name}: the {label} map is drawn repeating and smoothed, which the file does not ask for")
    return out
