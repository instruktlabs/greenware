"""The GLB writer. Self-contained files only: every buffer is embedded."""
from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass

import numpy as np

from greenware.bundle.frame import to_gltf

from greenware import __version__

GENERATOR = f"Greenware {__version__}"

# Plain PBR per material role; a project maps roles to its own materials.
ROLE_LOOK = {
    "bark": ((0.30, 0.22, 0.16, 1.0), 0.0, 0.9),
    "leaf": ((0.22, 0.40, 0.12, 1.0), 0.0, 0.7),
    "wood": ((0.45, 0.30, 0.18, 1.0), 0.0, 0.6),
    "metal": ((0.40, 0.41, 0.43, 1.0), 1.0, 0.45),
    "cloth": ((0.35, 0.37, 0.30, 1.0), 0.0, 0.9),
    "skin": ((0.70, 0.52, 0.42, 1.0), 0.0, 0.6),
    "stone": ((0.55, 0.54, 0.50, 1.0), 0.0, 0.85),
    "plaster": ((0.80, 0.78, 0.72, 1.0), 0.0, 0.9),
    "roof": ((0.45, 0.20, 0.15, 1.0), 0.0, 0.8),
}
DEFAULT_LOOK = ((0.60, 0.60, 0.60, 1.0), 0.0, 0.7)
EMISSIVE_STRENGTH = "KHR_materials_emissive_strength"


def read_glow(material: dict) -> dict:
    """Read the actual GLB settings, keeping zero strength distinct from the default."""
    if "emissiveFactor" not in material:
        return {}
    ext = material.get("extensions", {}).get(EMISSIVE_STRENGTH, {})
    return {"glow": material["emissiveFactor"], "glow_strength": ext.get("emissiveStrength", 1.)}


def _mat_attr(authored, key: str):
    if authored is None:
        return None
    return authored.get(key) if isinstance(authored, dict) else getattr(authored, key, None)


def material_definition(name: str, two_sided: bool = False, authored=None, *,
                        base_tex: int | None = None, mr_tex: int | None = None, role: str | None = None,
                        normal_tex: int | None = None, occlusion_tex: int | None = None) -> dict:
    """The complete glTF material used for both the emitted GLB and its output identity. A material that
    holds a sheet (a ribbon) or sets double_sided is two-sided, so both its faces draw."""
    colour, metal, rough = ROLE_LOOK.get(role or name, DEFAULT_LOOK)
    base_color = _mat_attr(authored, "base_color")
    metallic = _mat_attr(authored, "metallic")
    roughness = _mat_attr(authored, "roughness")
    double_sided = bool(two_sided or _mat_attr(authored, "double_sided"))
    alpha_mode = _mat_attr(authored, "alpha_mode")
    alpha_cutoff = _mat_attr(authored, "alpha_cutoff")

    has_base_map = base_tex is not None or _mat_attr(authored, "base_map") is not None
    has_mr_map = mr_tex is not None or _mat_attr(authored, "mr_map") is not None

    if base_color is not None:
        factor = [float(c) for c in base_color]
    elif has_base_map:
        factor = [1.0, 1.0, 1.0, 1.0]
    else:
        factor = list(colour)

    if metallic is not None:
        m_val = float(metallic)
    elif has_mr_map:
        m_val = 1.0
    else:
        m_val = metal

    if roughness is not None:
        r_val = float(roughness)
    elif has_mr_map:
        r_val = 1.0
    else:
        r_val = rough

    pbr: dict = {
        "baseColorFactor": factor,
        "metallicFactor": m_val,
        "roughnessFactor": r_val,
    }
    if base_tex is not None:
        pbr["baseColorTexture"] = {"index": base_tex}
    if mr_tex is not None:
        pbr["metallicRoughnessTexture"] = {"index": mr_tex}

    material: dict = {"name": name, "pbrMetallicRoughness": pbr}
    if normal_tex is not None:
        scale = _mat_attr(authored, "normal_scale")
        material["normalTexture"] = {"index": normal_tex, "scale": 1. if scale is None else float(scale)}
    if occlusion_tex is not None:
        factor = _mat_attr(authored, "occlusion_strength")
        material["occlusionTexture"] = {"index": occlusion_tex, "strength": 1. if factor is None else float(factor)}
    glow = _mat_attr(authored, "glow")
    if glow is not None:
        strength = _mat_attr(authored, "glow_strength")
        material["emissiveFactor"] = list(glow)
        material["extensions"] = {EMISSIVE_STRENGTH: {"emissiveStrength": 1. if strength is None else strength}}
    if role is not None:
        material["extras"] = {"greenware_role": role}
    if double_sided:
        material["doubleSided"] = True
    if alpha_mode is not None and alpha_mode != "OPAQUE":
        material["alphaMode"] = alpha_mode
        if alpha_mode == "MASK" and alpha_cutoff is not None:
            material["alphaCutoff"] = float(alpha_cutoff)
    return material


def level_materials(prims: list["GlbPrimitive"], two_sided=frozenset(), authored_materials=None,
                    binary=None, slot_roles=None, *, omit_images: bool = False) -> tuple[list[dict], list[bytes], list[int]]:
    """Deterministic glTF materials, deduplicated PNG images, and texture->image indices for one level."""
    materials: list[dict] = []
    images: list[bytes] = []
    textures: list[int] = []
    img_by_sha: dict[str, int] = {}
    tex_by_img: dict[int, int] = {}

    def register_tex(tex_ref) -> int | None:
        if tex_ref is None or omit_images:
            return None
        if isinstance(tex_ref, bytes):  # generated cutout, rebuilt from level 0
            sha = hashlib.sha256(tex_ref).hexdigest()
        else:
            if binary is None:
                raise ValueError("material references an embedded texture without binary parts data")
            desc = tex_ref if isinstance(tex_ref, dict) else tex_ref.model_dump()
            sha = desc["sha256"]
        if sha not in img_by_sha:
            img_by_sha[sha] = len(images)
            images.append(tex_ref if isinstance(tex_ref, bytes) else binary.read_bytes(desc))
        img_idx = img_by_sha[sha]
        if img_idx not in tex_by_img:
            tex_by_img[img_idx] = len(textures)
            textures.append(img_idx)
        return tex_by_img[img_idx]

    for name in dict.fromkeys(p.material for p in prims):
        role = slot_roles.get(name, name) if slot_roles else name
        authored = authored_materials.get(role) if authored_materials else None
        base_tex = register_tex(_mat_attr(authored, "base_map"))
        mr_tex = register_tex(_mat_attr(authored, "mr_map"))
        normal_tex = register_tex(_mat_attr(authored, "normal_map"))
        occlusion_tex = register_tex(_mat_attr(authored, "occlusion_map"))
        atlas = _mat_attr(authored, "atlas")
        if atlas is not None:
            from greenware.errors import GreenwareError

            for tex in (base_tex, mr_tex, normal_tex, occlusion_tex):
                if tex is None:
                    continue
                png = images[textures[tex]]
                if (not png.startswith(b"\x89PNG\r\n\x1a\n") or len(png) < 24 or
                        struct.unpack_from(">II", png, 16) != tuple(_mat_attr(atlas, "size"))):
                    raise GreenwareError("BAD_RECORD", f"atlas {role} and its image size differ",
                                         "pack the atlas again with the matching source images")
        materials.append(material_definition(
            name, role in two_sided, authored=authored, base_tex=base_tex, mr_tex=mr_tex,
            normal_tex=normal_tex, occlusion_tex=occlusion_tex, role=slot_roles.get(name) if slot_roles else None,
        ))
    return materials, images, textures


def _material_with_tex_digests(mat: dict, base_png: bytes | None, mr_png: bytes | None,
                               normal_png: bytes | None = None, occlusion_png: bytes | None = None) -> dict:
    """Attach embedded PNG SHA-256 digests to a material snapshot only when textures are present,
    keeping untextured material snapshots identical to raw glTF JSON."""
    if normal_png is not None:
        mat = {**mat, "normalTextureSha256": hashlib.sha256(normal_png).hexdigest()}
    if occlusion_png is not None:
        mat = {**mat, "occlusionTextureSha256": hashlib.sha256(occlusion_png).hexdigest()}
    if base_png is None and mr_png is None:
        return mat
    pbr = dict(mat.get("pbrMetallicRoughness", {}))
    if base_png is not None:
        pbr["baseColorTextureSha256"] = hashlib.sha256(base_png).hexdigest()
    if mr_png is not None:
        pbr["metallicRoughnessTextureSha256"] = hashlib.sha256(mr_png).hexdigest()
    return {**mat, "pbrMetallicRoughness": pbr}


def material_identities(materials: list[dict], images: list[bytes], tex_sources: list[int]) -> list[dict]:
    """Level material snapshots for output_id, including embedded PNG digests when textured."""
    out: list[dict] = []
    for mat in materials:
        pbr = mat.get("pbrMetallicRoughness", {})
        bt = pbr.get("baseColorTexture")
        mt = pbr.get("metallicRoughnessTexture")
        base_png = images[tex_sources[bt["index"]]] if bt is not None else None
        mr_png = images[tex_sources[mt["index"]]] if mt is not None else None
        normal_png = images[tex_sources[mat["normalTexture"]["index"]]] if "normalTexture" in mat else None
        occlusion_png = images[tex_sources[mat["occlusionTexture"]["index"]]] if "occlusionTexture" in mat else None
        out.append(_material_with_tex_digests(mat, base_png, mr_png, normal_png, occlusion_png))
    return out


def doc_material_identities(doc: dict, prims: list) -> list[dict]:
    """Read back the same material snapshots from a decoded GLB (doc, prims) for check()."""
    by_name = {}
    for p in prims:
        if p.material not in by_name:
            by_name[p.material] = tuple(getattr(p, key + "_image", None)
                                        for key in ("base", "mr", "normal", "occlusion"))
    out = []
    for mat in doc.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        base_img, mr_img, normal_img, occ_img = by_name.get(mat.get("name", ""), (None,) * 4)
        out.append(_material_with_tex_digests(
            mat,
            base_img if "baseColorTexture" in pbr else None,
            mr_img if "metallicRoughnessTexture" in pbr else None,
            normal_img if "normalTexture" in mat else None,
            occ_img if "occlusionTexture" in mat else None,
        ))
    return out


@dataclass
class GlbPrimitive:
    """One material's triangles, already float32 in glTF's frame (metres, Y up)."""

    material: str
    positions: np.ndarray
    normals: np.ndarray
    uv0: np.ndarray
    uv_sets: dict[int, np.ndarray]  # set -> (n, 2) float32
    indices: np.ndarray  # (m, 3) uint32
    node: str | None = None  # a moving part's node, its vertices in the node's frame; None for the root
    joints: np.ndarray | None = None  # (n, 4) uint8: each vertex's bones, by their place in the skin (M0-20)
    weights: np.ndarray | None = None  # (n, 4) float32: their weights, whole 255ths

    colors: np.ndarray | None = None  # linear RGBA, optional COLOR_0
    swap_slot: str | None = None  # the swap slot whose own skinned mesh and node hold it (M1-51)
    tangents: np.ndarray | None = None
    next_positions: np.ndarray | None = None  # (n, 3) float32 in node glTF frame (_NEXT_POSITION)
    next_normals: np.ndarray | None = None  # (n, 3) float32 in node glTF frame (_NEXT_NORMAL)
    next_uv0: np.ndarray | None = None  # (n, 2) float32 (_NEXT_TEXCOORD_0)


@dataclass
class GlbNode:
    """A moving part's node in glTF's frame: its place and turn relative to its parent node at rest."""

    name: str
    parent: str | None  # None: the asset's root node
    translation: list[float]
    rotation: list[float]  # a unit quaternion (x, y, z, w), w >= 0


def quaternion(r: np.ndarray) -> list[float]:
    """The unit quaternion (x, y, z, w), w >= 0, of a 3x3 rotation matrix."""
    t = float(np.trace(r))
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k])
        q = [0.0, 0.0, 0.0, (r[k, j] - r[j, k]) / s]
        q[i] = 0.25 * s
        q[j] = (r[j, i] + r[i, j]) / s
        q[k] = (r[k, i] + r[i, k]) / s
    q = np.asarray(q, dtype=np.float64)
    q /= np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    return [float(x) + 0.0 for x in q]


class _Bin:
    def __init__(self) -> None:
        self.data = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    def add(self, arr: np.ndarray, gltf_type: str, component: int, target: int | None,
            minmax: bool = False) -> int:
        """One accessor in its own view; `target` None for data that is not a vertex attribute or index (the
        inverse bind matrices and the clip's keys)."""
        while len(self.data) % 4:
            self.data.append(0)
        raw = np.ascontiguousarray(arr).tobytes()
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)}
        if target is not None:
            view["target"] = target
        self.views.append(view)
        self.data += raw
        acc = {
            "bufferView": len(self.views) - 1,
            "componentType": component,
            "count": int(arr.size) if gltf_type == "SCALAR" else int(arr.shape[0]),
            "type": gltf_type,
        }
        if minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def add_bytes(self, raw: bytes) -> int:
        """Append raw image bytes into a 4-byte-aligned bufferView without a vertex/index target."""
        while len(self.data) % 4:
            self.data.append(0)
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)}
        self.views.append(view)
        self.data += raw
        return len(self.views) - 1


def to_glb_primitive(material, positions, normals, uv0, values, value_layout, indices, node=None,
                     joints=None, weights=None, colors=None, swap_slot=None,
                     next_positions=None, next_normals=None, next_uv0=None) -> GlbPrimitive:
    n = len(positions)
    sets: dict[int, np.ndarray] = {}
    for name, where in value_layout.items():
        arr = sets.setdefault(where["set"], np.zeros((n, 2), dtype=np.float32))
        if name in values:
            arr[:, "xy".index(where["channel"])] = values[name]
    return GlbPrimitive(
        material,
        to_gltf(np.asarray(positions, dtype=np.float64)).astype(np.float32),
        to_gltf(np.asarray(normals, dtype=np.float64)).astype(np.float32),
        np.asarray(uv0, dtype=np.float32),
        sets,
        np.asarray(indices, dtype=np.uint32),
        node,
        None if joints is None else np.asarray(joints, dtype=np.uint8),
        None if weights is None else np.asarray(weights, dtype=np.float32),
        None if colors is None else np.asarray(colors, dtype=np.float32),
        swap_slot,
        None,
        None if next_positions is None else to_gltf(np.asarray(next_positions, dtype=np.float64)).astype(np.float32),
        None if next_normals is None else to_gltf(np.asarray(next_normals, dtype=np.float64)).astype(np.float32),
        None if next_uv0 is None else np.asarray(next_uv0, dtype=np.float32),
    )


def write_glb(name: str, prims: list[GlbPrimitive], extras: dict, two_sided=frozenset(),
              nodes: list[GlbNode] = (), skin=None, authored_materials=None, binary=None, slot_roles=None,
              *, omit_images: bool = False) -> bytes:
    """One level. Without moving parts or attachment points: one node and one mesh, named after the asset. With
    them, the root node holds the parts that stay, each moving part's node, a child of its parent's node, holds
    its own mesh, and each attachment point is an empty node, socket_<name>, in the node its part rides in.

    With a skeleton (`skin`, a bundle.skin.GlbSkin): the root node holds the skinned mesh and the skin, the
    bones are its children's tree, and the test clip turns them."""
    b = _Bin()
    materials, images_bytes, tex_sources = level_materials(
        prims, two_sided=two_sided, authored_materials=authored_materials, binary=binary, slot_roles=slot_roles,
        omit_images=omit_images,
    )
    mat_index = {m["name"]: i for i, m in enumerate(materials)}
    gl_prims = []
    for p in prims:
        attrs = {
            "POSITION": b.add(p.positions, "VEC3", 5126, 34962, minmax=True),
            "NORMAL": b.add(p.normals, "VEC3", 5126, 34962),
            "TEXCOORD_0": b.add(p.uv0, "VEC2", 5126, 34962),
        }
        if p.tangents is not None:
            attrs["TANGENT"] = b.add(p.tangents, "VEC4", 5126, 34962)
        if p.colors is not None:
            attrs["COLOR_0"] = b.add(p.colors, "VEC4", 5126, 34962)
        if p.next_positions is not None:
            attrs["_NEXT_POSITION"] = b.add(p.next_positions, "VEC3", 5126, 34962)
        if p.next_normals is not None:
            attrs["_NEXT_NORMAL"] = b.add(p.next_normals, "VEC3", 5126, 34962)
        if p.next_uv0 is not None:
            attrs["_NEXT_TEXCOORD_0"] = b.add(p.next_uv0, "VEC2", 5126, 34962)
        for s in sorted(p.uv_sets):
            attrs[f"TEXCOORD_{s}"] = b.add(p.uv_sets[s], "VEC2", 5126, 34962)
        if skin is not None:
            attrs["JOINTS_0"] = b.add(p.joints, "VEC4", 5121, 34962)
            attrs["WEIGHTS_0"] = b.add(p.weights, "VEC4", 5126, 34962)
        gl_prims.append({
            "attributes": attrs,
            "indices": b.add(p.indices.reshape(-1), "SCALAR", 5125, 34963),
            "material": mat_index[p.material],
            "mode": 4,
        })
    extra = {}
    if skin is not None:
        gl_nodes, meshes, extra = _skinned(name, gl_prims, skin, b, nodes, [p.swap_slot for p in prims])
    elif nodes:
        gl_nodes, meshes = _node_tree(name, prims, gl_prims, nodes)
    else:
        gl_nodes, meshes = [{"name": name, "mesh": 0}], [{"name": name, "primitives": gl_prims}]
    if images_bytes:
        gl_images = [{"bufferView": b.add_bytes(raw), "mimeType": "image/png"} for raw in images_bytes]
        gl_textures = [{"source": src, "sampler": 0} for src in tex_sources]
        extra = {
            **extra,
            "images": gl_images,
            "textures": gl_textures,
            "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        }
    while len(b.data) % 4:
        b.data.append(0)
    roots = [0] + [i for i, n in enumerate(gl_nodes) if i and "skin" in n]  # each swap slot's node is a root
    doc = {
        "asset": {"version": "2.0", "generator": GENERATOR, "extras": extras},
        "scene": 0,
        "scenes": [{"name": name, "nodes": roots}],
        "nodes": gl_nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": b.accessors,
        "bufferViews": b.views,
        "buffers": [{"byteLength": len(b.data)}],
        **extra,
    }
    if any("emissiveFactor" in m for m in materials):
        doc["extensionsUsed"] = [EMISSIVE_STRENGTH]
    js = json.dumps(doc, separators=(",", ":"), sort_keys=True).encode("utf-8")
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(b.data)
    return (
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(js), 0x4E4F534A) + js
        + struct.pack("<II", len(b.data), 0x004E4942) + bytes(b.data)
    )


def _node_tree(name: str, prims: list[GlbPrimitive], gl_prims: list[dict], nodes: list[GlbNode]):
    """Node 0 is the asset's root, holding the parts that stay; then each moving part's node, in part order (a
    parent before its children), holding its own mesh; then each attachment point's empty node. Meshes take
    their node's name."""
    gl_nodes: list[dict] = [{"name": name}]
    meshes: list[dict] = []
    index = {None: 0}
    for owner, label in [(None, name)] + [(n.name, n.name) for n in nodes]:
        own = [g for p, g in zip(prims, gl_prims) if p.node == owner]
        if owner is not None:
            n = next(n for n in nodes if n.name == owner)
            index[owner] = len(gl_nodes)
            gl_nodes.append({"name": owner, "translation": n.translation, "rotation": n.rotation})
            parent = gl_nodes[index[n.parent]]
            parent.setdefault("children", []).append(index[owner])
        if own:
            gl_nodes[index[owner]]["mesh"] = len(meshes)
            meshes.append({"name": label, "primitives": own})
    return gl_nodes, meshes


def _skinned(name: str, gl_prims: list[dict], skin, b: _Bin, sockets, swap_slots=None):
    """Node 0 is the asset's root, holding the skinned mesh and the skin; nodes 1.. are the bones in the order
    declared, the root bone node 0's child. The skin's joints are the bones in that order, so a vertex's joint
    index is its bone's place; the inverse bind matrices are column-major. The test clip has one key time
    accessor shared by every bone's rotation channel, LINEAR.

    With swap slots (M1-51): after the attachment points, each slot is a node of its own name, a root of the scene
    with no place or turn of its own (a skinned mesh's node must be, or the Khronos validator warns), holding its own
    mesh, of the same name, and the same skin. Node 0 holds the parts in no slot, and no mesh or skin if there
    are none."""
    swap_slots = swap_slots or [None] * len(gl_prims)
    own = [g for g, s in zip(gl_prims, swap_slots) if s is None]
    gl_nodes: list[dict] = [{"name": name, "mesh": 0, "skin": 0} if own else {"name": name}]
    index = {None: 0}
    for i, bone in enumerate(skin.bones, start=1):
        index[bone.name] = i
        gl_nodes.append({"name": bone.name, "translation": bone.translation, "rotation": bone.rotation})
        gl_nodes[index[bone.parent]].setdefault("children", []).append(i)
    joints = list(range(1, len(skin.bones) + 1))
    for socket in sockets:
        gl_nodes[index[socket.parent]].setdefault("children", []).append(len(gl_nodes))
        gl_nodes.append({"name": socket.name, "translation": socket.translation, "rotation": socket.rotation})
    ibm = b.add(np.ascontiguousarray(np.transpose(skin.ibm, (0, 2, 1)), dtype=np.float32), "MAT4", 5126, None)
    times = b.add(np.asarray(skin.times, dtype=np.float32).reshape(-1, 1), "SCALAR", 5126, None, minmax=True)
    samplers, channels = [], []
    for i, rotations in enumerate(skin.rotations):
        out = b.add(np.asarray(rotations, dtype=np.float32), "VEC4", 5126, None)
        samplers.append({"input": times, "interpolation": "LINEAR", "output": out})
        channels.append({"sampler": i, "target": {"node": joints[i], "path": "rotation"}})
    extra = {
        "skins": [{"name": name, "joints": joints, "skeleton": joints[0], "inverseBindMatrices": ibm}],
        "animations": [{"name": skin.clip, "samplers": samplers, "channels": channels}],
    }
    if skin.clips:
        from greenware.bundle.clips import emit
        extra["animations"].extend(emit(clip, joints, b) for clip in skin.clips)
    meshes = [{"name": name, "primitives": own}] if own else []
    for slot in dict.fromkeys(s for s in swap_slots if s is not None):
        gl_nodes.append({"name": slot, "mesh": len(meshes), "skin": 0})
        meshes.append({"name": slot, "primitives": [g for g, s in zip(gl_prims, swap_slots) if s == slot]})
    return gl_nodes, meshes, extra
