"""Bounded static GLB intake for standalone inspection and common embedded-buffer checks."""
from __future__ import annotations

from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from greenware.bundle.meshopt import EXT, _codec
from greenware.bundle.read import Bundle, ReadPrimitive, _DTYPES, _WIDTH, _quat_matrix, parse_glb


def _index(items, value, label):
    if type(value) is not int or not 0 <= value < len(items):
        raise ValueError(f"Invalid {label} index")
    return items[value]


def _positive(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid {label}")
    return value


def _span(row, length):
    offset = _positive(row.get("byteOffset", 0), "buffer offset", 0)
    end = offset + _positive(row["byteLength"], "buffer length")
    if end > length:
        raise ValueError("Buffer view extends past its source buffer")
    return offset, end


def parse_embedded(raw):
    doc, binary = parse_glb(raw)
    if doc["asset"]["version"] != "2.0":
        raise ValueError("Expected a glTF 2.0 asset")
    # Do not silently drop application-defined chunks on repack.
    offset = 12
    for kind in (b"JSON", b"BIN\0"):
        if raw[offset + 4:offset + 8] != kind:
            raise ValueError("Expected JSON and BIN chunks in that order")
        size = struct.unpack_from("<I", raw, offset)[0]
        if size % 4:
            raise ValueError("Unaligned GLB chunk")
        offset += size + 8
    if offset != len(raw):
        raise ValueError("Cannot preserve additional GLB chunks")
    buffers = doc["buffers"]
    size = _positive(buffers[0]["byteLength"], "embedded buffer length")
    if not 0 <= len(binary) - size <= 3:
        raise ValueError("Inconsistent embedded buffer length")
    if len(buffers) != 1 and not (
        len(buffers) == 2 and EXT in doc.get("extensionsRequired", [])
        and buffers[1].get("extensions", {}).get(EXT, {}).get("fallback") is True
    ):
        raise ValueError("Expected one embedded buffer and at most a meshopt fallback")
    for view in doc["bufferViews"]:
        buffer = _index(buffers, view["buffer"], "buffer")
        _span(view, _positive(buffer["byteLength"], "buffer length"))
        ext = view.get("extensions", {}).get(EXT)
        if ext is None:
            if view["buffer"] != 0:
                raise ValueError("Missing meshopt payload")
        else:
            _span(ext, size)
            n = _positive(ext["count"], "meshopt count")
            stride = _positive(ext["byteStride"], "meshopt stride")
            if ext["buffer"] != 0 or stride * n != view["byteLength"]:
                raise ValueError("Inconsistent meshopt source view")
    return doc, binary


MAX_FILE = 64 * 1024**2
MAX_VERTICES = 1_000_000
MAX_FACES = 1_000_000


def _values(raw, width, limit=1.e6):
    data = np.asarray(raw)
    if (data.shape != (width,) or data.dtype.kind not in "iuf" or not np.isfinite(data).all()
            or np.max(np.abs(data.astype(float))) > limit):
        raise ValueError(f"Expected {width} finite numbers with magnitude at most {limit:g}")
    return data.astype(float)


def _transform(node):
    if "matrix" in node:
        if any(k in node for k in ("translation", "rotation", "scale")):
            raise ValueError("Choose matrix or TRS on each node")
        matrix = _values(node["matrix"], 16).reshape(4, 4).T
        if not np.array_equal(matrix[3], [0, 0, 0, 1]):
            raise ValueError("Expected affine matrix")
        return matrix
    t = _values(node.get("translation", [0]*3), 3)
    q = _values(node.get("rotation", [0, 0, 0, 1]), 4)
    scale = _values(node.get("scale", [1]*3), 3)
    if abs(np.linalg.norm(q) - 1) > 1.e-4:
        raise ValueError("Expected unit quaternion")
    result = np.eye(4)
    result[:3, :3] = _quat_matrix(q / np.linalg.norm(q)) * scale
    result[:3, 3] = t
    return result


def _unit(v):
    sizes = np.linalg.norm(v, axis=1, keepdims=True)
    if not np.isfinite(sizes).all() or np.any(sizes < 1.e-12):
        raise ValueError("Invalid normal or tangent")
    return v / sizes


def _vector(doc, data, index, attr, width, count=None):
    acc = _index(doc["accessors"], index, "accessor")
    n = _positive(acc["count"], "accessor count")
    if count is not None and count != n:
        raise ValueError(f"Wrong vertex count for {attr}")
    indices = attr == "indices"
    if ("sparse" in acc or _WIDTH[acc["type"]] not in width
            or n > (MAX_FACES * 3 if indices else MAX_VERTICES)):
        raise ValueError(f"Unsupported {attr} width, count or sparse data")
    kind = acc["componentType"]
    dtype = np.dtype(_DTYPES[kind])
    normalized = acc.get("normalized", False)
    if indices:
        if kind not in (5121, 5123, 5125) or normalized:
            raise ValueError("Expected unsigned triangle indices")
    elif attr in ("JOINTS_0", "WEIGHTS_0") and kind in (5121, 5123):
        pass  # format and normalization checked in _check_weights
    elif kind != 5126:
        if kind == 5125 or ("KHR_mesh_quantization" not in doc.get("extensionsUsed", [])
                            and (attr not in {"TEXCOORD_0", "COLOR_0"} or kind not in (5121, 5123) or not normalized)):
            raise ValueError(f"Unsupported integer {attr}")
    elif normalized:
        raise ValueError("Cannot normalize floats")
    view = _index(doc["bufferViews"], acc["bufferView"], "accessor view")
    start, end = _span(view, len(data))
    offset = _positive(acc.get("byteOffset", 0), "accessor offset", 0)
    columns = _WIDTH[acc["type"]]
    length = dtype.itemsize * columns
    stride = _positive(view.get("byteStride", length), "accessor stride", length)
    if (view["buffer"] != 0 or (start + offset) % dtype.itemsize or stride % dtype.itemsize or stride > 252
            or start + offset + stride * (n - 1) + length > end):
        raise ValueError(f"Bad {attr} byte range")
    array = np.ndarray((n, columns), dtype, buffer=data, offset=start+offset, strides=(stride, dtype.itemsize))
    if indices:
        return array.astype(np.uint32).reshape(-1, 3)
    result = array.astype(np.float64)
    if normalized:
        result = np.maximum(result / np.iinfo(dtype).max, -1.)
    if not np.isfinite(result).all() or np.abs(result).max() > 1.e6:
        raise ValueError(f"Invalid {attr} values")
    return result


def _image_reader(doc, data):
    stored, pixels = {}, 0

    def texture(info):
        nonlocal pixels
        if info is None:
            return None
        if info.get("texCoord", 0) != 0 or info.get("extensions"):
            raise ValueError("Only untransformed texture coordinates on TEXCOORD_0 are supported")
        t = _index(doc["textures"], info["index"], "texture")
        if "sampler" in t:
            s = _index(doc["samplers"], t["sampler"], "sampler")
            if (s.get("wrapS", 10497) != 10497 or s.get("wrapT", 10497) != 10497
                    or s.get("magFilter", 9729) != 9729 or s.get("minFilter", 9987) != 9987):
                raise ValueError("Texture inspection uses linear repeat sampling with mipmaps")
        source = t["source"]
        image = _index(doc["images"], source, "image")
        if source not in stored:
            view = _index(doc["bufferViews"], image["bufferView"], "image view")
            start, end = _span(view, len(data))
            raw = data[start:end]
            with Image.open(BytesIO(raw), formats=("PNG", "JPEG")) as decoded:
                pixels += decoded.width * decoded.height
                if max(decoded.size) > 4096 or pixels > 32 * 1024**2:
                    raise ValueError("Expected images up to 4096 per side and 32 megapixels total")
                decoded.load()
            stored[source] = raw
        return stored[source]

    return texture


def _material(doc, primitive, texture):
    m = dict(_index(doc["materials"], primitive["material"], "material")) if "material" in primitive else {}
    if m.get("alphaMode", "OPAQUE") != "OPAQUE" or "emissiveTexture" in m:
        raise ValueError("Use opaque materials without emission maps for the studio")
    pbr = m.get("pbrMetallicRoughness", {})
    for item, key, width, default in ((m, "emissiveFactor", 3, 0), (pbr, "baseColorFactor", 4, 1)):
        if np.any(_values(item.get(key, [default]*width), width, 1) < 0):
            raise ValueError("Negative colour")
    for value in (pbr.get("roughnessFactor", 1), pbr.get("metallicFactor", 1),
                  m.get("occlusionTexture", {}).get("strength", 1)):
        if _values([value], 1, 1)[0] < 0:
            raise ValueError("Negative PBR factor")
    _values([m.get("normalTexture", {}).get("scale", 1)], 1, 100.)
    _values([m.get("extensions", {}).get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1)], 1)
    images = [texture(t) for t in (pbr.get("baseColorTexture"), pbr.get("metallicRoughnessTexture"),
                                   m.get("normalTexture"), m.get("occlusionTexture"))]
    if any(images) and "TEXCOORD_0" not in primitive["attributes"]:
        raise ValueError("Textured primitives need UVs")
    return m, images


def _unpack(doc, data):
    """Decode bounded interleaved studio inputs with the verified glTF decoder."""
    if EXT not in doc.get("extensionsUsed", ()):
        if len(doc["buffers"]) != 1:
            raise ValueError("Missing compression declaration")
        return data
    views = doc["bufferViews"]
    if len(views) > 8192 or sum(v["byteLength"] + 3 for v in views) > MAX_FILE:
        raise ValueError("Expanded studio buffers exceed 64 MiB or 8192 views")
    jobs, compressed = {}, 0
    for i, v in enumerate(views):
        ext = v.get("extensions", {}).get(EXT)
        if not ext:
            continue
        start, end = _span(ext, len(data))
        compressed += end - start
        mode, stride, n = ext["mode"], ext["byteStride"], ext["count"]
        method = ext.get("filter", "NONE")
        if (compressed > MAX_FILE or v.get("byteStride", stride) != stride
                or mode not in ("ATTRIBUTES", "TRIANGLES", "INDICES")
                or (mode == "ATTRIBUTES" and (stride % 4 or stride > 256))
                or (mode != "ATTRIBUTES" and (stride not in (2, 4) or method != "NONE"))
                or (mode == "TRIANGLES" and n % 3)
                or (method == "OCTAHEDRAL" and stride not in (4, 8))
                or method not in ("NONE", "OCTAHEDRAL")):
            raise ValueError("Unsupported compressed studio layout")
        job = dict(mode=mode, count=n, stride=stride, bytes=b64encode(data[start:end]).decode("ascii"))
        if method != "NONE":
            job["filter"] = method
        jobs[i] = job
    if not jobs:
        return data
    decoded = dict(zip(jobs, _codec(list(jobs.values()), False), strict=True))
    output = bytearray()
    for i, view in enumerate(views):
        if i in decoded:
            block = decoded[i][1]
        else:
            start, end = _span(view, len(data))
            block = data[start:end]
        if len(block) != view["byteLength"]:
            raise ValueError("Unexpected decoded buffer length")
        output.extend(bytes(-len(output) % 4))
        view.update(byteOffset=len(output), buffer=0)
        output.extend(block)
    return output


def _frames(doc, bind):
    selected = _index(doc["scenes"], doc.get("scene", 0), "scene")
    stack = [(i, np.eye(4), 0) for i in reversed(selected["nodes"])]
    result = {}
    while stack:
        i, parent, depth = stack.pop()
        node = _index(doc["nodes"], i, "node")
        if depth >= 64 or i in result or len(result) >= 4096:
            raise ValueError("Expected a tree of up to 4096 nodes and 64 levels")
        if (("skin" in node and not bind) or "weights" in node
                or "EXT_mesh_gpu_instancing" in node.get("extensions", {})):
            raise ValueError("Use engine captures for dynamic surfaces or portrait for a neutral skin")
        world = parent @ _transform(node)
        if not np.isfinite(world).all() or np.abs(world).max() > 1.e6:
            raise ValueError("Transform outside studio range")
        stack.extend((j, world, depth+1) for j in reversed(node.get("children", [])))
        result[i] = world
    return result


def _bind(doc, data, frames, index):
    """Only a common bind transform is allowed. Never guess a sampled or authored pose."""
    skin = _index(doc["skins"], index, "skin")
    joints = skin["joints"]
    if (not 1 <= len(joints) <= 1024 or any(type(i) is not int or i not in frames for i in joints)
            or len(set(joints)) != len(joints)):
        raise ValueError("Skin needs unique joints within the active scene")
    if "skeleton" in skin:
        roots = [skin["skeleton"]]
        descendants = set()
        while roots:
            j = roots.pop()
            if type(j) is not int or j not in frames or j in descendants:
                raise ValueError("Invalid skeleton root")
            descendants.add(j)
            roots += doc["nodes"][j].get("children", [])
        if not descendants.issuperset(joints):
            raise ValueError("Joints outside the declared skeleton")
    inverse = np.repeat(np.eye(4)[None], len(joints), axis=0)
    if "inverseBindMatrices" in skin:
        index = skin["inverseBindMatrices"]
        if _index(doc["accessors"], index, "inverse bind")["componentType"] != 5126:
            raise ValueError("Expected float32 inverse bind matrices")
        inverse = _vector(doc, data, index, "inverse bind", (16,), len(joints)).reshape(-1, 4, 4).transpose(0, 2, 1)
    combined = np.asarray([frames[j] for j in joints]) @ inverse
    if (not np.allclose(combined[:, 3], [0, 0, 0, 1], atol=1.e-6, rtol=0)
            or not np.isfinite(combined).all() or np.linalg.cond(combined[:, :3, :3]).max() > 1.e8):
        raise ValueError("Expected finite nonsingular affine joint transforms")
    delta = float(np.max(np.abs(combined - combined[0])))
    if delta > 1.e-5:
        raise ValueError("Default rig is outside bind pose. Supply rendered animation captures")
    # glTF applies skinning in world space. Applying the mesh node transform
    # again would double its effect. The common transform may include dequantization.
    return combined[0], dict(joints=len(joints), bind_matrix=combined[0].tolist(), max_matrix_delta=delta,
                             max_weight_sum_error=0.)


def _check_weights(doc, data, attrs, n, rig):
    if "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs or any(
            k.startswith(("JOINTS_", "WEIGHTS_")) and k not in ("JOINTS_0", "WEIGHTS_0") for k in attrs):
        raise ValueError("Expected exactly four joint indices and weights per vertex")
    j = _index(doc["accessors"], attrs["JOINTS_0"], "joint")
    w = _index(doc["accessors"], attrs["WEIGHTS_0"], "weight")
    if j["componentType"] not in (5121, 5123) or j.get("normalized"):
        raise ValueError("Expected unsigned joint indices")
    if w["componentType"] != 5126 and (w["componentType"] not in (5121, 5123) or not w.get("normalized")):
        raise ValueError("Expected float or normalized unsigned weights")
    ids = _vector(doc, data, attrs["JOINTS_0"], "JOINTS_0", (4,), n)
    weights = _vector(doc, data, attrs["WEIGHTS_0"], "WEIGHTS_0", (4,), n)
    error = float(np.abs(weights.sum(axis=1)-1).max())
    if ids.max() >= rig["joints"] or weights.min() < 0 or weights.max() > 1 or error > 1.e-4:
        raise ValueError("Invalid joint index or skin weight sum")
    rig["max_weight_sum_error"] = max(error, rig["max_weight_sum_error"])


def _build(doc, data, digest, bind, omit, focus):
    supported = {EXT, "KHR_mesh_quantization", "KHR_materials_emissive_strength"}
    if set(doc.get("extensionsUsed", ())).union(doc.get("extensionsRequired", ())) - supported:
        raise ValueError("Unsupported glTF extension. Export a plain static GLB first")
    if (doc.get("skins") or doc.get("animations")) and not bind:
        raise ValueError("Use portrait for a neutral rig, or a manifest for animated surfaces")
    data = _unpack(doc, data)
    texture = _image_reader(doc, data)
    frames = _frames(doc, bind)
    target = None
    if focus:
        matches = [world[:3, 3] for i, world in frames.items() if doc["nodes"][i].get("name") == focus]
        if len(matches) != 1:
            raise ValueError("Focus must be a unique node in the active scene")
        target = matches[0][[0, 2, 1]] * [1, -1, 1]
    prims, materials, labels, skins, omitted = [], [], {}, {}, []
    owners = {}
    vertices = triangles = 0
    for i, world in frames.items():
        node = doc["nodes"][i]
        if "mesh" not in node:
            continue
        rig = None
        if "skin" in node:
            idx = node["skin"]
            _index(doc["skins"], idx, "skin")
            if idx not in skins:
                skins[idx] = _bind(doc, data, frames, idx)
            world, rig = skins[idx]
        basis = world[:3, :3]
        det = np.linalg.det(basis)
        if not np.isfinite(det) or np.linalg.cond(basis) > 1.e8:
            raise ValueError("Singular node transform")
        mesh = _index(doc["meshes"], node["mesh"], "mesh")
        for j, p in enumerate(mesh["primitives"]):
            if len(prims) >= 256 or p.get("mode", 4) != 4 or "targets" in p or p.get("extensions"):
                raise ValueError("Expected up to 256 static triangle primitives")
            if "material" in p:
                label = _index(doc["materials"], p["material"], "material").get("name")
                if label in omit:
                    omitted.append(label)
                    continue
            attrs = p["attributes"]
            xyz = _vector(doc, data, attrs["POSITION"], "POSITION", (3,)) @ basis.T + world[:3, 3]
            n = len(xyz)
            if rig is not None:
                _check_weights(doc, data, attrs, n, rig)
            elif any(k.startswith(("JOINTS_", "WEIGHTS_")) for k in attrs):
                raise ValueError("Skin attributes without a skin")
            faces = (_vector(doc, data, p["indices"], "indices", (1,)) if "indices" in p else
                     np.arange(n, dtype=np.uint32).reshape(-1, 3))
            triangles += len(faces)
            vertices += n
            if (vertices > MAX_VERTICES or triangles > MAX_FACES or faces.max() >= n
                    or np.abs(xyz).max() > 1.e6):
                raise ValueError("Invalid indices, vertex count, triangle count or scene scale")
            if det < 0:
                faces = faces[:, ::-1].copy()
            def attr(name, widths):
                return _vector(doc, data, attrs[name], name, widths, n) if name in attrs else None

            normals, tangent = attr("NORMAL", (3,)), attr("TANGENT", (4,))
            uv, colors = attr("TEXCOORD_0", (2,)), attr("COLOR_0", (3, 4))
            if colors is not None and (colors.min() < 0 or colors.max() > 1):
                raise ValueError("Expected vertex colours in [0,1]")
            mat, (base, mr, normal, ao) = _material(doc, p, texture)
            # Missing normals imply flat shading in glTF. Preserve each corner's attributes.
            if normals is None:
                if tangent is not None or normal is not None:
                    raise ValueError("Supply base normals with tangent shading")
                vertices += faces.size - n
                if vertices > MAX_VERTICES:
                    raise ValueError("Expanded flat shading exceeds vertex budget")
                xyz = xyz[faces.ravel()]
                if uv is not None:
                    uv = uv[faces.ravel()]
                if colors is not None:
                    colors = colors[faces.ravel()]
                a, b, c = xyz.reshape(-1, 3, 3).transpose(1, 0, 2)
                normals = np.repeat(_unit(np.cross(b - a, c - a)), 3, axis=0)
                faces = np.arange(len(xyz), dtype=np.uint32).reshape(-1, 3)
            else:
                normals = _unit(normals @ np.linalg.inv(basis))
            if tangent is not None:
                tangent[:, :3] = _unit(tangent[:, :3] @ basis.T)
                tangent[:, 3] *= np.sign(det)
            name = f"node-{i}-primitive-{j}"
            material_name = ""
            if "material" in p:
                material_name = " ".join(str(doc["materials"][p["material"]].get("name") or "").split())[:120]
            owners[str(len(prims)+1)] = dict(node=i, mesh=node["mesh"], primitive=j,
                                             material=p.get("material"), reversed_winding=bool(det < 0),
                                             material_name=material_name, uv0="TEXCOORD_0" in attrs)
            label = " ".join(str(node.get("name") or mesh.get("name") or "").split())
            labels[str(len(prims)+1)] = (name + " " + label).strip()[:120]
            mat["name"] = name
            materials.append(mat)
            prims.append(ReadPrimitive(name, xyz, normals, uv if uv is not None else np.zeros((len(xyz), 2)),
                                       {}, faces, colors=colors, tangents=tangent, base_image=base,
                                       mr_image=mr, normal_image=normal, occlusion_image=ao))
    if set(omitted) != set(omit):
        raise ValueError("One or more omitted materials were not found")
    if not prims:
        raise ValueError("No visible static triangle geometry")
    # Render data only. No recipe, trust grant, executable source or bundle generation on disk.
    bundle = Bundle(Path("."), {"parts": [], "values": {}, "asset": "studio"},
                    [({"materials": materials}, prims)], digest)
    return bundle, dict(sha256=digest, labels=labels, owners=owners, vertices=vertices, triangles=triangles,
                        bounds=[p.tolist() for p in bundle.bounds()], omitted_materials=omitted,
                        target=None if target is None else target.tolist(), animations_ignored=len(doc.get("animations", [])),
                        skins={str(k): v[1] for k, v in skins.items()})


def read_static(path: Path, *, bind=False, omit=(), focus=None):
    """Flatten a static GLB's default scene to an in-memory look-1 input."""
    if path.suffix.lower() != ".glb" or not path.is_file() or path.stat().st_size > MAX_FILE:
        raise ValueError("Expected a local static .glb up to 64 MiB")
    with path.open("rb") as stream:
        raw = stream.read(MAX_FILE+1)
    if len(raw) > MAX_FILE:
        raise ValueError("GLB exceeds 64 MiB")
    try:
        doc, data = parse_embedded(raw)
        return _build(doc, data, sha256(raw).hexdigest(), bind, omit, focus)
    except (KeyError, TypeError, AttributeError, IndexError, np.linalg.LinAlgError, struct.error) as exc:
        raise ValueError("Invalid standalone GLB structure") from exc
