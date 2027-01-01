"""Build a standalone glTF document using only verified Greenware layouts."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256

import numpy as np

from greenware.bundle import meshopt
from greenware.bundle.read import parse_glb
from greenware.bundle.runtime import _only_render_extras, pack_glb
from greenware.bundle.storage import bad_bundle
from greenware.optimize.images import transcode

WEBP = "EXT_texture_webp"


def _bindings(doc):
    for m in doc.get("materials", []):
        pbr = m.get("pbrMetallicRoughness", {})
        for obj, key, role in ((pbr, "baseColorTexture", "base"),
                               (pbr, "metallicRoughnessTexture", "orm"),
                               (m, "normalTexture", "normal"),
                               (m, "occlusionTexture", "orm"),
                               (m, "emissiveTexture", "emissive")):
            if key in obj:
                yield obj[key], role


def _maps(doc, binary, profile):
    """Coalesce identical input bytes first. Protect every use of a shared map."""
    entries, ids, textures = {}, [], doc.get("textures", [])
    rows = doc.get("images", [])
    total = 0
    for image in rows:
        if image["mimeType"] != "image/png":
            raise bad_bundle("expected an embedded PNG in a web copy")
        raw = meshopt._slice(binary, doc["bufferViews"][image["bufferView"]])
        total += len(raw)
        data = entries.setdefault(raw, (image, len(entries), set(), set()))
        ids.append(data[1])
    unique = list(entries.values())
    for t in textures:
        t["source"] = ids[t["source"]]
    for binding, role in _bindings(doc):
        _, _, roles, scales = unique[textures[binding["index"]]["source"]]
        roles.add(role)
        if role == "normal":
            scales.add(float(binding.get("scale", 1.)))
    # Keep sampler, transform and material identities even when images coincide.
    coded, measures = {}, []
    for raw, (image, _, roles, scales) in entries.items():
        data, quality = transcode(raw, roles, profile, normal_scales=scales)
        if quality["codec"] != "png":
            image["mimeType"] = "image/webp"
        coded[image["bufferView"]] = data
        measures.append(quality)
    if rows:
        doc["images"] = [image for image, _, _, _ in unique]
    summary = dict(images=measures, duplicates_removed=len(rows)-len(unique), image_bytes_before=total,
                   image_bytes_after=sum(map(len, coded.values())),
                   rgba_mip_bytes=sum(m["mip_bytes"] for m in measures))
    return coded, summary


def _use_webp(doc):
    """A texture referencing WebP has no invalid PNG fallback in its source field."""
    used = False
    for t in doc.get("textures", []):
        if doc["images"][t["source"]]["mimeType"] == "image/webp":
            t.setdefault("extensions", {})[WEBP] = {"source": t.pop("source")}
            used = True
    if used:
        doc.setdefault("extensionsUsed", []).append(WEBP)
        doc.setdefault("extensionsRequired", []).append(WEBP)


def _only_this_level(doc):
    """A web copy is one level with no next one, so what each vertex becomes there is of no use."""
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            for name in [n for n in prim["attributes"] if n.startswith("_NEXT_")]:
                del prim["attributes"][name]


def _leave_out_unread_uvs(doc):
    """Drop the texture coordinate sets past the last one a primitive's own material samples a map with.

    Greenware keeps named values in the sets after the first, which no glTF material reads. Returns how many
    primitives lost each set. _compact then drops an accessor that no primitive refers to any more.
    """
    gone = {}
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            own = [doc["materials"][prim["material"]]] if "material" in prim else []
            read = [binding.get("texCoord", 0) for binding, _ in _bindings({"materials": own})]
            kept = max(read, default=-1) + 1  # glTF numbers the sets from 0 with no gap
            for name in [n for n in prim["attributes"] if n.startswith("TEXCOORD_")]:
                if int(name.removeprefix("TEXCOORD_")) >= kept:
                    del prim["attributes"][name]
                    gone[name] = gone.get(name, 0) + 1
    return dict(sorted(gone.items()))


def _references(doc):
    """All accessor references written by Greenware. Each is an editable field."""
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            yield prim, "indices"
            for row in [prim["attributes"], *prim.get("targets", [])]:
                for key in row:
                    yield row, key
    for skin in doc.get("skins", []):
        yield skin, "inverseBindMatrices"
    for clip in doc.get("animations", []):
        for track in clip["samplers"]:
            yield track, "input"
            yield track, "output"


def _compact(doc, binary, coded, omit_test):
    """Remove unreferenced views. Share only identical keyframes with identical metadata."""
    if omit_test and "animations" in doc:
        keep = [a for a in doc["animations"] if a["name"] != "test"]
        if keep:
            doc["animations"] = keep
        else:
            del doc["animations"]
    views = doc["bufferViews"]
    fields = list(_references(doc))
    used = {obj[key] for obj, key in fields}
    track_ids = {s[k] for a in doc.get("animations", []) for s in a["samplers"] for k in ("input", "output")}
    attrs, remap, tracks = [], {}, {}
    for i, a in enumerate(doc["accessors"]):
        if i not in used:
            continue
        if i in track_ids:
            fingerprint = (str({k: v for k, v in a.items() if k != "bufferView"}),
                           meshopt._slice(binary, views[a["bufferView"]]))
            if fingerprint in tracks:
                remap[i] = tracks[fingerprint]
                continue
            tracks[fingerprint] = len(attrs)
        remap[i] = len(attrs)
        attrs.append(a)
    for obj, key in fields:
        obj[key] = remap[obj[key]]
    doc["accessors"] = attrs
    members = [*attrs, *doc.get("images", [])]
    wanted = {a["bufferView"] for a in members}
    mapping, result, stream = {}, [], bytearray()
    for index, view in enumerate(views):
        if index not in wanted:
            continue
        mapping[index] = len(result)
        data = coded[index] if index in coded else meshopt._slice(binary, view)
        result.append(dict(view, byteOffset=meshopt._put(stream, data), byteLength=len(data)))
    for a in members:
        a["bufferView"] = mapping[a["bufferView"]]
    doc["bufferViews"] = result
    doc["buffers"] = [{"byteLength": len(stream)}]
    stream.extend(bytes(-len(stream) % 4))
    return bytes(stream)


def _shading(doc, binary, coded):
    """Keep positions, UVs and rig data exact. Bound changes to surface attributes.

    Power-of-two steps leave low mantissa bytes constant for meshopt, with
    ordinary float normals and tangents on the GPU. Colour UNORM16 is core
    glTF. It preserves far more precision in deep shadows than UNORM8.
    """
    angles, delta = 0., 0.
    semantics = {}
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            for name, index in prim["attributes"].items():
                semantics.setdefault(index, set()).add(name)
    for i, roles in semantics.items():
        if len(roles) != 1 or not roles <= {"NORMAL", "TANGENT", "COLOR_0"}:
            continue
        a = doc["accessors"][i]
        if a["componentType"] != 5126 or a.get("normalized") or "min" in a or "max" in a:
            continue
        key = a["bufferView"]
        width = {"VEC3": 3, "VEC4": 4}[a["type"]]
        raw = meshopt._slice(binary, doc["bufferViews"][key])
        values = np.frombuffer(raw, dtype="<f4").reshape(-1, width).astype("f8")
        if not np.isfinite(values).all():
            raise bad_bundle("nonfinite shading data")
        if "COLOR_0" in roles:
            if (width != 4 or (values < 0.).any() or (values > 1.).any() or
                    not np.isin(values[:, 3], [0., 1.]).all()):
                continue
            rounded = np.rint(values*65535.).astype("<u2")
            delta = max(delta, float(np.max(np.abs(values-rounded/65535.))))
            a.update(componentType=5123, normalized=True)
            doc["bufferViews"][key].pop("byteStride", None)
            coded[key] = rounded.tobytes()
        else:
            original = values[:, :3]
            after = np.rint(original*16384.)/16384.
            # Keep the fourth component (handedness) untouched.
            if np.max(np.abs(np.linalg.norm(after, axis=1)-1)) > .0001:
                continue
            radians = np.arctan2(np.linalg.norm(np.cross(original, after), axis=1),
                                 np.einsum("ij,ij->i", original, after))
            angle = float(np.degrees(radians.max()))
            if angle > .004:
                continue
            angles = max(angles, angle)
            values[:, :3] = after
            coded[key] = values.astype("<f4").tobytes()
    return dict(max_vector_degrees=angles, max_linear_colour_delta=delta)


def _counts(doc):
    primitives = [p for n in doc["nodes"] if "mesh" in n for p in doc["meshes"][n["mesh"]]["primitives"]]
    return dict(triangles=sum(doc["accessors"][p["indices"]]["count"]//3 for p in primitives),
                draws=len(primitives), joints=sum(len(s["joints"]) for s in doc.get("skins", [])),
                animations=[a["name"] for a in doc.get("animations", [])])


def encode(raw, *, profile, compress, omit_test, omit_unused_uvs=False):
    doc, binary = parse_glb(raw)
    if doc.get("extensionsRequired") or len(doc["buffers"]) != 1:
        raise bad_bundle("use a full, ordinary Greenware build as the web source")
    meshopt._layout(doc)
    _only_render_extras(doc)
    _only_this_level(doc)
    omitted = _leave_out_unread_uvs(doc) if omit_unused_uvs else None
    coded, summary = _maps(doc, binary, 'balanced' if profile == 'compact' else profile)
    if omitted is not None:
        summary["omitted_uvs"] = omitted
    if profile == 'compact':
        summary['shading'] = _shading(doc, binary, coded)
    data = _compact(doc, binary, coded, omit_test)
    summary.update(_counts(doc))
    if compress:
        packed, stream = meshopt.pack(deepcopy(doc), data)
        # Include the extension JSON and fallback table when comparing sizes.
        if len(pack_glb(packed, stream)) < len(pack_glb(doc, data)):
            doc, data = packed, stream
    _use_webp(doc)
    result = pack_glb(doc, data)
    summary.update(input_bytes=len(raw), output_bytes=len(result), source_sha256=sha256(raw).hexdigest(),
                   sha256=sha256(result).hexdigest(), required=doc.get("extensionsRequired", []))
    return result, summary
