"""Pack a built crowd into one small GLB: one mesh for each person and level, 20 bytes a vertex.

    python pack.py OUT/people people.glb

Any glTF viewer shows the near level in a row. A game reads two more things: `_LABEL` on every vertex and the joints
in the file's `extras.crowd`. The README says what each number means.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

import greenware

GROUPS = "near", "middle", "far"
JOINTS = "neck", "shoulder", "elbow", "wrist"
REACH = 2.0  # metres that a whole number of 32767 stands for


def upright(v):
    """From the program's metres (+Z up, front -Y) to glTF's (+Y up, front +Z)."""
    v = np.asarray(v, float)
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], -1)


def whole(values, most, kind):
    return np.clip(np.rint(np.asarray(values, float) * most), -most if np.iinfo(kind).min < 0 else 0, most).astype(kind)


def person(parts, foot):
    """One person at one level: its vertices as eight bytes of place and twelve of paint, and its triangles."""
    shape, paint, faces, count = [], [], [], 0
    for p in parts:
        n = len(p.positions)
        label = {name: np.asarray(p.values[name], float).reshape(n) for name in ("matter", "limb", "follow", "front", "shade")}
        place = np.zeros((n, 4), np.int16)
        place[:, :3] = whole(upright(p.positions - foot) / REACH, 32767, np.int16)
        look = np.zeros((n, 12), np.uint8)
        look[:, :3] = whole(upright(p.normals), 127, np.int8).view(np.uint8)
        look[:, 4:7], look[:, 7] = whole(p.colors[:, :3], 255, np.uint8), 255
        look[:, 8] = np.rint(label["matter"]) + 16 * np.rint(label["limb"])
        look[:, 9], look[:, 10] = whole(label["follow"] / 2, 254, np.uint8), whole(label["front"], 255, np.uint8)
        look[:, 11] = whole(label["shade"], 255, np.uint8)
        shape.append(place)
        paint.append(look)
        faces.append(np.asarray(p.indices).reshape(-1, 3) + count)
        count += n
    shape, paint, faces = np.vstack(shape), np.vstack(paint), np.vstack(faces)
    # Vertices that became the same are one, numbered in the order the triangles use them.
    both = np.hstack([shape.view(np.uint8).reshape(count, -1), paint])
    _, first, same = np.unique(both, axis=0, return_index=True, return_inverse=True)
    faces = first[same.reshape(-1)][faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    used, at = np.unique(faces, return_index=True)
    order = used[np.argsort(at)]
    number = np.zeros(count, int)
    number[order] = np.arange(len(order))
    return shape[order], paint[order], number[faces].astype(np.uint16)


def pack(bundle):
    levels = [greenware.read(bundle, level=n) for n in range(len(GROUPS))]
    sockets = {s.name: s for s in levels[0].attachments}
    names = list(dict.fromkeys(p.material for p in levels[0].parts))
    doc = {"asset": {"version": "2.0", "generator": "greenware bystanders"}, "scene": 0, "scenes": [{"nodes": []}],
           "extensionsUsed": ["KHR_mesh_quantization"], "extensionsRequired": ["KHR_mesh_quantization"],
           "materials": [{"name": "crowd", "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": .86}}],
           "nodes": [], "meshes": [], "accessors": [], "bufferViews": [], "buffers": []}
    blob = bytearray()

    def view(data, **more):
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": data.nbytes, **more})
        blob.extend(data.tobytes())
        blob.extend(bytes(-len(blob) % 4))
        return len(doc["bufferViews"]) - 1

    def accessor(at, kind, count, shape, offset=0, **more):
        doc["accessors"].append({"bufferView": at, "byteOffset": offset, "componentType": kind, "count": count,
                                 "type": shape, **more})
        return len(doc["accessors"]) - 1

    people = []
    for name in names:
        foot = np.asarray(sockets[name].position, float)
        joints = {j: upright(np.asarray(sockets[f"{name}_{j}"].position, float) - foot).round(4).tolist() for j in JOINTS}
        meshes = []
        for n, (level, group) in enumerate(zip(levels, GROUPS)):
            parts = [p for p in level.parts if p.material == name and p.group == group]
            if not parts:
                raise SystemExit(f"{name} has no parts in the group {group!r}: build people.gw.py with its three levels")
            shape, paint, faces = person(parts, foot)
            a = view(shape, byteStride=8, target=34962)
            b = view(paint, byteStride=12, target=34962)
            many = len(shape)
            low, high = shape[:, :3].min(0).tolist(), shape[:, :3].max(0).tolist()
            attributes = {
                "POSITION": accessor(a, 5122, many, "VEC3", normalized=True, min=low, max=high),
                "NORMAL": accessor(b, 5120, many, "VEC3", normalized=True),
                "COLOR_0": accessor(b, 5121, many, "VEC4", 4, normalized=True),
                "_LABEL": accessor(b, 5121, many, "VEC4", 8),
            }
            index = accessor(view(faces, target=34963), 5123, faces.size, "SCALAR")
            meshes.append(len(doc["meshes"]))
            doc["meshes"].append({"name": f"{name}.{n}", "primitives": [
                {"attributes": attributes, "indices": index, "material": 0}]})
        top = max(p.positions[:, 2].max() for p in levels[0].parts if p.material == name) - foot[2]
        people.append({"name": name, "meshes": meshes, "joints": joints, "height": round(float(top), 3),
                       "seated": joints["neck"][1] < 1.3})
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
        doc["nodes"].append({"name": name, "mesh": meshes[0], "scale": [REACH] * 3,
                             "translation": [(len(people) - 1) * .9, 0, 0]})
    doc["extras"] = {"crowd": {"reach": REACH, "people": people}}
    doc["buffers"].append({"byteLength": len(blob)})
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    size = 12 + 8 + len(text) + 8 + len(blob)
    return b"".join([struct.pack("<4sII", b"glTF", 2, size), struct.pack("<I4s", len(text), b"JSON"), text,
                     struct.pack("<I4s", len(blob), b"BIN\0"), bytes(blob)]), doc


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    data, made = pack(sys.argv[1])
    Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[2]).write_bytes(data)
    count = [sum(made["accessors"][made["meshes"][p["meshes"][n]]["primitives"][0]["indices"]]["count"] // 3
                 for p in made["extras"]["crowd"]["people"]) for n in range(3)]
    print(f"{sys.argv[2]}: {len(data):,} bytes, {len(made['extras']['crowd']['people'])} people, "
          f"{' / '.join(f'{c:,}' for c in count)} triangles near / middle / far")
