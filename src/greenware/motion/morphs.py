"""Shape keys for a mesh that already sits in a GLB: named glTF morph targets, and a clip that drives them.

Every number here is the exported file's own: glTF axes in the mesh node's frame, before its skin and its node move
it. The source file is read, never changed.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy

import numpy as np

from greenware._arrays import reals
from greenware.bundle.glb import _Bin
from greenware.bundle.meshopt import EXT
from greenware.bundle.read import accessor, parse_glb
from greenware.bundle.runtime import pack_glb
from greenware.errors import Fault
from greenware.record.clips import check_name, check_times

__all__ = ["morphed_glb", "unit_morphs"]

FIELDS = ("POSITION", "NORMAL", "TANGENT")
_FLOAT = 5126


def _single(values: np.ndarray, label: str) -> np.ndarray:
    """As the 32-bit numbers glTF stores."""
    if np.abs(values).max() > np.finfo(np.float32).max:
        raise ValueError(f"{label} does not fit in 32-bit numbers")
    return values.astype("<f4")


def _shapes(targets) -> dict[str, list[dict[str, np.ndarray] | None]]:
    """The targets checked, in the order given, each with one entry per primitive."""
    if not isinstance(targets, Mapping) or not targets:
        raise ValueError("targets must map at least one name to its changes, such as {'smile': [{'POSITION': ...}]}")
    out, seen, count = {}, set(), None
    for name, parts in targets.items():
        if not isinstance(name, str) or not name or name != name.strip() or not name.isprintable():
            raise ValueError(f"{name!r} is not a target name: use printable text without spaces round it")
        if name.casefold() in seen:
            raise ValueError(f"two targets are named {name!r}: give each its own name, even ignoring case")
        seen.add(name.casefold())
        if not isinstance(parts, Sequence) or isinstance(parts, str):
            raise ValueError(f"target {name!r} needs a list with one entry per primitive, None where nothing moves")
        count = len(parts) if count is None else count
        if len(parts) != count:
            raise ValueError(f"target {name!r} has {len(parts)} entries and the first target has {count}: "
                             "give each one per primitive")
        if all(part is None for part in parts):
            raise ValueError(f"target {name!r} moves nothing: give at least one primitive its POSITION")
        out[name] = [None if part is None else _changes(part, f"{name}[{i}]") for i, part in enumerate(parts)]
    return out


def _changes(part, label: str) -> dict[str, np.ndarray]:
    if not isinstance(part, Mapping) or "POSITION" not in part or not set(part) <= set(FIELDS):
        raise ValueError(f"{label} needs a POSITION, and can have a NORMAL and a TANGENT")
    out = {field: reals(part[field], f"{label} {field}", (None, 3)) for field in FIELDS if field in part}
    for field, values in out.items():
        if len(values) != len(out["POSITION"]):
            raise ValueError(f"{label} {field} has {len(values)} rows and its POSITION {len(out['POSITION'])}: "
                             "give one per vertex")
    return out


def _weights(tracks, names, ticks: int | None = None) -> dict[str, np.ndarray]:
    if not isinstance(tracks, Mapping) or set(tracks) != set(names):
        raise ValueError(f"tracks must give the weight of every target, and no other: {', '.join(names)}")
    out = {name: reals(tracks[name], f"track {name!r}", (None,)) for name in names}
    ticks = len(out[names[0]]) if ticks is None else ticks
    for name, values in out.items():
        if len(values) != ticks:
            raise ValueError(f"track {name!r} has {len(values)} weights for {ticks} times: give one each")
    return out


def _mesh(doc, node) -> tuple[int, dict]:
    """The chosen node and a mesh that is its own, so another node that shared it keeps its shape."""
    nodes, meshes = doc.get("nodes", []), doc.get("meshes", [])
    held = [i for i, n in enumerate(nodes) if "mesh" in n]
    listed = ", ".join(repr(nodes[i].get("name", i)) for i in held[:8]) or "none"
    found = [i for i in held if i == node and type(node) is int or nodes[i].get("name") == node]
    if len(found) != 1:
        raise Fault(f"{len(found)} mesh nodes are named {node!r}" if isinstance(node, str) else
                    f"node {node!r} holds no mesh", f"Give the name or the index of one mesh node. This GLB has: {listed}.")
    index = found[0]
    mesh = meshes[nodes[index]["mesh"]]
    if ("weights" in nodes[index] or any("targets" in p for p in mesh["primitives"])
            or any(c["target"].get("node") == index and c["target"]["path"] == "weights"
                   for clip in doc.get("animations", []) for c in clip["channels"])):
        raise Fault(f"the mesh of node {node!r} already has shape keys",
                    "Start from the GLB without them, and give every target in one call.")
    for p in mesh["primitives"]:
        if "KHR_draco_mesh_compression" in p.get("extensions", {}):
            raise Fault(f"the mesh of node {node!r} is packed with Draco, which can reorder its vertices",
                        "Add the shape keys to the GLB before it is packed.")
        if "_NEXT_POSITION" in p["attributes"]:
            raise Fault(f"the mesh of node {node!r} blends into the next far level, which has no shape keys to follow",
                        "Build the asset without levels(..., blend=True), then add the shape keys.")
    if any(i != index and nodes[i]["mesh"] == nodes[index]["mesh"] for i in held):
        mesh = deepcopy(mesh)
        nodes[index]["mesh"] = len(meshes)
        meshes.append(mesh)
    return index, mesh


def _stored(out: _Bin, change: np.ndarray, field: str, sparse: bool) -> int:
    """One stream of changes. Sparse keeps the rows that are not zero, where that is smaller."""
    if sparse:
        rows = np.flatnonzero(change.any(axis=1))
        kind, code = ((np.uint8, 5121) if rows[-1] < 256 else (np.dtype("<u2"), 5123) if rows[-1] < 65536
                      else (np.dtype("<u4"), 5125))
        ids = rows.astype(kind).tobytes()
        if len(ids) + -len(ids) % 4 + 12 * len(rows) < change.nbytes:
            entry = {"componentType": _FLOAT, "type": "VEC3", "count": len(change), "sparse": {
                "count": len(rows), "indices": {"bufferView": out.add_bytes(ids), "componentType": code},
                "values": {"bufferView": out.add_bytes(change[rows].tobytes())}}}
            if field == "POSITION":  # the zeros count too
                entry.update(min=change.min(axis=0).tolist(), max=change.max(axis=0).tolist())
            out.accessors.append(entry)
            return len(out.accessors) - 1
    return out.add(change, "VEC3", _FLOAT, 34962, minmax=field == "POSITION")


def _add_targets(doc, mesh, shapes, out: _Bin, sparse: bool) -> None:
    primitives = mesh["primitives"]
    names = list(shapes)
    if len(shapes[names[0]]) != len(primitives):
        raise ValueError(f"the targets have {len(shapes[names[0]])} entries and this mesh {len(primitives)} primitives: "
                         "give one entry per primitive, None where nothing moves")
    zeros = {}
    for i, primitive in enumerate(primitives):
        count = doc["accessors"][primitive["attributes"]["POSITION"]]["count"]
        # Every target of a primitive names the same attributes. Some readers fill a missing one with the base.
        fields = [f for f in FIELDS if f == "POSITION" or any(s[i] and f in s[i] for s in shapes.values())]
        for field in fields:
            if field not in primitive["attributes"]:
                raise ValueError(f"the targets change the {field} of primitive {i}, which has none")
        primitive["targets"] = []
        for name in names:
            part, target = shapes[name][i] or {}, {}
            for field in fields:
                label = f"{name}[{i}] {field}"
                if field in part and len(part[field]) != count:
                    raise ValueError(f"{label} has {len(part[field])} rows and the primitive {count} vertices: "
                                     "give one per vertex, in the GLB's order")
                change = _single(part[field], label) if field in part else None
                if change is not None and change.any():
                    target[field] = _stored(out, change, field, sparse)
                    continue
                if count not in zeros:  # an accessor without a view is all zeros, and takes no room in the file
                    zeros[count] = len(out.accessors)
                    out.accessors.append({"componentType": _FLOAT, "type": "VEC3", "count": count,
                                          "min": [0., 0., 0.], "max": [0., 0., 0.]})
                target[field] = zeros[count]
            primitive["targets"].append(target)
    mesh["weights"] = [0.] * len(names)
    mesh.setdefault("extras", {})["targetNames"] = names


def _clock(doc, binary, clip, seconds: np.ndarray) -> int:
    """The clip's own times, when they are these."""
    clocks = sorted({sampler["input"] for sampler in clip["samplers"]})
    for index in clocks:
        if EXT in doc["bufferViews"][doc["accessors"][index]["bufferView"]].get("extensions", {}):
            raise Fault(f"clip {clip['name']!r} is compressed", "Add the shape keys to the GLB before it is compressed, "
                        "or give the weights a clip of their own.")
        if not np.array_equal(accessor(doc, binary, index).ravel(), seconds):
            raise Fault(f"clip {clip['name']!r} has other times than the weights",
                        "Give one weight at each of the clip's own times, or give the weights a clip of their own.")
    return clocks[0]


def _add_clip(doc, binary, node: int, names, out: _Bin, clip, times, tracks) -> None:
    seconds = _single(reals(times, "times", (None,)), "times")
    check_times(seconds)
    rows = _weights(tracks, names, len(seconds))
    clips = doc.setdefault("animations", [])
    held = [c for c in clips if c.get("name") == clip]
    if len(held) > 1:
        raise Fault(f"the GLB has {len(held)} clips named {clip!r}", "Give the weights a clip of their own.")
    if held:
        into, clock = held[0], _clock(doc, binary, held[0], seconds)
    else:
        check_name(clip, {(c.get("name") or "").casefold() for c in clips})
        into, clock = {"name": clip, "samplers": [], "channels": []}, out.add(seconds, "SCALAR", _FLOAT, None)
        out.accessors[clock].update(min=[float(seconds[0])], max=[float(seconds[-1])])
        clips.append(into)
    table = _single(np.column_stack([rows[name] for name in names]), "tracks")
    into["samplers"].append({"input": clock, "interpolation": "LINEAR",
                             "output": out.add(table, "SCALAR", _FLOAT, None)})
    into["channels"].append({"sampler": len(into["samplers"]) - 1, "target": {"node": node, "path": "weights"}})


def morphed_glb(source: bytes, *, node: str | int, targets: Mapping, clip: str | None = None, times=None, tracks=None,
                sparse: bool = False) -> bytes:
    """A copy of the source GLB with shape keys on one mesh node, and a clip that drives them if you give one.

    `targets` maps each name to a list with one entry per primitive: None, or the change of every vertex from the
    base, as {"POSITION": (n, 3)} with an optional "NORMAL" and "TANGENT". At weight 0 the mesh is as it was, and at
    1 it has the whole change. `clip`, `times` and `tracks` go together: a weight for every target at every time. A
    clip the GLB already has gains the weights, when its times are the same. `sparse=True` stores only the vertices
    that move, where that is smaller. See docs/shape-keys.md.
    """
    shapes = _shapes(targets)
    given = [value is not None for value in (clip, times, tracks)]
    if any(given) and not all(given):
        raise ValueError("give clip, times and tracks together, or none of them")
    doc, binary = parse_glb(source)
    if not 0 <= len(binary) - doc["buffers"][0]["byteLength"] <= 3:
        raise Fault("the GLB's buffer is not the length it says", "Export the source again.")
    index, mesh = _mesh(doc, node)
    # New data goes after the old, so every view and accessor the source has keeps its number and its bytes.
    out = _Bin()
    out.data, out.views, out.accessors = bytearray(binary), doc["bufferViews"], doc["accessors"]
    _add_targets(doc, mesh, shapes, out, sparse)
    if clip is not None:
        _add_clip(doc, binary, index, list(shapes), out, clip, times, tracks)
    doc["buffers"][0]["byteLength"] = len(out.data)
    return pack_glb(doc, bytes(out.data))


def unit_morphs(targets: Mapping, tracks: Mapping, *, offset: str = "morphOrigin") -> tuple[dict, dict, dict]:
    """The same motion with every weight from 0 to 1, for tools whose sliders stop there.

    Returns new targets, new tracks, and the (lowest, highest) weight of each track that changed. Such a target now
    holds the change from its lowest weight to its highest. What the lowest weights add up to goes into one more
    target, `offset`, held at 1 through the clip. Every weight at 0 is still the base mesh.
    """
    shapes = _shapes(targets)
    weights = _weights(tracks, list(shapes))
    if offset.casefold() in {name.casefold() for name in shapes}:
        raise ValueError(f"a target is already named {offset!r}: give offset another name")
    new, bounded, ranges = {}, {}, {}
    lowest: list[dict[str, np.ndarray]] = [{} for _ in next(iter(shapes.values()))]
    for name, parts in shapes.items():
        low, high = min(0., float(weights[name].min())), max(0., float(weights[name].max()))
        if low == 0. and high <= 1.:
            new[name], bounded[name] = parts, weights[name]
            continue
        ranges[name], bounded[name] = (low, high), (weights[name] - low) / (high - low)
        new[name] = [part and {field: change * (high - low) for field, change in part.items()} for part in parts]
        for held, part in zip(lowest, parts):
            for field, change in (part or {}).items() if low else ():
                if field in held and len(held[field]) != len(change):
                    raise ValueError(f"target {name!r} has another number of vertices than the others")
                held[field] = held.get(field, 0.) + low * change
    if any(lowest):
        new[offset] = [held or None for held in lowest]
        bounded[offset] = np.ones(len(next(iter(weights.values()))))
    return new, bounded, ranges
