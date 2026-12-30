"""Append named, bind-space glTF shape deltas without rewriting existing streams."""

from __future__ import annotations

import struct
from base64 import b64encode
from collections.abc import Mapping, Sequence
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np

from greenware.bundle.glb import _Bin
from greenware.bundle.meshopt import EXT, MAX_EXPANDED, _codec
from greenware.bundle.runtime import pack_glb
from greenware.bundle.standalone import _index, _positive, _span, parse_embedded
from greenware.record.clips import check_name, check_times

_FIELDS = ("POSITION", "NORMAL", "TANGENT")


def _floats(values, label, shape=None):
    try:
        data = np.asarray(values)
        if data.dtype.kind not in "iuf":
            raise TypeError
        with np.errstate(over="ignore", invalid="ignore"):
            data = data.astype("<f4", copy=False)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} needs a rectangular numeric array") from None
    if shape is not None and data.shape != shape:
        raise ValueError(f"{label} needs shape {shape}, got {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError(f"{label} must be finite in float32")
    return data


def _select(doc, node):
    nodes = doc["nodes"]
    if isinstance(node, str):
        matches = [i for i, n in enumerate(nodes) if n.get("name") == node]
        if not node or len(matches) != 1:
            raise ValueError("Choose a unique mesh node name or its zero-based index")
        node = matches[0]
    owner = _index(nodes, node, "node")
    if "mesh" not in owner:
        raise ValueError("Choose a mesh node")
    index = owner["mesh"]
    mesh = _index(doc["meshes"], index, "mesh")
    if "EXT_mesh_gpu_instancing" in owner.get("extensions", {}):
        raise ValueError("Instance-specific targets are unsupported")
    if (
        "weights" in owner
        or "weights" in mesh
        or "targetNames" in mesh.get("extras", {})
        or any("targets" in p for p in mesh["primitives"])
    ):
        raise ValueError("Selected mesh already has morph data")
    for anim in doc.get("animations", []):
        for channel in anim["channels"]:
            dest = channel["target"]
            if dest.get("node") == node and dest.get("path") == "weights":
                raise ValueError("Selected node already has a weights channel")
    if any(i != node and n.get("mesh") == index for i, n in enumerate(nodes)):
        mesh = deepcopy(mesh)
        owner["mesh"] = len(doc["meshes"])
        doc["meshes"].append(mesh)
    return node, mesh


def _layout(doc, prim):
    if "KHR_draco_mesh_compression" in prim.get("extensions", {}):
        raise ValueError(
            "Decode Draco to a stable vertex order before authoring deltas"
        )
    attrs = prim["attributes"]
    count = None
    if "POSITION" not in attrs:
        raise ValueError("Every primitive needs a base POSITION")
    for field in _FIELDS:
        if field not in attrs:
            continue
        acc = _index(doc["accessors"], attrs[field], "base accessor")
        n = _positive(acc["count"], "vertex count")
        width = 4 if field == "TANGENT" else 3
        if n != (count or n) or acc["type"] != f"VEC{width}":
            raise ValueError(f"Inconsistent {field} count or width")
        count = n
        if "sparse" in acc or "bufferView" not in acc:
            raise ValueError("Expand sparse base attributes before authoring deltas")
        view = _index(doc["bufferViews"], acc["bufferView"], "base view")
        kind = acc["componentType"]
        unit = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5126: 4}.get(kind)
        if unit is None or (
            kind != 5126
            and "KHR_mesh_quantization" not in doc.get("extensionsUsed", [])
        ):
            raise ValueError("Unsupported attribute component type")
        if (kind == 5126 and acc.get("normalized")) or (
            field != "POSITION"
            and kind != 5126
            and (kind not in (5120, 5122) or not acc.get("normalized"))
        ):
            raise ValueError("Invalid base attribute normalization")
        offset = _positive(acc.get("byteOffset", 0), "accessor offset", 0)
        stride = _positive(
            view.get("byteStride", unit * width), "vertex stride", unit * width
        )
        if offset + (n - 1) * stride + unit * width > view["byteLength"]:
            raise ValueError(f"Base {field} exceeds its source view")
    return count


def _zero(b, zeros, count):
    # A glTF accessor without a view initializes to zero. Share inactive
    # attributes and parts with the same vertex count across all targets.
    if count not in zeros:
        zeros[count] = len(b.accessors)
        b.accessors.append(
            {
                "componentType": 5126,
                "type": "VEC3",
                "count": count,
                "min": [0, 0, 0],
                "max": [0, 0, 0],
            }
        )
    return zeros[count]


def _shape_stream(b, delta, position, sparse, zeros):
    if sparse:
        # Drop exactly zero rows after conversion to glTF float32. Tiny
        # corrections to thin triangles must survive the round trip.
        active = np.flatnonzero(np.any(delta != 0, axis=1))
        if not active.size:
            return _zero(b, zeros, len(delta))
        last = active[-1]
        dtype, kind = (
            ("u1", 5121)
            if last <= 255
            else ("<u2", 5123)
            if last <= 65535
            else ("<u4", 5125)
        )
        ids = active.astype(dtype)
        # Compare aligned binary lengths. Metadata can outweigh a small
        # saving on a tiny mesh. Dense arrays remain the default.
        if ids.nbytes + (-ids.nbytes % 4) + 12 * len(ids) < delta.nbytes:
            index = b.add_bytes(ids.tobytes())
            values = b.add_bytes(delta[active].tobytes())
            changes = {
                "count": len(ids),
                "indices": {"bufferView": index, "componentType": kind},
                "values": {"bufferView": values},
            }
            acc = {
                "componentType": 5126,
                "type": "VEC3",
                "count": len(delta),
                "sparse": changes,
            }
            if position:
                # Include the implicit zeros in the accessor's bounds.
                acc.update(
                    min=delta.min(axis=0).tolist(), max=delta.max(axis=0).tolist()
                )
            b.accessors.append(acc)
            return len(b.accessors) - 1
    return b.add(delta, "VEC3", 5126, 34962, minmax=position)


def _target_layout(targets, count=None):
    if not isinstance(targets, Mapping) or not targets:
        raise ValueError(
            "Supply a nonempty mapping of target names to per-primitive deltas"
        )
    names = list(targets)
    if not all(
        isinstance(s, str) and s.strip() == s and s and s.isprintable() for s in names
    ) or len({s.casefold() for s in names}) != len(names):
        raise ValueError("Use distinct nonempty target names, even ignoring case")
    for name, parts in targets.items():
        if count is None and isinstance(parts, Sequence):
            count = len(parts)
        if (
            not isinstance(parts, Sequence)
            or len(parts) != count
            or all(p is None for p in parts)
        ):
            raise ValueError(
                f"{name}: supply one entry per primitive with at least one active primitive"
            )
        for i, part in enumerate(parts):
            if part is not None and (
                not isinstance(part, Mapping)
                or "POSITION" not in part
                or set(part).difference(_FIELDS)
            ):
                raise ValueError(
                    f"{name}[{i}]: supply POSITION and optionally NORMAL or TANGENT"
                )
    return names, count


def unit_morphs(
    targets: Mapping, tracks: Mapping, *, offset: str = "morphOrigin"
) -> tuple[dict, dict, dict]:
    """Return new deltas, unit weight tracks and original ranges for changed tracks.

    For each signed or overdriven track, encode w = lo + (hi - lo) * u.
    Bake the spans into the deltas and collect all negative shifts into
    one target held at 1 during the clip. Zero default weights still give
    the original rest mesh. See docs/morph-targets.md for manual playback.
    """
    names, count = _target_layout(targets)
    if not isinstance(tracks, Mapping) or set(tracks) != set(names):
        raise ValueError("Weight track names must match all target names")
    if (
        not isinstance(offset, str)
        or not offset.isprintable()
        or not offset
        or offset.strip() != offset
        or offset.casefold() in {n.casefold() for n in names}
    ):
        raise ValueError("Choose a distinct, nonempty offset name")

    result, weights, ranges = {}, {}, {}
    origin = [{} for _ in range(count)]
    sizes = [None] * count
    frames = None
    expanded = 0
    for name in names:
        raw = tracks[name]
        data = _floats(raw, name)
        if data.ndim != 1 or data.size < 2 or (frames and len(data) != frames):
            raise ValueError("Use equal scalar tracks with at least two keys")
        frames = len(data)
        samples = np.asarray(raw, dtype=np.float64)
        lo, hi = min(0.0, float(samples.min())), max(0.0, float(samples.max()))
        scale = 1.0
        if lo < 0 or hi > 1:
            ranges[name] = (lo, hi)
            scale = hi - lo
            samples = (samples - lo) / scale
        weights[name] = samples.tolist()
        parts = result[name] = []
        for i, part in enumerate(targets[name]):
            if part is None:
                parts.append(None)
                continue
            out = {}
            for field, values in part.items():
                key = f"{name}[{i}].{field}"
                delta = _floats(values, key)
                if delta.ndim != 2 or not len(delta) or delta.shape[1] != 3:
                    raise ValueError(f"{key} needs vertex rows with three components")
                if sizes[i] is None:
                    sizes[i] = len(delta)
                if len(delta) != sizes[i]:
                    raise ValueError(f"{key} has an inconsistent vertex count")
                expanded += delta.nbytes
                if expanded > MAX_EXPANDED:
                    raise ValueError(
                        "Morph derivative exceeds the 256 MiB buffer limit"
                    )
                if lo:
                    if field not in origin[i]:
                        origin[i][field] = np.zeros_like(delta, dtype=np.float64)
                    origin[i][field] += lo * delta.astype(np.float64)
                out[field] = _floats(scale * delta.astype(np.float64), key)
            parts.append(out)
    if any(origin):
        result[offset] = [
            {field: _floats(delta, offset) for field, delta in part.items()} or None
            for part in origin
        ]
        weights[offset] = [1.0] * frames
    return result, weights, ranges


def _shapes(doc, mesh, targets, b, sparse):
    primitives = mesh["primitives"]
    if not primitives:
        raise ValueError("Empty mesh")
    names, _ = _target_layout(targets, len(primitives))
    mesh["weights"] = [0.0] * len(names)
    mesh.setdefault("extras", {})["targetNames"] = names
    zeros = {}
    expanded = len(b.data)
    for i, prim in enumerate(primitives):
        count = _layout(doc, prim)
        fields = {"POSITION"}
        for name, parts in targets.items():
            part = parts[i]
            if part is None:
                continue
            if not set(part).issubset(prim["attributes"]):
                raise ValueError(f"{name}[{i}]: missing corresponding base attribute")
            fields.update(part)
        prim["targets"] = []
        for name in names:
            target = {}
            part = targets[name][i]
            for field in _FIELDS:
                if field not in fields:
                    continue
                # Keep the attribute set consistent across all targets in this
                # primitive. Some readers substitute the base when one is absent.
                missing = part is None or field not in part
                if missing:
                    target[field] = _zero(b, zeros, count)
                    continue
                expanded += 12 * count
                if expanded > MAX_EXPANDED:
                    raise ValueError(
                        "Morph derivative exceeds the 256 MiB buffer limit"
                    )
                delta = _floats(part[field], f"{name}[{i}].{field}", (count, 3))
                target[field] = _shape_stream(
                    b, delta, field == "POSITION", sparse, zeros
                )
            prim["targets"].append(target)
    return names


def _clock(doc, binary, idx, times):
    acc = _index(doc["accessors"], idx, "clock accessor")
    if (
        acc["type"] != "SCALAR"
        or acc["componentType"] != 5126
        or acc.get("normalized")
        or "sparse" in acc
        or acc["count"] != len(times)
    ):
        raise ValueError("Existing clip needs the identical dense float32 time grid")
    view = _index(doc["bufferViews"], acc["bufferView"], "clock view")
    offset = _positive(acc.get("byteOffset", 0), "clock offset", 0)
    if offset % 4 or offset + times.nbytes > view["byteLength"] or "byteStride" in view:
        raise ValueError("Invalid clock view")
    ext = view.get("extensions", {}).get(EXT)
    if ext is not None:
        # Decode just this clock with Greenware's pinned local WebAssembly decoder.
        if (
            ext["mode"] != "ATTRIBUTES"
            or ext["byteStride"] != 4
            or ext.get("filter", "NONE") != "NONE"
            or view["byteLength"] > MAX_EXPANDED
        ):
            raise ValueError("Unsupported meshopt clock layout")
        start, end = _span(ext, len(binary))
        job = {
            "mode": "ATTRIBUTES",
            "stride": 4,
            "count": ext["count"],
            "bytes": b64encode(binary[start:end]).decode("ascii"),
        }
        raw = _codec([job], False)[0][1]
    else:
        start, end = _span(view, len(binary))
        raw = memoryview(binary)[start:end]
    if not np.array_equal(times, np.frombuffer(raw, "<f4", len(times), offset)):
        raise ValueError("Existing clip needs the identical float32 time grid")


def _animate(doc, binary, b, node, names, times, tracks, clip):
    if times is None and tracks is None and clip is None:
        return
    if (
        not isinstance(clip, str)
        or not clip.strip()
        or times is None
        or not isinstance(tracks, Mapping)
    ):
        raise ValueError("Supply times, tracks and clip together")
    if set(tracks) != set(names):
        raise ValueError("Weight track names must match all target names")
    seconds = _floats(times, "times")
    check_times(seconds)
    if len(b.data) + seconds.nbytes * (len(names) + 1) > MAX_EXPANDED:
        raise ValueError("Morph derivative exceeds the 256 MiB buffer limit")
    animations = doc.setdefault("animations", [])
    matches = [a for a in animations if a.get("name", "").casefold() == clip.casefold()]
    if matches:
        if len(matches) != 1 or matches[0]["name"] != clip:
            raise ValueError("Choose a unique, case-exact animation name")
        animation = matches[0]
        clocks = list(dict.fromkeys(s["input"] for s in animation["samplers"]))
        if not clocks:
            raise ValueError("Empty animation")
        for idx in clocks:
            _clock(doc, binary, idx, seconds)
        clock = clocks[0]
    else:
        check_name(clip, set())
        animation = {"name": clip, "samplers": [], "channels": []}
        animations.append(animation)
        clock = b.add(seconds[:, None], "SCALAR", 5126, None, minmax=True)
    weights = np.column_stack([_floats(tracks[s], s, seconds.shape) for s in names])
    output = b.add(weights.ravel(), "SCALAR", 5126, None)
    sampler = len(animation["samplers"])
    animation["samplers"].append(
        {"input": clock, "interpolation": "LINEAR", "output": output}
    )
    animation["channels"].append(
        {"sampler": sampler, "target": {"node": node, "path": "weights"}}
    )


def morphed_glb(
    source: bytes,
    *,
    node: str | int,
    targets: Mapping,
    times=None,
    tracks=None,
    clip: str | None = None,
    source_sha256: str | None = None,
    sparse: bool = False,
) -> bytes:
    """Return an independent GLB with named shape targets and optional animated weights.

    Each targets[name] is in primitive order. Supply a mapping of POSITION and
    optional NORMAL/TANGENT deltas (vertex count by 3), or None for zero.
    All deltas are in glTF accessor space, after integer normalization and
    before skinning or node transforms. Use sparse=True to store just the
    nonzero rows where that saves binary space. See docs/morph-targets.md.
    """
    if not isinstance(source, bytes):
        raise TypeError("Supply GLB bytes")
    if not isinstance(sparse, bool):
        raise TypeError("sparse must be a boolean")
    if source_sha256 is not None and sha256(source).hexdigest() != source_sha256:
        raise ValueError("Source revision changed")
    try:
        doc, binary = parse_embedded(source)
        index, mesh = _select(doc, node)
        b = _Bin()
        b.data = bytearray(binary)
        b.views, b.accessors = doc["bufferViews"], doc["accessors"]
        names = _shapes(doc, mesh, targets, b, sparse)
        _animate(doc, binary, b, index, names, times, tracks, clip)
        doc["buffers"][0]["byteLength"] = len(b.data)
        return pack_glb(doc, bytes(b.data))
    except (KeyError, IndexError, TypeError, AttributeError, struct.error) as exc:
        raise ValueError("Invalid GLB layout or morph data") from exc


def add_morphs(
    source: str | Path,
    out: str | Path,
    *,
    node: str | int,
    targets: Mapping,
    times=None,
    tracks=None,
    clip: str | None = None,
    source_sha256: str | None = None,
    sparse: bool = False,
) -> dict:
    """Write a new derivative without replacing any existing file. Return a revision receipt."""
    path = Path(out)
    if path.suffix.lower() != ".glb":
        raise ValueError("Choose a new .glb path")
    raw = Path(source).read_bytes()
    data = morphed_glb(
        raw,
        node=node,
        targets=targets,
        times=times,
        tracks=tracks,
        clip=clip,
        source_sha256=source_sha256,
        sparse=sparse,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
    return {
        "path": str(path),
        "source_sha256": sha256(raw).hexdigest(),
        "sha256": sha256(data).hexdigest(),
        "node": node,
        "targets": list(targets),
        "clip": clip,
        "frames": len(times) if times is not None else 0,
        "bytes": len(data),
    }
