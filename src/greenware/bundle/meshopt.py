"""Lossless EXT_meshopt_compression for Greenware's own packed buffer views."""
from __future__ import annotations

from base64 import b64decode, b64encode
import json
import subprocess

from greenware.bundle.storage import bad_bundle
from greenware.errors import GreenwareError

EXT = "EXT_meshopt_compression"
# Bound the expanded payload before constructing either side of the Python / Node transfer.
MAX_EXPANDED = 256 * 1024 * 1024
RETRY = ("Export the original full bundle again with runtime=True and omit compress for an ordinary game copy. "
         "For compression provide Node and set GREENWARE_MESHOPT_ARCHIVE to the local meshoptimizer-1.1.1.tgz.")


def _codec(jobs, encode):
    from greenware import _native
    from greenware.levels.meshopt import _runtime

    try:
        modules = ("encoder", "decoder") if encode else ("decoder",)
        # The packaged Python driver knows glTF attribute filters. Older compiled
        # wheels embed a driver that silently omits the filter argument.
        if any(job.get("filter") for job in jobs):
            from greenware._native_loops import meshopt_run
            result = meshopt_run(*_runtime(jobs, modules))
        else:
            result = _native.call("meshopt_run", *_runtime(jobs, modules))
        rows = json.loads(result.tobytes())
        if not isinstance(rows, list) or len(rows) != len(jobs):
            raise ValueError
        return [(row.get("mode"), b64decode(row["bytes"], validate=True)) for row in rows]
    except GreenwareError as exc:
        raise GreenwareError(exc.code, exc.message, RETRY) from None
    except (OSError, ValueError, TypeError, AttributeError, KeyError, RuntimeError, subprocess.TimeoutExpired):
        if not encode:
            raise GreenwareError("BAD_BUNDLE", "The meshopt stream did not decode.", RETRY) from None
        raise GreenwareError("BAD_GLB", "A compressed buffer did not reproduce the original bytes.", RETRY) from None


def _check(condition):
    if not condition:
        raise bad_bundle("invalid meshopt buffer layout")


def _layout(doc):
    from greenware.bundle.read import _DTYPES, _WIDTH

    # Each Greenware accessor occupies one complete view, including clip times and inverse bind matrices.
    layout = {}
    for a in doc["accessors"]:
        i = a["bufferView"]
        n = a["count"]
        _check(type(i) is int and 0 <= i < len(doc["bufferViews"]) and i not in layout
               and type(n) is int and n > 0 and a.get("byteOffset", 0) == 0 and "sparse" not in a)
        stride = int(_DTYPES[a["componentType"]][-1]) * _WIDTH[a["type"]]
        v = doc["bufferViews"][i]
        indices = v.get("target") == 34963
        _check(v["byteLength"] == n * stride and v.get("byteStride", stride) == stride
               and (stride in (2, 4) if indices else stride % 4 == 0 and stride <= 256))
        layout[i] = {"count": n, "stride": stride, "mode": "INDICES" if indices else "ATTRIBUTES"}
    images = {row["bufferView"] for row in doc.get("images", [])}
    _check(layout and not images.intersection(layout) and set(layout).union(images) == set(range(len(doc["bufferViews"]))))
    return layout


def _slice(binary, block):
    pos, length = block.get("byteOffset", 0), block["byteLength"]
    _check(type(pos) is int and pos >= 0 and type(length) is int and length > 0 and pos + length <= len(binary))
    return binary[pos:pos + length]


def _put(output, data):
    output.extend(bytes(-len(output) % 4))
    pos = len(output)
    output.extend(data)
    return pos


def pack(doc, binary):
    """Keep images and small unprofitable views as-is. The second buffer has no embedded fallback bytes."""
    if len(binary) > MAX_EXPANDED:
        raise GreenwareError("BAD_ARGUMENT", "The expanded web copy exceeds 256 MiB for one GLB.", RETRY)
    try:
        _check(len(doc["buffers"]) == 1 and not doc.get("extensionsRequired") and EXT not in doc.get("extensionsUsed", []))
        layout = _layout(doc)
        views = doc["bufferViews"]
        jobs = [{**spec, "bytes": b64encode(_slice(binary, views[i])).decode()} for i, spec in layout.items()]
        encoded = dict(zip(layout, _codec(jobs, True), strict=True))
        best = max(encoded, key=lambda i: views[i]["byteLength"] - len(encoded[i][1]))
        stream = bytearray()
        fallback = 0
        for i, view in enumerate(views):
            _check(view["buffer"] == 0 and not view.get("extensions"))
            data = _slice(binary, view)
            if i in encoded and (i == best or len(encoded[i][1]) + 130 < len(data)):
                mode, value = encoded[i]
                pos = _put(stream, value)
                view["extensions"] = {EXT: dict(buffer=0, byteOffset=pos, byteLength=len(value),
                                                byteStride=layout[i]["stride"], count=layout[i]["count"], mode=mode)}
                fallback += -fallback % 4
                view.update(buffer=1, byteOffset=fallback)
                fallback += len(data)
            else:
                view["byteOffset"] = _put(stream, data)
        doc["buffers"] = [{"byteLength": len(stream)}, {"byteLength": fallback, "extensions": {EXT: {"fallback": True}}}]
        doc.setdefault("extensionsUsed", []).append(EXT)
        doc["extensionsRequired"] = [EXT]
        stream.extend(bytes(-len(stream) % 4))
        return doc, bytes(stream)
    except (TypeError, ValueError, KeyError, IndexError, AttributeError):
        raise bad_bundle("cannot encode a malformed GLB") from None


def unpack(doc, binary):
    """Expand only verified Greenware layouts. No external buffers, optional filters or arbitrary lengths."""
    try:
        _check(doc["extensionsRequired"] == [EXT] and EXT in doc["extensionsUsed"] and len(doc["buffers"]) == 2)
        stream, fallback = doc["buffers"]
        size = stream["byteLength"]
        _check(type(size) is int and 0 <= len(binary) - size <= 3 and len(binary) <= MAX_EXPANDED + 4096
               and fallback.get("extensions") == {EXT: {"fallback": True}})
        layout = _layout(doc)
        views = doc["bufferViews"]
        blocks, jobs = {}, {}
        expanded, offset, cursor = 0, 0, 0
        for i, view in enumerate(views):
            length = view["byteLength"]
            _check(type(length) is int and length > 0)
            expanded += -expanded % 4 + length
            _check(expanded <= MAX_EXPANDED)
            ext = view.get("extensions", {}).get(EXT)
            block = view if ext is None else ext
            cursor += -cursor % 4
            _check(block["buffer"] == 0 and block.get("byteOffset", 0) == cursor)
            data = _slice(binary, block)
            cursor += len(data)
            if ext is None:
                blocks[i] = data
                continue
            offset += -offset % 4
            spec, mode = layout[i], ext["mode"]
            _check(view["buffer"] == 1 and view.get("byteOffset", 0) == offset and ext.get("filter", "NONE") == "NONE"
                   and type(ext["count"]) is int and type(ext["byteStride"]) is int
                   and ext["count"] == spec["count"] and ext["byteStride"] == spec["stride"]
                   and (mode == spec["mode"] or mode == "TRIANGLES" and spec["mode"] == "INDICES" and spec["count"] % 3 == 0))
            jobs[i] = {**spec, "mode": mode, "bytes": b64encode(data).decode()}
            offset += length
        _check(jobs and cursor == size and offset == fallback["byteLength"])
        for i, (_, data) in zip(jobs, _codec(list(jobs.values()), False), strict=True):
            _check(len(data) == views[i]["byteLength"])
            blocks[i] = data
        output = bytearray()
        for i, view in enumerate(views):
            view.update(buffer=0, byteOffset=_put(output, blocks[i]))
            view.pop("extensions", None)
        doc["buffers"] = [{"byteLength": len(output)}]
        del doc["extensionsRequired"]
        doc["extensionsUsed"].remove(EXT)
        if not doc["extensionsUsed"]:
            del doc["extensionsUsed"]
        output.extend(bytes(-len(output) % 4))
        return doc, bytes(output)
    except (TypeError, ValueError, KeyError, IndexError, AttributeError):
        raise bad_bundle("the compressed GLB has an invalid buffer table") from None
