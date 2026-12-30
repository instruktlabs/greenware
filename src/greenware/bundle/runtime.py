"""Derive game files from one verified generation. No author program or recipe travels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct

from greenware.bundle.storage import bad_bundle, file_inventory, relative_file
from greenware.errors import GreenwareError

AUTHOR_FIELDS = frozenset({"recipe", "parameters", "params", "families"})


def pack_glb(doc: dict, binary: bytes) -> bytes:
    js = json.dumps(doc, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf8")
    js += b" " * (-len(js) % 4)
    # The BIN chunk includes alignment bytes. The declared buffer and its
    # final view (for example an encoded PNG) retain their exact payload sizes.
    binary = bytes(binary) + b"\0" * (-len(binary) % 4)
    return (struct.pack("<5I", 0x46546C67, 2, 28 + len(js) + len(binary), len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(binary), 0x004E4942) + binary)


def _only_render_extras(value):
    """Greenware has one material role tag. No other user extras are needed in a runtime copy."""
    if isinstance(value, list):
        for item in value:
            _only_render_extras(item)
    elif isinstance(value, dict):
        value.pop("extras", None)
        for item in value.values():
            _only_render_extras(item)


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write(found, dest: Path, rows: list[dict], *, compress=None, sizes=None) -> str:
    listed, generation = file_inventory(found.path, found.sidecar["files"], found.asset)
    if generation != found.generation:
        raise bad_bundle("the bundle changed during delivery")

    def load(key):
        incoming = relative_file(found.path, key).read_bytes()
        if _digest(incoming) != listed[key]:
            raise bad_bundle(f"{key} changed during delivery")
        return incoming

    return write_data(found.sidecar, dest, rows, load, compress=compress, sizes=sizes)


def lineage(rows):
    credit = ("asset", "version", "source", "fingerprint", "parent", "authors", "licence")
    return [{k: r[k] for k in credit} for r in rows]


def game_glb(doc, binary, compress, sizes):
    if not compress:
        return pack_glb(doc, binary)
    from greenware.bundle.meshopt import pack

    sizes["ordinary"] += len(pack_glb(doc, binary))
    sizes["images"] += sum(doc["bufferViews"][i]["byteLength"] for i in
                           {img["bufferView"] for img in doc.get("images", [])})
    compressed = pack_glb(*pack(doc, binary))
    sizes["compressed"] += len(compressed)
    return compressed


def write_data(original, dest: Path, rows: list[dict], load, *, compress=None, sizes=None) -> str:
    """Pack either verified files or newly drawn levels without loading author files."""
    from greenware.bundle.history import check_parents
    from greenware.bundle.read import parse_glb
    from greenware.bundle.write import _json_bytes

    side = {k: v for k, v in original.items() if k not in AUTHOR_FIELDS}
    latest = rows[-1]
    side.update(runtime="runtime-1", authors=latest["authors"], licence=latest["licence"], lineage=lineage(rows))
    if compress:
        side["compression"] = compress
    check_parents(side, rows)
    name = side["asset"] + ".gw.json"
    raw = _json_bytes(side)
    (dest / name).write_bytes(raw)
    checks = {name: _digest(raw)}
    for level in side["levels"]:
        key = level["file"]
        doc, binary = parse_glb(load(key))
        roles = [material.get("extras", {}).get("greenware_role") for material in doc.get("materials", [])]
        _only_render_extras(doc)
        for role, mat in zip(roles, doc.get("materials", [])):
            if role is not None:
                if side["materials"].get(mat.get("name"), {}).get("role") != role:
                    raise bad_bundle("a material role is not listed in the sidecar")
                mat["extras"] = {"greenware_role": role}
        doc["asset"]["extras"] = {"greenware": {"sidecar": name, "sha256": checks[name]}}
        data = game_glb(doc, binary, compress, sizes)
        relative_file(dest, key).write_bytes(data)
        checks[key] = _digest(data)
    inventory = _json_bytes({"greenware": "files-1", "asset": side["asset"], "files": checks})
    relative_file(dest, side["files"]).write_bytes(inventory)
    return _digest(inventory)


def verified(side: dict, inventory, checked, *, allowed: bool):
    """Do not treat a partial author bundle as a runtime copy, or run one as a program."""
    from greenware.bundle.history import _check, check_parents

    if (side["runtime"] != "runtime-1" or inventory is None or set(inventory) != checked
            or AUTHOR_FIELDS.intersection(side) or not isinstance(side.get("lineage"), list)):
        raise bad_bundle("the runtime file list or lineage is invalid")
    try:
        fields = {"asset", "version", "source", "fingerprint", "parent", "authors", "licence"}
        if any(set(item) != fields for item in side["lineage"]):
            raise ValueError
        rows = [{**item, "date": "", "model": "", "note": ""} for item in side["lineage"]]
        _check(rows)
        check_parents(side, rows)
        if any(rows[-1][k] != side[k] for k in ("asset", "source", "fingerprint", "authors", "licence")):
            raise ValueError
    except (KeyError, ValueError, TypeError):
        raise bad_bundle("the runtime lineage is incomplete or does not identify the delivered asset") from None
    if not allowed:
        raise GreenwareError("RUNTIME_ONLY", "This is a game copy without an author program or parts record.",
                             "Use the original full bundle here, or import the game copy with matrix.")
    return rows
