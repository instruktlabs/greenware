"""Check an incoming parts record and its binary data before drawing a single part."""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import stat

from greenware.bundle.storage import relative_file
from greenware.errors import GreenwareError
from greenware.record.limits import LIMITS

# Incoming records and programs, independent of scene picture budgets.
RECORD_BYTES = 64 << 20
INDEX_BYTES = 16 << 20
MAX_WORK = 3_000_000
MAX_TEXELS = 4 * LIMITS["texture_dim"] ** 2
INPUT_BYTES = 256 << 20
INPUT_COUNT = 4096


def refused(reason):
    return GreenwareError("BAD_RECORD", f"Cannot draw this record. {reason}",
                          "Ask for a smaller, complete bundle built with the current Greenware.")


def bounded(path: Path, limit: int) -> bytes:
    # Keep filesystem errors distinct from size refusals. The caller knows
    # whether the missing member was a ledger, an inventory or worker data.
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"{path.name} is not a regular file")
    size = info.st_size
    if size > limit:
        raise refused(f"{path.name} exceeds {limit:,} bytes.")
    with path.open("rb") as handle:
        data = handle.read(size + 1)
    if len(data) != size:
        raise refused(f"{path.name} changed while it was read.")
    return data


class Inputs:
    """Limit allocations from a received bundle as we read, before copying or parsing a file."""

    def __init__(self):
        self.remaining = INPUT_BYTES

    @staticmethod
    def check_count(rows):
        if len(rows) > INPUT_COUNT:
            raise refused(f"More than {INPUT_COUNT:,} files in the received inventory.")

    def read(self, path, *, index=False):
        limit = INDEX_BYTES if index else INPUT_BYTES
        if path.name.endswith(".gw.py"):
            limit = LIMITS["program_bytes"]
        elif path.name.endswith((".json", ".gw.py.lock")):
            limit = min(limit, RECORD_BYTES)
        elif path.name.endswith(".parts.bin"):
            limit = LIMITS["binary_bytes"]
        data = bounded(path, min(limit, self.remaining))
        self.remaining -= len(data)
        return data


def parse(raw):
    import math

    def finite(text):
        value = float(text)
        if not math.isfinite(value):
            raise refused("Numbers must be finite.")
        return value

    return json.loads(raw, parse_float=finite, parse_constant=finite)


def _estimate(shape):
    """Estimate input triangles with repetitions, including operand meshes."""
    from greenware.draw.curved import triangles
    from greenware.draw.growing import DEFAULT_PROFILE, _segments, round_sides
    from greenware.draw.kinds import sides_for
    from greenware.record.schema import _loft_corners

    kind, p = shape.kind, shape.params
    if shape.operands:
        return sum(_estimate(item) for item in shape.operands)
    if kind == "mesh":
        return p["indices"]["shape"][0]
    if kind == "box":
        if steps := p.get("steps"):
            return 12 + 24 * steps + 8 * steps ** 2
        if p.get("radius"):
            return 12 * (2 * max(4, (sides_for(p["radius"]) + 7) // 8) + 1) ** 2
        return 12
    if kind == "loft":
        return 2 * len(p["outlines"]) * _loft_corners(p["outlines"][0])
    if kind == "cylinder":
        return 4 * (p.get("sides") or sides_for(p["radius"]))
    if kind in ("ribbon", "stem", "tube"):
        spans = _segments(float(p.get("bend", 0)))
        if kind == "ribbon":
            steps = len(p.get("profile") or DEFAULT_PROFILE) - 1
            return 2 * steps * ((spans + steps - 1) // steps)
        sides = p.get("sides", 3)
        if kind == "tube" or sides == "round":
            sides = round_sides(p["radius"], 0)
        return 2 * (spans + 1) * sides
    return triangles(kind, p)


def _check_channels(record):
    """Fail before allocating a float per vertex for each name, even inside operands."""
    from greenware.bundle.values import SLIDE, layout

    names = {"part"}
    for rule in record.behaviours or []:
        if rule.name == "wind":
            names.update(("phase", "kind"))
        elif rule.name == "level_slide":
            names.update(SLIDE)

    def include(values):
        for name in values or ():
            if name not in names:
                names.add(name)
                layout(names)

    def visit(shape):
        if shape.kind == "mesh":
            include(shape.params.get("values"))
        for child in shape.operands or ():
            visit(child)

    for part in record.parts:
        include(part.values)
        if part.per_vertex:
            include(part.per_vertex.values)
        visit(part.shape)


def validate(data, binary):
    from PIL import Image
    from greenware.record.binary import BinaryReader
    from greenware.record.schema import PartsRecord

    raw = parse(data)
    if not isinstance(raw, dict) or not isinstance(raw.get("parts"), list):
        raise refused("The parts list is missing.")
    if len(raw["parts"]) > LIMITS["parts"]:
        raise refused(f"The record exceeds {LIMITS['parts']:,} parts.")
    record = PartsRecord.model_validate(raw)
    _check_channels(record)
    descriptor = record.binary
    if bool(descriptor) != bool(binary):
        raise refused("The binary parts file does not match the record.")
    reader = None
    if descriptor:
        if descriptor.file != record.asset + ".parts.bin":
            raise refused("Unexpected binary file name.")
        reader = BinaryReader(binary, expected_sha256=descriptor.sha256, expected_bytes=descriptor.bytes)
    estimate = sum(_estimate(part.shape) for part in record.parts)
    if estimate > MAX_WORK:
        raise refused(f"The record asks for about {estimate:,} input triangles. First looks allow {MAX_WORK:,}.")
    texels = 0
    for material in (record.materials or {}).values():
        for channel in ("base_map", "mr_map", "normal_map", "occlusion_map"):
            desc = getattr(material, channel)
            if desc is None:
                continue
            if reader is None:
                raise refused(f"{channel} needs a binary parts file.")
            data = reader.read_bytes(desc.model_dump())
            try:
                with Image.open(BytesIO(data), formats=("PNG",)) as image:
                    texels += image.width * image.height
                    if max(image.size) > LIMITS["texture_dim"] or texels > MAX_TEXELS or image.is_animated:
                        raise refused("A texture exceeds the first-look size or frame limit.")
                    if channel == "normal_map" and image.mode not in ("RGB", "RGBA"):
                        raise refused("normal_map needs an RGB or RGBA tangent-space image.")
                    image.verify()
                with Image.open(BytesIO(data), formats=("PNG",)) as image:
                    image.load()
            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
                raise refused(f"The {channel} PNG cannot be read.") from error
    return record, reader


def load(folder: Path):
    """Read only the named data files. Ignore incoming programs, GLBs, recipes and pictures."""
    import hashlib
    import re

    from greenware.bundle.history import check_parents, decode, root
    from greenware.bundle.storage import bad_bundle

    sides = [p for p in folder.glob("*.gw.json") if not p.name.endswith(".scene.gw.json")]
    if len(sides) != 1:
        raise bad_bundle("give a single asset folder with a sidecar and parts record")
    name = sides[0].name.removesuffix(".gw.json")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name):
        raise bad_bundle("the asset name is invalid")

    def read(filename, limit):
        try:
            return bounded(relative_file(folder, filename), limit)
        except OSError:
            raise bad_bundle(f"{filename} is missing or unreadable") from None

    raw = read(name + ".files.json", INDEX_BYTES)
    index = parse(raw)
    if index["greenware"] != "files-1" or index["asset"] != name or not isinstance(index["files"], dict):
        raise bad_bundle("the file inventory does not identify this asset")

    def get(suffix, limit=INDEX_BYTES):
        filename = name + suffix
        raw = read(filename, limit)
        if hashlib.sha256(raw).hexdigest() != index["files"].get(filename):
            raise bad_bundle(f"{filename} differs from its file inventory")
        return raw

    side = parse(get(".gw.json"))
    if (side["greenware"] != "sidecar-1" or side["asset"] != name or side["files"] != name + ".files.json"
            or "runtime" in side or "failed" in side):
        raise bad_bundle("a first look needs a full asset record from a successful build")
    rows = [root(side)]
    if "history" in index:
        if index["history"] != index["files"].get(name + ".history.json"):
            raise bad_bundle("the ledger differs from the file inventory")
        rows = decode(get(".history.json"), source=side["source"], side=side)
    elif name + ".history.json" in index["files"] or "history_sources" in index:
        raise bad_bundle("the file inventory lost its ledger")
    check_parents(side, rows)
    record_data = get(".parts.json", RECORD_BYTES)
    binary = get(".parts.bin", LIMITS["binary_bytes"]) if name + ".parts.bin" in index["files"] else b""
    record, reader = validate(record_data, binary)
    if record.asset != name or record.source != side["source"]:
        raise bad_bundle("the parts record and the sidecar identify different assets")
    return record, binary, reader, side, rows
