"""Refresh or check the installed Greenware examples from the explicit source inventory."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import stat
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "src/greenware/examples/workshops.zip"
MEMBER = re.compile(r"README\.md|[a-z][a-z0-9_]*(?:\.scene\.gw|\.gw)?\.py")
FOLDER = re.compile(r"[a-z][a-z0-9_]*")
# Share these exact programs between the checkout and the installed workshop.
# This allowlist never expands to arbitrary files from the tools directory.
VISUAL_TOOLS = frozenset({
    "delight_tin.py", "fit_seat.py", "irradiance_tin.py", "qa_capture.py", "qa_sparkles.py",
    "refine_rotor.py", "rotor.gw.py", "seat.gw.py",
})


def text_file(path: Path) -> bytes:
    if path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"Refusing a linked example file: {path.name}")
    value = path.read_bytes().replace(b"\r\n", b"\n")
    value.decode("utf-8")
    if b"\x00" in value:
        raise ValueError(f"Expected UTF-8 source: {path.name}")
    return value


def members(root: Path = ROOT) -> dict[str, bytes]:
    """Only read files named by the catalog. Do not import or run an example."""
    source = root / "examples"
    if source.is_symlink() or source.resolve() != root.resolve() / "examples":
        raise ValueError("Refusing a linked examples directory")
    data = json.loads(text_file(source / "index.json"))
    if set(data) != {"schema", "workshops", "examples"} or data["schema"] != 1 or not data["examples"]:
        raise ValueError("Expected example catalog schema 1 with entries")
    payload = {}
    workshops = {}
    for folder, names in sorted(data["workshops"].items()):
        if not FOLDER.fullmatch(folder) or not names or names != sorted(set(names)):
            raise ValueError(f"Expected a workshop with sorted, distinct file names: {folder}")
        directory = source / folder
        if directory.is_symlink() or directory.resolve() != source.resolve() / folder:
            raise ValueError(f"Refusing a linked workshop: {folder}")
        digest = hashlib.sha256()
        files = []
        for name in names:
            if not MEMBER.fullmatch(name):
                raise ValueError(f"Unexpected example source name: {name}")
            relative = f"{folder}/{name}"
            parent = directory
            if folder == "visual_qa" and name in VISUAL_TOOLS:
                parent = root / "tools"
                if parent.is_symlink() or parent.resolve() != root.resolve() / "tools":
                    raise ValueError("Refusing a linked workshop tools directory")
            content = text_file(parent / name)
            payload[relative] = content
            files.append(relative)
            digest.update(relative.encode() + b"\0" + content + b"\0")
        if not any(path.endswith(".gw.py") for path in files):
            raise ValueError(f"No buildable entry in workshop {folder}")
        workshops[folder] = {"files": files, "sha256": digest.hexdigest()}

    pending = {name for name in payload if name.endswith(".gw.py")}
    ids = set()
    for row in data["examples"]:
        eid, entry = row["id"], row["entry"]
        folder, _, program = entry.partition("/")
        stem = program.removesuffix(".gw.py").removesuffix(".scene")
        if (eid in ids or entry not in pending
                or eid not in (f"example:{folder}", f"example:{folder}/{stem}")):
            raise ValueError(f"Invalid or repeated example id or entry: {eid}")
        fields = {"id", "entry", "title", "tags", "description", "edit"}
        words = [row.get(k) for k in ("title", "description", "edit", "note") if k != "note" or k in row]
        tags = row["tags"]
        model = "scene" if entry.endswith(".scene.gw.py") else "asset"
        if (not fields <= set(row) <= fields | {"note", "requires"}
                or not isinstance(tags, list) or not tags or tags[0] != model or len(tags) != len(set(tags))
                or not all(isinstance(w, str) and w.strip() for w in [*words, *tags])
                or not set(row.get("requires", [])) <= {"node", "skin", "solids", "unwrap", "runner", "vision"}):
            raise ValueError(f"Review the classification, dependencies and editing notes for {eid}")
        ids.add(eid)
        pending.remove(entry)
    if pending:
        raise ValueError(f"Missing descriptions for example programs {sorted(pending)}")
    data["workshops"] = workshops
    payload["index.json"] = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return dict(sorted(payload.items()))


def packed(contents: dict[str, bytes]) -> bytes:
    """Stable order, permissions, timestamps and line endings for local builds."""
    result = BytesIO()
    with ZipFile(result, "w") as archive:
        for path, data in sorted(contents.items()):
            info = ZipInfo(path)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return result.getvalue()


def verify(payload: bytes, root: Path = ROOT) -> None:
    expected = members(root)
    with ZipFile(BytesIO(payload)) as bundle:
        if bundle.namelist() != list(expected) or any(bundle.read(k) != v for k, v in expected.items()):
            raise ValueError("Stale or incomplete examples. Run scripts/pack_examples.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the inventory and installed snapshot without writing")
    args = parser.parse_args()
    try:
        if args.check:
            verify(ARCHIVE.read_bytes())
        else:
            payload = packed(members())
            verify(payload)
            ARCHIVE.write_bytes(payload)
    except (BadZipFile, ValueError, OSError, KeyError, TypeError) as error:
        raise SystemExit(f"Example snapshot failed. {error}") from None
    with ZipFile(ARCHIVE) as archive:
        catalog = json.loads(archive.read("index.json"))
        print(f"{len(catalog['examples'])} entries, {len(catalog['workshops'])} workshops, "
              f"{len(archive.namelist()) - 1} files, {ARCHIVE.stat().st_size} bytes")


if __name__ == "__main__":
    main()
