"""License metadata, notice texts and private material in the sdist and both wheels.

Each check runs on a freshly built source archive and portable wheel. The native wheel is
GREENWARE_NATIVE_WHEEL when set, for example the queued Windows build. Otherwise it is the
portable wheel retagged with a stand-in compiled module, which keeps maturin's metadata order.
"""
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import tarfile
from zipfile import ZIP_STORED, ZipFile

import pytest

from scripts import check_native

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Layout:
    metadata: str
    licenses: str
    package: str


def layout(path: Path, files: dict) -> Layout:
    if path.name.endswith(".tar.gz"):
        return Layout("PKG-INFO", "", "src/")
    info, = {name.split("/")[0] for name in files if name.split("/")[0].endswith(".dist-info")}
    return Layout(f"{info}/METADATA", f"{info}/licenses/", "")


def read(path: Path):
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path) as archive:
            files = {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}
        top = next(iter(files)).split("/")[0]
        return top, {name[len(top) + 1:]: data for name, data in files.items()}
    with ZipFile(path) as archive:
        return None, {n: archive.read(n) for n in archive.namelist() if not n.endswith("/")}


def write(path: Path, top, files: dict):
    if top is not None:
        with tarfile.open(path, "w:gz", compresslevel=1) as archive:
            for name, data in files.items():
                info = tarfile.TarInfo(f"{top}/{name}")
                info.size = len(data)
                archive.addfile(info, BytesIO(data))
    else:
        with ZipFile(path, "w", ZIP_STORED) as archive:
            for name, data in files.items():
                archive.writestr(name, data)


def rewrite(source: Path, target: Path, change):
    top, files = read(source)
    first = change(files, layout(source, files))
    first = first if isinstance(first, dict) else {}
    # Put added files first so a check that scans every member fails without reading the rest.
    write(target, top, {**first, **{k: v for k, v in files.items() if k not in first}})
    return target


def zip_bytes(data: bytes, change) -> bytes:
    with ZipFile(BytesIO(data)) as archive:
        files = {n: archive.read(n) for n in archive.namelist() if not n.endswith("/")}
    first = change(files)
    first = first if isinstance(first, dict) else {}
    out = BytesIO()
    with ZipFile(out, "w", ZIP_STORED) as archive:
        for name, payload in {**first, **{k: v for k, v in files.items() if k not in first}}.items():
            archive.writestr(name, payload)
    return out.getvalue()


def retag_native(plain: Path, target: Path) -> Path:
    """A stand-in native wheel: maturin's metadata order, the stable ABI tag and a compiled module entry."""
    _, files = read(plain)
    info = layout(plain, files)
    message = BytesParser(policy=policy.compat32).parsebytes(files[info.metadata])
    entries = message.get_all("License-File")
    del message["License-File"]
    for entry in reversed(entries):
        message["License-File"] = entry
    files[info.metadata] = message.as_bytes()
    wheel = info.metadata.replace("METADATA", "WHEEL")
    files[wheel] = files[wheel].replace(b"Tag: py3-none-any", b"Tag: cp311-abi3-win_amd64")
    files["greenware/_native_core.pyd"] = b"MZ stand-in for the compiled module"
    write(target, None, files)
    return target


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    work = tmp_path_factory.mktemp("license kit")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("UV_OFFLINE", "1")
        patch.setenv("RUSTUP_TOOLCHAIN", "greenware-no-toolchain")
        (plain,), source = check_native.build_wheels(work, python_only=True)
    native = os.environ.get("GREENWARE_NATIVE_WHEEL")
    native = Path(native) if native else retag_native(plain, work / "greenware-0.0.0-cp311-abi3-win_amd64.whl")
    assert native.is_file()
    return {"sdist": source, "portable": plain, "native": native}


KINDS = ["sdist", "portable", "native"]


@pytest.mark.parametrize("kind", KINDS)
def test_each_distribution_carries_the_apache_metadata_and_every_notice(artifacts, kind, capsys):
    path = artifacts[kind]
    check_native.verify_notices(path)
    assert "Apache-2.0 AND GPL-3.0-or-later with 5 license files" in capsys.readouterr().out
    _, files = read(path)
    info = layout(path, files)
    message = BytesParser(policy=policy.default).parsebytes(files[info.metadata])
    assert message["License-Expression"] == "Apache-2.0 AND GPL-3.0-or-later"
    assert sorted(message.get_all("License-File")) == sorted(check_native.LICENSE_FILES)
    for name in check_native.LICENSE_FILES:
        assert files[info.licenses + name] == (ROOT / name).read_bytes()
    with ZipFile(BytesIO(files[info.package + "greenware/engine-resources.zip"])) as helpers:
        assert b"Copyright (c) 2024, Mapbox" in helpers.read("importers/greenware-three/THIRD_PARTY_NOTICES.txt")
        assert b"three.js authors" in helpers.read("node_modules/three/LICENSE")
    assert b"Apache-2.0" in files[info.package + "greenware/notices/native.md"]
    assert check_native.cli(["--notices", str(path)]) is None


def _replace(name, old, new):
    def change(files, at):
        key = getattr(at, name[0]) + name[1]
        assert old in files[key]
        files[key] = files[key].replace(old, new)
    return change


def _drop(where, name):
    def change(files, at):
        del files[getattr(at, where) + name]
    return change


def _append(where, name, extra=b"\nAn added term.\n"):
    def change(files, at):
        files[getattr(at, where) + name] += extra
    return change


def _in_resources(inner_change):
    def change(files, at):
        key = at.package + "greenware/engine-resources.zip"
        files[key] = zip_bytes(files[key], inner_change)
    return change


def _in_workshops(inner_change):
    def change(files, at):
        key = at.package + "greenware/examples/workshops.zip"
        files[key] = zip_bytes(files[key], inner_change)
    return change


def _alter_search_model(name, change):
    def run(files, at):
        key = at.package + "greenware/examples/blink.zip"
        files[key] = zip_bytes(files[key], lambda inner: inner.update({name: change(inner[name])}))
    return run


def _tamper_native_zip(files, at):
    key = at.package + "greenware/notices/native.zip"
    def change(inner):
        name = next(n for n in inner if n.startswith("crates/"))
        inner[name] += b"\naltered"
    files[key] = zip_bytes(files[key], change)


def _alter_meshopt_license(files, at):
    key, = [k for k in files if k.startswith(at.package + "greenware/levels/meshoptimizer-")]
    out = BytesIO()
    with tarfile.open(fileobj=BytesIO(files[key])) as source, tarfile.open(fileobj=out, mode="w:gz") as target:
        for member in source:
            data = source.extractfile(member).read() if member.isfile() else None
            if member.name == "package/LICENSE.md":
                data = data.replace(b"Arseny Kapoulkine", b"Someone Else")
                member.size = len(data)
            target.addfile(member, BytesIO(data) if data is not None else None)
    files[key] = out.getvalue()


def _add(where, name, data=b"private"):
    def change(files, at):
        return {getattr(at, where) + name: data}
    return change


def _add_root(name):
    return lambda files, at: {name: b"private"}


NEGATIVE = {
    "Blender license is missing": (_in_resources(lambda inner: inner.pop(
        "importers/greenware-blender/greenware_blender/COPYING")), "Blender COPYING"),
    "Blender source is altered": (_in_resources(lambda inner: inner.update(
        {"importers/greenware-blender/greenware_blender/__init__.py": b""})), "Blender __init__"),
    "helper license is missing": (_in_resources(lambda inner: inner.pop("LICENSE")), "helper LICENSE"),
    "helper notice is altered": (_in_resources(lambda inner: inner.update({"NOTICE": b"changed"})), "helper NOTICE"),
    "expression is missing the add-on": (_replace(("metadata", ""), b"License-Expression: Apache-2.0 AND GPL-3.0-or-later",
        b"License-Expression: Apache-2.0"), "License-Expression"),
    "expression is unrelated": (_replace(("metadata", ""), b"License-Expression: Apache-2.0 AND GPL-3.0-or-later",
                                              b"License-Expression: MIT"), "License-Expression"),
    "a License-File entry is missing": (_replace(("metadata", ""), b"License-File: NOTICE\n", b""), "License-File"),
    "an unlisted License-File entry": (_replace(("metadata", ""), b"License-File: NOTICE\n",
                                                b"License-File: NOTICE\nLicense-File: OTHER\n"), "License-File"),
    "a legacy license classifier": (_replace(("metadata", ""), b"Classifier: Development Status",
                                             b"Classifier: License :: OSI Approved :: MIT License\n"
                                             b"Classifier: Development Status"), "legacy"),
    "CC0 text is missing": (_drop("licenses", "CC0-1.0.txt"), "missing license text CC0-1.0.txt"),
    "LICENSE is altered": (_append("licenses", "LICENSE"), "LICENSE differs"),
    "NOTICE is altered": (_append("licenses", "NOTICE"), "NOTICE differs"),
    "LICENSING.md is altered": (_append("licenses", "LICENSING.md"), "LICENSING.md differs"),
    "native index is missing": (_drop("package", "greenware/notices/native.md"), "native notice"),
    "native archive is altered": (_tamper_native_zip, "native notices"),
    "search model is missing": (_drop("package", "greenware/examples/blink.zip"), "search model"),
    "search model is altered": (_alter_search_model("vectors.i8", lambda data: b"\x01" + data[1:]), "search model"),
    "search model license is altered": (_alter_search_model("LICENSE.txt", lambda data: data + b"more"), "search model"),
    "Earcut notice is missing": (_in_resources(lambda inner: inner.pop(check_native.EARCUT_NOTICE[0])), "Earcut"),
    "Earcut notice is altered": (_in_resources(lambda inner: inner.update(
        {check_native.EARCUT_NOTICE[0]: inner[check_native.EARCUT_NOTICE[0]].replace(b"ISC", b"MIT")})), "Earcut"),
    "three.js license is missing": (_in_resources(lambda inner: inner.pop("node_modules/three/LICENSE")),
                                    "three.js license"),
    "three.js license is altered": (_in_resources(lambda inner: inner.update(
        {"node_modules/three/LICENSE": inner["node_modules/three/LICENSE"] + b"\nextra"})), "three.js license"),
    "meshoptimizer license is altered": (_alter_meshopt_license, "meshoptimizer license"),
    **{f"{folder}/ inside the package": (_add("package", f"greenware/{folder}/notes.txt"), "private folder")
       for folder in ("site", "projects", "agent", "evidence", "out", ".local")},
    "out/ inside the engine resources": (_in_resources(lambda inner: {"out/receipt.json": b"{}"}), "private folder"),
    "projects/ beside the package": (_add_root("projects/bane/bane.gw.py"), "top-level"),
    "Bane source inside workshops.zip": (_in_workshops(lambda inner: {"pump_vault/bane.gw.py": b"# private"}),
                                         "private file or folder"),
    "Bane folder inside the package": (_add("package", "greenware/bane/model.py", b"# private"),
                                       "private file or folder"),
    ".env inside the package": (_add("package", "greenware/.env", b"SECRET=1"), "private file or folder"),
    "a Windows home path": (_add("package", "greenware/guide/where.md", b"Saved at C:\\Users\\someone\\X\\file"),
                            "absolute user path"),
    "a Linux home path": (_add("package", "greenware/guide/where.md", b'"/home/someone/greenware"'),
                          "absolute user path"),
    "a UTF-16 macOS home path": (_add("package", "greenware/guide/where.bin",
                                      "\x00/Users/someone/project".encode("utf-16-le")), "absolute user path"),
}


@pytest.mark.parametrize("case", NEGATIVE)
@pytest.mark.parametrize("kind", KINDS)
def test_a_missing_or_altered_notice_or_private_file_fails(artifacts, kind, case, tmp_path):
    change, message = NEGATIVE[case]
    source = artifacts[kind]
    broken = rewrite(source, tmp_path / source.name, change)
    with pytest.raises(RuntimeError, match=message):
        check_native.verify_notices(broken)


@pytest.mark.parametrize("kind", KINDS)
def test_the_notice_command_exits_nonzero_for_a_broken_artifact(artifacts, kind, tmp_path):
    source = artifacts[kind]
    broken = rewrite(source, tmp_path / source.name, _append("licenses", "NOTICE"))
    with pytest.raises(SystemExit, match="NOTICE differs"):
        check_native.cli(["--notices", str(source), str(broken)])


def test_placeholders_and_shared_engine_locations_are_not_private_paths():
    for text in (b"C:\\Users\\<name>\\X", b"/Users/Shared/Epic Games", b"C:/Users/Public/Desktop",
                 b"%USERPROFILE%", b"https://example.com/home/page", "C:\\Users\\$env:USERNAME".encode("utf-16-le")):
        check_native._scan_local("allowed", text)
    for text in (b"D:\\Users\\builder\\cache", b"'/home/ci/work'", b"/Users/artist/Desktop"):
        with pytest.raises(RuntimeError, match="absolute user path"):
            check_native._scan_local("refused", text)


def test_pinned_texts_are_the_checkout_texts():
    for name, digest in check_native.PINNED_LICENSES.items():
        assert sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest
    assert sha256((ROOT / check_native.EARCUT_NOTICE[0]).read_bytes()).hexdigest() == check_native.EARCUT_NOTICE[1]
