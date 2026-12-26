"""Build and test Greenware's stable ABI wheel on the current machine."""
import argparse
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from configparser import ConfigParser
from email import policy
from email.parser import BytesParser
from hashlib import sha256, sha512
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import BadZipFile, ZipFile

from packaging.requirements import Requirement
from packaging.tags import parse_tag, sys_tags
from packaging.utils import parse_wheel_filename

if __package__:
    from .pack_engine_resources import THREE
    from .pack_examples import verify as verify_examples
    from .pack_native_notices import verify as verify_native_notices
    from .pack_search_model import verify as verify_search_model
else:
    from pack_engine_resources import THREE
    from pack_examples import verify as verify_examples
    from pack_native_notices import verify as verify_native_notices
    from pack_search_model import verify as verify_search_model

ROOT = Path(__file__).resolve().parents[1]
TESTS = (
    "tests/test_native_twins.py",
    "tests/test_native_cover.py",
    "tests/test_meshopt_order.py",
    "tests/test_attach.py::test_assets_without_attachment_points_are_unchanged",
    "tests/test_attach.py::test_the_brackets_fingerprints_are_the_same_on_every_python",
    "tests/test_collision.py::test_the_crate_is_pinned",
    "tests/test_skin.py::test_the_figure_is_pinned",
    "tests/test_moves.py::test_a_slanted_axis_is_the_same_on_every_python",
    "tests/test_group_slots.py",
    "tests/test_cross_os.py",
    "tests/test_native_loop_trials.py",
)


def run(label, args, *, env=None, cwd=ROOT):
    print(f"== {label} ==", flush=True)
    started = monotonic()
    # Keep the child's progress and error output when Windows starts it without
    # a console, including the slow interpreter and native verification passes.
    with subprocess.Popen(args, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
        for line in process.stdout:
            output = line.decode("utf-8", errors="replace")
            # A redirected Windows console can still use a legacy code page.
            # Preserve unrepresentable progress symbols as escaped text.
            encoding = sys.stdout.encoding or "utf-8"
            print(output.encode(encoding, "backslashreplace").decode(encoding), end="", flush=True)
        if code := process.wait():
            raise subprocess.CalledProcessError(code, args)
    print(f"{label}: {monotonic() - started:.2f} s", flush=True)


def wheel_in(directory):
    wheel, = directory.glob("*.whl")
    print(f"{wheel.name}: SHA-256 {sha256(wheel.read_bytes()).hexdigest()}", flush=True)
    return wheel


def verify_tags(filename, labels, *, supported=None):
    """Require the same platform and ABI in the file name, metadata and interpreter."""
    tags = {tag for label in labels for tag in parse_tag(label)}
    if not tags or any(tag.interpreter != "cp311" or tag.abi != "abi3" for tag in tags):
        raise RuntimeError(f"The native wheel needs the CPython 3.11 stable ABI, got {labels}")
    if parse_wheel_filename(filename)[3] != tags:
        raise RuntimeError(f"Wheel filename and internal tags differ: {filename}, {labels}")
    if tags.isdisjoint(sys_tags() if supported is None else supported):
        raise RuntimeError(f"The native wheel does not target this interpreter and platform: {labels}")


def _check_delivery(names, allowed_native=None):
    caches = {"Binaries", "Intermediate", "Saved", "DerivedDataCache"}
    forbidden = [name for name in names if name != allowed_native and
                 (caches.intersection(name.split("/")) or name.lower().endswith((".dll", ".pyd", ".dylib", ".so", ".pyc", ".pdb",
                                                                ".exe", ".glb", ".blend", ".fbx", ".mp4")))]
    if forbidden:
        raise RuntimeError(f"Unwanted binary in package: {forbidden}")


def _build_paths():
    """Match the most specific prefix last, including on hosts with spaces in their paths."""
    home = Path.home()
    roots = (
        ("home", home),
        ("cargo", Path(os.environ.get("CARGO_HOME", home / ".cargo"))),
        ("rustup", Path(os.environ.get("RUSTUP_HOME", home / ".rustup"))),
        ("checkout", ROOT),
    )
    for kind, root in roots:
        if root.is_absolute() and root != root.parent:
            for path in dict.fromkeys((str(root), root.as_posix())):
                yield kind, path


def _native_build_env():
    env = os.environ.copy()
    # Keep ZIP timestamps fixed like the plain wheel's, unless the caller has
    # supplied a reproducible build date. Remap Rust panic locations at compile time.
    env.setdefault("SOURCE_DATE_EPOCH", "315532800")
    original = env.get("CARGO_ENCODED_RUSTFLAGS")
    flags = original.split("\x1f") if original else env.get("RUSTFLAGS", "").split()
    flags += [f"--remap-path-prefix={path}=/build/{kind}" for kind, path in _build_paths()]
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags)
    return env


def _check_paths(archive):
    markers = [(kind, (path + separator).encode(encoding).lower())
               for kind, path in reversed(list(_build_paths()))
               for separator in ("/", "\\") for encoding in ("utf-8", "utf-16-le")]
    for name in archive.namelist():
        payload = archive.read(name).lower()
        for kind, value in markers:
            if value in payload:
                raise RuntimeError(f"Embedded local {kind} path in {name}")


# Every distribution carries these five files and lists each one as a License-File.
# Bane is fan art with no license given. The reference says so where a reader of the metadata looks.
LICENSE_EXPRESSION = "Apache-2.0 AND GPL-3.0-or-later AND MIT AND LicenseRef-Bane-No-License"
LICENSE_FILES = ("LICENSE", "NOTICE", "LICENSING.md", "CC0-1.0.txt", "GPL-3.0.txt")
# The standard legal texts are pinned. LICENSE is the Apache 2.0 text with an https
# link in its appendix. Review a changed text before recording its new digest.
PINNED_LICENSES = {
    "GPL-3.0.txt": "8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903",
    "LICENSE": "b1d2870f1a00e4d7f56576e5f0870cba109e041f8af66866cf5b499478e654e7",
    "CC0-1.0.txt": "a2010f343487d3f7618affe54f789f5487602331c0a8d03f49e9a7c547cf0499",
}
# The project's own notices can be edited, but must still name what they cover.
NOTICE_PHRASES = {
    "NOTICE": ("Instrukt Labs", "Apache License, Version 2.0", "LICENSING.md"),
    "LICENSING.md": ("Apache License, Version 2.0", "CC0 1.0 Universal", "fan art", "Three.js",
                     "Mapbox Earcut", "meshoptimizer", "native notice index"),
}
# Upstream texts inside the packaged archives, pinned for the versions package-lock.json records.
EARCUT_NOTICE = ("importers/greenware-three/THIRD_PARTY_NOTICES.txt",
                 "a8a268a58b16f968a8fecf08e906db392ba36aed57a9cd55de258c6a5621f431")
THREE_LICENSES = {"0.188.0": "8b378ebe60e2fe500158cb0ac71cb5e8b7d92953c2abcc63a0eb90499653b5bc"}
MESHOPT_LICENSES = {"1.1.1": "f03037ca7bad1e3eb7f4a63fa6084a8baabd5ba30d3c239a9a7f35705d873e26"}
# Checkout folders that never ship, at any depth and inside packaged archives.
PRIVATE_FOLDERS = {"site", "projects", "agent", "evidence", "out", "dist", ".git", ".venv", ".local"}
# Local secret files never ship anywhere in a distribution.
PRIVATE_NAMES = re.compile(r"(?i)^\.env(?:\.|$)")
SOURCE_ROOTS = {"PKG-INFO", "pyproject.toml", "pyproject.toml.orig", "src", *LICENSE_FILES}
# A user's home on Windows, Linux or macOS. Placeholders such as C:\Users\<name>, the shared
# and public profiles and macOS's /Users/Shared engine locations are allowed.
LOCAL_PATH = re.compile(
    r"(?i)(?<![a-z0-9])[a-z]:[\\/]{1,2}(?:users|documents and settings)[\\/]{1,2}"
    r"(?!(?:public|default|all users)\b)[^\\/\s\"'<>|*?%$]"
    r"|(?<![\w.~:-])/(?:home|users)/(?!shared\b)[a-z0-9_]")


def _distribution_files(path):
    """Read a wheel or source archive: files, metadata name, license folder, package prefix and roots."""
    if path.name.endswith(".tar.gz"):
        files = {}
        with tarfile.open(path) as archive:
            for member in archive:
                if not (member.isfile() or member.isdir()):
                    raise RuntimeError(f"{path.name}: unexpected link or device {member.name}")
                if member.isfile():
                    if member.name in files:
                        raise RuntimeError(f"{path.name}: duplicate entry {member.name}")
                    files[member.name] = archive.extractfile(member).read()
        tops = {PurePosixPath(name).parts[0] for name in files}
        if len(tops) != 1:
            raise RuntimeError(f"{path.name}: expected one top-level folder, got {sorted(tops)}")
        top, = tops
        files = {name[len(top) + 1:]: data for name, data in files.items()}
        # The package description is one file, never a directory of additional sources.
        if any(name.startswith("PYPI.md/") for name in files):
            raise RuntimeError(f"{path.name}: expected PYPI.md to be a file")
        return files, "PKG-INFO", "", "src/", SOURCE_ROOTS | {"PYPI.md"}
    with ZipFile(path) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        if len(set(names)) != len(names):
            raise RuntimeError(f"{path.name}: duplicate entry")
        files = {name: archive.read(name) for name in names}
    info = {PurePosixPath(name).parts[0] for name in files} - {"greenware"}
    if len(info) != 1 or not next(iter(info)).endswith(".dist-info"):
        raise RuntimeError(f"{path.name}: unexpected top-level entries {sorted(info)}")
    info, = info
    return files, f"{info}/METADATA", f"{info}/licenses/", "", {"greenware", info}


def _nested(name, data):
    """Yield this member and, recursively, each file inside a packaged ZIP or npm archive."""
    yield name, data
    if name.lower().endswith(".zip"):
        with ZipFile(BytesIO(data)) as archive:
            for inner in archive.namelist():
                if not inner.endswith("/"):
                    yield from _nested(f"{name}!{inner}", archive.read(inner))
    elif name.lower().endswith((".tgz", ".tar.gz")):
        with tarfile.open(fileobj=BytesIO(data)) as archive:
            for member in archive:
                if member.isfile():
                    yield from _nested(f"{name}!{member.name}", archive.extractfile(member).read())


def _scan_local(label, data):
    """Refuse build-host paths and any user's home folder, in UTF-8 or UTF-16 text, without printing them."""
    lowered = data.lower()
    for kind, path in reversed(list(_build_paths())):
        for separator in ("/", "\\"):
            for encoding in ("utf-8", "utf-16-le"):
                if (path + separator).encode(encoding).lower() in lowered:
                    raise RuntimeError(f"Embedded local {kind} path in {label}")
    for text in (data.decode("latin-1"), data.decode("utf-16-le", "ignore"), data[1:].decode("utf-16-le", "ignore")):
        if LOCAL_PATH.search(text):
            raise RuntimeError(f"Embedded absolute user path in {label}")


def _check_license_metadata(raw, label):
    message = BytesParser(policy=policy.default).parsebytes(raw)
    version = str(message.get("Metadata-Version", "0"))
    if tuple(int(part) for part in version.split(".")) < (2, 4):
        raise RuntimeError(f"{label}: Metadata-Version {version} cannot carry a License-Expression")
    expression = [str(value) for value in message.get_all("License-Expression", [])]
    if expression != [LICENSE_EXPRESSION]:
        raise RuntimeError(f"{label}: License-Expression must be {LICENSE_EXPRESSION}, got {expression}")
    if message.get_all("License") or any(str(c).startswith("License ::") for c in message.get_all("Classifier", [])):
        raise RuntimeError(f"{label}: a legacy License field or classifier conflicts with License-Expression")
    entries = [str(value) for value in message.get_all("License-File", [])]
    if sorted(entries) != sorted(LICENSE_FILES):
        raise RuntimeError(f"{label}: License-File entries {entries} differ from {list(LICENSE_FILES)}")


def _check_license_texts(files, folder, label):
    if folder:
        extra = {name for name in files if name.startswith(folder)} - {folder + name for name in LICENSE_FILES}
        if extra:
            raise RuntimeError(f"{label}: unlisted license text {sorted(extra)}")
    for name in LICENSE_FILES:
        data = files.get(folder + name)
        if data is None:
            raise RuntimeError(f"{label}: missing license text {name}")
        text = data.replace(b"\r\n", b"\n")
        if text != (ROOT / name).read_bytes().replace(b"\r\n", b"\n"):
            raise RuntimeError(f"{label}: license text {name} differs from the checkout")
        if name in PINNED_LICENSES and sha256(text).hexdigest() != PINNED_LICENSES[name]:
            raise RuntimeError(f"{label}: license text {name} differs from the reviewed text")
        for phrase in NOTICE_PHRASES.get(name, ()):
            if phrase.encode() not in text:
                raise RuntimeError(f"{label}: license text {name} no longer mentions {phrase}")


def _check_third_party(files, package, label):
    lock = json.loads((ROOT / "package-lock.json").read_bytes())["packages"]
    notices = package + "greenware/notices/"
    if notices + "native.md" not in files or notices + "native.zip" not in files:
        raise RuntimeError(f"{label}: missing native notice index or archive")
    try:
        verify_native_notices(files[notices + "native.md"], files[notices + "native.zip"])
    except (BadZipFile, KeyError, ValueError) as error:
        raise RuntimeError(f"{label}: invalid native notices: {error}") from error
    try:
        verify_search_model(files[package + "greenware/examples/blink.zip"])
    except (BadZipFile, KeyError, ValueError) as error:
        raise RuntimeError(f"{label}: invalid search model or notice: {error}") from error
    resources = files.get(package + "greenware/engine-resources.zip")
    if resources is None:
        raise RuntimeError(f"{label}: missing engine-resources.zip")
    with ZipFile(BytesIO(resources)) as helpers:
        names = set(helpers.namelist())
        for filename in ("LICENSE", "NOTICE"):
            expected_text = (ROOT / filename).read_bytes().replace(b"\r\n", b"\n")
            if helpers.namelist().count(filename) != 1 or helpers.read(filename) != expected_text:
                raise RuntimeError(f"{label}: helper {filename} missing, duplicated or altered")
        addon = "importers/greenware-blender/greenware_blender/"
        for member in ("COPYING", "NOTICE", "LICENSE-APACHE", "__init__.py"):
            path = addon + member
            source = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
            if helpers.namelist().count(path) != 1 or helpers.read(path) != source:
                raise RuntimeError(f"{label}: Blender {member} missing, duplicated or altered")
        if helpers.read(addon + "COPYING") != (ROOT / "GPL-3.0.txt").read_bytes().replace(b"\r\n", b"\n"):
            raise RuntimeError(f"{label}: Blender COPYING differs from the distribution license")
        if b"SPDX-License-Identifier: GPL-3.0-or-later" not in helpers.read(addon + "__init__.py"):
            raise RuntimeError(f"{label}: Blender source is missing the license identifier")
        name, expected = EARCUT_NOTICE
        if name not in names or sha256(helpers.read(name)).hexdigest() != expected:
            raise RuntimeError(f"{label}: the Mapbox Earcut notice in engine-resources.zip is missing or altered")
        version = lock["node_modules/three"]["version"]
        if version not in THREE_LICENSES:
            raise RuntimeError(f"Review the three.js {version} license and record its digest")
        three = "node_modules/three/LICENSE"
        if three not in names or sha256(helpers.read(three)).hexdigest() != THREE_LICENSES[version]:
            raise RuntimeError(f"{label}: the three.js license in engine-resources.zip is missing or altered")
    version = lock["node_modules/meshoptimizer"]["version"]
    if version not in MESHOPT_LICENSES:
        raise RuntimeError(f"Review the meshoptimizer {version} license and record its digest")
    archive = files.get(f"{package}greenware/levels/meshoptimizer-{version}.tgz")
    if archive is None:
        raise RuntimeError(f"{label}: missing meshoptimizer archive")
    with tarfile.open(fileobj=BytesIO(archive)) as npm:
        try:
            text = npm.extractfile("package/LICENSE.md").read()
        except KeyError:
            text = b""
    if sha256(text).hexdigest() != MESHOPT_LICENSES[version]:
        raise RuntimeError(f"{label}: the meshoptimizer license is missing or altered")


def verify_notices(path):
    """Check one sdist or wheel: license metadata and texts, bundled notices and no private material."""
    path = Path(path)
    label = path.name
    files, metadata, folder, package, roots = _distribution_files(path)
    unexpected = {PurePosixPath(name).parts[0] for name in files} - roots
    if unexpected:
        raise RuntimeError(f"{label}: unexpected top-level entries {sorted(unexpected)}")
    if metadata not in files:
        raise RuntimeError(f"{label}: missing {metadata}")
    _check_license_metadata(files[metadata], label)
    _check_license_texts(files, folder, label)
    _check_third_party(files, package, label)
    count = 0
    for name, data in files.items():
        for inner, payload in _nested(name, data):
            count += 1
            segments = [PurePosixPath(segment).parts for segment in inner.split("!")]
            folders = {part.casefold() for parts in segments for part in parts[:-1]}
            if folders & PRIVATE_FOLDERS:
                raise RuntimeError(f"{label}: private folder {sorted(folders & PRIVATE_FOLDERS)} in {inner}")
            private_names = [part for parts in segments for part in parts if PRIVATE_NAMES.search(part)]
            if private_names:
                raise RuntimeError(f"{label}: private file or folder {private_names} in {inner}")
            _scan_local(f"{label}: {inner}", payload)
    print(f"{label}: {LICENSE_EXPRESSION} with {len(LICENSE_FILES)} license files; native, Three.js, Earcut and "
          f"meshoptimizer notices verified; {count} files and archive members free of private paths", flush=True)


def _verify_helpers(packed, lock):
    """Check the snapshot without requiring a separate JavaScript installation."""
    with ZipFile(BytesIO(packed)) as helpers:
        _check_delivery(helpers.namelist())
        if (ROOT / ".git").exists():
            paths = subprocess.check_output(["git", "ls-files", "-z", "--", "importers"], cwd=ROOT)
            wanted = set(paths.decode().split("\0")) - {""}
        else:
            # Qualification also runs on a git archive sent to the Linux host.
            wanted = {p.relative_to(ROOT).as_posix() for p in (ROOT / "importers").rglob("*")
                      if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
        if not wanted:
            raise RuntimeError("Cannot verify helper sources without importers/")
        wanted.update(("LICENSE", "NOTICE"))
        wanted.update(f"node_modules/three/{name}" for name in THREE)
        names = set(helpers.namelist())
        if wanted != names or len(helpers.namelist()) != len(names):
            raise RuntimeError(f"Invalid helper list: missing {sorted(wanted - names)}, "
                               f"extra {sorted(names - wanted)} or duplicate. Refresh with scripts/pack_engine_resources.py")
        _check_paths(helpers)
        three = json.loads(helpers.read("node_modules/three/package.json"))
        if three["version"] != lock["node_modules/three"]["version"]:
            raise RuntimeError("The three.js snapshot differs from package-lock.json")
        for name in helpers.namelist():
            if name in {"LICENSE", "NOTICE"} or name.startswith("importers/"):
                path = ROOT / name
                data = path.read_bytes() if path.is_file() else None
                if data is None or helpers.read(name) not in (data, data.replace(b"\r\n", b"\n")):
                    raise RuntimeError(f"Stale helper {name}. Refresh with scripts/pack_engine_resources.py")


def verify_plain(plain, source):
    """Validate the distributable Python fallback, including its source archive."""
    workshops = "greenware/examples/workshops.zip"
    with tarfile.open(source) as archive:
        _check_delivery(archive.getnames())
        snapshots = [member for member in archive if member.isfile() and member.name.endswith("/" + workshops)]
        if len(snapshots) != 1:
            raise RuntimeError("Source distribution needs one example snapshot")
        snapshot = archive.extractfile(snapshots[0]).read()
    with ZipFile(plain) as wheel:
        _check_delivery(wheel.namelist())
        _check_paths(wheel)
        if parse_wheel_filename(plain.name)[3] != parse_tag("py3-none-any"):
            raise RuntimeError(f"Expected a platform-independent Python wheel, got {plain.name}")
        package = ROOT / "src/greenware"
        required = {
            "greenware/examples/__init__.py",
            "greenware/examples/cli.py",
            "greenware/examples/meaning.py",
            "greenware/examples/blink.zip",
            workshops,
            "greenware/engine-resources.zip",
            "greenware/ops/mcp.py",
            "greenware/ops/cli.py",
            "greenware/optimize/__init__.py",
            "greenware/optimize/__main__.py",
            "greenware/optimize/images.py",
            "greenware/optimize/glb.py",
            "greenware/unreal_probe/GreenwareSkinProbe/GreenwareSkinProbe.uplugin",
            *(p.relative_to(package.parent).as_posix() for p in (package / "guide/skills").rglob("*.md")),
            *(p.relative_to(package.parent).as_posix()
              for p in (package / "unreal_probe/GreenwareSkinProbe/Source").rglob("*") if p.is_file()),
        }
        missing = required.difference(wheel.namelist())
        if missing:
            raise RuntimeError(f"Python wheel missing {sorted(missing)}")
        if wheel.read(workshops) != snapshot:
            raise RuntimeError("Source and wheel example snapshots differ")
        verify_examples(snapshot, ROOT)
        with ZipFile(BytesIO(snapshot)) as examples:
            _check_delivery(examples.namelist())
            _check_paths(examples)
        packages = json.loads((ROOT / "package-lock.json").read_bytes())["packages"]
        _verify_helpers(wheel.read("greenware/engine-resources.zip"), packages)
        meshopt = packages["node_modules/meshoptimizer"]
        digest = b64decode(meshopt["integrity"].removeprefix("sha512-"))
        if sha512(wheel.read(f"greenware/levels/meshoptimizer-{meshopt['version']}.tgz")).digest() != digest:
            raise RuntimeError("Python wheel meshoptimizer archive differs from package-lock.json")


def verify_wheels(plain, native):
    with ZipFile(plain) as python_wheel, ZipFile(native) as native_wheel:
        def payload(wheel):
            return {name for name in wheel.namelist() if name.startswith("greenware/")
                    and not name.endswith("/")}

        python_files, native_files = payload(python_wheel), payload(native_wheel)
        missing = python_files - native_files
        changed = {name for name in python_files & native_files
                   if python_wheel.read(name) != native_wheel.read(name)}
        extra = native_files - python_files
        expected = "greenware/_native_core.pyd" if sys.platform == "win32" else "greenware/_native_core.abi3.so"
        _check_delivery(native_wheel.namelist(), expected)
        _check_paths(native_wheel)
        if missing or changed or extra != {expected}:
            raise RuntimeError(f"Wheel files differ: missing={sorted(missing)}, changed={sorted(changed)}, "
                               f"extra={sorted(extra)}, expected extra={expected}")
        if any(name.startswith("greenware/_native_core") for name in python_files):
            raise RuntimeError("The plain wheel contains a local copy of the native module")

        def metadata(wheel, filename):
            path, = [name for name in wheel.namelist() if name.endswith(f".dist-info/{filename}")]
            return wheel.read(path)

        parser = BytesParser(policy=policy.default)
        python_metadata = parser.parsebytes(metadata(python_wheel, "METADATA"))
        native_metadata = parser.parsebytes(metadata(native_wheel, "METADATA"))
        for field in ("Name", "Version", "Summary", "Requires-Python", "Requires-Dist", "Classifier"):
            if sorted(python_metadata.get_all(field, [])) != sorted(native_metadata.get_all(field, [])):
                # Requires-Dist format differs between packaging backends; compare parsed requirements.
                if field == "Requires-Dist":
                    if ({Requirement(line) for line in python_metadata.get_all(field, [])}
                            == {Requirement(line) for line in native_metadata.get_all(field, [])}):
                        continue
                raise RuntimeError(f"Wheel metadata differs in {field}")
        if python_metadata.get_payload().strip() != native_metadata.get_payload().strip():
            raise RuntimeError("Wheel descriptions differ")
        def entry_points(wheel):
            config = ConfigParser(interpolation=None)
            config.optionxform = str
            config.read_string(metadata(wheel, "entry_points.txt").decode())
            return {section: dict(config[section]) for section in config.sections()}

        if entry_points(python_wheel) != entry_points(native_wheel):
            raise RuntimeError("Wheel entry points differ")
        tags = parser.parsebytes(metadata(native_wheel, "WHEEL")).get_all("Tag", [])
        verify_tags(native.name, tags)
        print(f"{len(python_files)} plain package files retained byte for byte. Native tags: {', '.join(tags)}",
              flush=True)


def build_wheels(work: Path, *, python_only=False):
    """Build the same local artifacts for delivery and for the native qualification."""
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("Preparing Greenware wheels requires uv on PATH")
    maturin = shutil.which("maturin")
    if not python_only and not maturin:
        raise SystemExit("Preparing a native wheel requires maturin on PATH")
    plain, native = work / "plain", work / "native"
    run("plain source and wheel", [uv, "build", "--sdist", "--wheel", "--out-dir", plain])
    source, = plain.glob("*.tar.gz")
    python_wheel = wheel_in(plain)
    verify_plain(python_wheel, source)
    for artifact in (source, python_wheel):
        verify_notices(artifact)
    wheels = [python_wheel]
    if not python_only:
        run("native wheel", [maturin, "build", "--release", "--locked", "--interpreter", sys.executable,
                             "--out", native, "--target-dir", ROOT / "out/rust-target"], env=_native_build_env())
        native_wheel = wheel_in(native)
        verify_wheels(python_wheel, native_wheel)
        verify_notices(native_wheel)
        wheels.append(native_wheel)
    return wheels, source


def prepare_env(uv, directory, version):
    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(directory)}
    env.pop("VIRTUAL_ENV", None)
    run(f"set up Python {version}", [uv, "sync", "--locked", "--all-groups", "--no-install-project",
                                      "--python", version], env=env)
    return directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def main():
    if sys.platform not in ("win32", "linux", "darwin"):
        raise SystemExit("The native wheel check supports Windows, Linux and macOS")
    uv = shutil.which("uv")
    maturin = shutil.which("maturin")
    if not uv or not maturin:
        raise SystemExit("The native wheel check requires uv and maturin on PATH")

    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="check-native-", dir=out) as work:
        work = Path(work)
        (_, native_wheel), source = build_wheels(work)

        tests = [str(ROOT / test) for test in TESTS]
        clean_env = os.environ.copy()
        clean_env.pop("PYTHONPATH", None)
        # The native stage keeps the three-route comparison, as the gate does.
        clean_env["GREENWARE_ALL_ROUTES"] = "1"
        # uv is invoked by absolute path. Hide the Rust toolchain during source installation.
        no_rust = {**clean_env, "PATH": str(work), "RUSTUP_TOOLCHAIN": "greenware-no-toolchain"}
        if any(shutil.which(tool, path=no_rust["PATH"]) for tool in ("cargo", "rustc")):
            raise RuntimeError("The source fallback check needs Rust removed from PATH")
        versions = ("3.13", "3.12", "3.11")
        pythons = {version: prepare_env(uv, work / f"venv-{version}", version) for version in versions}
        per_version = max(2, (os.cpu_count() or 6) // len(versions))

        def check_version(version: str) -> None:
            python = pythons[version]
            run_dir = work / f"run-{version}"
            run_dir.mkdir()
            run(f"install native wheel for Python {version}",
                [uv, "pip", "install", "--python", python, "--no-deps", native_wheel])
            run(f"confirm installed wheel (Python {version})", [python, "-I", "-c",
                "from pathlib import Path; import sys, greenware; "
                "assert Path(greenware.__file__).is_relative_to(sys.prefix); print(sys.version)"],
                env=clean_env, cwd=run_dir)
            for mode in ("1", "0"):
                env = {**clean_env, "GREENWARE_NATIVE": mode, "GREENWARE_REQUIRE_NATIVE": "1"}
                run(f"Python {version}, GREENWARE_NATIVE={mode}",
                    [python, "-I", "-m", "pytest", "-q", "-n", str(per_version), "--dist", "worksteal", *tests],
                    env=env, cwd=run_dir)
            # A fresh URL for each source archive forces a local rebuild while an offline
            # builder can still use its cached uv_build backend.
            fresh_source = work / f"source-{version}" / source.name
            fresh_source.parent.mkdir()
            shutil.copyfile(source, fresh_source)
            run(f"install from source without Rust for Python {version}",
                [uv, "pip", "install", "--python", python, "--no-deps", "--reinstall",
                 "--no-binary", "greenware", fresh_source], env=no_rust)
            env = {**clean_env, "GREENWARE_NATIVE": "1"}
            env.pop("GREENWARE_REQUIRE_NATIVE", None)
            run(f"confirm source installation uses the Python twin (Python {version})", [python, "-I", "-c",
                "import greenware._native as native; "
                "assert native.capabilities() == {'available': False, 'active': False, 'functions': []}"],
                env=env, cwd=run_dir)
            with_fallback = [f"{ROOT}/tests/test_native_twins.py::"
                             "test_discover_capabilities_matches_the_active_switch_on_every_route", *tests[1:]]
            run(f"Python {version}, missing native module",
                [python, "-I", "-m", "pytest", "-q", "-n", str(per_version), "--dist", "worksteal", *with_fallback],
                env=env, cwd=run_dir)

        with ThreadPoolExecutor(max_workers=len(versions)) as pool:
            futures = [pool.submit(check_version, version) for version in versions]
            for fut in futures:
                fut.result()


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notices", nargs="+", type=Path, metavar="ARTIFACT",
                        help="only check the license metadata, notices and private paths of built sdists and wheels")
    args = parser.parse_args(argv)
    if not args.notices:
        main()
        return
    for artifact in args.notices:
        try:
            verify_notices(artifact)
        except (BadZipFile, OSError, RuntimeError, tarfile.TarError) as error:
            raise SystemExit(f"{artifact.name}: {error}") from error


if __name__ == "__main__":
    cli()
