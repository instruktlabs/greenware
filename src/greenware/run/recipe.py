"""Describe the inputs of a native build. Native Python can also observe unreported host state."""
from __future__ import annotations

import hashlib
import re
import sys
import tomllib
from contextlib import contextmanager
from functools import lru_cache
from importlib import metadata
from importlib.machinery import SourceFileLoader
from pathlib import Path, PurePosixPath, PureWindowsPath

from greenware import __version__
from greenware.errors import GreenwareError


def _local_module(path: Path, directory: Path) -> bool:
    return path.is_relative_to(directory) and not any(
        path.is_relative_to(prefix) for prefix in (sys.prefix, sys.base_prefix, Path(__file__).resolve().parents[1])
    )


def _helper_key(path: Path, helper_dirs: tuple[Path, ...]) -> str | None:
    """If `path` lies inside a declared workspace helper directory, return its bundle-relative `_helpers/...` key."""
    if any(path.is_relative_to(prefix) for prefix in (sys.prefix, sys.base_prefix, Path(__file__).resolve().parents[1])):
        return None
    for hdir in helper_dirs:
        if path.is_relative_to(hdir):
            return "_helpers/" + path.relative_to(hdir).as_posix()
    return None


@contextmanager
def observe_local_sources(program: Path, helper_dirs: tuple[Path, ...] = ()):
    """Capture the exact sibling and declared shared helper Python sources executed, bypassing stale bytecode.

    This hook is scoped to the disposable author process. Installed packages keep their normal loader.
    """
    captured = {}
    original = SourceFileLoader.get_code
    directory = program.parent.resolve()
    hdirs = tuple(Path(h).resolve() for h in helper_dirs)

    def get_code(loader, fullname):
        path = Path(loader.get_filename(fullname)).resolve()
        if _local_module(path, directory):
            name = path.relative_to(directory).as_posix()
        elif (hkey := _helper_key(path, hdirs)) is not None:
            name = hkey
        else:
            return original(loader, fullname)
        data = loader.get_data(str(path))
        digest = hashlib.sha256(data).hexdigest()
        if captured.setdefault(name, digest) != digest:
            raise ValueError(f"local source {name} changed during execution")
        return loader.source_to_code(data, str(path))

    SourceFileLoader.get_code = get_code
    try:
        yield captured
    finally:
        SourceFileLoader.get_code = original


def imported_inputs(program: Path, previously_loaded: set[str], helper_dirs: tuple[Path, ...] = ()) -> tuple[list[str], list[str]]:
    """Observe loaded Python modules after build(), including relative, shared helper, and dynamic imports."""
    directory = program.parent.resolve()
    hdirs = tuple(Path(h).resolve() for h in helper_dirs)
    sources, external = set(), set()
    for name, module in sys.modules.copy().items():
        top = name.partition(".")[0]
        if name in previously_loaded or top in {"greenware", "greenware_program", "__main__"}:
            continue
        origin = vars(module).get("__file__") if module is not None else None
        if not isinstance(origin, str) or not origin or origin.startswith("<"):
            continue
        path = Path(origin).resolve()
        if _local_module(path, directory):
            if path != program and path.is_file():
                sources.add(path.relative_to(directory).as_posix())
        elif (hkey := _helper_key(path, hdirs)) is not None:
            if path.is_file():
                sources.add(hkey)
        elif top not in sys.stdlib_module_names:
            # CPython generates a platform-specific table that its fixed stdlib
            # name list cannot enumerate. Keep similarly named third-party files.
            stdlib = getattr(sys, "_stdlib_dir", None)
            if (name.startswith("_sysconfigdata_") and stdlib and path.name == name + ".py"
                    and path.parent == Path(stdlib).resolve()):
                continue
            external.add(top)
    return sorted(sources), sorted(external)


@lru_cache(maxsize=1)
def _base_installed_roots() -> frozenset[Path]:
    import site
    import sysconfig

    return frozenset(Path(p).resolve() for p in (sys.prefix, sys.base_prefix, *sysconfig.get_paths().values(),
                                                 *site.getsitepackages(), site.getusersitepackages()) if p)


def outside_modules(names) -> list[str]:
    """Which of these top-level modules are an author's own helpers, reached through sys.path from outside the
    program's folder. Left out: what a distribution provides, and any file in a folder packages are installed to.
    A package may load compiled pieces under names no distribution lists (SciPy does), and a locked program's
    packages are in a folder of their own."""
    base = _base_installed_roots()
    extra = {Path(p).resolve() for p in sys.path if p and not any(Path(p).resolve().is_relative_to(b) for b in base)
             and any(Path(p).glob("*.dist-info"))}
    installed = base | extra if extra else base
    found = set()
    for name, module in sys.modules.copy().items():
        top = name.partition(".")[0]
        origin = vars(module).get("__file__") if top in names and module is not None else None
        if isinstance(origin, str) and origin and not origin.startswith("<"):
            path = Path(origin).resolve()
            if not any(path.is_relative_to(place) for place in installed):
                found.add(top)
    return sorted(found - _module_distributions().keys()) if found else []


def _error(message: str) -> GreenwareError:
    return GreenwareError("BAD_RECIPE", message, "check the script metadata and relative input files")


def _script_metadata(source: str) -> dict:
    blocks = re.findall(r"^# /// script\n((?:^#(?: [^\n]*)?\n)*?)^# ///$", source, re.MULTILINE)
    if not blocks:
        if re.search(r"^# /// script$", source, re.MULTILINE):
            raise _error("the inline script metadata block is incomplete")
        return {}
    if len(blocks) != 1:
        raise _error("the program has more than one inline script metadata block")
    text = "\n".join(line[2:] for line in blocks[0].splitlines())
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise _error(f"the inline script metadata is invalid: {exc}") from exc


def _local_input(directory: Path, name: str) -> bytes:
    relative = PurePosixPath(name)
    if (not name or "\\" in name or relative.is_absolute() or PureWindowsPath(name).drive
            or ".." in relative.parts or relative.as_posix() != name):
        raise _error(f"input {name!r} must be a relative file inside the program directory")
    path = (directory / name).resolve()
    if not path.is_relative_to(directory) or not path.is_file():
        raise _error(f"input {name!r} is missing or outside the program directory")
    return path.read_bytes()


def _source_digest(name: str, data: bytes, *, scene: bool = False) -> str:
    """The digest of a local input, as a source id covers it. Among a `scene`'s inputs are its assets' programs, and a
    byte-order mark on a program changes no id."""
    if scene and name.endswith(".gw.py"):
        from greenware.bundle.ids import normalise_text

        data = normalise_text(data.decode("utf-8", errors="replace")).encode("utf-8")
    if name.endswith(".py"):
        data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def source_of(entry: str, text: bytes, params: dict, files: dict[str, bytes]) -> str:
    """The source id of a program with its parameters and the files its recipe lists."""
    from greenware.bundle.ids import source_id

    digests = {name: _source_digest(name, data) for name, data in files.items() if name != entry + ".lock"}
    return source_id(text.decode("utf-8"), params, digests)


@lru_cache(maxsize=1)
def _compiler_digest() -> str:
    """Version a development checkout too, where several compiler revisions share a package version."""
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256(b"greenware-implementation-1\0")
    sources = [*root.rglob("*.py"), *root.rglob("*.wgsl")]
    for path in sorted(sources, key=lambda path: path.as_posix()):
        name = path.relative_to(root).as_posix()
        canonical = path.read_text(encoding="utf-8").encode("utf-8")
        h.update(name.encode("utf-8") + b"\0" + hashlib.sha256(canonical).hexdigest().encode("ascii"))
    return h.hexdigest()


@lru_cache(maxsize=1)
def _module_distributions() -> dict[str, list[str]]:
    return metadata.packages_distributions()


def declared_inputs(program: Path, source: str) -> tuple[dict, dict[str, bytes]]:
    """Snapshot declared data and the adjacent uv lock before executing the program."""
    script = _script_metadata(source)
    try:
        declared = script.get("tool", {}).get("greenware", {}).get("inputs", [])
    except AttributeError as exc:
        raise _error("tool.greenware must be a TOML table") from exc
    if not isinstance(declared, list) or not all(isinstance(n, str) for n in declared):
        raise _error("tool.greenware.inputs must be a list of relative filenames")
    names = set(declared)
    names.discard(program.name)
    from greenware.run import remix

    parent = remix.member(source)
    if parent:
        names.add(parent)
    lock = program.name + ".lock"
    if (program.parent / lock).is_file():
        names.add(lock)
    inputs = {name: _local_input(program.parent, name) for name in sorted(names)}
    if parent:
        remix.origin(source, inputs)
    return script, inputs


def _distribution_installed(name: str) -> bool:
    try:
        metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return False
    return True


def require_declared_packages(script: dict) -> None:
    """Refuse a program that declares a package this Python does not have, before the program runs.

    Only the distribution name is checked, never the version. importlib.metadata finds a name written in any
    spelling (PEP 503 normalisation), so `Pillow`, `pillow` and `pydantic_core` all count. A requirement whose
    environment marker rules this computer out is passed over.
    """
    from packaging.requirements import InvalidRequirement, Requirement  # FastMCP brings it

    requirements = script.get("dependencies", [])
    if not isinstance(requirements, list) or not all(isinstance(r, str) for r in requirements):
        raise _error("dependencies in the inline script metadata must be a list of requirement strings")
    missing: dict[str, str] = {}  # each package's name: the requirement as the program gives it
    addressed = False
    for requirement in requirements:
        try:
            parsed = Requirement(requirement)
        except InvalidRequirement:
            raise _error(f"the dependency {requirement!r} does not start with a package name, or is not written as "
                         "one, such as 'scipy' or 'scipy>=1.16'") from None
        if parsed.marker is not None and not parsed.marker.evaluate():
            continue
        name = re.sub(r"[-_.]+", "-", parsed.name).lower()
        if name not in missing and not _distribution_installed(name):
            parsed.marker = None
            # An address or an odd version is the program's own text: it is never put in a command to run.
            missing[name] = str(parsed)
            addressed |= not re.fullmatch(r"[A-Za-z0-9._\-\[\],<>=!~*+ ]+", missing[name])
    if missing:
        listed = ", ".join(missing)
        wanted = " ".join(f'"{requirement}"' for requirement in missing.values())
        how = (f"as the program's script metadata asks, once you have read and trust it, for the Python at {sys.executable}"
               if addressed else f'for the Python Greenware runs on, with `uv pip install --python "{sys.executable}" '
                                 f'{wanted}`')
        raise GreenwareError(
            "MISSING_PACKAGE",
            f"the program declares {'a package' if len(missing) == 1 else 'packages'} that "
            f"{'is' if len(missing) == 1 else 'are'} not installed here: {listed}",
            f"install {'it' if len(missing) == 1 else 'them'} {how}, "
            "or take the name out of the dependencies in the program's script metadata, and build again")


def _recipe_id(recipe: dict) -> str:
    from greenware.bundle.ids import canonical_json

    body = {key: value for key, value in recipe.items() if key != "id"}
    return hashlib.sha256(b"greenware-recipe-1\0" + canonical_json(body)).hexdigest()


def recipe_matches(recipe, *, entry: str, source: str | None, merge: str) -> bool:
    """Check a recorded recipe's identity against the bundle metadata that names it."""
    return (isinstance(recipe, dict) and recipe.get("schema") == "recipe-1"
            and recipe.get("entry") == entry and recipe.get("source") == source
            and recipe.get("merge", "material") == merge and recipe.get("id") == _recipe_id(recipe))


def _helper_input(directory: Path, name: str, helper_dirs: tuple[Path, ...]) -> bytes:
    """Read a local input or a declared shared helper (`_helpers/<relpath>`)."""
    if name.startswith("_helpers/"):
        rel_name = name.removeprefix("_helpers/")
        relative = PurePosixPath(rel_name)
        if (not rel_name or "\\" in rel_name or relative.is_absolute() or PureWindowsPath(rel_name).drive
                or ".." in relative.parts or relative.as_posix() != rel_name):
            raise _error(f"helper input {name!r} must be a relative path")
        local_bundle = (directory / "_helpers" / rel_name).resolve()
        if local_bundle.is_relative_to(directory) and local_bundle.is_file():
            return local_bundle.read_bytes()
        for hdir in helper_dirs:
            hroot = Path(hdir).resolve()
            cand = (hroot / rel_name).resolve()
            if cand.is_relative_to(hroot) and cand.is_file():
                return cand.read_bytes()
        raise _error(f"shared helper {name!r} is missing from declared helper folders")
    return _local_input(directory, name)


def capture_recipe(program: Path, source: str, params: dict, modules: list[str], external: list[str],
                   observed: dict[str, str], script: dict, declared: dict[str, bytes], *, merge: str = "material",
                   used: tuple[str, ...] = (), unwrapped: bool = False, runtime: dict | None = None,
                   helper_dirs: tuple[Path, ...] = ()):
    """Package local module bytes, declared shared helpers, declared data and the adjacent uv script lock. `used` names the
    optional packages the build draws with (including libigl for smooth skin weights), whose versions the recipe records."""
    from greenware.bundle.ids import source_id

    lock = program.name + ".lock"
    names = (set(modules) | set(declared) | set(observed)) - {program.name}
    inputs = {name: _helper_input(program.parent, name, helper_dirs) for name in sorted(names)}
    if any(inputs[name] != data for name, data in declared.items()):
        raise GreenwareError("SOURCE_CHANGED", "a declared input changed during the build", "retry the build")
    file_hashes = {n: hashlib.sha256(b).hexdigest() for n, b in inputs.items()}
    for name, digest in observed.items():
        current = (hashlib.sha256(program.read_bytes()).hexdigest() if name == program.name else file_hashes[name])
        if current != digest:
            raise GreenwareError("SOURCE_CHANGED", f"{name} changed during the build", "retry the build")
    source_hash = source_id(source, params, {n: _source_digest(n, b) for n, b in inputs.items() if n != lock})
    packages = {"numpy", "pydantic", "pydantic-core", "wgpu", "pillow", *used}
    if unwrapped and _distribution_installed("xatlas"):  # it makes the UVs, so its version is part of the recipe
        packages.add("xatlas")
    unlocated = []
    if external and runtime is None:
        distributions = _module_distributions()
        for name in external:
            provided_by = distributions.get(name, [])
            if provided_by:
                packages.update(provided_by)
            else:
                unlocated.append(name)
    recipe = {
        "schema": "recipe-1",
        "mode": "native-observed",
        "entry": program.name,
        "source": source_hash,
        "params": params,
        "files": file_hashes,
        "requirements": script.get("dependencies", []),
        "requires_python": script.get("requires-python"),
        "lock": lock if lock in inputs else None,
        "toolchain": {
            "greenware": __version__, "implementation": _compiler_digest(),
            "python": ".".join(map(str, sys.version_info[:3])), "interpreter": sys.implementation.name,
            "packages": {name: metadata.version(name) for name in sorted(packages)},
        },
        "unresolved_modules": unlocated,
    }
    if runtime is not None:
        # The toolchain above draws the record. Do not report the host's versions as
        # the packages imported by a separate interpreter or the locked program.
        recipe["mode"] = runtime["mode"]
        recipe["author_runtime"] = runtime
        recipe["author_modules"] = sorted(set(external))
    if merge == "group":
        recipe["merge"] = merge
    recipe["id"] = _recipe_id(recipe)
    return recipe, inputs


def scene_recipe(own: dict, inputs: dict[str, bytes], text: str, ran: list[tuple[str, bytes, dict, dict[str, bytes]]]):
    """A scene's recipe, from its own program's (capture_recipe) and each of its assets' runs: the program's path, its
    bytes, its recipe and its inputs. Two programs of one text are one asset, and the files of both are kept. Returns
    the recipe; every file it lists, by its path from the scene's program, which a bundle of the scene would carry; and
    those the scene's source id covers: all but the locks."""
    from greenware.bundle.ids import scene_source_id

    files, locks = dict(inputs), {own["entry"] + ".lock"}
    assets: dict[str, dict] = {}  # by source id, in the order they are first placed
    for program, data, asset, needed in ran:
        assets.setdefault(asset["source"], {"program": program, "recipe": asset})
        folder = PurePosixPath(program).parent
        locks.add(program + ".lock")
        for name, held in {program: data, **{(folder / n).as_posix(): b for n, b in needed.items()}}.items():
            if files.setdefault(name, held) != held:
                raise GreenwareError("SOURCE_CHANGED", f"{name} changed during the build", "retry the build")
    covered = {name: data for name, data in files.items() if name not in locks}
    digests = {name: _source_digest(name, data, scene=True) for name, data in covered.items()}
    recipe = {key: value for key, value in own.items() if key != "id"} | {
        "schema": "scene-recipe-1",
        "source": scene_source_id(text, own["params"], digests, list(assets)),
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
        "assets": list(assets.values()),
    }
    recipe["id"] = _recipe_id(recipe)
    return recipe, files, covered
