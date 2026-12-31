"""Runs one program and writes its parts record, or a scene program's plan. Started by greenware.run.native, never imported."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace


def _env_helper_dirs() -> tuple[Path, ...]:
    raw = os.environ.get("GREENWARE_HELPER_DIRS", "")
    return tuple(Path(p).resolve() for p in raw.split(os.pathsep) if p)


def main(program: str, params_file: str, out: str) -> int:
    path = Path(program)
    from greenware.run.recipe import observe_local_sources

    hdirs = _env_helper_dirs()
    for d in reversed(hdirs):
        s = str(d)
        if s not in sys.path:
            sys.path.insert(1 if sys.path else 0, s)
    with observe_local_sources(path, hdirs) as observed:
        return _run(path, params_file, out, observed, set(sys.modules), helper_dirs=hdirs)


def standby() -> int:
    """Pre-import Greenware's core authoring modules in a fresh disposable process, then run exactly one program
    received as a JSON line on stdin and exit. Keeps full one-process-per-program isolation while overlapping
    Python/NumPy/Pydantic startup with the parent's work."""
    from greenware.run.recipe import observe_local_sources

    previously_loaded = set(sys.modules)
    # Pre-load the modules that every Asset/Scene program imports anyway, after capturing previously_loaded
    # so imported_inputs() reports the exact same external set as a cold child.
    import greenware.author.asset  # noqa: F401
    import greenware.author.scene  # noqa: F401
    import greenware.declare  # noqa: F401
    import greenware.errors  # noqa: F401

    line = sys.stdin.readline()
    if not line:
        return 0
    job = json.loads(line)
    base_cwd = os.getcwd()
    cwd = job["cwd"]
    os.chdir(cwd)
    helpers = [str(Path(h).resolve()) for h in job.get("helpers") or ()]
    hdirs = tuple(Path(h) for h in helpers)
    if sys.path and sys.path[0] in ("", base_cwd):
        sys.path[0] = cwd
        sys.path[1:1] = helpers
    else:
        sys.path[:0] = [cwd, *helpers]
    path = Path(job["program"])
    with observe_local_sources(path, hdirs) as observed:
        return _run(path, job["given"], job["out"], observed, previously_loaded, helper_dirs=hdirs)


def _run(path: Path, params_file: str, out: str, observed: dict[str, str], previously_loaded: set[str],
         baseline_external: list[str] = (), helper_dirs: tuple[Path, ...] = ()) -> int:
    try:
        spec = importlib.util.spec_from_file_location("greenware_program", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["greenware_program"] = module
        spec.loader.exec_module(module)
        if not callable(getattr(module, "build", None)):
            return _fail(out, "NO_BUILD", "the program has no build(p) function", "add def build(p): ... return asset")
        params = dict(getattr(module, "PARAMS", {}) or {})
        overrides = json.loads(Path(params_file).read_text(encoding="utf-8"))
        unknown = sorted(set(overrides) - set(params))
        if unknown:
            return _fail(out, "UNKNOWN_PARAM", f"unknown parameters: {', '.join(unknown)}",
                         "use only names in the program's PARAMS")
        from greenware.declare import resolve, spread_families
        from greenware.errors import GreenwareError as Refused

        try:  # declared parameters (MS-16): a value outside what one allows is refused, never clamped
            joined = spread_families(path.read_text(encoding="utf-8"), vars(module))
            params, declared = resolve(params, overrides, joined)
        except Refused as e:
            return _fail(out, e.code, e.message, e.next or "give each parameter a value its PARAMS allows")
        made = module.build(SimpleNamespace(**params))
        from greenware.author.asset import Asset
        from greenware.author.scene import Scene
        from greenware.run.recipe import imported_inputs, outside_modules

        later = None
        if isinstance(made, Scene):  # its assets' programs are the parent's to run, each in a process of its own
            record = made.to_record(params=params)
        elif isinstance(made, Asset):
            if made._has_functions():
                # The program's functions run as the record is made (M2-06), after the drawing it needs has loaded:
                # what loads while they run is the program's too, and Greenware's own drawing is not.
                modules, external = imported_inputs(path, previously_loaded, helper_dirs)
                from greenware.draw.functions import warm_up

                warm_up()
                later = set(sys.modules)
                # Left for the parent: a program stopped at its time limit after this was drawing for its functions.
                Path(out).with_suffix(".functions").write_text("", encoding="utf-8")
            from time import perf_counter

            started = perf_counter()
            from greenware.errors import GreenwareError

            try:
                record = made.to_record(source="", params=params)
            except GreenwareError as e:  # a refusal while the program's functions are called, in its own words
                return _fail(out, e.code, e.message, e.next or "change the program as the message says, then build again")
            if later is not None:
                record["_functions_s"] = perf_counter() - started  # drawing for the functions and calling them
            binary = made.binary_bytes()
            if binary:
                Path(out).with_suffix(".bin").write_bytes(binary)
        elif path.name.endswith(".scene.gw.py"):
            return _fail(out, "NOT_A_SCENE", "build(p) did not return a Scene", "return the Scene you made")
        else:
            return _fail(out, "NOT_AN_ASSET", "build(p) did not return an Asset", "return the Asset you made")
        if later is None:
            record["_modules"], ext = imported_inputs(path, previously_loaded, helper_dirs)
            record["_external"] = sorted({*baseline_external, *ext})
        else:
            more, outside = imported_inputs(path, later, helper_dirs)
            record["_modules"] = sorted({*modules, *more})
            record["_external"] = sorted({*baseline_external, *external, *outside})
        if outside := outside_modules(record["_external"]):
            record["_outside"] = outside
        record["_observed"] = observed
        if declared is not None:
            record["_declared"] = declared
        Path(out).write_text(json.dumps({"ok": record}), encoding="utf-8")
        return 0
    except Exception as e:  # the program's own failure, reported without absolute paths
        tb = traceback.extract_tb(e.__traceback__)
        # The place stands apart from the sentence, in brackets: "... level 0 included (one.gw.py line 8, in build)".
        # A fault in a helper beside the program names the helper's line, then the program's that led to it.
        frames = [(f.filename == str(path), f"{Path(f.filename).name} line {f.lineno}"
                   + ("" if f.name == "<module>" else f", in {f.name}")) for f in tb if _own_source(f.filename, path, helper_dirs)]
        where = f" ({frames[-1][1]})" if frames else ""
        if frames and not frames[-1][0]:
            called = [words for main, words in frames if main]
            where = f" ({frames[-1][1]}" + (f"; called from {called[-1]})" if called else ")")
        from greenware.errors import Fault, GreenwareError

        # A fault that knows its own step (a geom helper's zero-area triangle) keeps its words, as mesh() gives them.
        # So does a refusal from greenware.draw or greenware.read called inside build(p) (MS-13).
        own = e.next if isinstance(e, (Fault, GreenwareError)) and e.next.strip() else ""
        said = e.message if isinstance(e, GreenwareError) else str(e)
        from greenware.declare import BadDeclaration

        if isinstance(e, BadDeclaration):  # a declaration in PARAMS that contradicts itself (MS-16)
            return _fail(out, e.code, f"{said}{where}", own or "correct the declaration in the program's PARAMS, then build again")
        return _fail(out, "PROGRAM_FAILED", f"{said}{where}" if own else f"{type(e).__name__}: {e}{where}",
                     own or ("this computer ran out of free memory: close what you can and build again. If it still stops, "
                             "use smaller pictures or fewer vertices" if isinstance(e, MemoryError)
                             else "change the program as the message says, then build again"))


def _own_source(filename: str, program: Path, helper_dirs: tuple[Path, ...]) -> bool:
    """Whether a traceback's file is the author's: the program, or a helper beside it or in a shared helper folder."""
    from greenware.run.recipe import _helper_key, _local_module

    if filename == str(program):
        return True
    if filename.startswith("<"):
        return False
    path = Path(filename).resolve()
    return _local_module(path, program.parent.resolve()) or _helper_key(path, helper_dirs) is not None


def _fail(out: str, code: str, message: str, next: str) -> int:
    Path(out).write_text(json.dumps({"error": {"code": code, "message": message, "next": next}}), encoding="utf-8")
    return 1


def reuse_loop() -> int:
    """Persistent child-process runner for test suites (opt-in via GREENWARE_TEST_REUSE_CHILD=1).

    Runs programs one at a time in an isolated child process with PYTHONHASHSEED=0. Pure-Python local
    modules added by a program are unloaded between jobs; if a program imports a package the baseline does not
    have, or any further extension module, or alters sys.meta_path, the worker exits cleanly after that
    job so the parent starts a fresh worker with zero stale module state. A further Python module of a package
    the baseline has (pydantic loads some of its own late) stays: every record names that package already.
    """
    import importlib
    from greenware.run.recipe import observe_local_sources

    previously_loaded = set(sys.modules)
    import greenware.author.asset  # noqa: F401
    import greenware.author.scene  # noqa: F401
    import greenware.declare  # noqa: F401
    import greenware.errors  # noqa: F401

    warm_modules = set(sys.modules)
    # Pre-compute the constant external top-level modules loaded by the warm baseline once, so each job only
    # scans the handful of modules added by that program instead of calling Path.resolve() on 200+ numpy/pydantic files.
    from greenware.run.recipe import imported_inputs

    _, baseline_external = imported_inputs(Path(__file__), previously_loaded)
    known_external = frozenset(baseline_external)
    kept = known_external | {"greenware"} | sys.stdlib_module_names
    base_sys_path = list(sys.path)
    base_meta_path = list(sys.meta_path)
    base_env = dict(os.environ)
    base_cwd = os.getcwd()
    replaces_head = bool(base_sys_path) and base_sys_path[0] in ("", base_cwd)
    # Communicate results over a dedicated copy of stdout, and redirect OS fd 1 to devnull so neither
    # Python print() nor C-level writes to fd 1 can corrupt the JSON protocol stream.
    proto_out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    devnull = open(os.devnull, "w", encoding="utf-8")
    os.dup2(devnull.fileno(), 1)
    sys.stdout = devnull
    try:
        while True:
            line = sys.stdin.readline()
            if not line:
                return 0
            job = json.loads(line)
            cwd = job["cwd"]
            os.chdir(cwd)
            helpers = [str(Path(h).resolve()) for h in job.get("helpers") or ()]
            hdirs = tuple(Path(h) for h in helpers)
            sys.path[:] = ([cwd, *helpers, *base_sys_path[1:]] if replaces_head else [cwd, *helpers, *base_sys_path])
            path = Path(job["program"])
            with observe_local_sources(path, hdirs) as observed:
                code = _run(path, job["given"], job["out"], observed, warm_modules, baseline_external, helper_dirs=hdirs)
            sys.stdout = devnull
            os.chdir(base_cwd)
            sys.path[:] = base_sys_path
            added = set(sys.modules) - warm_modules
            dirty = (
                sys.meta_path != base_meta_path
                or dict(os.environ) != base_env
                or not (warm_modules <= set(sys.modules))
            )
            if not dirty:
                allowed_dirs = (path.parent.resolve(), *hdirs)
                for name in added:
                    top = name.partition(".")[0]
                    if top in ("greenware_program", "greenware") or top in sys.stdlib_module_names:
                        continue
                    mod = sys.modules.get(name)
                    origin = getattr(mod, "__file__", None) if mod is not None else None
                    if not isinstance(origin, str) or not origin.endswith(".py"):
                        dirty = True
                        break
                    if top in known_external:  # more of a package every record names already: it stays loaded
                        continue
                    try:
                        resolved_origin = Path(origin).resolve()
                        if not any(resolved_origin.is_relative_to(d) for d in allowed_dirs):
                            dirty = True
                            break
                    except OSError:
                        dirty = True
                        break
            if not dirty:
                for name in added:
                    if name.partition(".")[0] not in kept:
                        sys.modules.pop(name, None)
                sys.modules.pop("greenware_program", None)
                importlib.invalidate_caches()
            proto_out.write(json.dumps({"code": code, "exit": dirty}) + "\n")
            proto_out.flush()
            if dirty:
                return 0
    finally:
        devnull.close()
        proto_out.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["--standby"]:
        sys.exit(standby())
    if sys.argv[1:] == ["--reuse"]:
        sys.exit(reuse_loop())
    sys.exit(main(*sys.argv[1:4]))
