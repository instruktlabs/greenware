"""Runs one program and writes its parts record, or a scene program's plan. Started by greenware.run.native, never imported."""
from __future__ import annotations

import importlib.util
import json
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace


def main(program: str, params_file: str, out: str) -> int:
    path = Path(program)
    from greenware.run.recipe import observe_local_sources

    with observe_local_sources(path) as observed:
        return _run(path, params_file, out, observed, set(sys.modules))


def _run(path: Path, params_file: str, out: str, observed: dict[str, str], previously_loaded: set[str]) -> int:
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
                modules, external = imported_inputs(path, previously_loaded)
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
            record["_modules"], record["_external"] = imported_inputs(path, previously_loaded)
        else:
            more, outside = imported_inputs(path, later)
            record["_modules"] = sorted({*modules, *more})
            record["_external"] = sorted({*external, *outside})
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
        frames = [f"{Path(f.filename).name} line {f.lineno}" + ("" if f.name == "<module>" else f", in {f.name}")
                  for f in tb if f.filename == str(path)]
        where = f" ({frames[-1]})" if frames else ""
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


def _fail(out: str, code: str, message: str, next: str) -> int:
    Path(out).write_text(json.dumps({"error": {"code": code, "message": message, "next": next}}), encoding="utf-8")
    return 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
