"""A program's PARAMS as written, read without running it (MS-16): what `source` shows with params=True.

Only literals are read. A declaring call whose arguments are all literals is made here, so what it allows is shown
as a build would record it; a family unpacked from a module beside the program is read the same way from that
module's text. Anything else is shown as written, to be listed by a build's sidecar. Nothing is imported or run.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, NamedTuple

ROWS_MAX = 50
WRITTEN_CHARS = 80


def _literal(node: ast.AST) -> tuple[bool, Any]:
    try:
        return True, ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError, OverflowError):
        return False, None


def _called(node: ast.AST) -> str | None:
    """The declaring call a node makes, by its public name, or None."""
    from greenware.declare import DECLARING

    if not isinstance(node, ast.Call):
        return None
    f = node.func
    name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
    return name if name in DECLARING else None


def _made(node: ast.Call, name: str):
    """The declaration a call with literal arguments makes; None if an argument is not a literal."""
    from greenware.declare import DECLARING

    args, kwargs = [], {}
    for a in node.args:
        ok, v = _literal(a)
        if not ok:
            return None
        args.append(v)
    for k in node.keywords:
        ok, v = _literal(k.value)
        if not ok or k.arg is None:
            return None
        kwargs[k.arg] = v
    return DECLARING[name](*args, **kwargs)


def _short(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= WRITTEN_CHARS else text[:WRITTEN_CHARS - 3] + "..."


def _assigned(tree: ast.Module, target: str) -> ast.AST | None:
    found = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == target for t in node.targets):
            found = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == target:
            found = node.value
    return found


def _one(name: str, node: ast.AST, text: str) -> dict:
    try:
        return _read_one(name, node, text)
    except Exception:  # whatever the text holds, source answers: what cannot be read is shown as written
        return {"name": name, "kind": "unread", "written": _short(ast.get_source_segment(text, node) or "")}


def _read_one(name: str, node: ast.AST, text: str) -> dict:
    from greenware.errors import GreenwareError

    called = _called(node)
    if called is not None and called != "family":
        try:
            made = _made(node, called)
        except GreenwareError as e:
            return {"name": name, "kind": "refused", "written": _short(ast.get_source_segment(text, node) or ""),
                    "fault": e.message}
        except TypeError as e:
            return {"name": name, "kind": "refused", "written": _short(ast.get_source_segment(text, node) or ""),
                    "fault": str(e)}
        if made is not None and made.problem is not None:
            return {"name": name, "kind": "refused", "written": _short(ast.get_source_segment(text, node) or ""),
                    "fault": made.problem[0]}
        if made is not None:
            return {"name": name, **made.table()}
    ok, value = _literal(node)
    if ok and called is None and len(repr(value)) <= WRITTEN_CHARS:
        return {"name": name, "kind": "plain", "default": value}
    return {"name": name, "kind": "unread", "written": _short(ast.get_source_segment(text, node) or "")}


def _family_rows(star: ast.AST, tree: ast.Module, folder: Path | None) -> list[dict] | None:
    """The rows of `**NAME` (`from family import NAME`, or `as NAME`) or `**module.NAME` (`import module`), where
    NAME is a family in a module beside the program."""
    module = None
    if isinstance(star, ast.Attribute) and isinstance(star.value, ast.Name):
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if (alias.asname or alias.name) == star.value.id and "." not in alias.name:
                        module, original = alias.name, star.attr
    elif isinstance(star, ast.Name):
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and "." not in node.module:
                for alias in node.names:
                    if (alias.asname or alias.name) == star.id:
                        module, original = node.module, alias.name
    if module is None or folder is None:
        return None
    path = folder / f"{module}.py"
    try:
        text = path.read_text(encoding="utf-8")
        theirs = ast.parse(text)
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    call = _assigned(theirs, original)
    if _called(call) != "family" or not call.args:
        return None
    ok, family = _literal(call.args[0])
    if not ok:
        return None
    rows = []
    for k in call.keywords:
        if k.arg is None:
            return None
        row = _one(k.arg, k.value, text)
        if row["kind"] not in ("unread", "refused"):
            row["family"] = family
        row["from"] = module
        rows.append(row)
    return rows


def row_text(row: dict) -> str:
    """One row as `source` prints it: `height  number 1.5 to 2.0, step 0.01 m  default 1.78  standing height`."""
    kind = row["kind"]
    if kind in ("number", "whole"):
        kind += f" {row['lowest']} to {row['highest']}" + (f", step {row['step']}" if "step" in row else "") + (
            f" {row['unit']}" if "unit" in row else "") + (
            f", {row['suggest'][0]} to {row['suggest'][1]} suggested" if "suggest" in row else "")
    elif kind == "choice":
        kind += " of " + ", ".join(repr(o) for o in row["options"])
    said = [f"{row['name']:<12} {kind}"]
    if "default" in row:
        said.append(f"default {row['default']!r}")
    if "written" in row:
        said.append(f"as written: {row['written']}")
    if "fault" in row:
        said.append(f"refused: {row['fault']}")
    if "family" in row:
        said.append(f"shared, family {row['family']!r}" + (f" from {row['from']}" if "from" in row else ""))
    if "left" in row:
        said.append(f"replaces the value of family {row['left']!r}")
    if "value" in row:
        said.append(f"built with {row['value']!r}")
    if "describe" in row:
        said.append(row["describe"])
    return "  ".join(said)


def _selection(call: ast.Call) -> ast.AST | None:
    """Only infer values when the footer applies them to the PARAMS we just read."""
    if len(call.args) == 4 and not call.keywords:
        match call.args[1]:
            case ast.Name(id="PARAMS"):
                return call.args[3]
            case ast.Call(func=ast.Attribute(attr="get",
                                            value=ast.Call(func=ast.Name(id="globals"), args=[], keywords=[])),
                          args=[ast.Constant(value="PARAMS")], keywords=[]):
                return call.args[3]
    return None


def _remix_defaults(text: str, tree: ast.Module, declaration: ast.Dict, named: dict[str, dict]) -> None:
    """Read literal choices in generated remix footers. Never call the user's build or evaluate an expression."""
    if "_greenware_variant" not in text:
        return
    from greenware.declare import Declared

    imported = False
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom) and statement.module == "greenware.run.remix":
            imported = any(a.name == "variant" and a.asname == "_greenware_variant" for a in statement.names)
        if not imported or not isinstance(statement, ast.Assign) or statement.lineno <= declaration.lineno:
            continue
        target = statement.targets[0]
        call = statement.value
        if not (isinstance(target, ast.Tuple) and [getattr(t, "id", None) for t in target.elts] == ["PARAMS", "build"]
                and isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                and call.func.id == "_greenware_variant"):
            continue
        choice = _selection(call)
        ok, values = _literal(choice) if choice is not None else (False, None)
        if not ok or not isinstance(values, dict):
            # The selection can change any earlier value. Avoid reporting the old values as defaults.
            written = _short(ast.get_source_segment(text, choice or call) or "_greenware_variant")
            for key, row in named.items():
                if row["kind"] != "refused":
                    named[key] = {"name": key, "kind": "unread", "written": written}
            continue
        for key, value in values.items():
            row = named.get(key)
            if row is None or "default" not in row:
                continue  # removed parameter, unread declaration or an earlier invalid selection
            try:
                fault = Declared(row["kind"], row["default"], allows=row).fault(value)
            except (TypeError, ValueError, OverflowError):
                fault = "is not a valid parameter value"
            if fault:
                named[key] = {"name": key, "kind": "refused", "fault": f"{key} {fault}. Update the remix selection."}
            else:
                row["default"] = value


def params_as_written(text: str, folder: Path | None) -> list[dict] | None:
    """Each PARAMS entry as written, in order; None when the program has no PARAMS dict to read. With no folder,
    a family from another module is left unread."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    node = _assigned(tree, "PARAMS")
    if not isinstance(node, ast.Dict):
        return None
    named: dict[str, dict] = {}  # as Python makes the dict: a later entry of one name replaces the earlier, in its place
    for key, value in zip(node.keys, node.values):
        if key is None:
            more = _family_rows(value, tree, folder)
            more = more if more is not None else [
                {"name": f"**{_short(ast.get_source_segment(text, value) or '')}", "kind": "unread"}]
        else:
            ok, name = _literal(key)
            more = [_one(name if ok and isinstance(name, str) else _short(ast.get_source_segment(text, key) or ""),
                         value, text)]
        for row in more:
            earlier = named.get(row["name"])
            if earlier is not None and "family" in earlier and row.get("family") != earlier["family"]:
                from greenware.declare import _same

                if "family" not in row and "default" in row and _same(row["default"], earlier.get("default")):
                    row = {**row, "family": earlier["family"], "from": earlier.get("from")}  # still the family's
                else:
                    row = {**row, "left": earlier["family"]}  # the program replaced its family's value
            named[row["name"]] = row
    _remix_defaults(text, tree, node, named)
    return _limited(list(named.values()))


def _limited(rows: list[dict]) -> list[dict]:
    if len(rows) <= ROWS_MAX:
        return rows
    left = len(rows) - ROWS_MAX + 1
    return rows[:ROWS_MAX - 1] + [{"name": "...", "kind": "unread", "written": f"{left} more entries not shown"}]


def kept_params(path: Path, text: str, values: dict) -> list[dict]:
    """The retained values are authoritative. Add constraints only when readable in the text."""
    declared = {r["name"]: r for r in params_as_written(text, path.parent) or []}
    return _limited([{**declared.get(name, {"name": name, "kind": "plain"}), "value": value}
                     for name, value in values.items()])


class BuiltParams(NamedTuple):
    rows: list[dict]
    source: str
    folder: Path
    families: dict | None = None
    merge: str | None = None


def _asset_params(side: dict, values: dict, folder: Path, merge: str) -> BuiltParams:
    from greenware.bundle.storage import bad_bundle

    if isinstance(side.get("params"), dict):
        rows = [{"name": k, **v} for k, v in side["params"].items()]
        if {r["name"]: r["value"] for r in rows} != values:
            raise bad_bundle("the parameter table differs from the values used by the program")
    else:
        rows = [{"name": k, "kind": "plain", "value": v} for k, v in values.items()]
    families = side.get("families") if isinstance(side.get("families"), dict) else None
    return BuiltParams(_limited(rows), side["source"], folder, families, merge)


def bundle_program(folder: Path) -> tuple[Path, str, BuiltParams]:
    """Read the named entry and settings together. No mesh decode, program execution or recovery write."""
    from greenware.bundle.ids import normalise_text
    from greenware.bundle.read import header
    from greenware.bundle.storage import bad_bundle, bundle_session, relative_file
    from greenware.errors import GreenwareError
    from greenware.ops.check import verified_inputs
    from greenware.ops.paths import shown
    from greenware.ops.scene_ops import verified_programs
    from greenware.record.received import Inputs

    with bundle_session(folder, recover=False) as held:
        names = [p.name for p in held.glob("*.gw.json")]
        if not names:
            raise GreenwareError("NO_PROGRAM", f"no program at {shown(held)}",
                                 "Give a .gw.py file or the author bundle folder returned by build.")
        if len(names) != 1:
            raise GreenwareError("NO_BUNDLE", f"{shown(held)} holds several sidecars.",
                                 "Give the folder of one author bundle or the exact .gw.py file.")
        try:
            if names[0].endswith(".scene.gw.json"):
                scene = names[0].removesuffix(".scene.gw.json")
                found, record, entry = verified_programs(held, scene, None, inputs_only=True)
                path = relative_file(held, entry)
                text = normalise_text(found.held[entry].decode("utf-8"))
                built = BuiltParams(kept_params(path, text, record["params"]), record["source"], held)
                return path, text, built
            inputs = Inputs()
            found = header(held, inputs=inputs)
            side = found.sidecar
            if "runtime" in side:
                raise GreenwareError("RUNTIME_ONLY", "This game copy has no author program.",
                                     "Read the full author bundle or fetch the saved revision.")
            raw, _, values, _, merge = verified_inputs(held, side, found.inventory, inputs)
            path = relative_file(held, side["asset"] + ".gw.py")
            return path, normalise_text(raw.decode("utf-8")), _asset_params(side, values, held, merge)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            raise bad_bundle("the program or its settings are incomplete or malformed") from None


def built_params(path: Path, text: str, *, inside: bool) -> BuiltParams | None:
    """An explicit copy always belongs to its own bundle. For a working copy
    try out/<asset> and let the caller match it against the latest kept revision.
    """
    import hashlib
    import json

    from greenware.bundle.ids import normalise_text
    from greenware.bundle.storage import bundle_session, file_inventory, relative_file
    from greenware.errors import GreenwareError
    from greenware.ops.check import verified_inputs
    from greenware.ops.paths import resolve
    from greenware.record.received import Inputs

    asset = path.name.removesuffix(".gw.py")
    is_scene = path.name.endswith(".scene.gw.py")
    folder = path.parent if inside else resolve("out") / asset.removesuffix(".scene")
    if not (folder / f"{asset}.files.json").is_file():
        return None
    try:
        with bundle_session(folder, recover=False) as folder:
            if is_scene:
                from greenware.bundle.scene import products
                from greenware.ops.scene_ops import verified_programs

                found, record, entry = verified_programs(folder, asset.removesuffix(".scene"), None, inputs_only=True)
                if normalise_text(found.held[entry].decode("utf-8")) != text:
                    return None
                if not inside:
                    local = Inputs()
                    if any(local.read(relative_file(path.parent, n)) != data for n, data in found.held.items()
                           if n not in products(found.scene)):
                        return None
                return BuiltParams(kept_params(path, text, record["params"]), record["source"], folder)

            inputs = Inputs()
            inventory, _ = file_inventory(folder, f"{asset}.files.json", asset, inputs=inputs)
            name = f"{asset}.gw.json"
            raw = inputs.read(relative_file(folder, name))
            if hashlib.sha256(raw).hexdigest() != inventory.get(name):
                return None
            side = json.loads(raw)
            if side.get("greenware") != "sidecar-1" or side.get("asset") != asset:
                return None
            entry, held, values, _, merge = verified_inputs(folder, side, inventory, inputs)
            if normalise_text(entry.decode("utf-8")) != text:
                return None
            if not inside and any(inputs.read(relative_file(path.parent, n)) != data for n, data in held.items()):
                return None
            return _asset_params(side, values, folder, merge)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, GreenwareError):
        return None


ROWS_CHARS = 12_000  # of source's answer, for the parameters' rows: with the families, inside what MS-15 allows an answer
FAMILIES_CHARS = 4_000  # besides the program's own text (20,000)


def bounded(rows: list[dict], families: dict | None) -> tuple[list[dict], dict | None]:
    """The rows and families as one source answer shows them: cut to their room, saying how many were left out."""
    import json

    kept, used = [], 0
    for i, row in enumerate(rows):
        size = len(json.dumps(row, ensure_ascii=False)) + 2
        if used + size > ROWS_CHARS:
            kept.append({"name": "...", "kind": "unread",
                         "written": f"{len(rows) - i} more entries not shown: read the sidecar's params"})
            break
        kept.append(row)
        used += size
    if families is None:
        return kept, None
    shown_families, used = {}, 0
    for i, (name, fam) in enumerate(families.items()):
        size = len(json.dumps({name: fam}, ensure_ascii=False))
        if used + size > FAMILIES_CHARS:
            shown_families["..."] = f"{len(families) - i} more families not shown: read the sidecar's families"
            break
        shown_families[name] = fam
        used += size
    return kept, shown_families
