"""The one table of operations. The SDK, the CLI and the MCP server are all made from it.

Each operation is a typed function with keyword arguments of plain types, returning a Pydantic model.
It imports drawing and viewing inside its body, so the table loads fast.

The table also refuses a call it can see is wrong before the operation runs: an argument the operation does not
have, a required one left out, a value of plainly the wrong type. The CLI and the MCP server build their own
refusals of such calls from the functions here, so the three give the same code, message and next step.

Values a route converts (proposal): every route takes what the SDK takes and refuses what it refuses. A route that
carries text reads it as the value it spells, and nothing looser: on the command line `--limit 3` is 3 and
`--wind` is True, while `--limit 2.5` is refused, as `limit=2.5` is. A whole number written with a point (2.0)
is refused everywhere: `test_the_sdk_refuses_a_value_of_plainly_the_wrong_type` holds `level=1.0` refused. One
conversion stays on one route: MCP reads a number sent as text ("3") as that number, which
`test_mcp_keeps_taking_a_number_written_as_text` holds, for harnesses that send every value as text.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel


@dataclass(frozen=True)
class Op:
    name: str
    fn: Callable[..., BaseModel]
    pictures: bool = False  # over MCP, the pictures it writes come back as images too
    mcp: bool = True  # whether an MCP server lists it; the SDK and the command line always have it
    targets: tuple[str, ...] = ()  # an MCP server lists it only where the workspace declares one of these

    def offered(self, declared: tuple[str, ...]) -> bool:
        """Whether an MCP server in a workspace with these targets lists it."""
        return self.mcp and (not self.targets or any(t in declared for t in self.targets))


OPS: dict[str, Op] = {}
COLLECTION: dict[str, Op] = {}  # opt-in tools for managing reviewed work


def _arguments(fn) -> dict:
    import inspect

    return dict(inspect.signature(fn).parameters)


def _hints(fn) -> dict:
    """The arguments' types. Read at the operation's first call, not when the table loads."""
    import inspect
    import typing

    fn = inspect.unwrap(fn)
    found = getattr(fn, "_greenware_hints", None)
    if found is None:
        found = typing.get_type_hints(fn)
        found.pop("return", None)
        fn._greenware_hints = found
    return found


def _described(op: str, fn) -> str:
    """Where the operation's arguments are written down: the end of every next step here."""
    names = ", ".join(_arguments(fn))
    return (f"{op} takes {names}. discover(ids=['api:{op}']) lists them with their types (on the command line, "
            f"greenware discover --ids api:{op}), and greenware {op} --help says what each is for")


def _shown(value) -> str:
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def _a_list(value) -> bool:
    """A list, a tuple, or a NumPy array of one dimension: what the operations have always taken for a list."""
    import numpy as np

    return isinstance(value, (list, tuple)) or (isinstance(value, np.ndarray) and value.ndim == 1)


def _fits(value, annotation) -> bool:
    """False only for a value of plainly the wrong type. A type this does not know is let through."""
    import collections.abc
    import numbers
    import os
    import types
    import typing

    import numpy as np

    origin, inner = typing.get_origin(annotation), typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        return any(_fits(value, a) for a in inner)
    if annotation is type(None):
        return value is None
    if annotation is bool:  # 1 and 0 have always passed for True and False, as has NumPy's own; text has not
        return isinstance(value, (numbers.Integral, np.bool_))
    if annotation is int:  # True is not a whole number here, Python's or NumPy's
        return isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_))
    if annotation is float:  # a whole number is a number; True is not one, Python's or NumPy's
        return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))
    if annotation is str:  # a path object is as good as its text
        return isinstance(value, (str, os.PathLike))
    if annotation is dict or origin is dict:
        return isinstance(value, collections.abc.Mapping)
    if annotation is list or origin is list:
        if not _a_list(value):
            return False
        if inner and inner[0] in (str, int, float):  # names and numbers are checked one by one
            return all(_fits(v, inner[0]) for v in value)
        # A list of parts (names or numbers) or of replacements: its operation says more about a wrong item than
        # its type ("replacement 1 is not ..."), and the MCP server passes that refusal on (ops/mcp.py).
        return True
    return True


def _kind(annotation) -> str:
    """The type in plain words: `int | None` is "a whole number"."""
    import types
    import typing

    origin, inner = typing.get_origin(annotation), typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        return " or ".join(dict.fromkeys(_kind(a) for a in inner if a is not type(None)))
    if annotation is list or origin is list:
        each = {str: "text", int: "whole numbers", float: "numbers", bool: "True or False", dict: "dicts",
                (str | int): "text or whole numbers"}
        return f"a list of {each[inner[0]]}" if inner and inner[0] in each else "a list"
    if annotation is dict or origin is dict:
        return "a dict"
    return {str: "text", int: "a whole number", float: "a number", bool: "True or False"}.get(annotation, "another type")


# An argument one operation lacks because another operation does that work: (operation, arguments) -> where to go.
ELSEWHERE = {
    "sheet": (frozenset({"eye", "target", "camera", "cameras", "views", "view", "fov", "fov_deg", "ortho_height",
                         "look_at", "up"}),
              "sheet draws fixed sides and distances. For a camera of your own use picture: picture(bundle, "
              "views=[{'eye': [1.2, -2, 0.8], 'target': [0, 0, 0.4]}]); on the command line, greenware picture "
              "--bundle out/<asset> --views '[{\"eye\": [1.2, -2, 0.8], \"target\": [0, 0, 0.4]}]'. "),
}


def unknown_argument(op: str, fn, name: str):
    from greenware.errors import GreenwareError

    names, elsewhere = ELSEWHERE.get(op, (frozenset(), ""))
    return GreenwareError("BAD_ARGUMENT", f"{op} has no argument '{name}'",
                          (elsewhere if name in names else "") + _described(op, fn))


def missing_argument(op: str, fn, name: str):
    from greenware.errors import GreenwareError

    return GreenwareError("BAD_ARGUMENT", f"{op} needs the argument '{name}', and it was not given",
                          ("Use greenware first_look --bundle out/model --out reviews/model. "
                           if op == "first_look" and name == "out" else "")
                          + f"give {name}. {_described(op, fn)}")


def given_twice(op: str, fn, name: str):
    from greenware.errors import GreenwareError

    return GreenwareError("BAD_ARGUMENT", f"{op} was given {name} twice", f"give {name} once. {_described(op, fn)}")


def _numbers(annotation):
    """The item type of a list of numbers (float or int), or None."""
    import typing

    for a in (annotation, *typing.get_args(annotation)):
        if typing.get_origin(a) is list and typing.get_args(a) in ((float,), (int,)):
            return typing.get_args(a)[0]
    return None


def wrong_type(op: str, fn, name: str, value, given: dict | None = None):
    from greenware.errors import GreenwareError

    annotation = _hints(fn).get(name)
    kind = _kind(annotation)
    flag = f"--{name.replace('_', '-')}"
    message = f"{name} takes {kind}, and got {_shown(value)}"
    if name == "replacements":
        found = [value] if isinstance(value, dict) else None
        step = f"pass a list: {name}={found!r}" if _valid_replacements(found) else edit_source_step(given)
        return GreenwareError("BAD_ARGUMENT", message, step)
    if kind == "text":
        step = f"give {name} as text"
    elif kind == "True or False":
        step = f"give {name} True or False (on the command line, {flag} for True and --no-{name.replace('_', '-')} for False)"
    elif "dict" in kind:
        step = f"give {name} {kind} ({'JSON objects' if kind.startswith('a list') else 'a JSON object'})"
    elif _numbers(annotation) is not None:
        # The command line reads a list of numbers itself; its refusal is this one, so it names the flag too.
        if name == "grid":
            a, b = ("3", "3")
        else:
            a, b = ("1.5", "3") if _numbers(annotation) is float else ("1", "3")
        message += f" (on the command line, {flag} takes numbers)"
        step = f"for example {flag} {a} {b} or {flag} {a},{b} on the command line, or {name}=[{a}, {b}]"
    else:
        step = f"give {name} {kind}"
    return GreenwareError("BAD_ARGUMENT", message, f"{step}. {_described(op, fn)}")


# What each list argument's next step shows, and what leaving it out means. A list the table does not name here
# gets a plain example.
LIST_EXAMPLES = {
    "engines": ["blender", "three"], "ids": ["kind:loft", "api:material"], "sides": ["front", "left"],
    "distances": [2, 5], "parts": ["lid", "body"], "values": ["part"], "gap": ["body", "handle"],
    "gaps": ["0:1"],
    "views": [{"eye": [1.2, -2, 0.8], "target": [0, 0, 0.4]}], "replacements": [{"old": "0.30", "new": "0.34"}],
    "grid": [2, 3], "overlays": ["attachments", "colliders"],
    "targets": ["three", "blender"], "use": ["three", "unreal"],
    "keep_separate": ["glass", "trim"],
    "programs": ["programs/box.gw.py", "programs/crate.gw.py"],
}
LEFT_OUT = {"engines": "the workspace's declared targets", "sides": "every side", "distances": "the far levels' own distances",
            "parts": "every part", "values": "every named value", "ids": "the grammar card",
            "gap": "the asset's own measures", "views": "then give cameras",
            "grid": "the sheet kind's own layout", "overlays": "no overlays",
            "targets": "no external readers", "use": "the targets as they are",
            "keep_separate": "no materials kept apart", "programs": "every program in programs/"}


def _cli_value(value) -> str:
    """A value as the command line writes it: a name bare, an object as JSON in single quotes."""
    import json

    if isinstance(value, (dict, list)):
        return "'" + json.dumps(value) + "'"
    return str(value)


def shell_command(op: str, arguments: dict) -> str:
    """Quote a complete command in each shell, sharing the line when both quote it alike."""
    import json
    import re

    def command(powershell):
        words = ["greenware", op]
        for name, value in arguments.items():
            value = value if isinstance(value, str) else json.dumps(value)
            if powershell:
                value = re.sub("['‘’‚‛]", lambda match: "'" + match[0], value)
            else:
                value = value.replace("'", "'\"'\"'")
            words.extend(["--" + name.replace("_", "-"), f"'{value}'"])
        return " ".join(words)

    bash, pwsh = command(False), command(True)
    if bash == pwsh:
        return f"{bash} (bash and PowerShell 7)"
    return f"{bash} (bash) or {pwsh} (PowerShell 7)"


def edit_source_step(given: dict | None) -> str:
    """An unclear edit can only show how to read the program before asking for the exact change."""
    program = (given or {}).get("program")
    change = "Then give the exact old text and the new text you want."
    if not isinstance(program, str) or not program.strip():
        return f"Give the program path to source to read it. {change}"
    return (f"Read the program with source(program={program!r}) or "
            f"{shell_command('source', {'program': program})}. {change}")


def list_next_step(fn, name: str, given: dict | None = None) -> str:
    """The next step of every refusal of an empty list, on every route: name a value, or leave the list out."""
    import inspect

    if name == "replacements":
        return edit_source_step(given)
    flag = f"--{name.replace('_', '-')}"
    example = _suggest_list(name, given or {}, None)
    if example is None:
        return _omit_gap(name)
    step = (f"name at least one value, for example {flag} {' '.join(_cli_value(v) for v in example)} on the "
            f"command line, or {name}={example!r} in Python and MCP")
    parameter = _arguments(fn).get(name)
    if parameter is not None and parameter.default is inspect.Parameter.empty:
        return f"{step}. {name} is required"
    meaning = LEFT_OUT.get(name)
    return f"{step}; or leave {flag} out ({name} in Python and MCP)" + (f": {meaning}" if meaning else "")


def empty_list(op: str, fn, name: str, given: dict | None = None):
    """An empty list is a mistake (an unset variable, an empty selection), never "all": `engines=[]` would start
    every engine. Refused the same on every route."""
    from greenware.errors import GreenwareError

    return GreenwareError("BAD_ARGUMENT", f"{op} was given an empty list for {name}", list_next_step(fn, name, given))


def empty_item(op: str, fn, name: str, value, given: dict | None = None):
    """A list holding empty text beside its values: most often an unset shell variable."""
    from greenware.errors import GreenwareError

    step = list_next_step(fn, name, given)
    if name != "replacements":
        step = f"remove the empty value (an unset shell variable gives one), or {step}"
    return GreenwareError("BAD_ARGUMENT", f"{op} was given an empty value in {name}: {_shown(list(value))}", step)


def unknown_operation(name: str, ops) -> "GreenwareError":
    """A name that is no operation, asked for by an MCP harness (the command line names `mcp` too)."""
    from greenware.errors import GreenwareError

    return GreenwareError("BAD_ARGUMENT", f"greenware has no operation '{name}'",
                          f"the operations are {', '.join(ops)}. List the tools to see what each one takes")


def _item_kinds(annotation) -> set:
    """The kinds a list argument's items may be: {str}, {float}, {str, int}, {dict}."""
    import types
    import typing

    for a in (annotation, *typing.get_args(annotation)):
        if typing.get_origin(a) is list and typing.get_args(a):
            item = typing.get_args(a)[0]
            kinds = set(typing.get_args(item)) if typing.get_origin(item) in (typing.Union, types.UnionType) else {item}
            return {dict if k is dict or typing.get_origin(k) is dict else k for k in kinds}
    return set()


NUMBER = r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"  # as the command line reads a number


def _piece(text: str, kinds: set):
    """One value of a list written in text, as the SDK takes it: a number where the list holds numbers. None for a
    number that is not finite ('1e400'): no step shows one. Text Python reads as a number only loosely ('nan', 'inf',
    '1_0', '0x10') stays text, and so fits no list of numbers."""
    import math
    import re

    if int in kinds and re.fullmatch(r"-?[0-9]+", text):
        return int(text)
    if float in kinds and re.fullmatch(NUMBER, text):
        number = float(text)
        if not math.isfinite(number):
            return None
        return int(number) if number.is_integer() and re.fullmatch(r"-?[0-9]+", text) else number
    return text


def _finite(value) -> bool:
    """False for a number that is not finite: Python cannot read `nan` or `inf` back as written in a step."""
    import math
    import numbers

    try:
        return not (isinstance(value, numbers.Real) and not isinstance(value, bool) and not math.isfinite(value))
    except OverflowError:
        return False


def _as_list(text, annotation=None) -> list | None:
    """The list a text given for a list stands for, or None when it holds no list of the right kind. A pasted list
    ('["kind:box"]') is that list; a JSON object, or several ('{...}, {...}'), is a list of them; other text is split
    at its commas and its spaces (no value of a list of names or numbers holds a space), and brackets and quotes
    left on its items are dropped: '[kind:box, kind:sweep]' is two ids. None when any item does not fit the list's
    kind, or is a number that is not finite."""
    import ast
    import collections.abc
    import json
    import re

    if not isinstance(text, str):
        return None
    kinds = _item_kinds(annotation) if annotation is not None else {str}
    found = text.strip()
    value = None
    for read in (json.loads, ast.literal_eval, lambda t: json.loads(f"[{t}]")):
        try:
            value = read(found)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
        if isinstance(value, (list, tuple, dict)):
            break
        value = None
    if isinstance(value, dict):
        value = [value]
    elif value is None and dict not in kinds:
        pieces = [p.strip("[]()'\"` ") for p in re.split(r"[\s,]+", found)]
        value = [_piece(p, kinds) for p in pieces if p]
    if not value:
        return None
    value = list(value)
    for v in value:
        if isinstance(v, str) and not v.strip():
            return None
        if dict in kinds and not isinstance(v, collections.abc.Mapping):
            return None
        if dict not in kinds and not any(_fits(v, k) for k in kinds):
            return None
        if not _finite(v):
            return None
    return value


def _omit_gap(name="gap") -> str:
    return (f"leave out {name} (--{name} on the command line) and level to measure the whole asset. "
            "A gap needs two different parts at the requested level")


def _gap_example(stored, record, level, items, example, *, multiple=False):
    from greenware.errors import GreenwareError
    from greenware.measure.report import _part
    from greenware.measure.surface import read_surfaces

    if type(level) is not int or not 0 <= level < len(stored.levels):
        return None
    present, _ = read_surfaces(stored, level, record.parts)
    if multiple and items:
        try:
            for item in items:
                a, b = item.split(":")
                if _part(a, record.parts, present) == _part(b, record.parts, present):
                    break
            else:
                return items
        except (ValueError, GreenwareError):
            pass
        items = None
    for pair in (items, example):
        if pair and len(pair) == 2:
            try:
                if _part(pair[0], record.parts, present) != _part(pair[1], record.parts, present):
                    return pair
            except GreenwareError:
                pass
    if len(present) >= 2:
        return [str(i) for i in sorted(present)[:2]]
    return None


def _views_fit(items, places, given, asset):
    from greenware.errors import GreenwareError
    from greenware.view import asks, labelled

    try:
        size = given.get("size", 384)
        kind = given.get("kind") or "camera"
        groups = given.get("parts") or list(places.groups)
        if kind not in asks.SHEET_KINDS or (kind == "parts" and any(group not in places.groups for group in groups)):
            return False
        views = asks.resolve(asks.sheet_asks(kind, items, groups), places, [size, size])
        grid = asks.sheet_grid(kind, len(views), given.get("grid"))
        header = f"{asset}   /   {given.get('name', 'picture')}   /   look-1"
        if given.get("level"):
            header += f"   /   level {given['level']}"
        width, height = labelled.layout([v["size"] for v in views], [v["label"] for v in views], header,
                                        grid, decorated=True)["size"]
        return width * height <= labelled.MAX_SHEET_PIXELS
    except (GreenwareError, ValueError, TypeError, OverflowError):
        return False


def read_edit_objects(text: str, *, allow_python: bool) -> list | None:
    """Read edit objects without losing a repeated field to a dictionary's last value."""
    import ast
    import json

    def unique_fields(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("repeated edit field")
        return value

    try:
        try:
            value = json.loads(text, object_pairs_hook=unique_fields)
        except json.JSONDecodeError:
            try:
                value = json.loads(f"[{text}]", object_pairs_hook=unique_fields)
            except json.JSONDecodeError:
                if not allow_python:
                    return None
                tree = ast.parse(text.strip(), mode="eval")
                for node in ast.walk(tree):
                    if isinstance(node, ast.Dict):
                        unique_fields([(ast.literal_eval(key), None) for key in node.keys])
                value = ast.literal_eval(tree)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None
    if isinstance(value, dict):
        return [value]
    return list(value) if isinstance(value, (tuple, list)) else None


def _replacement_shape(value) -> bool:
    return (isinstance(value, dict) and {"old", "new"} <= set(value) <= {"old", "new", "all"}
            and isinstance(value["old"], str) and isinstance(value["new"], str)
            and isinstance(value.get("all", False), bool))


def _valid_replacements(items: list | None) -> bool:
    from greenware.record.limits import LIMITS

    return bool(items) and len(items) <= LIMITS["edit_replacements"] and all(
        _replacement_shape(r) and r["old"] and edit_lines(r["new"]) != edit_lines(r["old"]) for r in items)


def edit_lines(text: str) -> str:
    """Match the line endings of the source used for applying an edit."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _suggest_list(name: str, given: dict, items: list | None) -> list | None:
    """Return the usable parsed list or an example. An unclear edit or a gap with too few parts has no example."""
    from greenware.errors import GreenwareError

    example = LIST_EXAMPLES.get(name, ["a", "b"])
    if name == "engines":
        from greenware.matrix.engines import ENGINES

        return items if items and all(item in ENGINES for item in items) else example
    if name in ("targets", "use"):
        from greenware.ops.targets import DECLARED_TARGETS

        return items if items and all(item in DECLARED_TARGETS for item in items) else example
    if name == "sides":
        from greenware.view.sheets import SIDES, selected

        try:
            selected(items, SIDES, name)
        except GreenwareError:
            return example
        return items or example
    if name == "distances":
        return items if items and len(items) <= 64 and all(d > 0 for d in items) else example
    if name == "ids":
        from greenware.guide.catalog import resolve_ids

        return items if items and not resolve_ids(items)[1] else example
    if name == "programs":
        from greenware.ops.build_many import named

        return items if named(items) else example
    if name == "grid":
        from greenware.view.asks import checked_grid

        kind = given.get("kind")
        if kind == "orbit":
            example = [3, 3]
        if items:
            views = max(len(given.get("views") or []), {"orbit": 8, "sides": 6}.get(kind, 0))
            views = max(views, len(given.get("parts") or [])) if kind == "parts" else views
            try:
                checked_grid(items, views)
                return items
            except GreenwareError:
                pass
        return example
    if name == "overlays":
        from greenware.view.asks import SHEET_OVERLAYS

        return items if items and all(item in SHEET_OVERLAYS for item in items) and len(items) == len(set(items)) else example
    if name == "replacements":
        return items if _valid_replacements(items) else None
    if name not in ("views", "parts", "values", "gap", "gaps", "keep_separate"):
        return items or example

    from greenware.bundle.read import open_bundle
    from greenware.bundle.storage import relative_file
    from greenware.ops.paths import resolve
    from greenware.record.schema import PartsRecord
    from greenware.view.asks import ATTACHMENT_KEYS, Places
    from greenware.view.sheets import _validate_draw_args

    try:
        with open_bundle(resolve(given["bundle"]), looking=True) as stored:
            if name == "keep_separate":
                mats = list(stored.sidecar.get("materials", ()))
                if items and all(item in mats for item in items):
                    return items
                return mats[:2] or example
            if name == "parts" and given.get("kind") == "parts":
                groups = list(dict.fromkeys(part["group"] for part in stored.sidecar["parts"]))
                if items and len(items) <= 9 and all(item in groups for item in items) and len(items) == len(set(items)):
                    return items
                return groups[:1]
            if name in ("parts", "values"):
                for choice in (items, example):
                    if choice:
                        try:
                            selection = dict(sides=None, distances=None, parts=None, values=None, device="auto")
                            selection[name] = choice
                            _validate_draw_args(stored, **selection)
                            return choice
                        except GreenwareError:
                            pass
                if name == "parts":
                    return [stored.sidecar["parts"][0]["id"]]
                return list(stored.sidecar["values"])[:1]
            if name == "views" and (given.get("kind") or "camera") == "camera" and (
                    not items or all(isinstance(view, dict) and view.keys().isdisjoint(("at", *ATTACHMENT_KEYS))
                                     for view in items)):
                return items if items and _views_fit(items, Places(), given, stored.asset) else example
            record = PartsRecord.model_validate_json(relative_file(stored.path, f"{stored.asset}.parts.json").read_bytes())
            if name == "gap":
                return _gap_example(stored, record, given.get("level", 0), items, example)
            if name == "gaps":
                pair = _gap_example(stored, record, given.get("level", 0), items, None, multiple=True)
                if items and pair is items:
                    return items
                return [":".join(pair)] if pair else None
            from greenware.ops.picture import _places

            return items if _views_fit(items, _places(stored, record), given, stored.asset) else example
    except (GreenwareError, OSError, KeyError, IndexError, TypeError, ValueError):
        # A missing or unreadable bundle has its own refusal on the next call. Its names cannot be checked here.
        if name == "views":
            return items if items and _views_fit(items, Places(), given, "") else example
        return items or example


def text_for_a_list(op: str, fn, name: str, value, given: dict | None = None):
    """Refuse text given for a list. Show the parsed list when every item fits the operation.
    For an unclear edit, show how to read the source. For other lists, show a usable example if one exists."""
    from greenware.errors import GreenwareError

    annotation = _hints(fn).get(name)
    message = f"{name} takes {_kind(annotation)}, and got the text {_shown(value)}"
    found = read_edit_objects(value, allow_python=True) if name == "replacements" else _as_list(value, annotation)
    example = _suggest_list(name, given or {}, found)
    if example is None:
        return GreenwareError("BAD_ARGUMENT", message, edit_source_step(given) if name == "replacements" else _omit_gap(name))
    if example is found:
        return GreenwareError("BAD_ARGUMENT", message, f"pass a list: {name}={found!r}")
    return GreenwareError("BAD_ARGUMENT", message, f"give {name} {_kind(annotation)}, for example {name}={example!r}. "
                                                   f"{_described(op, fn)}")


def refusal(op: str, fn, args: tuple, kwargs: dict):
    """The refusal of a call that is wrong before the operation runs, or None when the call can go ahead."""
    import inspect

    from greenware.errors import GreenwareError

    parameters = _arguments(fn)
    names = list(parameters)
    if len(args) > len(names):
        return GreenwareError("BAD_ARGUMENT", f"{op} takes {len(names)} arguments at most, and got {len(args)}",
                              _described(op, fn))
    given = dict(zip(names, args))
    for name, value in kwargs.items():
        if name not in parameters:
            return unknown_argument(op, fn, name)
        if name in given:
            return given_twice(op, fn, name)
        given[name] = value
    for name, value in given.items():
        if str(parameters[name].annotation).startswith("list[") and isinstance(value, (str, bytes)):
            return text_for_a_list(op, fn, name, value, given)
        if str(parameters[name].annotation).startswith("list[") and _a_list(value):
            if len(value) == 0:
                return empty_list(op, fn, name, given)
            if any(isinstance(v, str) and not v.strip() for v in value):
                return empty_item(op, fn, name, value, given)
    for name, parameter in parameters.items():
        if name not in given and parameter.default is inspect.Parameter.empty:
            return missing_argument(op, fn, name)
        if parameter.default is inspect.Parameter.empty and isinstance(given[name], str) and not given[name].strip():
            # `--program=` on the command line: refused here, not as "no program at " with an empty place.
            return GreenwareError("BAD_ARGUMENT", f"{op} was given an empty {name}", f"give {name}. {_described(op, fn)}")
    hints = _hints(fn)
    for name, value in given.items():
        if name in hints and not _fits(value, hints[name]):
            return wrong_type(op, fn, name, value, given)
    return None


def operation(name: str, *, pictures: bool = False, mcp: bool = True, targets: tuple[str, ...] = (),
              collection: bool = False):
    def register(fn):
        import functools

        if name in OPS or name in COLLECTION:
            raise ValueError(f"operation {name} registered twice")

        @functools.wraps(fn)
        def checked(*args, **kwargs):
            refused = refusal(name, fn, args, kwargs)
            if refused is not None:
                raise refused
            return fn(*args, **kwargs)

        def result_fields():
            """Map each possible SDK result type to its fields and types without running it."""
            from inspect import formatannotation
            from typing import get_args, get_type_hints
            result = get_type_hints(fn)["return"]
            return {t.__name__: {key: formatannotation(field.annotation)
                                 for key, field in t.model_fields.items()} for t in get_args(result) or (result,)
                    if hasattr(t, "model_fields")}

        checked.result_fields = result_fields

        registry = COLLECTION if collection else OPS
        registry[name] = Op(name, checked, pictures, mcp, targets)
        return checked

    return register


def load_all(*, collection: bool = False) -> dict[str, Op]:
    """Authoring operations, plus the collection tools when requested."""
    from greenware.ops import build, build_many, check, compare_views, discover, importers, init, matrix, measure, picture, qa_run, roblox, sheet, source, update  # noqa: F401

    if collection:
        from greenware.ops import checkout, export, first_look, library, remix  # noqa: F401

        return OPS | COLLECTION
    return OPS
