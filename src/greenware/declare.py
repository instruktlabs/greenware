"""Declared parameters (MS-16): a PARAMS entry may say what it allows, and a family's shared values are declared once.

A program's PARAMS holds plain values, as before, or declared ones made by the calls in DECLARING. A declared one's
default is what a plain value was: the program's `p` holds the same values either way, and the source id covers the
same values. What a declaration allows is checked where the program runs (run/child.py), on every route: a value
outside it is refused, never clamped. The sidecar lists the declarations and the values built with, under "params",
and the families a program takes, under "families"; a program with plain values only writes neither.

An author writes them as `declare.number(...)`, `declare.family(...)` and so on, after `from greenware import declare`. The rest of this module is Greenware's own: `dir(declare)` and `import *` from it show only
the calls in DECLARING.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass, field
from typing import Any

from greenware.errors import GreenwareError

DESCRIBE_CHARS = 200  # a description is one short line
UNIT_CHARS = 16
OPTIONS_MAX = 64
OPTION_CHARS = 80  # of one option's text, so a choice's row stays small in the sidecar and in source
SEED_HIGHEST = 2**31 - 1  # a seed every engine and a game's own code can hold as a signed 32-bit whole number
STEP_TOLERANCE = 1e-6  # of a step: (1.78 - 1.5) / 0.01 is 28.000000000000004
_HEX = re.compile(r"#[0-9A-Fa-f]{6}")
_DECLARE_STEP = "correct the declaration in the program's PARAMS, then build again"
# A family override builds successfully and reports a warning.
FAMILY_VALUE_REPLACED = "warn"


class BadDeclaration(GreenwareError):
    """A declaration that contradicts itself: lowest above highest, or a default outside what it allows."""

    def __init__(self, message: str, next: str = _DECLARE_STEP) -> None:
        super().__init__("BAD_DECLARATION", message, next)


def _number(value: Any) -> bool:
    try:  # an int too large for a float overflows here, and is no number a slider or an engine can hold
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _shown(value: Any) -> str:
    """A value in Python's words (True, None, 'race'), as every other refusal shows one, on every route alike."""
    try:
        text = repr(value)
    except (RecursionError, ValueError):  # an int too long to write out
        text = "a value too large to show"
    return text if len(text) <= 60 else text[:57] + "..."


def _call(kind: str) -> str:
    return f"declare.{kind}"


def _plain(value: Any) -> bool:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return False
    return True


def _text(label: str, value: Any, most: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or "\n" in value or len(value) > most:
        raise BadDeclaration(f"{label} must be one line of text, at most {most} characters, not {_shown(value)}")
    return value


@dataclass(frozen=True)
class Declared:
    """One declared parameter: its kind, its default, what it allows, and what it is for."""

    kind: str
    default: Any
    allows: dict = field(default_factory=dict)
    describe: str | None = None
    family: str | None = None  # the family it is shared through, if any
    module: str | None = None  # the module that declared that family
    digest: str | None = None  # of that family's declarations
    problem: tuple[str, str] | None = None  # why the declaration contradicts itself, refused once its name is known
    members: tuple = ()  # with a family: each value it shares, with its default, as (name, default)

    def table(self) -> dict:
        """What the sidecar lists for it, without the value built with."""
        row = {"kind": self.kind, **self.allows, "default": self.default}
        if self.describe is not None:
            row["describe"] = self.describe
        if self.family is not None:
            row["family"] = self.family
        return row

    def allowed(self) -> str:
        """What it allows, in words, as a refusal gives them."""
        a = self.allows
        if self.kind in ("number", "whole"):
            what = "a number" if self.kind == "number" else "a whole number"
            text = f"{what} from {_shown(a['lowest'])} to {_shown(a['highest'])}"
            if "step" in a:
                text += f" in steps of {_shown(a['step'])}"
            return text + (f" ({a['unit']})" if "unit" in a else "")
        if self.kind == "choice":
            return "one of " + ", ".join(_shown(o) for o in a["options"])
        if self.kind == "toggle":
            return "True or False (true or false in JSON)"
        if self.kind == "color":
            return "a colour as '#RRGGBB' text"
        if self.kind == "seed":
            return f"a whole number from 0 to {SEED_HIGHEST}"
        return "any value a PARAMS can hold"

    def fault(self, value: Any) -> str | None:
        """Why a value is not one it allows, or None."""
        a = self.allows
        if self.kind in ("number", "whole"):
            if not (_whole(value) if self.kind == "whole" else _number(value)):
                return "is not " + ("a whole number" if self.kind == "whole" else "a finite number")
            if not a["lowest"] <= value <= a["highest"]:
                return "is outside its range"
            if "step" in a:
                k = (value - a["lowest"]) / a["step"]
                if abs(k - round(k)) > STEP_TOLERANCE:
                    return "is not on a step"
            return None
        if self.kind == "choice":
            return None if _option_key(value) in {_option_key(o) for o in a["options"]} else "is not offered"
        if self.kind == "toggle":
            return None if isinstance(value, bool) else "is not True or False"
        if self.kind == "color":
            return None if isinstance(value, str) and _HEX.fullmatch(value) else "is not '#RRGGBB' text"
        if self.kind == "seed":
            return None if _whole(value) and 0 <= value <= SEED_HIGHEST else "is not a whole number from 0 to " \
                                                                             f"{SEED_HIGHEST}"
        return None if _plain(value) else "is not plain data"

    def nearest_step(self, value: float) -> str:
        """The steps either side of a value within the range, each one the declaration allows."""
        a = self.allows
        k = math.floor((value - a["lowest"]) / a["step"])
        near = [_on_step(a["lowest"], a["step"], n, self.kind == "whole") for n in (k, k + 1)]
        near = [x for x in near if self.fault(x) is None]
        return "such as " + " or ".join(_shown(x) for x in near)


def _on_step(lowest, step, n: int, whole: bool):
    """The n-th step from lowest, written as a person would (0.95, not 0.9500000000000001)."""
    x = lowest + n * step
    return int(round(x)) if whole else round(x, 12)


def _option_key(value: Any):
    """A choice's option as Python compares it, except that True and False are never 1 and 0 (as for a scene's
    parameters, MS-02): 1 and 1.0 are one option, True and 1 are two."""
    if isinstance(value, bool):
        return ("bool", value)
    if _number(value):
        return ("number", value)
    if isinstance(value, str):
        return ("text", value)
    return ("other", repr(value))


def _ranged(kind: str, default, lowest, highest, step, unit, describe, suggest) -> Declared:
    ok = _whole if kind == "whole" else _number
    what = "whole numbers" if kind == "whole" else "finite numbers"
    for label, v in (("lowest", lowest), ("highest", highest), ("default", default)):
        if not ok(v):
            raise BadDeclaration(f"the {label} of {_call(kind)} must be a {what[:-1]}, not {_shown(v)}")
    if lowest > highest:
        raise BadDeclaration(f"{_call(kind)} has its lowest, {_shown(lowest)}, above its highest, "
                             f"{_shown(highest)}", "swap them, or correct one, then build again")
    allows: dict[str, Any] = {"lowest": lowest, "highest": highest}
    if step is not None:
        if not ok(step) or step <= 0:
            raise BadDeclaration(f"the step of {_call(kind)} must be one of the {what} above 0, not {_shown(step)}")
        steps = (highest - lowest) / step
        if abs(steps - round(steps)) > STEP_TOLERANCE:  # its own highest would be off its steps
            below, above = (_on_step(lowest, step, n, kind == "whole") for n in (math.floor(steps), math.ceil(steps)))
            raise BadDeclaration(f"{_call(kind)}'s highest, {_shown(highest)}, is not a whole number of steps of "
                                 f"{_shown(step)} from its lowest, {_shown(lowest)}",
                                 f"make its highest {_shown(below)} or {_shown(above)}, or change its step, then build "
                                 "again")
        allows["step"] = step
    if unit is not None:
        allows["unit"] = _text("a unit", unit, UNIT_CHARS)
    if suggest is not None:
        if not isinstance(suggest, (list, tuple)) or len(suggest) != 2 or not all(ok(v) for v in suggest):
            raise BadDeclaration(f"{_call(kind)}'s suggest must be two {what}, (from, to), not {_shown(suggest)}")
        first, last = suggest
        if not lowest <= first <= last <= highest:
            raise BadDeclaration(f"{_call(kind)} suggests {_shown(first)} to {_shown(last)}, which is not a range "
                                 f"within {_shown(lowest)} to {_shown(highest)}")
        if not first <= default <= last:
            raise BadDeclaration(f"{_call(kind)}'s default, {_shown(default)}, is outside the {_shown(first)} to "
                                 f"{_shown(last)} it suggests", "suggest a range that holds the default, then build "
                                 "again")
        allows["suggest"] = [first, last]
    made = Declared(kind, default, allows, _text("a description", describe, DESCRIBE_CHARS))
    if (fault := made.fault(default)) is not None:
        raise BadDeclaration(f"{_call(kind)}'s default, {_shown(default)}, {fault}: it allows "
                             f"{made.allowed()}", "give it a default it allows, then build again")
    return made


def number(default: float, lowest: float, highest: float, *, step: float | None = None, unit: str | None = None,
           describe: str | None = None, suggest: tuple[float, float] | None = None) -> Declared:
    """A real number from lowest to highest, such as a height in metres; with a step, only the steps from lowest. A
    value outside the (from, to) you suggest still builds, with a warning."""
    return _held("number", default, lambda: _ranged("number", default, lowest, highest, step, unit, describe, suggest))


def whole(default: int, lowest: int, highest: int, *, step: int | None = None, unit: str | None = None,
          describe: str | None = None, suggest: tuple[int, int] | None = None) -> Declared:
    """A whole number from lowest to highest, such as a count of leaves; with a step, only the steps from lowest. A
    value outside the (from, to) you suggest still builds, with a warning."""
    return _held("whole", default, lambda: _ranged("whole", default, lowest, highest, step, unit, describe, suggest))


def choice(default: Any, options: list, *, describe: str | None = None) -> Declared:
    """One of a list of options: text, numbers, or True and False."""
    return _held("choice", default, lambda: _choice(default, options, describe))


def _choice(default: Any, options: list, describe: str | None) -> Declared:
    if not isinstance(options, (list, tuple)) or not 1 <= len(options) <= OPTIONS_MAX:
        raise BadDeclaration(f"declare.choice's options must be a list of 1 to {OPTIONS_MAX} values, not {_shown(options)}")
    seen = set()
    for o in options:
        if not (isinstance(o, (str, bool)) or _number(o)):
            raise BadDeclaration(f"declare.choice's options must be text, numbers, True or False, not {_shown(o)}")
        if isinstance(o, str) and len(o) > OPTION_CHARS:
            raise BadDeclaration(f"declare.choice's option {_shown(o)} is over {OPTION_CHARS} characters",
                                 "give it a shorter option, then build again")
        key = _option_key(o)
        if key in seen:
            raise BadDeclaration(f"declare.choice offers {_shown(o)} twice", "offer each option once, then build again")
        seen.add(key)
    made = Declared("choice", default, {"options": list(options)}, _text("a description", describe, DESCRIBE_CHARS))
    if made.fault(default) is not None:
        raise BadDeclaration(f"declare.choice's default, {_shown(default)}, is not among its options: it allows "
                             f"{made.allowed()}", "give it a default among its options, then build again")
    return made


def toggle(default: bool, *, describe: str | None = None) -> Declared:
    """On or off: True or False."""
    return _held("toggle", default, lambda: _single("toggle", default, describe))


def color(default: str, *, describe: str | None = None) -> Declared:
    """A colour as '#RRGGBB' text, as a material's base_color takes it."""
    return _held("color", default, lambda: _single("color", default, describe))


def seed(default: int, *, describe: str | None = None) -> Declared:
    """A seed for streams(): a whole number from 0 to 2,147,483,647."""
    return _held("seed", default, lambda: _single("seed", default, describe))


def _held(kind: str, default: Any, make) -> Declared:
    """The declaration, or one that holds why it contradicts itself: the build refuses it by its parameter's name."""
    try:
        return make()
    except BadDeclaration as e:
        return Declared(kind, default, problem=(e.message, e.next))


def _single(kind: str, default: Any, describe: str | None) -> Declared:
    made = Declared(kind, default, {}, _text("a description", describe, DESCRIBE_CHARS))
    if made.fault(default) is not None:
        raise BadDeclaration(f"{_call(kind)}'s default, {_shown(default)}, is not {made.allowed()}",
                             "give it a default it allows, then build again")
    return made


def family(name: str, **values: Any) -> dict[str, Declared]:
    """Values a family of assets shares, declared once in a module its programs import: `SKIER = declare.family(
    "skier", height=declare.number(1.78, 1.5, 2.0))` in family.py, then `PARAMS = {**SKIER, ...}` in each program.
    Each bundle records the family's name, its module and a digest of its declarations, with the values it was built
    with."""
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name):
        raise BadDeclaration(f"a family is named by text such as 'skier', not {_shown(name)}")
    if not values:
        raise BadDeclaration(f"family {name!r} shares no values", "give it values, such as height=declare.number(...)")
    made = {k: v if isinstance(v, Declared) else Declared("plain", _checked_plain(k, v)) for k, v in values.items()}
    for k, v in made.items():
        if v.family is not None:
            raise BadDeclaration(f"family {name!r} takes {k} from family {v.family!r}: a value has one family",
                                 "declare it in one family only, then build again")
    digest = hashlib.sha256(json.dumps({"family": name, "values": {k: v.table() for k, v in made.items()}},
                                       sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    module = sys._getframe(1).f_globals.get("__name__", "")
    if module == "greenware_program":  # declared in the program itself, which run/child.py loads by that name
        module = "the program"
    members = tuple((k, v.default) for k, v in made.items())
    return {k: Declared(v.kind, v.default, v.allows, v.describe, name, module, digest, v.problem, members)
            for k, v in made.items()}


def _checked_plain(name: str, value: Any) -> Any:
    if not _plain(value):
        raise BadDeclaration(f"{name} is {_shown(value)}, which a PARAMS cannot hold")
    return value


# The declaring calls, by the names a program uses. Proposals: renaming one here renames it everywhere.
DECLARING = {"number": number, "whole": whole, "choice": choice, "toggle": toggle, "color": color, "seed": seed,
             "family": family}


def resolve(declared: dict, given: dict, joined: list | tuple = ()) -> tuple[dict, dict | None]:
    """The values a program is built with, and what the sidecar lists of them (None when nothing is declared). A
    value given that its declaration does not allow is refused, named, with what it allows. `joined` holds the
    families PARAMS spreads (`**SKIER`), found by `spread_families`: a family whose every value PARAMS replaced leaves
    nothing of itself in PARAMS, and is still taken part in."""
    for k, v in declared.items():
        if isinstance(v, Declared) and v.problem is not None:
            raise BadDeclaration(f"{k} in PARAMS: {v.problem[0]}", v.problem[1])
        if not isinstance(v, Declared) and _holds_declared(v):
            raise BadDeclaration(f"{k} in PARAMS holds a declaration inside a list or dict, and a declaration is a "
                                 "parameter's whole value", f"declare {k} itself, such as {k}=declare.number(...), or "
                                 "give it a plain value, then build again")
    taken = _families(declared, joined)
    values = {k: v.default if isinstance(v, Declared) else v for k, v in declared.items()}
    refusals = []
    for name, value in given.items():
        d = declared.get(name)
        if isinstance(d, Declared) and (fault := d.fault(value)) is not None:
            refusals.append((name, value, d, fault))
    if refusals:
        message = "; ".join(f"{n} is {_shown(v)}, which {fault}: its PARAMS allows {d.allowed()}"
                            for n, v, d, fault in refusals)
        n, v, d, fault = refusals[0]
        step = (f"give {n} a value on a step, {d.nearest_step(v)}" if fault == "is not on a step"
                else f"give {n} {d.allowed()}")
        raise GreenwareError("BAD_PARAM", message, f"{step}, or leave it out for its default, {_shown(d.default)}")
    values.update(given)
    if not any(isinstance(v, Declared) for v in declared.values()) and not taken:
        return values, None
    rows = {k: {**(v.table() if isinstance(v, Declared) else {"kind": "plain", "default": v}), "value": values[k]}
            for k, v in declared.items()}
    families: dict[str, dict] = {}
    for name, (one, members) in taken.items():
        fam = families[name] = {"module": one.module, "digest": one.digest, "values": {}}
        for k, default in members:
            v = declared.get(k)
            written = v.default if isinstance(v, Declared) else v
            if isinstance(v, Declared) and v.family == name:
                fam["values"][k] = values[k]
            elif k in declared and _same(written, default):  # replaced by the family's own value: still the family's
                fam["values"][k] = values[k]
                rows[k]["family"] = name
            elif k in declared:  # PARAMS replaced the family's value with one of its own
                fam.setdefault("replaced", {})[k] = {"value": values[k], "family_default": default}
                rows[k]["left"] = name
        if "replaced" in fam and FAMILY_VALUE_REPLACED == "refuse":
            raise BadDeclaration(f"{', '.join(fam['replaced'])} in PARAMS replaces family {name!r}'s value")
    table = {"params": rows}
    if families:
        table["families"] = families
    return values, table


def _holds_declared(value: Any) -> bool:
    if isinstance(value, Declared):
        return True
    if isinstance(value, dict):
        return any(_holds_declared(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_holds_declared(v) for v in value)
    return False


def _families(declared: dict, joined=()) -> dict:
    """Each family PARAMS takes: one of its declarations and its members. One name with two different sets of
    declarations is refused: two families of one name would record one digest for both. So is one value shared by two
    families PARAMS takes: a value has one family."""
    taken: dict[str, tuple] = {}
    found = [v for v in declared.values() if isinstance(v, Declared) and v.family is not None]
    found += [next(iter(fam.values())) for fam in joined]
    for v in found:
        first = taken.setdefault(v.family, (v, v.members))[0]
        if first.digest != v.digest:
            raise BadDeclaration(f"family {v.family!r} is named twice in PARAMS, by two different declarations",
                                 f"give one of them another name than {v.family!r}, or take it from one "
                                 "module, then build again")
    owner: dict[str, str] = {}
    for name, (_, members) in taken.items():
        for k, _default in members:
            if owner.setdefault(k, name) != name:
                raise BadDeclaration(f"{k} is shared by family {owner[k]!r} and family {name!r}, and PARAMS takes "
                                     "both: a value has one family", f"spread only one of them into PARAMS, or "
                                     f"rename {k} in one family, then build again")
    return taken


def _same(a: Any, b: Any) -> bool:
    """Equal as Python counts it, except that True and False are never 1 and 0."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    try:
        return bool(a == b)
    except Exception:
        return False


def _is_family(value: Any) -> bool:
    """A dict that declare.family made: every value a declaration of one family."""
    return (isinstance(value, dict) and bool(value) and all(isinstance(v, Declared) and v.family for v in
                                                             value.values())
            and len({(v.family, v.digest) for v in value.values()}) == 1)


def spread_families(text: str, namespace: dict) -> list[dict]:
    """The families the program's PARAMS spreads, `**SKIER` or `**fam.SKIER`, read from its text and found in its
    namespace after it ran. Only a spread joins a family: a plain value that only shares a member's name is the
    program's own. A PARAMS that is not written as one dict shows no spreads, and only its declarations are seen."""
    import ast

    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    node = None
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "PARAMS"
                                                     for x in statement.targets):
            node = statement.value
        elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name) \
                and statement.target.id == "PARAMS":
            node = statement.value
    if not isinstance(node, ast.Dict):
        return []
    found = []
    for key, value in zip(node.keys, node.values):
        if key is not None:
            continue
        names = []
        while isinstance(value, ast.Attribute):
            names.insert(0, value.attr)
            value = value.value
        if not isinstance(value, ast.Name):
            continue
        obj = namespace.get(value.id)
        for name in names:
            obj = getattr(obj, name, None)
        if _is_family(obj):
            found.append(obj)
    return found


WARNINGS_CHARS = 2_000  # of the build's answer, for these warnings: it is held to REPORT_CHARS (MS-15)


def family_warnings(table: dict | None, skip: set | frozenset = frozenset()) -> list[str]:
    """The build's warning for each family whose value its PARAMS replaced: one line a family, naming at most three of
    its values, and the lines cut to WARNINGS_CHARS, saying how many families were left out."""
    lines, used = [], 0
    replacing = [(n, f) for n, f in ((table or {}).get("families") or {}).items() if f.get("replaced") and n not in skip]
    for i, (name, fam) in enumerate(replacing):
        said = [f"{k} is {_shown(r['value'])} here and {_shown(r['family_default'])} in the family"
                for k, r in fam["replaced"].items()]
        more = f", and {len(said) - 3} more in the sidecar" if len(said) > 3 else ""
        line = (f"family {name!r}: this program's PARAMS replaces its shared value: {', '.join(said[:3])}{more}. "
                "Other assets of the family keep the family's")
        if used + len(line) > WARNINGS_CHARS:
            lines.append(f"and {len(replacing) - i} more families whose values this program's PARAMS replaces: "
                         "read the sidecar's families")
            break
        lines.append(line)
        used += len(line)
    return lines


def suggestion_warnings(table: dict | None) -> list[str]:
    """The build's one warning for values outside the range their declarations suggest, naming at most three."""
    said = [f"{k} is {_shown(row['value'])} and {_shown(row['suggest'][0])} to {_shown(row['suggest'][1])} is suggested"
            for k, row in ((table or {}).get("params") or {}).items()
            if "suggest" in row and not row["suggest"][0] <= row["value"] <= row["suggest"][1]]
    if not said:
        return []
    more = f", and {len(said) - 3} more in the sidecar" if len(said) > 3 else ""
    return [f"PARAMS outside the suggested range: {', '.join(said[:3])}{more}. It is built as given. Look closely at "
            "what these values shape"]


def family_mismatches(assets: list[tuple[str, dict | None]]) -> list[str]:
    """Where assets that take one family were built with different declarations of it, or different values of it:
    one line for each, naming the assets and the value. `assets` is each asset's name with what its sidecar lists."""
    seen: dict[str, list[tuple[str, dict]]] = {}
    for asset, table in assets:
        for name, fam in ((table or {}).get("families") or {}).items():
            seen.setdefault(name, []).append((asset, fam))
    lines = []
    for name, rows in seen.items():
        rows = [(asset, {**fam, "values": {**fam["values"], **{k: r["value"] for k, r in
                                                               (fam.get("replaced") or {}).items()}}})
                for asset, fam in rows]  # a value an asset replaced is the one it was built with
        digests = {}
        for asset, fam in rows:
            digests.setdefault(fam["digest"], []).append(asset)
        if len(digests) > 1:
            lines.append(f"family {name!r} is declared differently in what " + " and what ".join(
                f"{', '.join(dict.fromkeys(a))} took ({d[:8]}..)" for d, a in digests.items())
                + ": build them from one module")
            continue
        for value in dict.fromkeys(v for _, fam in rows for v in fam["values"]):
            built = {}
            for asset, fam in rows:
                if value in fam["values"]:
                    built.setdefault(_shown(fam["values"][value]), []).append(asset)
            if len(built) > 1:
                lines.append(f"family {name!r} shares {value}, and its assets were built with different values: "
                             + "; ".join(f"{v} in {', '.join(dict.fromkeys(a))}" for v, a in built.items()))
    return lines


__all__ = list(DECLARING)


def __dir__() -> list[str]:
    return list(DECLARING)
