"""The CLI: `greenware <operation>`, made by Cyclopts from the operations table's own signatures.

Readable text by default; `--json` prints the result in its schema. Parameters typed as dicts take JSON
text on the command line. A list takes several values after one flag, separated by spaces or commas, or the flag
repeated: `--ids a b`, `--ids a,b` and `--ids a --ids b` are the same list. A list of dicts (`--views`,
`--replacements`) takes one JSON object per value, spaced or repeated, or one JSON list. A list option with nothing
after it, or an empty list, is refused, as the SDK and MCP refuse an empty list. Exit codes: 0 done, 2 a Greenware
failure (with its code), 1 any other error.
"""
from __future__ import annotations

import inspect
import json
import os
import re
import sys
import typing

EXIT_FAILURE = 2


def _json_typed(annotation) -> bool:
    """Dicts, and lists of them, take JSON text on the command line."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if annotation is dict or origin is dict:
        return True
    return any(_json_typed(a) for a in args if a is not type(None))


def _list_item(annotation):
    """The item type of a parameter that is a list of plain values, or None when it is not such a list."""
    for a in (annotation, *typing.get_args(annotation)):
        if a is list:
            return str
        if typing.get_origin(a) is list:
            return (typing.get_args(a) or (str,))[0]
    return None


def _item(text: str, item):
    """One value of a list, as the SDK would be given it: a number where the list holds numbers."""
    kinds = set(typing.get_args(item)) or {item}
    # Plain digits only: `03`, `+3` and `1_0` stay text (or are refused), as the SDK would treat them.
    if int in kinds and re.fullmatch(r"0|[1-9][0-9]*", text):
        return int(text)
    if int in kinds and str not in kinds:
        raise ValueError(text)
    if float in kinds and str not in kinds:
        if not re.fullmatch(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", text):
            raise ValueError(text)  # becomes BAD_ARGUMENT in the caller
        return float(text)
    return text


def _shown_item(text: str, item):
    """A value of a list as a refusal shows it: as the SDK would have it, or as the text when it is no such value."""
    try:
        return _item(text, item) if text else text
    except ValueError:
        return text


def _spelt(text: str):
    """The value a text spells, for a refusal: '2.5' is 2.5 and '3' is 3, so the message reads as the SDK's."""
    if re.fullmatch(r"-?[0-9]+", text.strip()):
        return int(text)
    if re.fullmatch(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", text.strip()):
        return float(text)
    return text


def _object_list(annotation) -> bool:
    """A parameter that is a list of dicts (`views`, `replacements`): each value on the command line is JSON."""
    for a in (annotation, *typing.get_args(annotation)):
        if typing.get_origin(a) is list and typing.get_args(a) and (
                typing.get_args(a)[0] is dict or typing.get_origin(typing.get_args(a)[0]) is dict):
            return True
    return False


def _list_pieces(given: list[str]) -> tuple[list[str], bool]:
    """Every value of a list option, however it was written: spaced, with commas, repeated, or one pasted Python or
    JSON list (`"['a', 'b']"`). Empty values are kept as empty text, so they can be refused. The second answer is
    True when the values were one pasted list."""
    pasted = _pasted(given)
    if pasted is not None:
        return [v.strip() for v in pasted], True
    return [t.strip() for value in given for t in value.split(",")], False


def _pasted(given: list[str]) -> list[str] | None:
    """The values of one pasted Python or JSON list of names or numbers, as written (`'[" "]'` is one blank value),
    or None when the values are not one such list."""
    if len(given) == 1 and given[0].strip().startswith("[") and given[0].strip().endswith("]"):
        try:
            pasted = json.loads(given[0].replace("'", '"'))
        except json.JSONDecodeError:
            pasted = None
        if isinstance(pasted, list) and all(isinstance(v, (str, int, float)) and not isinstance(v, bool) for v in pasted):
            return [str(v) for v in pasted]
    return None


def _unbracketed(texts: list[str]) -> list[str]:
    """The values of a list pasted without its quotes, or with some (`[kind:box,`, `'["kind:box"]'`): brackets and
    quotes left on each value dropped, as no name or number holds one."""
    return [v for v in (t.strip("[]'\" ") for t in texts) if v]


def _bracket_step(op, fn, name: str, item, values: list[str], kwargs: dict) -> str:
    """The step for a list pasted without its quotes: the values without brackets, and as one JSON list, only when
    each is a value the operation takes; else the list's own example. A step never echoes text it has not checked."""
    from greenware.ops.table import _finite, _suggest_list, list_next_step

    flag = f"--{name.replace('_', '-')}"
    try:
        items = [_item(v, item) for v in values]
    except ValueError:
        items = None
    if values and items is not None and all(_finite(v) for v in items) and _suggest_list(name, kwargs, items) is items:
        return (f"write the values without brackets, as in {flag} {' '.join(values)}, or paste a JSON list in single "
                f"quotes, as in {flag} '{json.dumps(items)}'")
    return f"write the values without brackets: {list_next_step(fn, name, kwargs)}"


def _edit_step(values: list[str], kwargs: dict) -> str:
    """Recover every pasted replacement or give the read-only source call."""
    from greenware.ops.table import _valid_replacements, edit_source_step, read_edit_objects, shell_command

    replacements = []
    for text in values:
        items = read_edit_objects(text, allow_python=True)
        if not items:
            return edit_source_step(kwargs)
        replacements.extend(items)
    if not _valid_replacements(replacements):
        return edit_source_step(kwargs)
    arguments = {**kwargs, "replacements": replacements}
    return f"write the replacements as JSON, as in {shell_command('edit', arguments)}."


# What a JSON option's example shows.
_JSON_EXAMPLES = {"params": """'{"seed": 2}'"""}
_PS51 = ("To avoid shell quoting, pass '@values.json' with UTF-8 JSON from this folder. "
         "Windows PowerShell 5.1 strips the inner quotes: there, write each one as \\\"")


def _json_argument(value: str, name: str) -> str:
    """Expand only explicit file arguments on structured CLI flags, never MCP or SDK values."""
    if not value.startswith("@"):
        return value
    from pathlib import Path
    from greenware.errors import GreenwareError

    try:
        path = Path(value[1:])
        if (path.suffix.lower() != ".json" or path.is_absolute() or path.drive or ".." in path.parts
                or not path.resolve().is_relative_to(Path.cwd().resolve()) or not path.is_file()):
            raise ValueError
        with path.open("rb") as stream:
            raw = stream.read(1_048_577)
        if len(raw) > 1_048_576:
            raise ValueError
        text = raw.decode("utf-8-sig")
        data = json.loads(text)
        if not isinstance(data, (dict, list)):
            raise ValueError
        return text
    except (OSError, ValueError, RuntimeError):
        raise GreenwareError("BAD_ARGUMENT", f"--{name.replace('_', '-')} could not read its JSON file.",
                             "Use '@values.json' with a UTF-8 object or array up to 1 MiB under the current folder.") from None


def _described(fn, name: str) -> str:
    """The parameter's own description from the docstring, without the SDK's own list example."""
    # The operations write their arguments as `name: text`, one to a paragraph, under "Args:".
    found = re.search(rf"^[ \t]+{re.escape(name)}:[ \t]*(?P<text>.*?)(?=^[ \t]+\w+:|^\s*$|\Z)", fn.__doc__ or "", re.M | re.S)
    described = found.group("text") if found else ""
    # The docstring's example is the SDK's list; on the command line the forms below replace it.
    described = re.sub(r"\s*\((?:e\.g\.|for example)[^()]*\[[^()]*\)", "", described)
    return " ".join(described.split())


def _list_help(fn, name: str, flag: str, item) -> str:
    """The parameter's own description from the docstring, with how a list is written on the command line."""
    if name in ("grid", "overlays"):
        from greenware.ops.table import LIST_EXAMPLES

        a, b = map(str, LIST_EXAMPLES[name])
    else:
        a, b = ("2", "5") if item in (float, int) else ("a", "b")
    return (f"{_described(fn, name)} Several values: `{flag} {a} {b}`, `{flag} {a},{b}` or "
            f"`{flag} {a} {flag} {b}`.").strip()


def _object_help(fn, name: str, flag: str) -> str:
    """The same for a list of dicts: each value is one JSON object, or a JSON list of them."""
    from greenware.ops.table import LIST_EXAMPLES

    one = "'" + json.dumps((LIST_EXAMPLES.get(name) or [{"key": "value"}])[0]) + "'"
    return (f"{_described(fn, name)} Each value is a JSON object, in single quotes: `{flag} {one} {one}`, "
            f"`{flag} {one} {flag} {one}`, one JSON list `{flag} '[...]'`, or a UTF-8 file `{flag} '@values.json'`.").strip()


def _objects(op, fn, name: str, given: list[str], kwargs: dict | None = None):
    """The list a list-of-dicts option stands for, or the refusal of it. A value that is a JSON list is spread, one
    that is a JSON object is one item, and `{..},{..}` is read as the list it spells. Items are passed on as they are:
    the operation says more about a wrong one than this could. An empty JSON list beside other values is refused, as
    a blank value beside them is."""
    from greenware.errors import GreenwareError
    from greenware.ops.table import LIST_EXAMPLES, empty_item, empty_list, list_next_step, shell_command

    flag = f"--{name.replace('_', '-')}"
    if not any(t.strip() for t in given):
        return GreenwareError("BAD_ARGUMENT", f"{flag} was given no value", list_next_step(fn, name, kwargs))
    if not all(t.strip() for t in given):
        return empty_item(op.name, fn, name, given, kwargs)
    items, emptied = [], False
    for text in given:
        if name == "replacements":
            from greenware.ops.table import read_edit_objects

            parsed = read_edit_objects(text, allow_python=False)
            if parsed is None:
                return GreenwareError("BAD_ARGUMENT", f"{flag} takes JSON objects, or a JSON list of them, and got {text!r}",
                                      _edit_step(given, kwargs or {}))
            items.extend(parsed)
            emptied = emptied or not parsed
            continue
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            try:
                value = json.loads(f"[{text}]")
            except json.JSONDecodeError:
                value = None
        if isinstance(value, list):
            items += value
            emptied = emptied or not value
        elif isinstance(value, dict):
            items.append(value)
        else:
            example = (LIST_EXAMPLES.get(name) or [{"key": "value"}])[0]
            one = "'" + json.dumps(example) + "'"
            arguments = {p.name: (kwargs or {}).get(p.name, p.name) for p in inspect.signature(fn).parameters.values()
                         if p.default is inspect.Parameter.empty and p.name != name}
            command = shell_command(op.name, {**arguments, name: example})
            step = (f"write each as a JSON object in single quotes, as in {command}. "
                    f"Several are spaced or repeated: {flag} {one} {one}. {_PS51}")
            return GreenwareError(
                "BAD_ARGUMENT", f"{flag} takes JSON objects, or a JSON list of them, and got {text!r}",
                step)
    if not items:
        return empty_list(op.name, fn, name, kwargs)
    if emptied:  # `--views '{...}' '[]'`: an empty list beside real values, most often an unset variable
        return empty_item(op.name, fn, name, given, kwargs)
    return items


def _command(op):
    from cyclopts import Parameter

    fn = op.fn
    hints = typing.get_type_hints(fn)
    sig = inspect.signature(fn)
    params, json_names, list_items, whole, object_lists = [], set(), {}, set(), set()
    for p in sig.parameters.values():
        ann = hints.get(p.name, str)
        flag = f"--{p.name.replace('_', '-')}"
        setting = Parameter(name=flag)
        if ann is int or ann == (int | None):
            # Kept as text and converted in run(): Cyclopts would round `--limit 2.5` to 2, where the SDK refuses 2.5.
            whole.add(p.name)
            setting = Parameter(name=flag, converter=lambda type_, tokens: tokens[-1].value)
        elif _object_list(ann):
            # Each value is JSON: an object is one item, a list is spread. Read as text and converted in run().
            object_lists.add(p.name)
            ann = list[str] if p.default is inspect.Parameter.empty else list[str] | None
            setting = Parameter(name=flag, consume_multiple=True, negative_iterable=(), help=_object_help(fn, p.name, flag))
        elif _json_typed(ann):
            json_names.add(p.name)
            ann = str | None
            setting = Parameter(name=flag, help=f"{_described(fn, p.name)} Inline JSON or a UTF-8 file '@values.json'.")
        elif _list_item(ann) is not None:
            # Read every value as text, then split and convert here: Cyclopts alone takes `--ids a --ids b` only.
            list_items[p.name] = _list_item(ann)
            ann = list[str] if p.default is inspect.Parameter.empty else list[str] | None
            setting = Parameter(name=flag, consume_multiple=True, negative_iterable=(), help=_list_help(fn, p.name, flag, list_items[p.name]))
        params.append(p.replace(annotation=typing.Annotated[ann, setting], kind=inspect.Parameter.KEYWORD_ONLY))
    if op.name == "discover":
        params.append(inspect.Parameter("path", inspect.Parameter.KEYWORD_ONLY, default=None,
                      annotation=typing.Annotated[str | None, Parameter(name="--path",
                          help="With --capabilities, inspect this initialized workspace from its parent.")]))
    params.append(inspect.Parameter("json", inspect.Parameter.KEYWORD_ONLY, default=False,
                                    annotation=typing.Annotated[bool, Parameter(name="--json", negative=())]))

    def refuse(as_json: bool, message: str, next_step: str) -> int:
        from greenware.errors import GreenwareError

        return _refused(GreenwareError("BAD_ARGUMENT", message, next_step), as_json)

    def run(**kwargs):
        from greenware.errors import GreenwareError
        from greenware.ops.table import empty_item, empty_list, list_next_step, wrong_type

        as_json = kwargs.pop("json", False)
        try:
            for name in sorted(json_names | object_lists):
                if kwargs.get(name) is not None:
                    kwargs[name] = ([_json_argument(t, name) for t in kwargs[name]] if name in object_lists
                                    else _json_argument(kwargs[name], name))
        except GreenwareError as exc:
            return _refused(exc, as_json)
        for name in whole:
            text = kwargs.get(name)
            if isinstance(text, str):
                if re.fullmatch(r"-?[0-9]+", text.strip()):
                    kwargs[name] = int(text)
                else:  # refused as the SDK refuses the value the text spells: 2.5 for `--limit 2.5`
                    return _refused(wrong_type(op.name, fn, name, _spelt(text)), as_json)
        for name in json_names:
            if kwargs.get(name) is not None:
                try:
                    kwargs[name] = json.loads(kwargs[name])
                except RecursionError:
                    return refuse(as_json, f"--{name.replace('_', '-')} is nested too deep",
                                  "give it simpler values, as the program's PARAMS holds them")
                except json.JSONDecodeError:
                    example = _JSON_EXAMPLES.get(name, """'{"seed": 2}'""")
                    return refuse(as_json, f"--{name.replace('_', '-')} must be JSON, and got {kwargs[name]!r}",
                                  f"for example --{name.replace('_', '-')} {example}. JSON writes True, False and "
                                  f"None as true, false and null. {_PS51}")
        for name in object_lists:
            if kwargs.get(name) is not None:
                found = _objects(op, fn, name, kwargs[name], kwargs)
                if isinstance(found, GreenwareError):
                    return _refused(found, as_json)
                kwargs[name] = found
        for name, item in list_items.items():
            if kwargs.get(name) is not None:
                flag = f"--{name.replace('_', '-')}"
                pieces, pasted = _list_pieces(kwargs[name])
                texts = [t for t in pieces if t]
                if pasted and not pieces:  # `--engines "[]"`: the empty list itself, refused as the SDK refuses it
                    return _refused(empty_list(op.name, fn, name, kwargs), as_json)
                if pasted and len(texts) < len(pieces):
                    # `--ids '[" "]'`: the SDK's refusal of the same list, its values as written.
                    return _refused(empty_item(op.name, fn, name, [_shown_item(t, item) for t in _pasted(kwargs[name])], kwargs),
                                    as_json)
                if not texts:
                    # An option with nothing after it is a mistake (an unset shell variable, a stray comma). Never
                    # read it as "all": `matrix --engines` would start every engine.
                    return refuse(as_json, f"{flag} was given no value", list_next_step(fn, name, kwargs))
                bracketed = next((t for t in texts if t.startswith("[") or t.endswith("]")), None)
                if bracketed is not None:  # `--ids "[kind:box, api:levels]"`, a list pasted without its quotes
                    message = f"{flag} was given {bracketed!r}: a list on the command line has no brackets"
                    return refuse(as_json, message, _bracket_step(op, fn, name, item, _unbracketed(texts), kwargs))
                if len(texts) < len(pieces):  # `--engines blender ""`: an unset variable beside a value
                    return _refused(empty_item(op.name, fn, name, [_shown_item(t, item) for t in pieces], kwargs), as_json)
                try:
                    kwargs[name] = [_item(t, item) for t in texts]
                except ValueError:
                    # The SDK's refusal of the same list, with each value that is a number read as one.
                    return _refused(wrong_type(op.name, fn, name, [_spelt(t) for t in texts]), as_json)
        if op.name == "discover" and (folder := kwargs.pop("path", None)) is not None:
            # CLI only. A server must always answer for its own root.
            from contextlib import chdir
            from greenware.ops.library import _path
            from greenware.workspace import MARKER, _descriptor, _read
            if not kwargs.get("capabilities"):
                return refuse(as_json, "--path requires --capabilities",
                              "use greenware discover --capabilities --path studio")
            try:
                root = _path(folder)
                _descriptor(_read(root / MARKER))
                with chdir(root):
                    return _run(fn, as_json, kwargs)
            except GreenwareError as exc:
                return _refused(exc, as_json)
            except (OSError, ValueError):
                return refuse(as_json, "Cannot open the requested workspace.", "Check --path and folder access.")
        return _run(fn, as_json, kwargs)

    run.__name__ = op.name
    run.__doc__ = fn.__doc__
    run.__signature__ = sig.replace(parameters=params, return_annotation=int)
    run.__annotations__ = {p.name: p.annotation for p in params} | {"return": int}
    return run


def _refused(e, as_json: bool) -> int:
    """Show a refusal: its JSON on standard output with --json, else its message and next step on standard error."""
    if as_json:
        print(json.dumps(e.to_json()))
    else:
        print(f"{e.code}: {e.message}", file=sys.stderr)
        if e.next:
            print(f"next: {e.next}", file=sys.stderr)
    return EXIT_FAILURE


def _run(fn, as_json: bool, kwargs: dict) -> int:
    from greenware.errors import GreenwareError

    try:
        result = fn(**kwargs)
    except GreenwareError as e:
        return _refused(e, as_json)
    print(result.model_dump_json(ensure_ascii=True) if as_json else result.text())
    return EXIT_FAILURE if getattr(result, "ok", True) is False else 0


_BOOL_WORDS = {"true", "false", "yes", "no", "1", "0", "on", "off", "t", "f", "y", "n"}


def _misread(op, tokens: list[str], missing: str | None):
    """What a command line Cyclopts could not read most likely meant: a misspelt option, a value after a True-or-False
    flag, or a required value written without its option. None when it is none of these."""
    from greenware.errors import GreenwareError
    from greenware.ops.table import unknown_argument

    hints = typing.get_type_hints(op.fn)
    flags = {f"--{n.replace('_', '-')}": n for n in inspect.signature(op.fn).parameters}
    if op.name == "discover":
        flags["--path"] = "path"
    switches = {f for f, n in flags.items() if hints.get(n) is bool or hints.get(n) == (bool | None)}
    known = set(flags) | {f"--no-{f[2:]}" for f in switches} | {"--json", "--help", "-h"}
    rest = tokens[tokens.index(op.name) + 1:] if op.name in tokens else []
    for t in rest:
        if t.startswith("--") and t.split("=")[0] not in known:
            return unknown_argument(op.name, op.fn, t.split("=")[0][2:].replace("-", "_"))
    for t, after in zip(rest, rest[1:]):
        if t in switches and after.lower() in _BOOL_WORDS:
            return GreenwareError("BAD_ARGUMENT", f"{t} takes no value after a space, and got {after!r} after it",
                                  f"write {t} alone for True, or --no-{t[2:]} for False ({t}=false also works). "
                                  f"greenware {op.name} --help shows each option")
    loose = [t for t, before in zip(rest, [op.name, *rest]) if not t.startswith("-") and (before == op.name or before == "--json")]
    if missing and loose:
        return GreenwareError("BAD_ARGUMENT", f"{op.name} was given {loose[0]!r} with no option before it",
                              f"write {missing} before it: greenware {op.name} {missing} {loose[0]}. "
                              f"greenware {op.name} --help shows each option")
    return None


def _mcp_unreadable(e, tokens: list[str], flag: str | None):
    from cyclopts import exceptions as said

    from greenware.errors import GreenwareError

    step = "write greenware mcp to serve the folder you are in, or greenware mcp --workspace <folder> to serve another"
    if isinstance(e, said.MissingArgumentError) and flag:
        return GreenwareError("BAD_ARGUMENT", f"{flag} was given no value", step)
    if isinstance(e, said.UnknownOptionError) and getattr(e, "token", None) is not None:
        return GreenwareError("BAD_ARGUMENT", f"greenware mcp has no option '{e.token.keyword or e.token.value}'", step)
    loose = " ".join(getattr(e, "unused_tokens", None) or [t for t in tokens[1:] if t != "--workspace"])
    return GreenwareError("BAD_ARGUMENT", f"greenware mcp takes only --workspace, and got {loose!r}", step)


def _unreadable(e, tokens: list[str]):
    """The refusal of a command line Cyclopts could not read. For an operation's own arguments it is the refusal the
    SDK gives for the same mistake, built by the operations table, so the routes agree."""
    from cyclopts import exceptions as said

    from greenware.errors import GreenwareError
    from greenware.ops.table import given_twice, load_all, missing_argument, unknown_argument, wrong_type

    ops = load_all(collection=True)
    name = getattr(e.target, "__name__", None)
    op = ops.get(name)

    def argument(flag: str | None) -> str:
        return (flag or "").lstrip("-").replace("-", "_")

    if isinstance(e, said.UnknownCommandError):
        loose = [t for t in (e.unused_tokens or tokens) if not t.startswith("-")]
        asked = (loose or e.unused_tokens or tokens or [""])[0]
        return GreenwareError("BAD_ARGUMENT", f"greenware has no operation '{asked}'",
                              f"the operations are {', '.join(ops)} and mcp. greenware --help describes them")
    token = getattr(e, "token", None)
    flag = getattr(getattr(e, "argument", None), "name", None)
    if name == "mcp":
        return _mcp_unreadable(e, tokens, flag)
    if argument(flag) == "json" or (token is not None and (token.keyword or "").split("=")[0] == "--json"):
        if isinstance(e, said.RepeatArgumentError):
            return GreenwareError("BAD_ARGUMENT", "--json was given twice", "give --json once")
        if isinstance(e, said.CoercionError):
            return GreenwareError("BAD_ARGUMENT", "--json takes no value",
                                  "write --json alone to have the answer as JSON, or leave it out for text")
    if op is not None:
        found = _misread(op, tokens, isinstance(e, said.MissingArgumentError) and flag)
        if found is not None:
            return found
    if op is not None and isinstance(e, said.UnknownOptionError) and token is not None:
        return unknown_argument(op.name, op.fn, argument(token.keyword or token.value))
    if op is not None and isinstance(e, said.CoercionError) and token is not None and argument(flag) != "json":
        return wrong_type(op.name, op.fn, argument(flag), _spelt(token.value))
    held = getattr(getattr(e, "argument", None), "tokens", None)
    if op is not None and isinstance(e, said.ValidationError) and held and argument(flag) in inspect.signature(op.fn).parameters:
        return wrong_type(op.name, op.fn, argument(flag), _spelt(held[-1].value))  # `--limit three`, `--line 2.5`
    if op is not None and isinstance(e, said.RepeatArgumentError) and token is not None and token.keyword:
        name = argument(token.keyword)
        hint = typing.get_type_hints(op.fn).get(name)
        if _list_item(hint) is not None or _object_list(hint):
            # A list option may be repeated; Cyclopts calls it repeated only when one of them has nothing after it
            # (`--engines blender --engines`).
            from greenware.ops.table import list_next_step

            # Cyclopts has no bound arguments on this error. Recover the program or bundle and level.
            given = {}
            for i, word in enumerate(tokens):
                key, equals, value = word.partition("=")
                if key in ("--program", "--bundle", "--level") and (equals or i + 1 < len(tokens)):
                    value = value if equals else tokens[i + 1]
                    given[key[2:]] = _spelt(value) if key == "--level" else value
            return GreenwareError("BAD_ARGUMENT", f"--{name.replace('_', '-')} was given no value",
                                  list_next_step(op.fn, name, given))
        return given_twice(op.name, op.fn, name)
    if op is not None and isinstance(e, said.MissingArgumentError) and flag:
        if flag in tokens:  # the option is there, with nothing after it
            return GreenwareError("BAD_ARGUMENT", f"{flag} was given no value",
                                  f"write the value after {flag}. greenware {op.name} --help shows each option")
        return missing_argument(op.name, op.fn, argument(flag))
    if op is not None and isinstance(e, said.UnusedCliTokensError):
        loose = " ".join(e.unused_tokens or [])
        first = next(iter(inspect.signature(op.fn).parameters), "option")
        return GreenwareError("BAD_ARGUMENT", f"{op.name} takes named options only, and got {loose!r} with no option before it",
                              f"write each value after its option, as in --{first.replace('_', '-')} <value>. "
                              f"greenware {op.name} --help shows each option")
    known = name in ops or name == "mcp" or (name and tokens and tokens[0].replace("-", "_") == name)
    help_for = f"greenware {tokens[0] if known else ''} --help".replace("  ", " ")
    return GreenwareError("BAD_ARGUMENT", " ".join(str(e).split()), f"{help_for} shows what the command line takes")


def _extra_commands():
    from greenware.examples.cli import examples
    from greenware.ops.doctor import doctor
    from greenware.ops.mesh_view import mesh_view
    from greenware.ops.permissions import packages, trust
    from greenware.ops.table import Op
    from greenware.ops.targets import targets
    from greenware.workspace import maintain, stamp

    return {
        "targets": Op("targets", targets),
        "trust": Op("trust", trust),
        "packages": Op("packages", packages),
        "doctor": Op("doctor", doctor, mcp=False),
        "mesh-view": Op("mesh-view", mesh_view, mcp=False),
        "workspace": Op("workspace", maintain),
        "stamp": Op("stamp", stamp),
        "examples": Op("examples", examples, mcp=False),
    }


def _new_app():
    from cyclopts import App

    from greenware import __version__

    return App(name="greenware", version=__version__, result_action="return_value",
               help="Author 3D assets as code. Use examples for editable projects, discover for the SDK guide, "
                    "importers --all-helpers for local project helpers "
                    "and mcp to connect an agent.\n\n"
                    "Greenware is open source. See https://github.com/instruktlabs/greenware "
                    "for source and CONTRIBUTING.md or https://github.com/instruktlabs/greenware/issues for bugs.")


def _mcp_command(*, workspace: str | None = None, everything: bool = False, collection: bool = False) -> int:
    """Serve the operations over MCP, on standard input and output: those for the workspace's targets.

    Args:
        workspace: the folder to work in; the operations' paths are relative to it.
        everything: list every operation, whatever the workspace's targets.
        collection: include tools that store or retrieve a reviewed revision.
    """
    import os

    from greenware.ops.mcp import server

    if workspace:
        os.chdir(workspace)
    # Starting the server must print no third-party banner and make no network request. fastmcp's banner is
    # what looks for a newer fastmcp on PyPI, so leaving it out also stops that request; the update check is
    # switched off as well. A value the owner has set in the environment still wins.
    if "FASTMCP_CHECK_FOR_UPDATES" not in os.environ:
        import fastmcp

        fastmcp.settings.check_for_updates = "off"
    instance = server(everything, collection=True) if collection else server(everything)
    instance.run(show_banner=None if "FASTMCP_SHOW_SERVER_BANNER" in os.environ else False)
    return 0


_mcp_command.__name__ = "mcp"


def app():
    from greenware.ops.table import load_all

    a = _new_app()
    for op in load_all(collection=True).values():
        a.command(_command(op), name=op.name)
    for name, op in _extra_commands().items():
        a.command(_command(op), name=name)
    a.command(_mcp_command, name="mcp")
    return a


_DEFAULT_APP = app
_CACHED_APP = None
_SINGLE_APPS: dict[str, object] = {}


def _cached_app():
    global _CACHED_APP
    if app is not _DEFAULT_APP:
        return app()
    if _CACHED_APP is None:
        _CACHED_APP = app()
    return _CACHED_APP


def _app_for(tokens: list[str]):
    """Build and cache only the requested subcommand's Cyclopts app so cold CLI calls skip registering all 26."""
    if app is not _DEFAULT_APP:
        return app()
    if not tokens or tokens[0].startswith("-"):
        return _cached_app()
    name = tokens[0]
    cached = _SINGLE_APPS.get(name)
    if cached is not None:
        return cached
    if _CACHED_APP is not None:
        return _CACHED_APP
    if name == "mcp":
        a = _new_app()
        a.command(_mcp_command, name="mcp")
        _SINGLE_APPS[name] = a
        return a
    from greenware.ops.table import load_all

    op = load_all(collection=True).get(name) or _extra_commands().get(name)
    if op is None:
        return _cached_app()
    a = _new_app()
    a.command(_command(op), name=name)
    _SINGLE_APPS[name] = a
    return a


def plain_examples(tokens: list[str]) -> list[str]:
    """`greenware examples list` lists them and `greenware examples desert motorcycle` searches for that."""
    if tokens[:1] != ["examples"]:
        return tokens
    end = next((i for i, t in enumerate(tokens) if i and t.startswith("-")), len(tokens))
    loose, rest = tokens[1:end], tokens[end:]
    if not loose or any(t.partition("=")[0] in ("--query", "--copy") for t in rest):
        return tokens
    return ["examples", *([] if loose in (["list"], ["ls"]) else ["--query", " ".join(loose)]), *rest]


def command_tokens(tokens: list[str]) -> list[str]:
    """Expand the same command aliases for the CLI and runnable documentation."""
    if tokens[:2] == ["qa", "run"]:
        return ["qa_run", *tokens[2:]]
    return plain_examples(tokens)


def main(argv: list[str] | None = None) -> int:
    from cyclopts import CycloptsError

    for stream in (sys.stdout, sys.stderr):
        # Piped output is read by agents and tools, as UTF-8. Windows would otherwise write its own code page.
        if not os.environ.get("PYTHONIOENCODING") and hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8", errors=stream.errors)
    tokens = command_tokens(list(argv if argv is not None else sys.argv[1:]))
    try:
        # Cyclopts would print its own boxed text and exit: a command line it cannot read is refused here as every
        # other mistake is, with a code, a message and a next step, and as JSON when --json was asked for.
        code = _app_for(tokens)(tokens, exit_on_error=False, print_error=False)
    except CycloptsError as e:
        return _refused(_unreadable(e, tokens), "--json" in tokens)
    return code if isinstance(code, int) else 0


if __name__ == "__main__":
    sys.exit(main())
