"""M1-22: every list option on the command line takes several values.

The table here is read from the operations themselves, so a list
parameter added later is covered without a new test."""
from __future__ import annotations

import asyncio
import inspect
import json
import os
import subprocess
import sys
import typing

import pytest

from greenware.errors import GreenwareError
from greenware.ops import cli
from greenware.ops.table import load_all
from helpers.three_ways import _strip, three_ways

SAMPLES = {str: ["alpha", "beta", "gamma"], float: [1.5, 2.0, 30.0], int: [1, 2, 3], (str | int): ["body", 3, "lid"]}


def list_parameters() -> list[tuple[str, str]]:
    found = []
    for name, op in load_all().items():
        hints = typing.get_type_hints(op.fn)
        for p in inspect.signature(op.fn).parameters.values():
            if not cli._json_typed(hints.get(p.name)) and cli._list_item(hints.get(p.name)) is not None:
                found.append((name, p.name))
    return found


def required(op, but: str) -> list[str]:
    """A plain value for every required argument of the operation, so only the list is under test."""
    return [x for p in inspect.signature(op.fn).parameters.values()
            if p.default is inspect.Parameter.empty and p.name != but
            for x in ("--" + p.name.replace("_", "-"), "x")]


def by_cli(op: str, *argv: str) -> dict:
    done = subprocess.run([sys.executable, "-m", "greenware", op, "--json", *argv], capture_output=True, text=True,
                          encoding="utf-8")
    return _strip(json.loads(done.stdout.strip().splitlines()[-1]))


def test_the_table_finds_the_list_options_the_pilot_tripped_on():
    assert {("discover", "ids"), ("sheet", "sides"), ("matrix", "engines"), ("measure", "gap")} <= set(list_parameters())


@pytest.mark.parametrize("op_name, param", list_parameters())
def test_every_list_option_takes_spaced_comma_and_repeated_values(op_name, param, monkeypatch):
    op = load_all()[op_name]
    hints = typing.get_type_hints(op.fn)
    item = cli._list_item(hints[param])
    values = SAMPLES[item]
    texts = [str(v) for v in values]
    flag = "--" + param.replace("_", "-")
    seen = []
    monkeypatch.setattr(cli, "_run", lambda fn, as_json, kwargs: seen.append(kwargs) or 0)
    forms = {
        "spaced": [flag, *texts],
        "commas": [flag, ",".join(texts)],
        "repeated": [x for t in texts for x in (flag, t)],
        "mixed": [flag, f"{texts[0]},{texts[1]}", flag, texts[2]],
        "commas in a later value": [flag, texts[0], flag, f"{texts[1]},{texts[2]}"],
        "spaced, then another option": [flag, *texts, "--json"],
        "a pasted list": [flag, json.dumps(values)],
        "a pasted Python list": [flag, repr(values)],
    }
    for label, argv in forms.items():
        assert cli.main([op_name, *required(op, param), *argv]) == 0, label
        assert seen[-1][param] == values, (label, seen[-1][param])
        assert [type(v) for v in seen[-1][param]] == [type(v) for v in values], label


@pytest.mark.parametrize("op_name, param", list_parameters())
@pytest.mark.parametrize("nothing", [[], [""], [","], [" , "]], ids=["bare flag", "empty text", "a comma", "spaces"])
def test_a_list_option_given_nothing_is_refused_and_never_means_everything(op_name, param, nothing, monkeypatch, capsys):
    """`matrix --engines` with nothing after it once reached the operation as an empty list, which means every
    engine. An unset shell variable would have started Unreal and Unity."""
    op = load_all()[op_name]
    flag = "--" + param.replace("_", "-")
    seen = []
    monkeypatch.setattr(cli, "_run", lambda fn, as_json, kwargs: seen.append(kwargs) or 0)
    assert cli.main([op_name, *required(op, param), flag, *nothing, "--json"]) == cli.EXIT_FAILURE
    assert seen == [], "the operation must not run"
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "BAD_ARGUMENT" and f"{flag} was given no value" in error["message"], error
    assert f"for example {flag} " in error["next"] and f"leave {flag} out" in error["next"]


@pytest.mark.parametrize("op_name, param", list_parameters())
def test_a_bare_string_for_a_list_is_refused_by_the_sdk(op_name, param):
    """Python reads a string where a list belongs letter by letter: discover(ids='kind:box') once answered about
    `k`, `i`, `n` and `d`. MCP refuses a string by its schema; the SDK now refuses it too."""
    op = load_all()[op_name]
    plain = {p.name: "x" for p in inspect.signature(op.fn).parameters.values()
             if p.default is inspect.Parameter.empty and p.name != param}
    with pytest.raises(GreenwareError) as refused:
        op.fn(**plain, **{param: "kind:box"})
    assert refused.value.code == "BAD_ARGUMENT" and f"{param} takes a list" in refused.value.message
    if param == "distances":
        # 'kind:box' is no number: the step gives the kind and an example that works when followed, not
        # distances=['kind:box'], which is refused again.
        assert refused.value.next.startswith("give distances a list of numbers, for example distances=[2, 5]. ")
    elif param == "grid":
        assert refused.value.next.startswith("give grid a list of whole numbers, for example grid=[2, 3]. ")
    elif param == "overlays":
        assert refused.value.next.startswith(
            "give overlays a list of text, for example overlays=['attachments', 'colliders']. "
        )
    elif param in ("sides", "engines", "targets"):
        choices = {"sides": ["front", "left"], "engines": ["blender", "three"], "targets": ["three", "blender"]}[param]
        assert refused.value.next.startswith(f"give {param} a list of text, for example {param}={choices!r}. ")
    else:
        assert f"{param}=['kind:box']" in refused.value.next


def test_a_list_of_numbers_refuses_a_word_with_the_next_step(capsys):
    assert cli.main(["sheet", "--bundle", "out/none", "--distances", "2", "near", "--json"]) == cli.EXIT_FAILURE
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "BAD_ARGUMENT" and "--distances" in error["message"] and "--distances 1.5 3" in error["next"]
    # Without --json the refusal is for a person: standard error, nothing on standard output.
    assert cli.main(["sheet", "--bundle", "out/none", "--distances", "2", "near"]) == cli.EXIT_FAILURE
    shown = capsys.readouterr()
    assert shown.out == "" and "BAD_ARGUMENT" in shown.err and "next: for example --distances 1.5 3" in shown.err


def test_numbers_are_read_as_the_sdk_would_read_them(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(cli, "_run", lambda fn, as_json, kwargs: seen.append(kwargs) or 0)
    # A part is a name or an index. `3` is the index; `03` and `+3` are names, as they would be in the SDK.
    assert cli.main(["sheet", "--bundle", "b", "--parts", "lid", "3", "03", "+3"]) == 0
    assert seen[-1]["parts"] == ["lid", 3, "03", "+3"]
    assert cli.main(["sheet", "--bundle", "b", "--distances", "2", "2.5", "1e1", "-.5"]) == 0
    assert seen[-1]["distances"] == [2.0, 2.5, 10.0, -0.5]
    for odd in ("1_0", "nan", "inf", "0x10", "１２"):
        assert cli.main(["sheet", "--bundle", "b", "--distances", odd, "--json"]) == cli.EXIT_FAILURE, odd
    assert len(seen) == 2


@pytest.mark.parametrize("op_name, param", list_parameters())
def test_help_shows_how_a_list_is_written(op_name, param):
    op = load_all()[op_name]
    flag = "--" + param.replace("_", "-")
    shown = subprocess.run([sys.executable, "-m", "greenware", op_name, "--help"], capture_output=True, text=True,
                           encoding="utf-8").stdout
    flat = " ".join(shown.replace("|", " ").replace("│", " ").split())
    numbers = cli._list_item(typing.get_type_hints(op.fn)[param]) in (float, int)
    if param == "grid":
        a, b = "2", "3"
    elif param == "overlays":
        a, b = "attachments", "colliders"
    else:
        a, b = ("2", "5") if numbers else ("a", "b")
    assert f"{flag} {a} {b}" in flat and f"{flag} {a},{b}" in flat and f"{flag} {a} {flag} {b}" in flat, flat
    assert "--empty" not in flat
    # The argument's own description is still there, and its Python-list example is not.
    own = cli._list_help(op.fn, param, flag, str).split(" Several values:")[0]
    assert len(own) > 12 and " ".join(own.split()[:4]) in flat, (own, flat)
    assert "['" not in own and '["' not in own, own


def test_discover_ids_agree_on_all_three_routes_and_through_every_cli_form(workspace):
    ids = ["kind:box", "api:collision", "api:levels"]
    same = three_ways("discover", ids=ids)
    assert [e["id"] for e in same["entries"]] == ids
    forms = [("--ids", *ids), ("--ids", ",".join(ids)), ("--ids", ids[0], "--ids", ids[1], "--ids", ids[2]),
             ("--ids", repr(ids))]
    for form in forms:
        assert by_cli("discover", *form) == same, form
    # An id asked for twice is answered once, on every route.
    twice = three_ways("discover", ids=["kind:box", "kind:box", "api:levels", "kind:box"])
    assert [e["id"] for e in twice["entries"]] == ["kind:box", "api:levels"] and twice["omitted_ids"] == []
    assert by_cli("discover", "--ids", "kind:box,kind:box", "api:levels") == twice


def test_stdio_mcp_takes_the_same_list(workspace):
    """The in-memory client is not what a harness uses: ask the real server, over stdio."""
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    ids = ["kind:box", "api:collision", "api:levels", "kind:box"]

    async def ask():
        transport = StdioTransport(command=sys.executable, args=["-m", "greenware", "mcp", "--workspace", str(workspace)],
                                   env=dict(os.environ))
        async with Client(transport) as client:
            good = await client.call_tool("discover", {"ids": ids}, raise_on_error=False)
            bare = await client.call_tool("discover", {"ids": "kind:box"}, raise_on_error=False)
        return good, bare

    good, bare = asyncio.run(ask())
    answer = _strip(json.loads([c.text for c in good.content if c.type == "text"][0]))
    import greenware

    assert answer == _strip(greenware.discover(ids=ids).model_dump(mode="json"))
    assert bare.is_error, "a bare string for a list is refused over MCP too"


def test_more_ids_than_the_limit_returns_the_limit_and_names_the_rest(workspace):
    ids = ["kind:box", "kind:cylinder", "kind:loft", "kind:cut", "kind:join", "kind:sphere", "kind:capsule",
           "kind:revolve", "kind:intersect", "kind:bevel", "kind:mesh", "kind:stem", "kind:tube", "kind:ribbon",
           "api:part", "api:parts", "api:material", "api:attach", "api:bone", "api:collider", "kind:sweep", "api:levels"]
    answer = three_ways("discover", ids=ids)
    assert [e["id"] for e in answer["entries"]] == ids[:20]
    assert answer["omitted_ids"] == ids[20:]
    text = subprocess.run([sys.executable, "-m", "greenware", "discover", "--ids", *ids], capture_output=True,
                          text=True, encoding="utf-8", check=True).stdout
    assert "not shown, ask for these next: kind:sweep, api:levels" in text


def test_the_overview_shows_the_command_line_form_on_the_command_line():
    text = subprocess.run([sys.executable, "-m", "greenware", "discover"], capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout
    assert "next: greenware discover --query hinge" in text and "greenware discover --ids kind:cut api:material" in text


def test_sheet_and_measure_lists_give_the_sdks_answer_through_every_form(workspace):
    built = three_ways("build", program="programs/crate.gw.py")
    assert "error" not in built, built
    bundle = ("--bundle", built["bundle"])

    # An answer names its device and any retry, so with auto one dropped graphics card draw tells two processes apart.
    draw = (*bundle, "--device", "cpu")
    sheet = three_ways("sheet", bundle=built["bundle"], sides=["front", "left"], distances=[2.0, 5.0], parts=["lid", 0],
                       device="cpu")
    assert "error" not in sheet, sheet
    for form in (("--sides", "front", "left", "--distances", "2", "5", "--parts", "lid", "0"),
                 ("--sides", "front,left", "--distances", "2,5", "--parts", "lid,0"),
                 ("--sides", "front", "--sides", "left", "--distances", "2", "--distances", "5", "--parts", "lid",
                  "--parts", "0")):
        assert by_cli("sheet", *draw, *form) == sheet, form

    # `values` names per-vertex values; whatever the answer for this asset, every form gives the same one.
    values = three_ways("sheet", bundle=built["bundle"], values=["roughness", "metallic"], device="cpu")
    assert by_cli("sheet", *draw, "--values", "roughness", "metallic") == values
    assert by_cli("sheet", *draw, "--values", "roughness,metallic") == values

    gap = three_ways("measure", bundle=built["bundle"], gap=["body", "handle"])
    assert "error" not in gap, gap
    for form in (("--gap", "body", "handle"), ("--gap", "body,handle"), ("--gap", "body", "--gap", "handle")):
        assert by_cli("measure", *bundle, *form) == gap, form


# Every list parameter, by kind. Lists of names or numbers take spaced, comma and repeated values (above); lists of
# objects take one JSON object per value, spaced or repeated, or one JSON list (below). No kind is left out.

def all_list_parameters() -> list[tuple[str, str]]:
    """Every parameter of every operation whose type is a list, read from the table's own types, not the CLI's."""
    from greenware.ops.table import _hints

    return [(name, p) for name, op in sorted(load_all().items()) for p, hint in _hints(op.fn).items()
            if "list[" in str(hint) or typing.get_origin(hint) is list
            or any(typing.get_origin(a) is list for a in typing.get_args(hint))]


def object_list_parameters() -> list[tuple[str, str]]:
    return [(name, p) for name, p in all_list_parameters()
            if cli._object_list(typing.get_type_hints(load_all()[name].fn)[p])]


OBJECTS = [{"old": "a, b", "new": "it's \"x\", y"}, {"eye": [1.2, -2, 0.8], "label": "two words"}]


def test_every_list_parameter_is_covered_by_one_kind():
    every = set(all_list_parameters())
    plain, objects = set(list_parameters()), set(object_list_parameters())
    assert not plain & objects and plain | objects == every, (every - plain - objects, plain & objects)
    assert {("picture", "views"), ("edit", "replacements")} <= objects


def plain_args(op, but: str) -> dict:
    return {p.name: "x" for p in inspect.signature(op.fn).parameters.values()
            if p.default is inspect.Parameter.empty and p.name != but}


@pytest.mark.parametrize("op_name, param", object_list_parameters())
def test_every_object_list_option_takes_spaced_repeated_and_json_list_values(op_name, param, monkeypatch):
    op = load_all()[op_name]
    flag = "--" + param.replace("_", "-")
    one, two = (json.dumps(o) for o in OBJECTS)
    seen = []
    monkeypatch.setattr(cli, "_run", lambda fn, as_json, kwargs: seen.append(kwargs) or 0)
    forms = {
        "spaced": [flag, one, two],
        "repeated": [flag, one, flag, two],
        "one JSON list": [flag, json.dumps(OBJECTS)],
        "an object, then a list": [flag, one, flag, json.dumps(OBJECTS[1:])],
        "with commas": [flag, f"{one},{two}"],
        "spaced, then another option": [flag, one, two, "--json"],
        "with =": [f"{flag}={one}", f"{flag}={two}"],
    }
    for label, argv in forms.items():
        assert cli.main([op_name, *required(op, param), *argv]) == 0, label
        assert seen[-1][param] == OBJECTS, (label, seen[-1][param])
    # Items pass on as they are: the operation says more about a wrong one ("replacement 1 is not ...").
    assert cli.main([op_name, *required(op, param), flag, "[null]"]) == 0 and seen[-1][param] == [None]


@pytest.mark.parametrize("op_name, param", object_list_parameters())
@pytest.mark.parametrize("nothing", [[], [""], ["  "]], ids=["bare flag", "empty text", "spaces"])
def test_an_object_list_option_given_nothing_is_refused(op_name, param, nothing, monkeypatch, capsys):
    op = load_all()[op_name]
    flag = "--" + param.replace("_", "-")
    seen = []
    monkeypatch.setattr(cli, "_run", lambda fn, as_json, kwargs: seen.append(kwargs) or 0)
    assert cli.main([op_name, *required(op, param), flag, *nothing, "--json"]) == cli.EXIT_FAILURE
    assert seen == []
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "BAD_ARGUMENT" and f"{flag} was given no value" in error["message"], error
    if op_name == "edit":
        assert_source_advice(error["next"])
        return
    assert f"for example {flag} '" in error["next"], error
    optional = inspect.signature(op.fn).parameters[param].default is not inspect.Parameter.empty
    assert (f"leave {flag} out" in error["next"]) if optional else (f"{param} is required" in error["next"]), error


@pytest.mark.parametrize("op_name, param", object_list_parameters())
@pytest.mark.parametrize("bad", ["nope", "5", '"text"', "{bad", "{'old': 'a'}"])
def test_an_object_list_value_that_is_no_json_object_is_refused_with_a_line_that_works(op_name, param, bad,
                                                                                       monkeypatch, capsys):
    import shlex

    op = load_all()[op_name]
    flag = "--" + param.replace("_", "-")
    seen = []
    monkeypatch.setattr(cli, "_run", lambda fn, as_json, kwargs: seen.append(kwargs) or 0)
    assert cli.main([op_name, *required(op, param), flag, bad, "--json"]) == cli.EXIT_FAILURE
    assert seen == []
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "BAD_ARGUMENT" and f"{flag} takes JSON objects" in error["message"] and repr(bad) in error["message"]
    if op_name == "edit":
        line = assert_source_advice(error["next"])
        assert cli.main(shlex.split(line)[1:]) == 0
        assert seen == [{"program": "x"}]
        return
    # The line the next step shows is one the command line takes, in bash's quoting (PowerShell 7 reads it alike).
    line = error["next"].split("as in ", 1)[1].split(" (bash and PowerShell 7)")[0]
    words = shlex.split(line)
    assert words[:2] == ["greenware", op_name], line
    words = [w if not (w.startswith("<") and w.endswith(">")) else "x" for w in words[1:]]
    assert cli.main(words) == 0 and len(seen) == 1 and isinstance(seen[0][param][0], dict), line


def assert_source_advice(step: str) -> str:
    line = "greenware source --program 'x'"
    assert step == (f"Read the program with source(program='x') or {line} (bash and PowerShell 7). "
                    "Then give the exact old text and the new text you want.")
    return line


@pytest.mark.parametrize("op_name, param", object_list_parameters())
def test_help_shows_how_a_list_of_objects_is_written(op_name, param):
    flag = "--" + param.replace("_", "-")
    shown = subprocess.run([sys.executable, "-m", "greenware", op_name, "--help"], capture_output=True, text=True,
                           encoding="utf-8").stdout
    flat = " ".join(shown.replace("|", " ").replace("│", " ").split())
    assert f"{flag} '{{" in flat and "one JSON list" in flat and "--empty" not in flat, flat


@pytest.mark.parametrize("op_name, param", all_list_parameters())
def test_an_empty_list_is_refused_alike_on_every_route(op_name, param, workspace, monkeypatch, capsys):
    """`matrix(bundle, engines=[])` once started all five engines through the SDK and MCP, while the command line
    refused it. An empty list now means nothing on any route; only a list left out takes the default."""
    from helpers.three_ways import mcp, sdk

    import importlib

    engine_run = importlib.import_module("greenware.matrix.run")  # `greenware.matrix` is also the SDK's function

    def no_engine(*args, **kwargs):
        raise AssertionError("an engine was asked to start")

    monkeypatch.setattr(engine_run, "run_engine", no_engine)
    for variable in ("GREENWARE_UNREAL", "GREENWARE_UNITY", "GREENWARE_GODOT", "GREENWARE_BLENDER", "GREENWARE_CHROME"):
        monkeypatch.setenv(variable, str(workspace / "no-engine"))
    op = load_all()[op_name]
    flag = "--" + param.replace("_", "-")
    given = plain_args(op, param)
    expected = sdk(op_name, **given, **{param: []})
    assert expected["error"]["code"] == "BAD_ARGUMENT", expected
    assert expected["error"]["message"] == f"{op_name} was given an empty list for {param}", expected
    if op_name == "edit":
        assert_source_advice(expected["error"]["next"])
    else:
        assert f"for example {flag} " in expected["error"]["next"] and f"{param}=[" in expected["error"]["next"]
    assert mcp(op_name, **given, **{param: []}) == expected
    # The command line says an empty list as a pasted one: `--engines "[]"`.
    assert cli.main([op_name, *required(op, param), flag, "[]", "--json"]) == cli.EXIT_FAILURE
    assert json.loads(capsys.readouterr().out) == expected


@pytest.mark.parametrize("op_name, param", list_parameters())
def test_an_empty_value_beside_others_is_refused_alike_on_every_route(op_name, param, workspace, capsys):
    """`--engines blender "$E"` with E unset once ran blender alone, and the slip went unseen."""
    from helpers.three_ways import mcp, sdk

    op = load_all()[op_name]
    flag = "--" + param.replace("_", "-")
    value = SAMPLES[cli._list_item(typing.get_type_hints(op.fn)[param])][0]
    given = plain_args(op, param)
    expected = sdk(op_name, **given, **{param: [value, ""]})
    assert expected["error"]["code"] == "BAD_ARGUMENT" and "an empty value" in expected["error"]["message"], expected
    assert "unset shell variable" in expected["error"]["next"]
    assert mcp(op_name, **given, **{param: [value, ""]}) == expected
    for form in ([flag, str(value), ""], [flag, str(value), flag, ""], [flag, f"{value},"]):
        assert cli.main([op_name, *required(op, param), *form, "--json"]) == cli.EXIT_FAILURE, form
        assert json.loads(capsys.readouterr().out) == expected, form


@pytest.mark.parametrize("op_name, param", all_list_parameters())
def test_a_list_option_repeated_with_nothing_after_the_last_says_so(op_name, param, monkeypatch, capsys):
    """`--engines blender --engines` was answered "given twice": repeating is allowed, the fault is the missing value."""
    op = load_all()[op_name]
    flag = "--" + param.replace("_", "-")
    hint = typing.get_type_hints(op.fn)[param]
    value = json.dumps(OBJECTS[0]) if cli._object_list(hint) else str(SAMPLES[cli._list_item(hint)][0])
    monkeypatch.setattr(cli, "_run", lambda fn, as_json, kwargs: 0)
    for argv in ([flag, value, flag], [flag, flag, value]):
        assert cli.main([op_name, *required(op, param), *argv, "--json"]) == cli.EXIT_FAILURE, argv
        error = json.loads(capsys.readouterr().out)["error"]
        assert error["message"] == f"{flag} was given no value" and "twice" not in error["next"], error
        if op_name == "edit":
            assert_source_advice(error["next"])
        else:
            assert f"for example {flag} " in error["next"], error


@pytest.mark.parametrize("argv", [["--ids", "[kind:box, api:levels]"], ["--ids", "[kind:box,", "api:levels]"]])
def test_a_list_pasted_without_its_quotes_is_refused_with_the_form_that_works(argv, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(cli, "_run", lambda fn, as_json, kwargs: seen.append(kwargs) or 0)
    assert cli.main(["discover", *argv, "--json"]) == cli.EXIT_FAILURE and seen == []
    error = json.loads(capsys.readouterr().out)["error"]
    assert "has no brackets" in error["message"], error
    assert "--ids kind:box api:levels" in error["next"] and """--ids '["kind:box", "api:levels"]'""" in error["next"]


def test_duplicate_ids_do_not_use_up_the_limit_on_any_route(workspace):
    """Planting "discover keeps duplicates" once survived every test: the six would hold the same id three times."""
    others = ["kind:cylinder", "kind:loft", "kind:cut", "kind:join", "kind:sphere", "kind:capsule", "kind:revolve",
              "kind:intersect", "kind:bevel", "kind:mesh", "kind:stem", "kind:tube", "kind:ribbon", "api:part",
              "api:parts", "api:material", "api:attach", "api:bone", "api:collider", "kind:sweep", "api:levels"]
    ids = ["kind:box", "kind:box", *others[:3], "kind:box", *others[3:]]
    answer = three_ways("discover", ids=ids)
    assert [e["id"] for e in answer["entries"]] == ["kind:box", *others[:19]]
    assert answer["omitted_ids"] == others[19:]
    assert by_cli("discover", "--ids", "kind:box,kind:box", *others[:3], "kind:box", *others[3:]) == answer


def test_stdio_mcp_refuses_as_the_sdk_does(workspace, monkeypatch):
    """The real server, over stdio: the refusals' words, not only that they are refusals."""
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    from helpers.three_ways import sdk

    for variable in ("GREENWARE_UNREAL", "GREENWARE_UNITY", "GREENWARE_GODOT", "GREENWARE_BLENDER", "GREENWARE_CHROME"):
        monkeypatch.setenv(variable, str(workspace / "no-engine"))
    calls = [("discover", {"ids": "kind:box"}), ("discover", {"ids": '["kind:box"]'}), ("discover", {"ids": []}),
             ("discover", {"ids": ["kind:box", ""]}), ("matrix", {"bundle": "out/none", "engines": []}),
             ("picture", {"bundle": "out/none", "views": []})]

    async def ask():
        transport = StdioTransport(command=sys.executable, args=["-m", "greenware", "mcp", "--workspace", str(workspace)],
                                   env=dict(os.environ))
        async with Client(transport) as client:
            return [await client.call_tool(op, kw, raise_on_error=False) for op, kw in calls]

    for (op, kw), real in zip(calls, asyncio.run(ask())):
        (text,) = [c.text for c in real.content if c.type == "text"]
        expected = sdk(op, **kw)
        assert real.is_error and json.loads(text) == expected and expected["error"]["code"] == "BAD_ARGUMENT", (op, kw)


def test_the_skills_checker_catches_an_option_a_list_swallowed():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "check_skills.py"
    spec = importlib.util.spec_from_file_location("check_skills_under_test", path)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    app = cli.app()
    assert "--parts" in checker.command_error("greenware sheet --bundle out/x --sides front left parts lid", app)
    assert checker.command_error("greenware sheet --bundle out/x --sides front left --parts lid", app) is None


def test_matrix_engines_give_the_sdks_answer_through_every_form(workspace, monkeypatch):
    built = three_ways("build", program="programs/box.gw.py")
    # No engine is started: both paths lead nowhere, and the refusal is the same on every route and form.
    for name in ("GREENWARE_BLENDER", "GREENWARE_CHROME"):
        monkeypatch.setenv(name, str(workspace / "no-such-program"))
    answer = three_ways("matrix", bundle=built["bundle"], engines=["blender", "three"])
    assert [e["engine"] for e in answer["engines"]] == ["blender", "three"]
    for form in (("--engines", "blender", "three"), ("--engines", "blender,three"),
                 ("--engines", "blender", "--engines", "three")):
        assert by_cli("matrix", "--bundle", built["bundle"], *form) == answer, form


@pytest.mark.parametrize("repeat", [False, True], ids=["spaced", "repeated"])
@pytest.mark.parametrize("options_first", [True, False], ids=["options-first", "options-last"])
def test_correction_keeps_every_replacement_and_the_other_edit_options(repeat, options_first, monkeypatch, capsys):
    import re
    import shlex

    edits = [{"old": "left", "new": "centre"}, {"old": "centre", "new": "right"}, {"old": "20", "new": "24"}]
    values = [json.dumps(edits[0]), repr(edits[1]), json.dumps(edits[2:])]
    flags = [word for value in values for word in ("--replacements", value)] if repeat else ["--replacements", *values]
    options = {"program": "a's parts/test.gw.py", "base": "base-id", "out": "new output", "params": {"size": 3}}
    seen = []
    monkeypatch.setattr(cli, "_run", lambda fn, as_json, kwargs: seen.append(kwargs) or 0)
    other_flags = ["--out", options["out"], "--params", json.dumps(options["params"])]
    arguments = [*other_flags, *flags] if options_first else [*flags, *other_flags]
    assert cli.main(["edit", "--program", options["program"], "--base", options["base"], *arguments, "--json"]) == cli.EXIT_FAILURE
    assert seen == []
    step = json.loads(capsys.readouterr().out)["error"]["next"]
    line = re.search(r"(greenware edit .+?) \(bash(?: and PowerShell 7)?\)", step)[1]
    assert cli.main(shlex.split(line)[1:]) == 0
    assert seen == [{**options, "replacements": edits}]
