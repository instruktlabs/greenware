"""MS-16: parameters that declare their range.

A PARAMS entry may be a plain value, as before, or a declared one (a number or whole number with a lowest, a highest,
a step and a unit; a choice; a toggle; a colour; a seed). A value outside what a parameter declares is refused, never
clamped, on every route. The sidecar lists the declarations and the values built with, and `source` shows them
without running the program. A family's shared values are declared once, in a module its programs import, and each
bundle records the family it was built with; a scene warns when its assets disagree on one."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import greenware
from greenware import declare
from greenware.declare import DECLARING, resolve
from helpers import three_ways as tw

# Built from main at a57f8f2d, before MS-16: what a program with plain values gives, which MS-16 must not move. Every
# managed file but the recipe (its implementation digest moves with any change to Greenware's code) was compared byte
# for byte, main against this branch. When a later feature changes every bundle's sidecar on purpose, these move with
# it: run scripts/plain_bundle_ids.py from a checkout of main (its docstring says how) and paste what it prints here.
ON_MAIN = {
    "box": {
        "fingerprint": "4ab9a1713cdb150ea20f972d92e4779d6165845695564de3c4eaced6de23de59",
        "source": "fda6a6b3bdc2347aa04f569b3826f4dfdb6db55f7a134773c98b6507fa894d2c",
        "output_id": "991a427881f82134deed8a7365b4903e27b8a1b2b84d020477a90b228d4e0498",
    },
    "potted": {
        "fingerprint": "99f821837c62960100e7af5818ea095ecc0bc674c09a228256223a9316e2c4c3",
        "source": "45549f3eb558cdb503b22e45804d531be5b9c00ad0cbb84666c52da9e0abef8f",
        "output_id": "9976a6fb403cffd65218309a84202d7186ff47ceb491700e5327c0e9bb0fdac1",
    },
    "figure": {
        "fingerprint": "a7e4ffc2a81049e401a6a6ad0357a979963bd32df8dc2e7e2af8d6066282cd0b",
        "source": "3787a42f1ced105aaad853b6964d232b1fde8125a15dbda0ad12a95f11d2c117",
        "output_id": "50ea55e7df2582c09fce2b2de07d3e8038eac99f9889578b00aa81fc55ce1742",
    },
    "mallotus": {
        "fingerprint": "321ad62b9ae707867a464aecf260b1d6f469b6293bc45a0f37db0e84e1e77c39",
        "source": "119559bc5f87c91a227a13282668fa2c1275ec89a988710e8dff027017fafffb",
        "output_id": "0d9506ee99650353faef1fd2defe305b2a36cfeaf553a653892736cd266aae78",
    },
}


GEAR = '''from greenware import Asset, box, declare

PARAMS = {
    "length": declare.number(1.6, 1.2, 2.0, step=0.05, unit="m", describe="ski length"),
    "count": declare.whole(2, 1, 4),
    "style": declare.choice("race", ["race", "park"]),
    "lit": declare.toggle(False),
    "coat": declare.color("#C03020"),
    "seed": declare.seed(7),
    "note": "plain",
}


def build(p):
    a = Asset("gear")
    a.material("paint", base_color=p.coat)
    a.part(box(0.1, p.length, 0.02 * p.count), group="ski", material="paint")
    return a
'''
GEAR_PATH = "programs/gear.gw.py"

FAMILY = '''from greenware import declare

SKIER = declare.family("skier", height=declare.number(1.78, 1.5, 2.0, step=0.01, unit="m", describe="standing height"),
                       coat=declare.color("#C03020"))
'''
KIT_ASSET = '''from greenware import Asset, box, declare
from family import SKIER

PARAMS = {{**SKIER, "size": declare.number({size}, 0.1, 1.0){more}}}


def build(p):
    a = Asset("{name}")
    a.material("cloth", base_color=p.coat)
    a.part(box(p.size, 0.1, p.height / 4), group="body", material="cloth")
    return a
'''
KIT_SCENE = '''from greenware import Scene


def build(p):
    scene = Scene("kit")
    skis, other = scene.asset("skis.gw.py"), scene.asset("{other}.gw.py")
    scene.place(skis)
    scene.place(other, params={other_params})
    return scene
'''


def _good(answer: dict) -> dict:
    assert "error" not in answer, answer
    return answer


def _sidecar(workspace: Path, answer: dict) -> dict:
    folder = workspace / answer["bundle"]
    return json.loads((folder / f"{answer['asset']}.gw.json").read_text(encoding="utf-8"))


def _write(workspace: Path, name: str, text: str) -> str:
    path = workspace / "programs" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return f"programs/{name}"


def _suggested(next_step: str) -> list[float]:
    """The values a next step suggests, 'such as 0.6 or 0.9' or 'make its highest 0.95 or 1.05'."""
    import re

    found = re.search(r"(?:such as|make its highest) (-?[0-9.]+)(?: or (-?[0-9.]+))?", next_step)
    assert found, next_step
    return [float(x) if "." in x else int(x) for x in found.groups() if x is not None]


# Step 1: plain values build as before, and declared ones build the same geometry.

@pytest.mark.parametrize("name", list(ON_MAIN))
def test_a_program_with_plain_values_builds_as_on_main(workspace, name):
    answer = _good(tw.sdk("build", program=f"programs/{name}.gw.py"))
    side = _sidecar(workspace, answer)
    assert {k: side[k] for k in ("fingerprint", "source", "output_id")} == ON_MAIN[name]
    assert "params" not in side and "families" not in side


def _geometry(program: str) -> str:
    """A digest of what a build draws, every level: the fingerprint's hash before the sidecar is added."""
    from greenware.bundle.ids import _hash_asset
    from greenware.ops.build import build_bundle

    _, _, bundle = build_bundle(program)
    return _hash_asset(b"geometry\0", bundle["glb_levels"], bundle["glb_nodes"], bundle["glb_skin"]).hexdigest()


@pytest.mark.parametrize("name, plain, declared", [
    ("box", '{"width": 0.4, "depth": 0.3, "height": 0.2}',
     '{"width": declare.number(0.4, 0.1, 1.0, step=0.05, unit="m", describe="across"), '
     '"depth": declare.number(0.3, 0.1, 1.0), "height": 0.2}'),
    ("potted", '{"leaves": 8}', '{"leaves": declare.whole(8, 2, 20, describe="leaves on each stalk")}'),
    ("figure", '{"height": 1.0}', '{"height": declare.number(1.0, 0.5, 2.0, unit="m")}'),
])
def test_the_same_program_with_declared_values_builds_the_same_geometry(workspace, name, plain, declared):
    program = workspace / "programs" / f"{name}.gw.py"
    before = _good(tw.sdk("build", program=f"programs/{name}.gw.py"))
    drawn = _geometry(str(program))
    text = program.read_text(encoding="utf-8")
    assert f"PARAMS = {plain}" in text
    text = text.replace(f"PARAMS = {plain}", f"PARAMS = {declared}")
    text = text.replace("from greenware import ", "from greenware import declare, ", 1)
    program.write_text(text, encoding="utf-8", newline="\n")
    after = _good(tw.sdk("build", program=f"programs/{name}.gw.py"))
    assert _geometry(str(program)) == drawn
    # The values the program was built with are the same: parts.json holds them as before.
    parts = [json.loads((workspace / a["bundle"] / f"{name}.parts.json").read_text(encoding="utf-8"))["params"]
             for a in (before, after)]
    assert parts[0] == parts[1]
    # The text changed, so the source id did; the sidecar now lists the declarations, so the fingerprint did.
    side = _sidecar(workspace, after)
    assert after["source"] != before["source"] and after["fingerprint"] != before["fingerprint"]
    assert set(side["params"]) == set(parts[0])
    assert all(row["value"] == parts[0][k] == row["default"] for k, row in side["params"].items())


def test_a_declared_bundle_lists_its_parameters_and_checks(workspace):
    _write(workspace, "gear.gw.py", GEAR)
    answer = _good(tw.sdk("build", program=GEAR_PATH, params={"length": 1.8, "style": "park"}))
    side = _sidecar(workspace, answer)
    assert side["params"] == {
        "length": {"kind": "number", "lowest": 1.2, "highest": 2.0, "step": 0.05, "unit": "m",
                   "describe": "ski length", "default": 1.6, "value": 1.8},
        "count": {"kind": "whole", "lowest": 1, "highest": 4, "default": 2, "value": 2},
        "style": {"kind": "choice", "options": ["race", "park"], "default": "race", "value": "park"},
        "lit": {"kind": "toggle", "default": False, "value": False},
        "coat": {"kind": "color", "default": "#C03020", "value": "#C03020"},
        "seed": {"kind": "seed", "default": 7, "value": 7},
        "note": {"kind": "plain", "default": "plain", "value": "plain"},
    }
    assert "families" not in side and answer["warnings"] == []
    # check rebuilds with the recorded values, which pass their own declarations unchanged.
    assert _good(tw.sdk("check", bundle=answer["bundle"]))["ok"] is True


# Step 2: refused, never clamped, alike on every route. Values are shown in Python's words on every route, as every
# other refusal shows them, so the three routes give one message.

@pytest.mark.parametrize("params, said", [
    ({"length": 2.5}, ["length", "2.5", "outside its range", "from 1.2 to 2.0 in steps of 0.05 (m)"]),
    ({"length": 1.62}, ["length", "1.62", "not on a step", "such as 1.6 or 1.65"]),
    ({"style": "slalom"}, ["style is 'slalom'", "not offered", "one of 'race', 'park'"]),
    ({"length": "long"}, ["length is 'long'", "not a finite number", "a number from 1.2 to 2.0"]),
    ({"count": 2.0}, ["count is 2.0", "not a whole number", "a whole number from 1 to 4"]),
    ({"count": True}, ["count is True", "not a whole number"]),
    ({"length": None}, ["length is None", "not a finite number"]),
    ({"lit": 1}, ["lit is 1", "not True or False", "give lit True or False (true or false in JSON)",
                  "its default, False"]),
    ({"coat": "red"}, ["coat is 'red'", "'#RRGGBB'"]),
    ({"seed": -1}, ["seed is -1", "from 0 to 2147483647"]),
], ids=["out-of-range", "off-step", "not-offered", "wrong-kind", "float-for-whole", "bool-for-whole", "none",
        "toggle", "color", "seed"])
def test_a_value_outside_its_declaration_is_refused_alike_on_every_route(workspace, params, said):
    _write(workspace, "gear.gw.py", GEAR)
    error = tw.every_route("build", program=GEAR_PATH, params=params)["error"]
    assert error["code"] == "BAD_PARAM", error
    for words in said:
        assert words in error["message"] + " " + error["next"], (words, error)
    name = next(iter(params))
    assert error["message"].startswith(f"{name} is "), error
    assert error["next"].startswith(f"give {name} ") and "or leave it out for its default" in error["next"], error
    # Python's words throughout; JSON's are named once, in their own clause, where a toggle is asked for.
    said_all = (error["message"] + error["next"]).replace("(true or false in JSON)", "")
    for json_word in ("true", "false", "null", '"'):
        assert json_word not in said_all, (json_word, error)
    assert not (workspace / "out" / "gear").exists(), "nothing is built from a refused value"


@pytest.mark.parametrize("declared, given", [
    ("declare.number(1.6, 1.2, 2.0, step=0.05)", 1.62),
    ("declare.number(0.6, 0.0, 0.9, step=0.3)", 0.7),
    ("declare.number(0.05, 0.05, 0.95, step=0.1)", 0.95 - 0.04),
    ("declare.whole(4, 0, 10, step=2)", 9),
])
def test_every_step_a_refusal_suggests_builds(workspace, declared, given):
    text = GEAR.replace('declare.number(1.6, 1.2, 2.0, step=0.05, unit="m", describe="ski length")', declared)
    _write(workspace, "gear.gw.py", text)
    error = tw.every_route("build", program=GEAR_PATH, params={"length": given})["error"]
    assert error["code"] == "BAD_PARAM" and "not on a step" in error["message"], error
    for value in _suggested(error["next"]):
        _good(tw.sdk("build", program=GEAR_PATH, params={"length": value}))


@pytest.mark.parametrize("declared, said", [
    ("declare.number(1.5, 2.0, 1.0)", "its lowest, 2.0, above its highest, 1.0"),
    ("declare.number(3.0, 1.0, 2.0)", "default, 3.0, is outside its range"),
    ("declare.number(1.53, 1.0, 2.0, step=0.1)", "default, 1.53, is not on a step"),
    ("declare.choice('x', ['a', 'b'])", "default, 'x', is not among its options"),
    ("declare.whole(True, 0, 3)", "must be a whole number"),
    ("declare.choice(1, [1, 1.0])", "offers 1.0 twice"),
    ("declare.number(0.05, 0.05, 1.0, step=0.1)", "highest, 1.0, is not a whole number of steps"),
    ("declare.number(0.6, 0.0, 1.0, step=0.3)", "highest, 1.0, is not a whole number of steps"),
], ids=["lowest-above-highest", "default-outside", "default-off-step", "default-not-offered", "bool-for-whole",
        "repeated-option", "highest-off-step", "highest-off-step-2"])
def test_a_malformed_declaration_is_refused_by_its_name_on_every_route(workspace, declared, said):
    old = 'declare.number(1.6, 1.2, 2.0, step=0.05, unit="m", describe="ski length")'
    _write(workspace, "gear.gw.py", GEAR.replace(old, declared))
    error = tw.every_route("build", program=GEAR_PATH)["error"]
    assert error["code"] == "BAD_DECLARATION" and error["message"].startswith("length in PARAMS: "), error
    assert "declare." in error["message"], error
    assert said in error["message"] and error["next"], error


LENGTH = 'declare.number(1.6, 1.2, 2.0, step=0.05, unit="m", describe="ski length")'


def test_a_value_outside_what_is_suggested_builds_with_one_warning_on_every_route(workspace):
    _write(workspace, "gear.gw.py", GEAR.replace(LENGTH, "declare.number(1.6, 1.2, 2.0, suggest=(1.5, 1.7))")
           .replace("declare.whole(2, 1, 4)", "declare.whole(2, 1, 4, suggest=(1, 2))"))
    for inside in ({}, {"length": 1.5}, {"length": 1.7, "count": 1}):
        answer = _good(tw.sdk("build", program=GEAR_PATH, params=inside))
        assert not [w for w in answer["warnings"] if "suggested" in w], answer
    answer = _good(tw.every_route("build", program=GEAR_PATH, params={"length": 1.9, "count": 4}))
    (warning,) = [w for w in answer["warnings"] if "suggested" in w]
    assert "length is 1.9 and 1.5 to 1.7 is suggested, count is 4 and 1 to 2 is suggested" in warning, warning
    row = _sidecar(workspace, answer)["params"]["length"]
    assert row["value"] == 1.9 and row["suggest"] == [1.5, 1.7] and row["highest"] == 2.0  # built as given
    error = tw.sdk("build", program=GEAR_PATH, params={"length": 2.1})["error"]
    assert error["code"] == "BAD_PARAM" and "from 1.2 to 2.0" in error["message"], error  # the hard range still holds


@pytest.mark.parametrize("suggest, said", [
    ("(1.0, 1.7)", "suggests 1.0 to 1.7, which is not a range within 1.2 to 2.0"),
    ("(1.7, 1.5)", "suggests 1.7 to 1.5, which is not a range within 1.2 to 2.0"),
    ("(1.7, 1.9)", "default, 1.6, is outside the 1.7 to 1.9 it suggests"),
    ("1.5", "suggest must be two finite numbers, (from, to), not 1.5"),
    ("(1.5, None)", "suggest must be two finite numbers"),
])
def test_a_suggestion_that_cannot_hold_is_refused_by_its_name(workspace, suggest, said):
    _write(workspace, "gear.gw.py", GEAR.replace(LENGTH, f"declare.number(1.6, 1.2, 2.0, suggest={suggest})"))
    error = tw.sdk("build", program=GEAR_PATH)["error"]
    assert error["code"] == "BAD_DECLARATION" and error["message"].startswith("length in PARAMS: "), error
    assert said in error["message"], error


@pytest.mark.parametrize("lowest, highest, step, near", [(0.05, 1.0, 0.1, [0.95, 1.05]), (0.0, 1.0, 0.3, [0.9, 1.2])])
def test_each_highest_a_bad_declaration_suggests_builds(workspace, lowest, highest, step, near):
    old = 'declare.number(1.6, 1.2, 2.0, step=0.05, unit="m", describe="ski length")'
    _write(workspace, "gear.gw.py", GEAR.replace(old, f"declare.number({lowest + step}, {lowest}, {highest}, step={step})"))
    error = tw.sdk("build", program=GEAR_PATH)["error"]
    assert error["code"] == "BAD_DECLARATION" and _suggested(error["next"]) == near, error
    for suggested in near:
        _write(workspace, "gear.gw.py", GEAR.replace(old, f"declare.number({lowest + step}, {lowest}, {suggested}, step={step})"))
        _good(tw.sdk("build", program=GEAR_PATH))


def test_a_value_on_a_step_is_taken_as_given_though_floating_point_misses_it():
    rows = {"h": declare.number(1.78, 1.5, 2.0, step=0.01)}
    assert resolve(rows, {"h": 1.79})[0] == {"h": 1.79}
    assert resolve(rows, {"h": 2.0})[0] == {"h": 2.0}
    # Within a millionth of a step: taken and built as given, not moved onto the step.
    near = {"x": declare.number(0.0, 0.0, 1.0, step=0.1)}
    assert resolve(near, {"x": 0.3000000001})[0] == {"x": 0.3000000001}
    assert resolve(near, {"x": 0.1 + 0.2})[0] == {"x": 0.1 + 0.2}
    # A whole number given to a number stays as given: the canonical values, and the source id, do not move.
    assert json.dumps(resolve({"n": declare.number(2, 1, 3)}, {})[0]) == '{"n": 2}'


def test_a_choice_compares_options_as_python_does_but_true_is_not_one():
    both = declare.choice(1, [1, True])  # two options: True is not 1, as for a scene's parameters (MS-02)
    assert resolve({"c": both}, {"c": True})[0] == {"c": True}
    with pytest.raises(greenware.GreenwareError) as refused:
        resolve({"c": declare.choice(1, [1, 2])}, {"c": True})
    assert refused.value.code == "BAD_PARAM" and "c is True, which is not offered" in refused.value.message
    assert resolve({"c": declare.choice(1, [1, 2])}, {"c": 1.0})[0] == {"c": 1.0}  # 1.0 is 1, given as written


def test_plain_values_resolve_as_before():
    plain = {"width": 0.4, "tags": ["a"], "none": None}
    assert resolve(plain, {"width": 0.5}) == ({"width": 0.5, "tags": ["a"], "none": None}, None)


def test_a_declaration_inside_a_list_or_dict_is_refused_before_build_runs(workspace):
    text = GEAR.replace('"note": "plain"', '"note": [declare.number(1, 0, 2)]').replace(
        'a = Asset("gear")', 'open("ran.txt", "w").write("ran")\n    a = Asset("gear")')
    _write(workspace, "gear.gw.py", text)
    error = tw.every_route("build", program=GEAR_PATH)["error"]
    assert error["code"] == "BAD_DECLARATION" and error["message"].startswith("note in PARAMS holds a declaration"), error
    assert not (workspace / "programs" / "ran.txt").exists(), "build(p) never ran"


def test_the_declaring_calls_are_only_under_declare():
    import greenware

    names = dict.fromkeys(DECLARING)
    assert sorted(dir(declare)) == sorted(names) and set(declare.__all__) == set(names)
    for name in names:
        assert not hasattr(greenware, name), name
    assert "declare" in greenware.__all__
    space: dict = {}
    exec("from random import seed, choice\nfrom greenware import *\n", space)
    import random

    assert space["seed"] == random.seed and space["choice"] == random.choice and space["declare"] is declare


def test_a_number_too_large_for_a_float_is_refused_and_a_long_option_is_a_bad_declaration():
    with pytest.raises(greenware.GreenwareError) as refused:
        resolve({"h": declare.number(1, 0, 2)}, {"h": 10**400})
    assert refused.value.code == "BAD_PARAM" and "not a finite number" in refused.value.message
    with pytest.raises(greenware.GreenwareError) as bad:
        resolve({"c": declare.choice("x", ["x", "y" * 81])}, {})
    assert bad.value.code == "BAD_DECLARATION" and "over 80 characters" in bad.value.message


# Step 3: source shows them, from the built bundle when there is one; discover says where to look.

def test_source_lists_params_as_written_when_nothing_is_built_on_every_route(workspace):
    _write(workspace, "gear.gw.py", GEAR)
    answer = _good(tw.every_route("source", program=GEAR_PATH, params=True))
    assert answer["excerpts"] == [] and answer["params_read"].startswith("as written: no bundle holds this text")
    assert "greenware build --program programs/gear.gw.py" in answer["params_read"]
    rows = {row["name"]: row for row in answer["params"]}
    assert rows["length"] == {"name": "length", "kind": "number", "lowest": 1.2, "highest": 2.0, "step": 0.05,
                              "unit": "m", "describe": "ski length", "default": 1.6}
    assert rows["style"]["options"] == ["race", "park"] and rows["note"]["kind"] == "plain"
    text = greenware.source(program=GEAR_PATH, params=True).text()
    assert "length       number 1.2 to 2.0, step 0.05 m  default 1.6  ski length" in text, text
    _write(workspace, "gear.gw.py", GEAR.replace('describe="ski length"', 'suggest=(1.5, 1.7)'))
    text = greenware.source(program=GEAR_PATH, params=True).text()
    assert "length       number 1.2 to 2.0, step 0.05 m, 1.5 to 1.7 suggested  default 1.6" in text, text
    # Without params, source answers as before.
    assert "params" not in tw.sdk("source", program=GEAR_PATH, find="seed")


def test_source_lists_a_built_bundles_params_with_the_values_built_with_on_every_route(workspace):
    _write(workspace, "gear.gw.py", GEAR)
    built = _good(tw.sdk("build", program=GEAR_PATH, params={"length": 1.8}))
    side = _sidecar(workspace, built)
    for program in (GEAR_PATH, "out/gear/gear.gw.py"):  # the program, and the bundle's own copy of it
        answer = _good(tw.every_route("source", program=program, params=True))
        assert answer["params_read"] == "as out/gear was built with them (its sidecar)", answer
        assert {row["name"]: {k: v for k, v in row.items() if k != "name"} for row in answer["params"]} == \
            side["params"]
    assert {r["name"]: r["value"] for r in _good(tw.sdk("source", program=GEAR_PATH, params=True))["params"]}[
        "length"] == 1.8
    # A plain program built: its values, from its parts record.
    _good(tw.sdk("build", program="programs/box.gw.py"))
    rows = _good(tw.sdk("source", program="programs/box.gw.py", params=True))["params"]
    assert {r["name"]: r for r in rows} == {n: {"name": n, "kind": "plain", "value": v}
                                            for n, v in {"width": 0.4, "depth": 0.3, "height": 0.2}.items()}
    # Once the text changes, the bundle no longer holds it: source reads the text again.
    path = workspace / GEAR_PATH
    path.write_text(path.read_text(encoding="utf-8").replace("1.6, 1.2", "1.7, 1.2"), encoding="utf-8")
    assert _good(tw.sdk("source", program=GEAR_PATH, params=True))["params_read"].startswith("as written")


def test_source_shows_what_it_cannot_read_as_written(workspace):
    _write(workspace, "odd.gw.py", "from greenware import declare\nLOW = 1.0\n"
                                   "PARAMS = {'a': declare.number(LOW, 0.5, 2.0), 'b': [1, 2], "
                                   "'c': declare.number(3, 1, 2)}\ndef build(p):\n    pass\n")
    rows = {r["name"]: r for r in _good(tw.sdk("source", program="programs/odd.gw.py", params=True))["params"]}
    assert rows["a"] == {"name": "a", "kind": "unread", "written": "declare.number(LOW, 0.5, 2.0)"}
    assert rows["b"] == {"name": "b", "kind": "plain", "default": [1, 2]}
    assert rows["c"]["kind"] == "refused" and "outside its range" in rows["c"]["fault"], rows["c"]


def test_source_reads_what_it_can_and_bounds_its_rows(workspace):
    entries = ", ".join(f"'p{i}': {i}" for i in range(60))
    _write(workspace, "many.gw.py", "from greenware import declare\n"
                                    f"PARAMS = {{'a': declare.number(1, 0, 10**400), {entries}}}\n"
                                    "def build(p):\n    pass\n")
    rows = _good(tw.sdk("source", program="programs/many.gw.py", params=True))["params"]
    assert rows[0]["kind"] == "unread" and len(rows) == 50
    assert rows[-1] == {"name": "...", "kind": "unread", "written": "12 more entries not shown"}


def test_discover_describes_the_declaring_calls_and_where_a_bundles_are_read():
    (entry,) = _good(tw.sdk("discover", ids=["api:params"]))["entries"]
    for name in DECLARING:
        assert f"declare.{name}(" in entry["signature"], name
    assert any("source(program, params=True)" in line for line in entry["limitations"]), entry
    assert any("description or a unit" in line for line in entry["limitations"]), entry
    assert "params" in tw.sdk("discover", query="declared parameters range")["matches"][0]["id"]


# Step 4: a family's shared values, declared once.

def _kit(workspace: Path, other: str = "jacket", other_params: str = "None", more: str = "") -> None:
    _write(workspace, "kit/family.py", FAMILY)
    _write(workspace, "kit/skis.gw.py", KIT_ASSET.format(name="skis", size=0.2, more=""))
    _write(workspace, f"kit/{other}.gw.py", KIT_ASSET.format(name=other, size=0.5, more=more))
    _write(workspace, "kit/kit.scene.gw.py", KIT_SCENE.format(other=other, other_params=other_params))


def test_two_assets_importing_one_family_record_the_same_shared_values(workspace):
    _kit(workspace)
    families = []
    for name in ("skis", "jacket"):
        answer = _good(tw.sdk("build", program=f"programs/kit/{name}.gw.py"))
        assert answer["warnings"] == []
        side = _sidecar(workspace, answer)
        families.append(side["families"])
        assert side["params"]["height"]["family"] == "skier" and "family" not in side["params"]["size"]
        files = json.loads((workspace / answer["bundle"] / f"{name}.files.json").read_text(encoding="utf-8"))
        assert "family.py" in files["files"], "the family's module travels with the bundle, under the source id"
    assert families[0] == families[1]
    (row,) = families[0].values()
    assert row["module"] == "family" and row["values"] == {"height": 1.78, "coat": "#C03020"}
    assert "replaced" not in row
    assert len(row["digest"]) == 64 and "programs" not in json.dumps(families[0]), "no machine path"


def test_source_reads_a_family_from_the_module_beside_the_program_on_every_route(workspace):
    _kit(workspace)
    rows = {r["name"]: r for r in _good(tw.every_route("source", program="programs/kit/skis.gw.py",
                                                         params=True))["params"]}
    assert rows["height"]["family"] == "skier" and rows["height"]["from"] == "family"
    assert rows["height"]["lowest"] == 1.5 and rows["size"]["default"] == 0.2


@pytest.mark.parametrize("more, kind", [(', "height": 1.9', "plain"),
                                        (', "height": declare.number(1.9, 1.0, 2.5)', "number")],
                         ids=["plain", "declared"])
def test_a_family_value_replaced_in_params_builds_with_a_warning_and_is_recorded(workspace, more, kind):
    _kit(workspace, other="tall", more=more)
    answer = _good(tw.every_route("build", program="programs/kit/tall.gw.py"))
    (warning,) = answer["warnings"]
    assert warning.startswith("family 'skier': this program's PARAMS replaces its shared value: height is 1.9 here "
                              "and 1.78 in the family"), warning
    side = _sidecar(workspace, answer)
    fam = side["families"]["skier"]
    assert fam["values"] == {"coat": "#C03020"} and fam["replaced"] == {"height": {"value": 1.9,
                                                                                   "family_default": 1.78}}
    assert side["params"]["height"]["kind"] == kind and side["params"]["height"]["left"] == "skier"
    # Read from the text, before it is built: height once, saying it left the family.
    (workspace / "out" / "tall").rename(workspace / "out" / "tall-kept")
    rows = _good(tw.every_route("source", program="programs/kit/tall.gw.py", params=True))["params"]
    heights = [r for r in rows if r["name"] == "height"]
    assert len(heights) == 1 and heights[0]["left"] == "skier" and "family" not in heights[0], heights


def test_a_scene_reports_an_asset_that_replaced_a_family_value(workspace):
    _kit(workspace, other="tall", more=', "height": 1.9')
    answer = _good(tw.every_route("build", program="programs/kit/kit.scene.gw.py"))
    (warning,) = answer["warnings"]
    assert "family 'skier' shares height" in warning and "1.78 in skis" in warning and "1.9 in tall" in warning


def test_a_scene_reports_assets_built_with_different_shared_values(workspace):
    _kit(workspace, other_params='{"height": 1.9}')
    answer = _good(tw.every_route("build", program="programs/kit/kit.scene.gw.py"))
    (warning,) = answer["warnings"]
    assert "family 'skier' shares height" in warning and "1.78 in skis" in warning and "1.9 in jacket" in warning


def test_a_scene_whose_assets_agree_reports_nothing(workspace):
    _kit(workspace)
    assert _good(tw.sdk("build", program="programs/kit/kit.scene.gw.py"))["warnings"] == []


def test_a_scene_names_the_asset_built_outside_what_is_suggested(workspace):
    _kit(workspace, other_params='{"size": 0.9}')
    jacket = workspace / "programs" / "kit" / "jacket.gw.py"
    text = jacket.read_text(encoding="utf-8")
    jacket.write_text(text.replace("0.1, 1.0)", "0.1, 1.0, suggest=(0.3, 0.7))"), encoding="utf-8")
    (warning,) = _good(tw.every_route("build", program="programs/kit/kit.scene.gw.py"))["warnings"]
    assert warning.startswith("jacket: ") and "size is 0.9 and 0.3 to 0.7 is suggested" in warning, warning


def test_a_scene_reports_a_family_declared_differently(workspace):
    _kit(workspace)
    _write(workspace, "kit/kit2/family.py", FAMILY.replace("2.0, step=0.01", "2.1, step=0.01"))
    _write(workspace, "kit/kit2/jacket.gw.py", KIT_ASSET.format(name="jacket", size=0.5, more=""))
    _write(workspace, "kit/kit.scene.gw.py", KIT_SCENE.format(other="kit2/jacket", other_params="None"))
    (warning,) = _good(tw.sdk("build", program="programs/kit/kit.scene.gw.py"))["warnings"]
    assert "family 'skier' is declared differently" in warning and "skis" in warning and "jacket" in warning


def test_a_scene_shared_value_is_checked_against_each_asset_declaration_on_every_route(workspace):
    _kit(workspace)
    _write(workspace, "kit/kit.scene.gw.py", KIT_SCENE.format(other="jacket", other_params="None").replace(
        'scene = Scene("kit")', 'scene = Scene("kit")\n    scene.shared(height=2.5)'))
    error = tw.every_route("build", program="programs/kit/kit.scene.gw.py")["error"]
    assert error["code"] == "BAD_PARAM" and error["message"].startswith("skis.gw.py: height is 2.5"), error
    assert "from 1.5 to 2.0" in error["message"], error


def test_a_family_named_twice_in_one_program_is_refused(workspace):
    _write(workspace, "twice.gw.py", "from greenware import Asset, box, declare\n"
           "PARAMS = {**declare.family('skier', h=declare.number(1, 0, 2)), "
           "**declare.family('skier', w=declare.number(1, 0, 2))}\n"
           "def build(p):\n    a = Asset('twice')\n    a.part(box(p.w, p.h, 1), group='g', material='m')\n    return a\n")
    error = tw.every_route("build", program="programs/twice.gw.py")["error"]
    assert error["code"] == "BAD_DECLARATION" and "family 'skier' is named twice in PARAMS" in error["message"], error


def test_a_family_declared_in_the_program_itself_says_so(workspace):
    _write(workspace, "own.gw.py", "from greenware import Asset, box, declare\n"
           "PARAMS = {**declare.family('own', h=declare.number(1, 0, 2))}\n"
           "def build(p):\n    a = Asset('own')\n    a.part(box(1, p.h, 1), group='g', material='m')\n    return a\n")
    side = _sidecar(workspace, _good(tw.sdk("build", program="programs/own.gw.py")))
    assert side["families"]["own"]["module"] == "the program"


# A family of one value, the commonest there will be (MS-16's third review round): a program that replaces every value
# a family shares leaves nothing of it in PARAMS, and must still be warned and recorded.

FAMILY_ONE = '''from greenware import declare

SKIER = declare.family("skier", height=declare.number(1.78, 1.5, 2.0, step=0.01, unit="m"))
OTHER = declare.family("other", height=declare.number(1.0, 0.5, 2.0))
'''
ONE_ASSET = '''from greenware import Asset, box, declare
{imports}

PARAMS = {params}


def build(p):
    a = Asset("{name}")
    a.material("cloth", base_color="#808080")
    a.part(box(0.2, 0.1, p.height / 4), group="body", material="cloth")
    return a
'''
ONE_SCENE = '''from greenware import Scene


def build(p):
    scene = Scene("one")
    scene.place(scene.asset("base.gw.py"))
    scene.place(scene.asset("tall.gw.py"))
    return scene
'''


def _one(workspace: Path, name: str, params: str, imports: str = "from fam import SKIER") -> str:
    _write(workspace, "one/fam.py", FAMILY_ONE)
    return _write(workspace, f"one/{name}.gw.py", ONE_ASSET.format(name=name, imports=imports, params=params))


def test_a_family_of_one_value_replaced_warns_and_is_recorded_on_every_route(workspace):
    program = _one(workspace, "tall", '{**SKIER, "height": 1.9}')
    answer = _good(tw.every_route("build", program=program))
    (warning,) = answer["warnings"]
    assert warning.startswith("family 'skier': this program's PARAMS replaces its shared value: height is 1.9 here "
                              "and 1.78 in the family"), warning
    side = _sidecar(workspace, answer)
    assert side["families"]["skier"]["replaced"] == {"height": {"value": 1.9, "family_default": 1.78}}
    assert side["families"]["skier"]["values"] == {} and side["params"]["height"]["left"] == "skier"
    rows = _good(tw.every_route("source", program=program, params=True))["params"]
    assert rows == [{"name": "height", "kind": "plain", "default": 1.9, "value": 1.9, "left": "skier"}], rows


def test_a_scene_reports_an_asset_that_replaced_the_only_value_of_a_family(workspace):
    _one(workspace, "base", "{**SKIER}")
    _one(workspace, "tall", '{**SKIER, "height": 1.9}')
    _write(workspace, "one/one.scene.gw.py", ONE_SCENE)
    answer = _good(tw.every_route("build", program="programs/one/one.scene.gw.py"))
    (warning,) = answer["warnings"]
    assert "family 'skier' shares height" in warning and "1.78 in base" in warning and "1.9 in tall" in warning


@pytest.mark.parametrize("imports, params", [
    ("from fam import SKIER as S", '{**S, "height": 1.9}'),
    ("import fam", '{**fam.SKIER, "height": 1.9}'),
], ids=["renamed", "module-attribute"])
def test_a_family_spread_under_another_name_is_still_the_family(workspace, imports, params):
    answer = _good(tw.sdk("build", program=_one(workspace, "tall", params, imports)))
    assert len(answer["warnings"]) == 1 and "family 'skier'" in answer["warnings"][0], answer["warnings"]
    assert _sidecar(workspace, answer)["families"]["skier"]["replaced"]["height"]["value"] == 1.9


@pytest.mark.parametrize("params", ['{"size": 0.2, "height": 1.0}', '{"height": 1.9}'],
                         ids=["unused", "same-name-not-spread"])
def test_a_family_imported_but_not_spread_into_params_takes_no_part(workspace, params):
    """Only `**FAMILY` in PARAMS joins a family: a plain value that shares a member's name is the program's own."""
    answer = _good(tw.sdk("build", program=_one(workspace, "own", params)))
    assert answer["warnings"] == []
    assert "families" not in _sidecar(workspace, answer)


def test_a_family_value_replaced_by_an_equal_value_is_still_the_family_s(workspace):
    answer = _good(tw.sdk("build", program=_one(workspace, "same", '{**SKIER, "height": 1.78}')))
    assert answer["warnings"] == []
    fam = _sidecar(workspace, answer)["families"]["skier"]
    assert fam["values"] == {"height": 1.78} and "replaced" not in fam


def test_two_families_that_share_a_name_cannot_both_be_spread(workspace):
    program = _one(workspace, "both", "{**SKIER, **OTHER}", "from fam import SKIER, OTHER")
    error = tw.every_route("build", program=program)["error"]
    assert error["code"] == "BAD_DECLARATION" and "height" in error["message"] and "'skier'" in error["message"] \
        and "'other'" in error["message"], error


def test_the_command_line_names_json_words_when_it_cannot_read_params(workspace):
    """An author told "give lit True or False" who types Python's True on the command line is told JSON's word."""
    _write(workspace, "gear.gw.py", GEAR)
    import subprocess
    import sys

    proc = subprocess.run([sys.executable, "-m", "greenware", "build", "--json", "--program", GEAR_PATH, "--params",
                           '{"lit": True}'], capture_output=True, text=True, timeout=300)
    error = json.loads(proc.stdout.strip().splitlines()[-1])["error"]
    assert proc.returncode == 2, proc
    assert error["code"] == "BAD_ARGUMENT" and "JSON writes True, False and None as true, false and null" in \
        error["next"], error


def test_source_s_header_agrees_with_the_built_values_outside_a_workspace(workspace):
    _write(workspace, "gear.gw.py", GEAR)
    _good(tw.sdk("build", program=GEAR_PATH))
    text = greenware.source(program=GEAR_PATH, params=True).text()
    head = text.splitlines()[0]
    assert "not built" not in head and "built, with no revision kept to edit from" in head, text
    assert "PARAMS, as out/gear was built with them (its sidecar)" in text, text


def test_many_declared_parameters_and_families_fit_the_answers_and_say_what_they_left_out(workspace):
    from greenware.measure.report import REPORT_CHARS

    families = "".join(f"F{i} = declare.family('fam{i}', v{i}=declare.number(1.0, 0.5, 2.0, describe='{'d' * 150}'))\n"
                       for i in range(40))
    options = [f"option_{j:02d}_" + "x" * 60 for j in range(64)]
    params = ", ".join([f"**F{i}, 'v{i}': 1.5" for i in range(40)]
                       + [f"'c{j}': declare.choice({options[0]!r}, {options!r})" for j in range(12)])
    _write(workspace, "many.gw.py", "from greenware import Asset, box, declare\n" + families + f"PARAMS = {{{params}}}\n"
           "def build(p):\n    a = Asset('many')\n    a.material('m', base_color='#808080')\n"
           "    a.part(box(1, 1, 1), group='g', material='m')\n    return a\n")
    answer = tw.mcp("build", program="programs/many.gw.py")
    assert "error" not in answer and len(json.dumps(answer)) <= REPORT_CHARS, len(json.dumps(answer))
    assert answer["warnings"][-1].startswith("and ") and "more families" in answer["warnings"][-1], answer["warnings"]
    side = _sidecar(workspace, answer)
    assert len(side["families"]) == 40 and len(side["params"]) == 52, "the sidecar keeps every one"
    shown = tw.mcp("source", program="programs/many.gw.py", params=True)
    assert len(json.dumps(shown)) <= 20_000, len(json.dumps(shown))
    assert shown["params"][-1]["name"] == "..." and "more entries not shown" in shown["params"][-1]["written"]
    assert "..." in shown["families"] and "more families not shown" in shown["families"]["..."]


# The scene bundle (MS-02): each asset's bundle under the scene's assets/ carries its parameters and families, the
# scene's sidecar says which family values each asset was built with, and the family warnings are cut and counted
# with the scene's other warnings.

def test_a_scene_bundle_carries_each_asset_s_parameters_and_families(workspace):
    _kit(workspace, other_params='{"height": 1.9}')
    answer = _good(tw.sdk("build", program="programs/kit/kit.scene.gw.py"))
    folder = workspace / answer["bundle"]
    scene_side = json.loads((folder / "kit.scene.gw.json").read_text(encoding="utf-8"))
    by_asset = {row["asset"]: row for row in scene_side["assets"]}
    assert by_asset["skis"]["families"]["skier"]["values"]["height"] == 1.78
    assert by_asset["jacket"]["families"]["skier"]["values"]["height"] == 1.9
    for row in scene_side["assets"]:
        own = json.loads((folder / row["bundle"] / f"{row['asset']}.gw.json").read_text(encoding="utf-8"))
        assert own["families"] == row["families"] and own["params"]["height"]["value"] == row["params"]["height"]


def test_a_scene_s_family_warnings_are_cut_and_counted(workspace):
    families = "".join(f"F{i} = declare.family('fam{i}', v{i}=declare.number(1.0, 0.5, 2.0))\n" for i in range(80))
    _write(workspace, "wide/fams.py", "from greenware import declare\n" + families)
    for name, value in (("base", ""), ("tall", ", 'v{i}': 1.5")):
        spread = ", ".join(f"**F{i}" + value.format(i=i) for i in range(80))
        _write(workspace, f"wide/{name}.gw.py", "from greenware import Asset, box, declare\n"
               f"from fams import {', '.join(f'F{i}' for i in range(80))}\nPARAMS = {{{spread}}}\n"
               f"def build(p):\n    a = Asset('{name}')\n    a.material('m', base_color='#808080')\n"
               "    a.part(box(1, 1, 1), group='g', material='m')\n    return a\n")
    _write(workspace, "wide/wide.scene.gw.py", "from greenware import Scene\n\n\ndef build(p):\n"
           "    scene = Scene('wide')\n    scene.place(scene.asset('base.gw.py'))\n"
           "    scene.place(scene.asset('tall.gw.py'))\n    return scene\n")
    answer = _good(tw.every_route("build", program="programs/wide/wide.scene.gw.py"))
    assert answer["warnings_not_shown"] > 0 and all("family 'fam" in w for w in answer["warnings"]), answer
    assert len(answer["warnings"]) + answer["warnings_not_shown"] == 80, answer
