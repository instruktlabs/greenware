"""M1-23: a refusal says what to do next.

Every case runs through the SDK, the command line and MCP, and the three give the same code and text."""
from __future__ import annotations

import ast
import asyncio
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from helpers.three_ways import three_ways

HEAD = "import numpy as np\nfrom greenware import Asset, box, cylinder, drop, mesh, sweep\n\n\ndef build(p):\n"


def refusal(workspace, name: str, body: str) -> dict:
    """Build a program whose `build` holds `body`, three ways, and return the error they agree on."""
    (workspace / "programs" / f"{name}.gw.py").write_text(HEAD + body, encoding="utf-8")
    result = three_ways("build", program=f"programs/{name}.gw.py")
    assert "error" in result, result
    return result["error"]


def test_one_level_says_to_leave_levels_out(workspace):
    error = refusal(workspace, "one", "    a = Asset('one')\n    a.part(box(1, 1, 1), group='b', material='wood')\n"
                                      "    a.levels(count=1)\n    return a\n")
    assert "leave levels() out" in error["message"] and "2 to 6" in error["message"], error


def test_a_rule_that_is_not_built_names_the_rules_that_are(workspace):
    error = refusal(workspace, "later", "    a = Asset('later')\n    a.part(box(1, 1, 1), group='b', material='wood')\n"
                                        "    a.levels(b='simplify')\n    return a\n")
    message = error["message"]
    assert "'simplify' is not built yet" in message, error
    assert "'keep'" in message and "'thin'" in message and "drop(from_level=n)" in message
    # An author cannot act on a feature number or a milestone.
    assert "milestone" not in message and "M1-" not in message


@pytest.mark.parametrize("given", ["blend", "Blend", "BLEND", " mask "])
def test_alpha_mode_takes_any_case(workspace, given):
    body = ("    a = Asset('glass')\n"
            f"    a.material('pane', base_color=(0.2, 0.7, 0.9, 0.4), alpha_mode={given!r})\n"
            "    a.part(box(1, 1, 0.01), group='pane', material='pane')\n    return a\n")
    (workspace / "programs" / "glass.gw.py").write_text(HEAD + body, encoding="utf-8")
    built = three_ways("build", program="programs/glass.gw.py")
    assert "error" not in built, built


def test_a_wrong_alpha_mode_names_the_choices(workspace):
    error = refusal(workspace, "glass", "    a = Asset('glass')\n    a.material('pane', alpha_mode='clear')\n    return a\n")
    assert "'OPAQUE', 'MASK' or 'BLEND'" in error["message"] and "'CLEAR'" in error["message"], error


def test_a_hull_over_the_limit_names_the_shapes_that_fit(workspace):
    body = ("    from greenware import sphere\n"
            "    a = Asset('ball')\n    a.part(sphere(0.5, segments=48), group='ball', material='steel')\n"
            "    a.collision(groups=['ball'], shape='hull')\n    return a\n")
    error = refusal(workspace, "ball", body)
    assert error["code"] == "BAD_GEOMETRY" and "more than 129" in error["message"], error
    assert "shape='box'" in error["next"] and "shape='capsule'" in error["next"] and "smaller groups" in error["next"]


def test_a_mesh_that_faces_inward_says_where(workspace):
    # A unit cube around (2, 3, 4) with one face wound the wrong way and its own normals pointing out.
    body = ("    a = Asset('cube')\n"
            "    c = np.array([2.0, 3.0, 4.0])\n"
            "    pos, nrm, idx = [], [], []\n"
            "    for axis in range(3):\n"
            "        for sign in (-1.0, 1.0):\n"
            "            n = np.zeros(3); n[axis] = sign\n"
            "            u = np.zeros(3); u[(axis + 1) % 3] = 1.0\n"
            "            v = np.cross(n, u)\n"
            "            k = len(pos)\n"
            "            pos += [c + 0.5 * n + 0.5 * (su * u + sv * v) for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]\n"
            "            nrm += [n] * 4\n"
            "            tris = [[k, k + 1, k + 2], [k, k + 2, k + 3]]\n"
            "            idx += [t[::-1] for t in tris] if (axis, sign) == (2, 1.0) else tris\n"
            "    a.part(mesh(np.array(pos), np.array(idx), normals=np.array(nrm)), group='cube', material='wood')\n"
            "    return a\n")
    error = refusal(workspace, "cube", body)
    message = error["message"]
    assert error["code"] == "BAD_GEOMETRY" and "2 of 12" in message, error
    # The wrong triangles are the top face, at z = 4.5, across x 1.5 to 2.5 and y 2.5 to 3.5.
    assert "between (1.500, 2.500, 4.500) and (2.500, 3.500, 4.500) m" in message, message
    assert "centred near (2.000, 3.000, 4.500)" in message and "reverse those triangles' winding" in message
    assert "shapes or sizes" not in error["next"], error
    assert "swap two of the three corners" in error["next"] and "counter-clockwise seen from outside" in error["next"]
    assert "normals" in error["next"] and "build again" in error["next"]


def test_an_engine_that_is_not_set_up_says_how_to_set_it(workspace, monkeypatch):
    built = three_ways("build", program="programs/box.gw.py")
    for name in ("GREENWARE_BLENDER", "GREENWARE_CHROME"):
        monkeypatch.setenv(name, str(workspace / "no-such-program"))
    result = three_ways("matrix", bundle=built["bundle"], engines=["blender", "three"])
    assert result["ok"] is False
    blender, three = result["engines"]
    assert blender["error"]["code"] == three["error"]["code"] == "ENGINE_NOT_FOUND"
    assert "GREENWARE_BLENDER" in blender["error"]["next"] and "engines.local.json" in blender["error"]["next"]
    assert '"blender": "<that path>"' in blender["error"]["next"]
    # three.js runs in Chrome, and the message says so instead of asking for a "three" program.
    assert "GREENWARE_CHROME" in three["error"]["next"] and "Chrome" in three["error"]["next"]
    assert "check and measure still verify the bundle" in blender["error"]["next"]
    # The readable text carries the next step on the first line too.
    shown = subprocess.run([sys.executable, "-m", "greenware", "matrix", "--bundle", built["bundle"], "--engines", "blender"],
                           capture_output=True, text=True, encoding="utf-8").stdout
    assert "ENGINE_NOT_FOUND" in shown and "next: set the environment variable GREENWARE_BLENDER" in shown, shown
    # Roblox Studio, the sixth target, in the same words (the third M1-23 review, finding 1). The variable names a
    # file that does not exist: unset, Studio would be found where it is installed, and started.
    monkeypatch.setenv("GREENWARE_ROBLOX", str(workspace / "no-such-program"))
    roblox = three_ways("roblox", bundle=built["bundle"], run=True)["error"]
    assert roblox["code"] == "ENGINE_NOT_FOUND", roblox
    assert roblox["next"].startswith("set the environment variable GREENWARE_ROBLOX to the full path of"), roblox
    assert '{"roblox": "<that path>"} in engines.local.json' in roblox["next"], roblox
    assert "While GREENWARE_ROBLOX is set, engines.local.json is not read for roblox" in roblox["next"], roblox


def test_missing_importers_say_where_they_come_from(workspace, monkeypatch):
    built = three_ways("build", program="programs/box.gw.py")
    monkeypatch.setenv("GREENWARE_IMPORTERS", str(workspace / "no-importers"))
    monkeypatch.setenv("GREENWARE_BLENDER", sys.executable)  # any file that exists: the importers are looked for next
    result = three_ways("matrix", bundle=built["bundle"], engines=["blender"])
    (blender,) = result["engines"]
    assert blender["error"]["code"] == "NO_IMPORTERS", blender
    assert "GREENWARE_IMPORTERS" in blender["error"]["next"] and "Greenware checkout" in blender["error"]["next"]
    assert "editable install" in blender["error"]["next"] and "run matrix from" not in blender["error"]["next"]


def test_capabilities_say_which_engines_are_set_up(workspace, monkeypatch):
    monkeypatch.setenv("GREENWARE_BLENDER", sys.executable)
    monkeypatch.setenv("GREENWARE_GODOT", str(workspace / "no-such-program"))
    caps = three_ways("discover", capabilities=True)["capabilities"]
    assert caps["engines"]["blender"] is True and caps["engines"]["godot"] is False
    assert set(caps["engines"]) == {"unreal", "unity", "godot", "blender", "three"}
    # Paths stay out of the answer: only whether each engine can be found.
    assert sys.executable not in json.dumps(caps)


def test_a_search_with_no_match_says_what_to_try(workspace):
    result = three_ways("discover", query="zzzqx")
    assert result["matches"] == [] and "zzzqx" in result["next"], result
    assert "discover()" in result["next"]
    shown = subprocess.run([sys.executable, "-m", "greenware", "discover", "--query", "zzzqx"], capture_output=True,
                           text=True, encoding="utf-8").stdout
    assert "no entry matches" in shown and "greenware discover" in shown
    # A search that finds something carries no such note.
    assert three_ways("discover", query="hinge").get("next") is None



CUBE = '''\
import numpy as np
from greenware import Asset, box, cut, mesh


def cube(flip=None):
    """A unit cube around (2, 3, 4) with its own normals pointing out. flip='top' winds the top face the wrong
    way; flip='all' winds every face the wrong way."""
    c = np.array([2.0, 3.0, 4.0])
    pos, nrm, idx = [], [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            n = np.zeros(3); n[axis] = sign
            u = np.zeros(3); u[(axis + 1) % 3] = 1.0
            v = np.cross(n, u)
            k = len(pos)
            pos += [c + 0.5 * n + 0.5 * (su * u + sv * v) for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            nrm += [n] * 4
            tris = [[k, k + 1, k + 2], [k, k + 2, k + 3]]
            idx += [t[::-1] for t in tris] if flip == 'all' or (flip == 'top' and (axis, sign) == (2, 1.0)) else tris
    return mesh(np.array(pos), np.array(idx), normals=np.array(nrm))


def build(p):
    a = Asset(NAME)
    a.part(cut(cube(FLIP), box(0.2, 0.2, 0.2, at=(2, 3, 4))), group='cube', material='wood')
    return a
'''


def program_refusal(workspace, name: str, text: str) -> dict:
    """Build a whole program three ways, and return the error they agree on."""
    (workspace / "programs" / f"{name}.gw.py").write_text(text, encoding="utf-8")
    result = three_ways("build", program=f"programs/{name}.gw.py")
    assert "error" in result, result
    return result["error"]


def test_a_cut_from_a_shape_that_is_not_closed_says_how_to_close_it(workspace):
    error = program_refusal(workspace, "open", CUBE.replace("NAME", "'open'").replace("FLIP", "'top'"))
    assert error["code"] == "BAD_GEOMETRY" and "the shape is not closed" in error["message"], error
    step = error["next"]
    assert "shapes or sizes" not in step, error
    assert "closed shapes only" in step and "exactly two triangles" in step and "fill the holes" in step
    # One face wound the other way is what opened this one, and the step says so.
    assert "counter-clockwise seen from outside" in step and "build again" in step


def test_a_cut_from_a_shape_wound_inside_out_says_how_to_turn_it(workspace):
    error = program_refusal(workspace, "inside", CUBE.replace("NAME", "'inside'").replace("FLIP", "'all'"))
    assert error["code"] == "BAD_GEOMETRY" and "wound inside out" in error["message"], error
    assert "shapes or sizes" not in error["next"] and "indices[:, ::-1]" in error["next"], error


@pytest.mark.parametrize("shape, said", [
    ({"kind": "mesh", "params": {"normals": True}}, "swap two of the three corners"),
    ({"kind": "mesh", "params": {"crease_deg": 30.0}}, "a crease_deg lower than 30"),
    ({"kind": "mesh", "params": {}}, "pass mesh() crease_deg"),
    ({"kind": "cut", "params": {}}, "find the mesh() among the shapes given to cut"),
])
def test_every_facing_refusal_carries_its_own_next_step(shape, said):
    from greenware.draw.kinds import faces_with_their_normals
    from greenware.errors import Fault

    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    down = np.tile([0.0, 0.0, -1.0], (3, 1))  # the triangle faces up, and its normals point down
    with pytest.raises(Fault) as refused:
        faces_with_their_normals(pos, down, np.array([[0, 1, 2]]), shape)
    # One triangle: the words are singular.
    assert "faces against its normals" in str(refused.value)
    assert said in refused.value.next and refused.value.next.endswith("then build again"), refused.value.next
    # It is still the ValueError every caller caught before.
    assert isinstance(refused.value, ValueError)


@pytest.mark.parametrize("name, lines, said", [
    ("nolid", "    a.part(box(1, 1, 1), group='b', material='wood')\n    a.levels(lid='thin')\n",
     "levels: the asset has no group lid"),
    ("nohull", "    a.part(box(1, 1, 1), group='b', material='wood')\n    a.collision(groups=['lid'], shape='box')\n",
     "collision: the asset has no group lid"),
    ("empty", "", "the asset has no parts"),
    ("boxthin", "    a.part(box(1, 1, 1), group='b', material='wood')\n    a.levels(b='thin')\n",
     "thin is for growing parts"),
])
def test_a_record_refused_as_a_whole_names_no_place_and_no_part(workspace, name, lines, said):
    error = refusal(workspace, name, f"    a = Asset({name!r})\n{lines}    return a\n")
    assert error["code"] == "BAD_RECORD", error
    assert error["message"].startswith("the parts record is not valid: ") and said in error["message"], error
    # No empty place, and none of the validator's own words.
    assert " at :" not in error["message"] and "Value error" not in error["message"], error
    assert error["next"] == "change the program as the message says, then build again", error


def test_a_record_refused_in_one_part_names_that_part(workspace):
    text = ("from greenware import Asset, box\nfrom greenware.author.kinds import Shape\n\n\ndef build(p):\n"
            "    a = Asset('rod')\n    a.part(box(1, 1, 1), group='base', material='wood')\n"
            "    a.part(Shape('cylinder', {'radius': 0.1, 'length': -1.0, 'axis': '+z'}), group='pin', material='metal')\n"
            "    return a\n")
    error = program_refusal(workspace, "rod", text)
    assert error["code"] == "BAD_RECORD" and "cylinder length" in error["message"], error
    assert error["message"].startswith("the parts record is not valid at parts.1.shape"), error
    assert "Value error" not in error["message"]
    assert error["next"] == "change part 1 (pin) in the program as the message says, then build again", error


def test_a_refusal_raised_in_a_program_sets_its_place_apart(workspace):
    error = refusal(workspace, "one", "    a = Asset('one')\n    a.part(box(1, 1, 1), group='b', material='wood')\n"
                                      "    a.levels(count=1)\n    return a\n")
    assert error["code"] == "PROGRAM_FAILED", error
    # The sentence ends, then the place follows in brackets: once it read "... included at one.gw.py:8 in build".
    assert error["message"].endswith("level 0 included (one.gw.py line 8, in build)"), error
    assert " at one.gw.py" not in error["message"] and "one.gw.py:8" not in error["message"]
    assert error["next"] == "change the program as the message says, then build again"
    # A failure outside any function names the file and the line only.
    top = program_refusal(workspace, "top", "from greenware import Asset\nx = 1 / 0\n\n\ndef build(p):\n"
                                             "    return Asset('top')\n")
    assert top["message"] == "ZeroDivisionError: division by zero (top.gw.py line 2)", top


def test_the_one_level_warning_names_no_milestone(workspace):
    body = "    a = Asset('same')\n    a.part(box(1, 1, 1), group='b', material='wood')\n    a.levels(b='keep')\n    return a\n"
    (workspace / "programs" / "same.gw.py").write_text(HEAD + body, encoding="utf-8")
    built = three_ways("build", program="programs/same.gw.py")
    assert "error" not in built, built
    (warning,) = [w for w in built["warnings"] if w.startswith("levels()")]
    assert "come with simplify, which is not built yet" in warning and "milestone" not in warning, warning


# A mistake the operations table catches before the operation runs (finding 5).

def operations():
    from greenware.ops.table import load_all

    return sorted(load_all())


def plain(op_name: str) -> dict:
    """A plain value for each of the operation's required arguments."""
    from greenware.ops.table import load_all

    values = {"str": "x", "list[dict]": [{"old": "a", "new": "b"}]}
    return {p.name: values[str(p.annotation)] for p in inspect.signature(load_all()[op_name].fn).parameters.values()
            if p.default is inspect.Parameter.empty}


@pytest.mark.parametrize("op_name", operations())
def test_an_argument_the_operation_lacks_is_refused_the_same_three_ways(workspace, op_name):
    from greenware.ops.table import load_all

    error = three_ways(op_name, **plain(op_name), zzz_none="1")["error"]
    assert error["code"] == "BAD_ARGUMENT" and error["message"] == f"{op_name} has no argument 'zzz_none'", error
    # The step names every argument the operation does take, and where they are described.
    for name in inspect.signature(load_all()[op_name].fn).parameters:
        assert re.search(rf"\b{name}\b", error["next"]), (name, error)
    assert f"discover(ids=['api:{op_name}'])" in error["next"]
    assert f"greenware discover --ids api:{op_name}" in error["next"]


def test_the_entry_each_refusal_points_to_exists(workspace):
    import greenware

    ids = [f"api:{name}" for name in operations()]
    for start in range(0, len(ids), 6):
        answer = greenware.discover(ids=ids[start:start + 6])
        assert answer.unknown == [] and answer.omitted_ids == [], answer


@pytest.mark.parametrize("op_name", [name for name in operations() if plain(name)])
def test_a_required_argument_left_out_is_refused_the_same_three_ways(workspace, op_name):
    given = plain(op_name)
    left_out = next(iter(given))
    del given[left_out]
    error = three_ways(op_name, **given)["error"]
    assert error["code"] == "BAD_ARGUMENT", error
    assert error["message"] == f"{op_name} needs the argument '{left_out}', and it was not given", error
    assert error["next"].startswith(f"give {left_out}. {op_name} takes ") and f"api:{op_name}" in error["next"]


@pytest.mark.parametrize("op_name, given, said", [
    ("discover", {"query": "hinge", "limit": "three"}, "limit takes a whole number, and got 'three'"),
    ("source", {"program": "programs/box.gw.py", "line": "x"}, "line takes a whole number, and got 'x'"),
    ("measure", {"bundle": "out/box", "level": "near"}, "level takes a whole number, and got 'near'"),
])
def test_a_value_of_the_wrong_type_is_refused_the_same_three_ways(workspace, op_name, given, said):
    error = three_ways(op_name, **given)["error"]
    assert error["code"] == "BAD_ARGUMENT" and error["message"] == said, error
    name = said.split()[0]
    assert error["next"].startswith(f"give {name} a whole number. {op_name} takes ") and f"api:{op_name}" in error["next"]


@pytest.mark.parametrize("op_name, given, said", [
    ("discover", {"ids": [3]}, "ids takes a list of text, and got [3]"),
    ("discover", {"query": 3}, "query takes text, and got 3"),
    ("discover", {"limit": 2.5}, "limit takes a whole number, and got 2.5"),
    ("discover", {"limit": True}, "limit takes a whole number, and got True"),  # a bool is not a whole number here
    ("discover", {"capabilities": "yes"}, "capabilities takes True or False, and got 'yes'"),
    ("build", {"program": 3}, "program takes text, and got 3"),
    ("build", {"program": "p", "params": ["seed", 2]}, "params takes a dict, and got ['seed', 2]"),
    ("build", {"program": None}, "program takes text, and got None"),
    ("sheet", {"bundle": "b", "sides": ["front", 2]}, "sides takes a list of text, and got ['front', 2]"),
    ("sheet", {"bundle": "b", "wind": "yes"}, "wind takes True or False, and got 'yes'"),
    ("matrix", {"bundle": "b", "engines": {"blender": True}}, "engines takes a list of text, and got {'blender': True}"),
    ("roblox", {"bundle": "b", "level": 1.0}, "level takes a whole number, and got 1.0"),
])
def test_the_sdk_refuses_a_value_of_plainly_the_wrong_type(op_name, given, said):
    import greenware
    from greenware.errors import GreenwareError

    with pytest.raises(GreenwareError) as refused:
        getattr(greenware, op_name)(**given)
    assert refused.value.code == "BAD_ARGUMENT" and refused.value.message == said, refused.value.message
    assert f"api:{op_name}" in refused.value.next


def test_the_check_of_types_lets_through_what_the_operations_take():
    from greenware.ops.table import load_all, refusal

    ops = load_all()

    def passes(op_name: str, *args, **kwargs) -> bool:
        return refusal(op_name, ops[op_name].fn, args, kwargs) is None

    # A whole number where a number is wanted, a NumPy number, a path for text, None where it is allowed.
    assert passes("sheet", bundle="b", distances=[2, 2.5, np.float64(3.0)], parts=["lid", 0, np.int64(2)], wind=False)
    assert passes("build", program=Path("programs/box.gw.py"), params={"seed": 2}, text=None)
    assert passes("discover", ids=["kind:box"], limit=np.int32(3))
    assert passes("discover") and passes("source", "programs/box.gw.py", find="hinge")  # by position, as its example
    assert not passes("source", "programs/box.gw.py", program="programs/box.gw.py")
    assert not passes("source", "a", "b", 1, 2, False, "one too many")
    # The one rule about True and False: neither is a whole number. 1 for True is let through, as it always was.
    assert passes("discover", capabilities=1) and not passes("discover", limit=True)
    # A list of other things than text is left to its operation, which says more than a type can: edit names the
    # replacement at fault ("replacement 1 is not ..."), and tests/test_source_edit.py holds that.
    assert passes("edit", program="p", base="b", replacements=[None]) and passes("sheet", bundle="b", parts=[1.5])


def test_a_long_value_is_cut_short_in_the_refusal():
    import greenware
    from greenware.errors import GreenwareError

    with pytest.raises(GreenwareError) as refused:
        greenware.discover(query=list(range(400)))
    assert len(refused.value.message) < 140 and refused.value.message.endswith("..."), refused.value.message


@pytest.mark.parametrize("argv, said, step", [
    (["source", "--program", "programs/box.gw.py", "--match", "zzz"], "source has no argument 'match'",
     "greenware discover --ids api:source"),
    (["build"], "build needs the argument 'program', and it was not given", "greenware discover --ids api:build"),
    (["discover", "--limit", "three"], "limit takes a whole number, and got 'three'", "give limit a whole number"),
    (["discover", "--capabilities=maybe"], "capabilities takes True or False, and got 'maybe'", "api:discover"),
    (["build", "--program", "a", "--program", "b"], "build was given program twice", "give program once"),
    (["source", "--program"], "--program was given no value", "greenware source --help"),
    (["build", "stray", "--program", "x"], "build takes named options only, and got 'stray'", "greenware build --help"),
    (["carve"], "greenware has no operation 'carve'", "greenware --help"),
])
def test_a_command_line_that_cannot_be_read_is_refused_like_any_other_mistake(workspace, capsys, argv, said, step):
    """Cyclopts once answered these itself: a box of its own words on standard error, and no JSON with --json."""
    from greenware.ops import cli

    assert cli.main([argv[0], "--json", *argv[1:]]) == cli.EXIT_FAILURE
    shown = capsys.readouterr()
    error = json.loads(shown.out)["error"]
    assert shown.err == "" and error["code"] == "BAD_ARGUMENT" and said in error["message"] and step in error["next"], error
    # For a person: the message and its next step on standard error, and nothing on standard output.
    assert cli.main(argv) == cli.EXIT_FAILURE
    shown = capsys.readouterr()
    assert shown.out == "", shown.out
    assert shown.err.splitlines() == [f"BAD_ARGUMENT: {error['message']}", f"next: {error['next']}"], shown.err


def test_the_command_line_still_shows_its_help_and_version(capsys):
    from greenware.ops import cli

    assert cli.main(["--version"]) == 0 and capsys.readouterr().out.strip()
    assert cli.main(["build", "--help"]) == 0
    assert "--program" in capsys.readouterr().out


def test_mcp_keeps_taking_a_number_written_as_text(workspace):
    """Some harnesses send every value as text. FastMCP reads "3" as 3, and the refusals leave that alone."""
    from helpers.three_ways import mcp

    assert len(mcp("discover", query="hinge", limit="3")["matches"]) <= 3


# The engine refusals (finding 6) and the engine names (finding 8). No engine is started here.

def test_an_engine_variable_that_names_no_file_says_so(workspace, monkeypatch):
    built = three_ways("build", program="programs/box.gw.py")
    monkeypatch.setenv("GREENWARE_GODOT", str(workspace / "gone" / "godot.exe"))
    # A file that would work is there too, and is not read while the variable is set: tests and the Linux test machine point the
    # variable at nothing to hide an engine, so the variable keeps the last word.
    (workspace / "engines.local.json").write_text(json.dumps({"godot": sys.executable}), encoding="utf-8")
    (godot,) = three_ways("matrix", bundle=built["bundle"], engines=["godot"])["engines"]
    error = godot["error"]
    assert error["code"] == "ENGINE_NOT_FOUND", error
    assert error["message"] == ("godot is not set up on this machine: GREENWARE_GODOT is set to gone/godot.exe, and "
                                "that file does not exist"), error
    assert "While GREENWARE_GODOT is set, engines.local.json is not read for godot" in error["next"]
    assert "correct the variable, or unset it to use the file" in error["next"]
    assert error["next"].startswith("set the environment variable GREENWARE_GODOT to the full path of godot's program")


def test_an_engine_named_in_the_file_is_found_and_a_wrong_path_there_is_named(workspace, monkeypatch):
    from greenware.errors import GreenwareError
    from greenware.matrix.engines import engine_path

    for name in ("GREENWARE_GODOT", "GREENWARE_CHROME"):
        monkeypatch.delenv(name, raising=False)
    config = workspace / "engines.local.json"
    config.write_text(json.dumps({"godot": sys.executable, "chrome": str(workspace / "gone" / "chrome.exe")}), encoding="utf-8")
    assert engine_path("godot") == Path(sys.executable)
    caps = three_ways("discover", capabilities=True)["capabilities"]
    assert caps["engines"]["godot"] is True and caps["engines"]["three"] is False
    with pytest.raises(GreenwareError) as refused:
        engine_path("three")
    assert refused.value.message == ('three is not set up on this machine: engines.local.json gives "chrome" as '
                                     "gone/chrome.exe, and that file does not exist"), refused.value.message
    assert "is not read" not in refused.value.next and "GREENWARE_CHROME" in refused.value.next
    # Neither is set: the message names nothing that was tried.
    config.write_text("{}", encoding="utf-8")
    with pytest.raises(GreenwareError) as refused:
        engine_path("godot")
    assert refused.value.message == "godot is not set up on this machine"


def test_a_name_that_is_no_engine_is_refused_in_one_wording(workspace):
    from greenware.errors import GreenwareError
    from greenware.matrix.engines import ENGINES, engine_path

    built = three_ways("build", program="programs/box.gw.py")
    asked = three_ways("matrix", bundle=built["bundle"], engines=["blender", "maya"])["error"]
    with pytest.raises(GreenwareError) as refused:
        engine_path("maya")
    assert asked == refused.value.to_json()["error"]
    assert asked["code"] == "UNKNOWN_ENGINE" and asked["next"] == f"name one or more of {', '.join(ENGINES)}"


# Every refusal, held by reading the source (finding 7).

SOURCE = Path(__file__).resolve().parents[1] / "src" / "greenware"
RAISED = {"GreenwareError": 2, "Fault": 1}  # where each one's next step is, counted from 0
# A helper that writes a refusal without making a GreenwareError: the program's child process writes JSON.
WRITTEN = {("run/child.py", "_fail"): 3}


def source_trees() -> list[tuple[str, ast.Module]]:
    files = sorted(SOURCE.rglob("*.py"))
    assert len(files) > 60, "the source was not found"
    return [(f.relative_to(SOURCE).as_posix(), ast.parse(f.read_text(encoding="utf-8"))) for f in files]


def called(call: ast.Call) -> str | None:
    return call.func.id if isinstance(call.func, ast.Name) else getattr(call.func, "attr", None)


def step_of(call: ast.Call, index: int, name: str) -> ast.expr | None:
    if len(call.args) > index:
        return call.args[index]
    return next((k.value for k in call.keywords if k.arg == name), None)


def step_kind(node: ast.expr | None) -> str:
    """'missing', 'empty', 'literal' (words written there) or 'variable' (made elsewhere, and accepted)."""
    if node is None:
        return "missing"
    if isinstance(node, ast.Constant):
        return "literal" if isinstance(node.value, str) and node.value.strip() else "empty"
    if isinstance(node, ast.JoinedStr):
        return "literal" if node.values else "empty"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        kinds = {step_kind(node.left), step_kind(node.right)}
        return "literal" if "literal" in kinds else "variable"
    return "variable"


def test_every_refusal_in_the_source_passes_a_next_step():
    """Not a list of chosen messages: every GreenwareError the source makes, and every helper that makes one."""
    counts = {"literal": 0, "variable": 0}
    faults, helpers, fixed = [], set(), set()
    for path, tree in source_trees():
        passes_on = dict({name: (index, "next") for (file, name), index in WRITTEN.items() if file == path})
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            names = [a.arg for a in fn.args.args]
            for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call) and called(n) in RAISED):
                step = step_of(call, RAISED[called(call)], "next")
                if isinstance(step, ast.Name) and step.id in names:
                    passes_on[fn.name] = (names.index(step.id), step.id)  # its callers give the step
                elif step_kind(step) == "literal":
                    fixed.add(fn.name)  # it gives the step itself
        helpers |= set(passes_on)
        for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
            name = called(call)
            if name in RAISED:
                kind = step_kind(step_of(call, RAISED[name], "next"))
            elif name in passes_on:
                kind = step_kind(step_of(call, *passes_on[name]))
            else:
                continue
            if kind in counts:
                counts[kind] += 1
            else:
                faults.append(f"{path}:{call.lineno} {name}(...) has a {kind} next step")
    assert not faults, "\n".join(faults)
    # The helpers the review named: three give a fixed step themselves, the others take it from each caller.
    assert {"bad_bundle", "_conflict", "_error"} <= fixed and {"_refuse", "_fail", "refuse"} <= helpers, (fixed, helpers)
    # Most steps are words written where the refusal is made; the count holds this test to the real source.
    assert counts["literal"] >= 120 and counts["literal"] > 4 * counts["variable"], counts


def test_a_refusal_made_with_no_next_step_would_be_caught():
    """The check above sees the faults it is for."""
    tree = ast.parse("raise GreenwareError('X', 'no step')\nraise GreenwareError('X', 'empty', '  ')\n"
                     "raise GreenwareError('X', 'made', step)\nraise GreenwareError('X', 'said', f'do {this}')\n"
                     "raise GreenwareError('X', 'named', next='')\n")
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert [step_kind(step_of(c, 2, "next")) for c in calls] == ["missing", "empty", "variable", "literal", "empty"]


def test_no_text_in_the_source_names_a_milestone_or_a_feature_number():
    """An author cannot act on "milestone 1" or "M1-42". Docstrings are for the people who write Greenware, and are
    left out; every other piece of text may reach an author in a message, a warning or a report."""
    names = re.compile(r"milestone|\bM\d+-\d+\b", re.IGNORECASE)
    found, read = [], 0
    for path, tree in source_trees():
        docs = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                    docs.add(id(first.value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
                read += 1
                if names.search(node.value):
                    found.append(f"{path}:{node.lineno} {node.value[:100]!r}")
    assert read > 5000, "the source's text was not read"
    assert not found, "\n".join(found)
    assert names.search("comes in milestone 1") and names.search("until M1-42 lands") and not names.search("an M10 bolt")


# As an author sees a raised refusal (finding 7): on the command line without --json, and from the real MCP server.

def test_a_raised_refusal_is_readable_on_the_command_line(workspace):
    import greenware
    from greenware.errors import GreenwareError

    (workspace / "programs" / "open.gw.py").write_text(CUBE.replace("NAME", "'open'").replace("FLIP", "'top'"),
                                                        encoding="utf-8")
    for argv in (["build", "--program", "programs/open.gw.py"], ["build", "--program", "programs/none.gw.py"],
                 ["source", "--program", "programs/box.gw.py", "--match", "zzz"]):
        op, *options = argv
        with pytest.raises(GreenwareError) as refused:
            getattr(greenware, op)(**{options[i].lstrip("-"): options[i + 1] for i in range(0, len(options), 2)})
        done = subprocess.run([sys.executable, "-m", "greenware", *argv], capture_output=True, text=True, encoding="utf-8")
        # The message, then its next step, on standard error; nothing on standard output; exit code 2.
        assert done.returncode == 2 and done.stdout == "", (argv, done)
        assert done.stderr.splitlines() == [f"{refused.value.code}: {refused.value.message}",
                                            f"next: {refused.value.next}"], (argv, done.stderr)
        assert refused.value.next.strip()


def test_the_real_mcp_server_gives_the_sdks_refusal(workspace):
    """Over stdio, as a harness reaches it: a refusal the operation raises, and two the table raises before it."""
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    from helpers.three_ways import sdk

    (workspace / "programs" / "open.gw.py").write_text(CUBE.replace("NAME", "'open'").replace("FLIP", "'top'"),
                                                        encoding="utf-8")
    calls = [("build", {"program": "programs/open.gw.py"}), ("build", {"program": "programs/none.gw.py"}),
             ("source", {"program": "programs/box.gw.py", "match": "zzz"}), ("discover", {"limit": "three"}),
             ("build", {}), ("discover", {"ids": "kind:box"})]

    async def ask():
        transport = StdioTransport(command=sys.executable, args=["-m", "greenware", "mcp", "--workspace", str(workspace)],
                                   env=dict(os.environ))
        async with Client(transport) as client:
            return [await client.call_tool(op, kw, raise_on_error=False) for op, kw in calls]

    for (op, kw), answer in zip(calls, asyncio.run(ask())):
        (text,) = [c.text for c in answer.content if c.type == "text"]
        expected = sdk(op, **kw)
        assert "error" in expected and expected["error"]["next"].strip(), (op, kw, expected)
        assert answer.is_error and answer.structured_content is None, (op, kw)
        assert json.loads(text) == expected, (op, kw, text)


def test_the_author_skill_says_to_read_the_message_with_the_next_line():
    from greenware.guide import read_skill

    skill = read_skill("greenware-author-asset")
    assert "Read the message and the `next:` line together" in skill
    assert "a refusal raised inside your own program names it there" in skill


# What follows answers the second M1-23 review.

# Finding A: NumPy's True and False, whole numbers and numbers pass wherever Python's do.

NUMPY = {"np.bool_": np.bool_(True), "np.False_": np.bool_(False), "np.int64": np.int64(2),
         "np.float32": np.float32(2.5), "np.float64": np.float64(2.5)}


def scalar_arguments() -> list[tuple[str, str, type]]:
    """Every argument the table checks as one True-or-False, whole number or number, read from the table."""
    import types
    import typing

    from greenware.ops.table import _hints, load_all

    found = []
    for op_name, op in sorted(load_all().items()):
        for name, annotation in _hints(op.fn).items():
            kinds = set(typing.get_args(annotation)) - {type(None)} if typing.get_origin(annotation) in (
                typing.Union, types.UnionType) else {annotation}
            for kind in kinds & {bool, int, float}:
                found.append((op_name, name, kind))
    return found


@pytest.mark.parametrize("op_name, name, kind", scalar_arguments())
def test_numpy_scalars_pass_where_python_ones_do(op_name, name, kind):
    from greenware.ops.table import load_all, refusal

    fn = load_all()[op_name].fn
    plain_args = {p.name: "x" for p in inspect.signature(fn).parameters.values()
                  if p.default is inspect.Parameter.empty and p.name != name}
    if op_name == "edit":
        plain_args["replacements"] = [{"old": "a", "new": "b"}]

    def passes(value) -> bool:
        return refusal(op_name, fn, (), {**plain_args, name: value}) is None

    python = {bool: [True, False, 1], int: [2, 0], float: [2, 2.5]}[kind]
    assert all(passes(v) for v in python), (op_name, name)
    takes = {bool: ["np.bool_", "np.False_", "np.int64"], int: ["np.int64"],
             float: ["np.int64", "np.float32", "np.float64"]}[kind]
    for label in takes:
        assert passes(NUMPY[label]), (op_name, name, label)
    # The one rule about True and False holds for NumPy's too: neither is a whole number.
    if kind is int:
        assert not passes(NUMPY["np.bool_"]) and not passes(True) and not passes(NUMPY["np.float64"])


def test_numpy_numbers_pass_in_a_list_of_numbers_and_numpy_arrays_pass_for_lists():
    from greenware.ops.table import load_all, refusal

    fn = load_all()["sheet"].fn
    numbers = [NUMPY["np.int64"], NUMPY["np.float32"], NUMPY["np.float64"], 2, 2.5]
    assert refusal("sheet", fn, (), {"bundle": "b", "distances": numbers}) is None
    assert refusal("sheet", fn, (), {"bundle": "b", "distances": np.array([2.0, 5.0])}) is None
    assert refusal("sheet", fn, (), {"bundle": "b", "distances": (2.0, 5.0)}) is None
    assert refusal("discover", load_all()["discover"].fn, (), {"ids": np.array(["kind:box"])}) is None
    assert refusal("sheet", fn, (), {"bundle": "b", "distances": [NUMPY["np.bool_"]]}) is not None


def test_the_reviews_numpy_calls_run(workspace):
    import greenware

    built = greenware.build("programs/box.gw.py")
    assert greenware.sheet(built.bundle, sides=["front"], wind=np.bool_(False)).pictures
    assert greenware.discover(capabilities=(np.array([1, 2]) > 0).any()).mode == "capabilities"


# Finding B: one wrong call gets one refusal on every route, generated from the table.

def list_arguments() -> list[tuple[str, str, object]]:
    """(operation, argument, item type) for every list argument of every operation."""
    import typing

    from greenware.ops.cli import _json_typed
    from greenware.ops.table import _hints, load_all

    found = []
    for op_name, op in sorted(load_all().items()):
        for name, annotation in _hints(op.fn).items():
            for a in (annotation, *typing.get_args(annotation)):
                if typing.get_origin(a) is list:
                    found.append((op_name, name, typing.get_args(a)[0], _json_typed(annotation)))
    return found


def wrong_items(item) -> list:
    """A list item of plainly the wrong type, by the item type."""
    import types
    import typing

    kinds = set(typing.get_args(item)) if typing.get_origin(item) in (typing.Union, types.UnionType) else {item}
    if kinds == {str}:
        return [3]
    if kinds <= {int, float}:
        return ["a"]
    if dict in kinds:
        return [None]
    return [1.5]  # names or numbers: a number that is no whole number


def given_for(workspace, op_name: str) -> dict:
    """Plain, real values for the operation's required arguments: a built bundle, the test program, its revision."""
    from greenware.ops.table import load_all

    built = given_for.built = getattr(given_for, "built", None) if getattr(given_for, "at", None) == workspace else None
    if built is None:
        from helpers.three_ways import sdk

        # A workspace as init makes one, so the build keeps a revision for edit to start from.
        (workspace / ".greenware").mkdir(exist_ok=True)
        (workspace / ".greenware" / "workspace.json").write_text('{"greenware": "workspace-1", "name": "t"}\n',
                                                                  encoding="utf-8")
        built = given_for.built = sdk("build", program="programs/box.gw.py")
        given_for.at = workspace
    real = {"bundle": built["bundle"], "program": "programs/box.gw.py", "base": built["source"],
            "replacements": [{"old": "0.4", "new": "0.5"}]}
    return {p.name: real[p.name] for p in inspect.signature(load_all()[op_name].fn).parameters.values()
            if p.default is inspect.Parameter.empty}


def wrong_calls(workspace) -> list[tuple[str, dict, bool]]:
    """(operation, arguments, whether the command line can say it). Every list argument gets a value that is no list
    and a list of a wrong item."""
    import types
    import typing

    calls = []
    for op_name, name, item, as_json in list_arguments():
        given = given_for(workspace, op_name)
        kinds = set(typing.get_args(item)) if typing.get_origin(item) in (typing.Union, types.UnionType) else {item}
        # The command line reads every list item as text: it can say a wrong item only where text is wrong, or as JSON.
        calls.append((op_name, {**given, name: 3}, False))
        calls.append((op_name, {**given, name: wrong_items(item)}, as_json or str not in kinds))
    calls.append(("edit", {**given_for(workspace, "edit"), "replacements": {"old": "0.4", "new": "0.5"}}, False))
    calls.append(("sheet", {**given_for(workspace, "sheet"), "distances": 2.5}, False))
    return calls


def test_every_list_argument_is_covered():
    found = {(op, name) for op, name, _, _ in list_arguments()}
    assert {("sheet", "parts"), ("sheet", "distances"), ("edit", "replacements"), ("discover", "ids"),
            ("matrix", "engines"), ("measure", "gap")} <= found, found


def test_a_wrong_list_gets_one_refusal_on_every_route(workspace, monkeypatch):
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    from helpers.three_ways import cli, mcp, sdk

    for variable in ("GREENWARE_UNREAL", "GREENWARE_UNITY", "GREENWARE_GODOT", "GREENWARE_BLENDER", "GREENWARE_CHROME"):
        monkeypatch.setenv(variable, str(workspace / "no-engine"))  # nothing may start an engine here
    calls = wrong_calls(workspace)

    async def over_stdio():
        transport = StdioTransport(command=sys.executable, args=["-m", "greenware", "mcp", "--workspace", str(workspace)],
                                   env=dict(os.environ))
        async with Client(transport) as client:
            return [await client.call_tool(op, kw, raise_on_error=False) for op, kw, _ in calls]

    stdio = asyncio.run(over_stdio())
    for (op_name, kw, said_on_cli), real in zip(calls, stdio):
        expected = sdk(op_name, **kw)
        assert "error" in expected and expected["error"]["next"].strip(), (op_name, kw, expected)
        assert mcp(op_name, **kw) == expected, (op_name, kw)
        (text,) = [c.text for c in real.content if c.type == "text"]
        assert real.is_error and json.loads(text) == expected, (op_name, kw, text)
        if said_on_cli:
            assert cli(op_name, **kw) == expected, (op_name, kw)


def test_the_reviews_wrong_calls_get_greenwares_words(workspace):
    from helpers.three_ways import sdk

    bundle = given_for(workspace, "sheet")["bundle"]
    assert sdk("sheet", bundle=bundle, parts=3)["error"]["message"] == "parts takes a list of text or whole numbers, and got 3"
    distances = sdk("sheet", bundle=bundle, distances=["a"])["error"]
    assert distances["message"].startswith("distances takes a list of numbers, and got ['a']"), distances
    assert "distances=[1.5, 3]" in distances["next"] and "--distances 1.5 3" in distances["next"]
    edit = sdk("edit", **{**given_for(workspace, "edit"), "replacements": {"old": "0.4", "new": "0.5"}})["error"]
    assert edit["message"].startswith("replacements takes a list of dicts, and got {"), edit
    assert "empty" not in edit["message"]
    # A replacement of the wrong kind keeps edit's own, more exact words, on every route (the test above).
    assert "replacement 1" in sdk("edit", **{**given_for(workspace, "edit"), "replacements": [None]})["error"]["message"]


# Finding C: values a route converts. Every route refuses what the SDK refuses.

@pytest.mark.parametrize("op_name, given, argv", [
    ("discover", {"limit": True}, None),
    ("discover", {"limit": 2.0}, ["discover", "--limit", "2.0"]),
    ("discover", {"limit": 2.5}, ["discover", "--limit", "2.5"]),
    ("discover", {"capabilities": "yes"}, None),
    ("source", {"program": "programs/box.gw.py", "line": 2.5}, ["source", "--program", "programs/box.gw.py", "--line", "2.5"]),
    ("roblox", {"bundle": "out/none", "level": 1.0}, ["roblox", "--bundle", "out/none", "--level", "1.0"]),
])
def test_a_value_a_route_would_convert_is_refused_as_the_sdk_refuses_it(workspace, capsys, op_name, given, argv):
    from helpers.three_ways import mcp, sdk
    from greenware.ops import cli

    expected = sdk(op_name, **given)
    assert expected["error"]["code"] == "BAD_ARGUMENT" and "takes" in expected["error"]["message"], expected
    assert mcp(op_name, **given) == expected
    if argv:
        assert cli.main([*argv, "--json"]) == cli.EXIT_FAILURE
        assert json.loads(capsys.readouterr().out) == expected


def test_a_whole_number_on_the_command_line_still_reads_as_one(workspace):
    from helpers.three_ways import cli, sdk

    assert cli("source", program="programs/box.gw.py", line=3, around=1) == sdk("source", program="programs/box.gw.py",
                                                                              line=3, around=1)
    assert len(cli("discover", query="hinge", limit=1)["matches"]) == 1


# Finding D: an engines.local.json that is not JSON.

FIVE = ("GREENWARE_UNREAL", "GREENWARE_UNITY", "GREENWARE_GODOT", "GREENWARE_BLENDER", "GREENWARE_CHROME")


@pytest.mark.parametrize("text, said", [
    ('{"godot": "C:\\Tools\\Godot\\godot.exe"}', "line 1, column"),  # a Windows path pasted as it is shown
    ('{\n  "blender": "C:/b.exe",\n  "godot": "C:\\Tools"\n}', "line 3"),
    ("", "line 1"),
    ("3", "one JSON object"),
    ('["C:/godot.exe"]', "one JSON object"),
    ('{"godot": 3}', 'gives "godot" as 3'),
])
def test_an_engine_file_that_cannot_be_read_names_the_file_and_the_line(workspace, monkeypatch, text, said):
    from greenware.errors import GreenwareError
    from greenware.matrix.engines import engine_path

    for name in FIVE:
        monkeypatch.delenv(name, raising=False)
    (workspace / "engines.local.json").write_text(text, encoding="utf-8")
    with pytest.raises(GreenwareError) as refused:
        engine_path("godot")
    error = refused.value
    assert error.code == "BAD_ENGINE_FILE" and "engines.local.json" in error.message and said in error.message, error
    assert "forward slashes" in error.next and "doubled" in error.next, error.next
    # discover --capabilities still answers: the engine is not set up.
    caps = three_ways("discover", capabilities=True)["capabilities"]
    assert caps["engines"]["godot"] is False


def test_the_engine_file_step_works_when_followed(workspace, monkeypatch):
    from greenware.matrix.engines import engine_path

    for name in FIVE:
        monkeypatch.delenv(name, raising=False)
    config = workspace / "engines.local.json"
    pasted = str(Path(sys.executable))  # a real program, as Windows shows its path
    config.write_text('{"godot": "' + pasted + '"}', encoding="utf-8")
    if "\\" in pasted:
        with pytest.raises(Exception):
            engine_path("godot")
    # Followed: forward slashes, then each backslash doubled.
    config.write_text('{"godot": "' + pasted.replace("\\", "/") + '"}', encoding="utf-8")
    assert engine_path("godot") == Path(sys.executable)
    config.write_text('{"godot": "' + pasted.replace("\\", "\\\\") + '"}', encoding="utf-8")
    assert engine_path("godot") == Path(sys.executable)
    assert three_ways("discover", capabilities=True)["capabilities"]["engines"]["godot"] is True


def test_an_engine_path_that_is_a_folder_is_called_a_folder(workspace, monkeypatch):
    from greenware.errors import GreenwareError
    from greenware.matrix.engines import engine_path

    monkeypatch.setenv("GREENWARE_GODOT", str(workspace / "programs"))
    with pytest.raises(GreenwareError) as refused:
        engine_path("godot")
    assert refused.value.message.endswith("is set to programs, and that is a folder, not a program"), refused.value
    # A path outside the folder run from shows the home folder as ~, not the user's name.
    elsewhere = Path.home() / "gw-no-such-folder" / "godot.exe"
    monkeypatch.setenv("GREENWARE_GODOT", str(elsewhere))
    with pytest.raises(GreenwareError) as refused:
        engine_path("godot")
    assert "~/gw-no-such-folder/godot.exe" in refused.value.message and str(Path.home()) not in refused.value.message


# Finding E: the mesh faults next door to facing say what to do, and the step works when followed.

MESH = ("import numpy as np\nfrom greenware import Asset, mesh\n\n\ndef build(p):\n    a = Asset('sheet')\n"
        "    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0]], float)\n"
        "    a.part(mesh(pos, np.array(ROWS)TWO), group='g', material='wood')\n    return a\n")


def mesh_build(workspace, rows: list, two_sided: bool = False) -> dict:
    text = MESH.replace("ROWS", repr(rows)).replace("TWO", ", two_sided=True" if two_sided else "")
    (workspace / "programs" / "sheet.gw.py").write_text(text, encoding="utf-8")
    return three_ways("build", program="programs/sheet.gw.py")


def test_a_repeated_triangle_says_which_row_to_delete_and_that_works(workspace):
    error = mesh_build(workspace, [[0, 1, 2], [1, 2, 0]])["error"]
    assert error["code"] == "BAD_GEOMETRY" and "0 and 1 (rows of indices, from 0) use the same three vertices" in error["message"]
    assert "shapes or sizes" not in error["next"] and "delete row 1" in error["next"], error
    assert "error" not in mesh_build(workspace, [[0, 1, 2]])  # row 1 deleted
    # The two sides of a sheet: the step says to keep one and pass two_sided=True, and that builds.
    error = mesh_build(workspace, [[0, 1, 2], [0, 2, 1]])["error"]
    assert "delete row 1" in error["next"] and "two_sided=True" in error["next"], error
    assert "error" not in mesh_build(workspace, [[0, 1, 2]], two_sided=True)


def test_a_triangle_of_no_area_is_named_and_the_step_works(workspace):
    error = mesh_build(workspace, [[0, 1, 2], [0, 1, 3]])["error"]
    assert error["code"] == "BAD_GEOMETRY" and "mesh triangle 1 (rows of indices, from 0; 1 of 2)" in error["message"], error
    assert "is a zero-area triangle: its three corners lie on one line or at one point" in error["message"], error
    assert "shapes or sizes" not in error["next"] and "delete that row" in error["next"], error
    assert "error" not in mesh_build(workspace, [[0, 1, 2]])


# Finding F: the three faults the tests did not notice.

@pytest.mark.parametrize("name, body", [
    ("nothing", "    a.part(cut(box(1, 1, 1), box(2, 2, 2)), group='g', material='wood')\n"),
    ("flat", "    a.part(mesh(np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], float), np.array([[0, 1, 2]])), group='g',"
             " material='wood')\n"),
])
def test_a_drawing_fault_with_no_step_of_its_own_still_has_one(workspace, name, body):
    """A fault raised at run time: the reading of the source cannot see an empty step made there."""
    text = ("import numpy as np\nfrom greenware import Asset, box, cut, mesh\n\n\ndef build(p):\n"
            f"    a = Asset({name!r})\n{body}    return a\n")
    error = program_refusal(workspace, name, text)
    assert error["code"] == "BAD_GEOMETRY" and error["next"].strip(), error
    done = subprocess.run([sys.executable, "-m", "greenware", "build", "--program", f"programs/{name}.gw.py"],
                          capture_output=True, text=True, encoding="utf-8")
    assert done.stderr.splitlines()[1:] == [f"next: {error['next']}"], done.stderr


def test_no_docstring_an_author_is_shown_names_a_milestone_or_a_feature_number():
    """`--help`, the MCP tool list, `discover` and help() show these: each operation's, and what greenware exports."""
    import greenware
    import greenware.geom
    from greenware.ops.table import load_all

    names = re.compile(r"milestone|\bM\d+-\d+\b", re.IGNORECASE)
    shown = {f"op {n}": op.fn.__doc__ for n, op in load_all().items()}
    for module in (greenware, greenware.geom):
        for n in module.__all__:
            found = getattr(module, n)
            shown[f"{module.__name__}.{n}"] = getattr(found, "__doc__", None) if callable(found) else None
            if inspect.isclass(found) and found.__module__.startswith("greenware"):
                for m, member in vars(found).items():
                    if not m.startswith("_") and callable(member):
                        shown[f"{module.__name__}.{n}.{m}"] = member.__doc__
    assert len([d for d in shown.values() if d]) > 40, "the docstrings were not read"
    found = [f"{where}: {names.findall(doc)}" for where, doc in shown.items() if doc and names.search(doc)]
    assert not found, "\n".join(found)


def test_the_hull_refusal_names_what_works_now(workspace):
    """The step names boxes, capsules and smaller groups, the same
    on every route. The named collider alternative is available and each suggested call exists."""
    import greenware
    from greenware import Asset
    from greenware.ops.table import load_all

    body = ("    from greenware import sphere\n"
            "    a = Asset('ball')\n    a.part(sphere(0.5, segments=48), group='ball', material='steel')\n"
            "    a.collision(groups=['ball'], shape='hull')\n    return a\n")
    (workspace / "programs" / "ball.gw.py").write_text(HEAD + body, encoding="utf-8")
    error = three_ways("build", program="programs/ball.gw.py")["error"]
    assert error["code"] == "BAD_GEOMETRY" and "more than 129" in error["message"], error
    words = error["message"] + " " + error["next"]
    assert "shape='box'" in error["next"] and "shape='capsule'" in error["next"] and "smaller groups" in error["next"]
    assert "collider()" in error["next"], error
    named = set(re.findall(r"\b([a-z_]\w*)\(", words))
    unbuilt = {n for n in named if not (hasattr(greenware, n) or hasattr(Asset, n) or n in load_all())}
    assert not unbuilt, (unbuilt, error)


# Finding G: command lines that say what they know.

@pytest.mark.parametrize("argv, said, step", [
    (["build", "programs/box.gw.py"], "build was given 'programs/box.gw.py' with no option before it",
     "greenware build --program programs/box.gw.py"),
    (["build", "--programme", "programs/box.gw.py"], "build has no argument 'programme'", "build takes program"),
    (["mcp", "stray"], "greenware mcp takes only --workspace, and got 'stray'", "greenware mcp --workspace <folder>"),
    (["mcp", "--bogus"], "greenware mcp has no option '--bogus'", "greenware mcp --workspace <folder>"),
    (["mcp", "--workspace"], "--workspace was given no value", "greenware mcp --workspace <folder>"),
    (["discover", "--json=maybe"], "--json takes no value", "write --json alone"),
    (["--json", "carve"], "greenware has no operation 'carve'", "greenware --help"),
    (["build", "--json", "--json", "--program", "programs/box.gw.py"], "--json was given twice", "give --json once"),
    (["build", "--program="], "build was given an empty program", "give program."),
    (["source", "--program", "programs/box.gw.py", "--regex", "False"], "--regex takes no value after a space",
     "--no-regex for False"),
])
def test_a_command_line_slip_is_named_for_what_it_is(workspace, capsys, argv, said, step):
    from greenware.ops import cli

    assert cli.main(argv) == cli.EXIT_FAILURE
    shown = capsys.readouterr()
    if "--json" in argv:  # asked for JSON: the refusal is on standard output, as JSON
        error = json.loads(shown.out)["error"]
        assert shown.err == "" and said in error["message"] and step in error["next"], error
        return
    assert shown.out == "", shown.out
    message, next_step = shown.err.splitlines()
    assert message.startswith("BAD_ARGUMENT: ") and said in message, shown.err
    assert next_step.startswith("next: ") and step in next_step, shown.err
    assert "Unused Tokens" not in shown.err and "Unknown option" not in shown.err and "convert" not in shown.err
    if argv[0] == "build" and "--json" not in argv:
        assert "json" not in next_step  # the operation's own arguments only


# Finding H, I and J.

def test_missing_importers_name_no_pip(workspace, monkeypatch):
    from greenware.errors import GreenwareError
    from greenware.matrix.engines import importers_root

    monkeypatch.setenv("GREENWARE_IMPORTERS", str(workspace / "no-importers"))
    with pytest.raises(GreenwareError) as refused:
        importers_root()
    step = refused.value.next
    assert "pip" not in step and step.startswith("set the environment variable GREENWARE_IMPORTERS"), step
    assert "unset" in step and "importers bundled in the wheel" in step
    monkeypatch.delenv("GREENWARE_IMPORTERS")
    assert (importers_root() / "greenware-blender/receipt.py").is_file()


def test_the_words_of_a_wrong_type_read_plainly():
    import greenware
    from greenware.errors import GreenwareError

    with pytest.raises(GreenwareError) as refused:
        greenware.build("programs/box.gw.py", text=3)
    assert refused.value.next.startswith("give text as text. build takes "), refused.value.next
    assert "greenware build --help says what each is for" in refused.value.next
    with pytest.raises(GreenwareError) as refused:
        greenware.build("programs/box.gw.py", params=["seed", 2])
    assert "a JSON object" in refused.value.next


def test_a_pasted_list_for_a_list_is_shown_as_that_list():
    import greenware
    from greenware.errors import GreenwareError

    with pytest.raises(GreenwareError) as refused:
        greenware.discover(ids='["kind:box"]')
    assert refused.value.next == "pass a list: ids=['kind:box']", refused.value.next
    assert greenware.discover(ids=["kind:box"]).unknown == []


def test_mcp_names_a_tool_that_does_not_exist_in_greenwares_words():
    from helpers.three_ways import mcp

    error = mcp("carve")["error"]
    assert error["code"] == "BAD_ARGUMENT" and error["message"] == "greenware has no operation 'carve'", error
    assert "build" in error["next"] and "List the tools" in error["next"]


# What follows answers the third M1-23 review.

# Finding 1: Roblox Studio's ENGINE_NOT_FOUND names its variable and its file, and both work when followed.

def test_roblox_studios_step_works_when_followed(workspace, monkeypatch):
    from greenware.errors import GreenwareError
    from greenware.ops import roblox_studio_path
    from greenware.ops.roblox_studio_path import studio_path

    program = Path(sys.executable)  # any program that exists stands in for Studio: nothing here starts it
    monkeypatch.setenv("GREENWARE_ROBLOX", str(workspace / "gone" / "studio.exe"))
    with pytest.raises(GreenwareError) as refused:
        studio_path()
    assert refused.value.code == "ENGINE_NOT_FOUND" and "GREENWARE_ROBLOX" in refused.value.next
    assert '{"roblox": "<that path>"} in engines.local.json' in refused.value.next, refused.value.next
    # Followed: the variable set to the program, then the file's entry with the variable unset.
    monkeypatch.setenv("GREENWARE_ROBLOX", str(program))
    assert studio_path() == program.resolve()
    monkeypatch.delenv("GREENWARE_ROBLOX")
    (workspace / "engines.local.json").write_text(json.dumps({"roblox": program.as_posix()}), encoding="utf-8")
    assert studio_path() == program.resolve()
    # With neither, and no Studio found where it installs: the same two ways, and installing it.
    (workspace / "engines.local.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(roblox_studio_path, "_windows_studio", lambda: None)
    monkeypatch.setattr(roblox_studio_path.sys, "platform", "win32")
    with pytest.raises(GreenwareError) as refused:
        studio_path()
    step = refused.value.next
    assert step.startswith("install Roblox Studio, or set the environment variable GREENWARE_ROBLOX"), step
    assert '{"roblox": "<that path>"} in engines.local.json' in step and "is not read" not in step, step


# Finding 2: text given where a list is wanted gets a next step that works when followed word for word.

def list_parameters() -> list[tuple[str, str]]:
    """Every list argument of every operation, read from the operations table."""
    from greenware.ops.table import _hints, _item_kinds, load_all

    return [(op_name, name) for op_name, op in sorted(load_all().items()) for name, hint in _hints(op.fn).items()
            if _item_kinds(hint)]


def followed(step: str, name: str):
    """The value a next step shows for `name`, read from the step as printed: `name=[...]`, up to its closing bracket."""
    start = step.index(f"{name}=[") + len(name) + 1
    depth, quote = 0, None
    for i, c in enumerate(step[start:], start):
        if quote:
            quote = None if c == quote and step[i - 1] != "\\" else quote
        elif c in "'\"":
            quote = c
        elif c in "[{":
            depth += 1
        elif c in "]}":
            depth -= 1
            if depth == 0:
                return ast.literal_eval(step[start:i + 1])
    raise AssertionError(f"no list for {name} in {step!r}")


def text_shapes(op_name: str, name: str) -> list[tuple[str, str, list | None]]:
    """(shape, text, the list the text holds) for one list argument, from the table's own example of it. None: the
    text holds no list of the right kind, and the step shows the example."""
    from greenware.ops.table import LIST_EXAMPLES, _hints, _item_kinds, load_all

    assert name in LIST_EXAMPLES, f"{op_name}({name}=...) has no example for its next steps in ops/table.py"
    example = LIST_EXAMPLES[name]
    if dict in _item_kinds(_hints(load_all()[op_name].fn)[name]):
        return [("commas", ", ".join(json.dumps(v) for v in example * 2), example * 2),
                ("JSON object", json.dumps(example[0]), example[:1]),
                ("JSON list", json.dumps(example), example),
                ("unreadable", "eye=1", None)]
    return [("commas", ", ".join(str(v) for v in example), example),
            ("JSON object", json.dumps({"a": 1}), None),
            ("JSON list", json.dumps(example), example),
            ("unreadable", " , ", None),
            ("a word", "near" if name == "distances" else "  ", None)]


def text_cases():
    return [pytest.param(op_name, name, shape, text, holds, id=f"{op_name}-{name}-{shape}")
            for op_name, name in list_parameters() for shape, text, holds in text_shapes(op_name, name)]


@pytest.mark.parametrize("op_name, name, shape, text, holds", text_cases())
def test_text_for_a_list_gets_a_step_that_works_when_followed(op_name, name, shape, text, holds):
    from helpers.three_ways import mcp, sdk

    from greenware.ops.table import LIST_EXAMPLES, load_all, refusal

    fn = load_all()[op_name].fn
    given = {p.name: "x" for p in inspect.signature(fn).parameters.values()
             if p.default is inspect.Parameter.empty and p.name != name}
    expected = sdk(op_name, **given, **{name: text})
    assert expected["error"]["code"] == "BAD_ARGUMENT" and "and got the text" in expected["error"]["message"], expected
    assert mcp(op_name, **given, **{name: text}) == expected, (op_name, name, shape)
    step = expected["error"]["next"]
    if name == "replacements" and holds is None:
        assert step == ("Read the program with source(program='x') or "
                        "greenware source --program 'x' (bash and PowerShell 7). "
                        "Then give the exact old text and the new text you want.")
        return
    value = followed(step, name)
    # The list the text holds, item for item: 'kind:box, kind:sweep' is two ids, not one; else the table's example.
    assert value == (holds if holds is not None else LIST_EXAMPLES[name]), (shape, text, step)
    assert all(type(v) is type(w) or {type(v), type(w)} <= {int, float} for v, w in zip(value, holds or value))
    # Followed word for word, the call is not refused for its list. That the examples are real values the operations
    # take is held by test_the_lists_the_steps_show_run below.
    assert refusal(op_name, fn, (), {**given, name: value}) is None, (shape, step)


def test_the_reviews_three_texts_get_steps_that_work():
    import greenware
    from greenware.errors import GreenwareError

    def step(op, **kw) -> str:
        with pytest.raises(GreenwareError) as refused:
            getattr(greenware, op)(**kw)
        return refused.value.next

    assert step("discover", ids="kind:box, kind:sweep") == "pass a list: ids=['kind:box', 'kind:sweep']"
    assert greenware.discover(ids=followed(step("discover", ids="kind:box, kind:sweep"), "ids")).unknown == []
    assert step("picture", bundle="b", views='{"eye": [1, -2, 1], "target": [0, 0, 0]}') == \
        "pass a list: views=[{'eye': [1, -2, 1], 'target': [0, 0, 0]}]"
    assert step("edit", program="p", base="b", replacements='{"old": "0.4", "new": "0.5"}') == \
        "pass a list: replacements=[{'old': '0.4', 'new': '0.5'}]"
    # Text that holds no list of the kind wanted: the kind, and an example that works, never the text in a list.
    unreadable = step("picture", bundle="b", views="eye=1")
    assert unreadable.startswith("give views a list of dicts, for example views=[{") and "eye=1" not in unreadable


TRAY = ("from greenware import Asset, box\n\n\ndef build(p):\n    a = Asset('tray')\n"
        "    a.part(box(0.40, 0.30, 0.05), group='body', material='wood', at=(0, 0, 0.025))\n    return a\n")


def test_the_lists_the_steps_show_run(workspace, monkeypatch):
    """Each list a next step shows, run for real: the examples are values the operations take, on an asset they are
    true for (the crate has a lid, a body and a handle; the tray holds 0.30)."""
    from helpers.three_ways import sdk

    from greenware.matrix.engines import ENGINES
    from greenware.ops.table import LIST_EXAMPLES

    for variable in (*FIVE, "GREENWARE_ROBLOX"):
        monkeypatch.setenv(variable, str(workspace / "no-engine"))  # nothing may start an engine here
    (workspace / ".greenware").mkdir(exist_ok=True)
    (workspace / ".greenware" / "workspace.json").write_text('{"greenware": "workspace-1", "name": "t"}\n',
                                                              encoding="utf-8")
    crate = sdk("build", program="programs/crate.gw.py")
    assert "error" not in crate, crate
    (workspace / "programs" / "tray.gw.py").write_text(TRAY, encoding="utf-8")
    tray = sdk("build", program="programs/tray.gw.py")
    assert "error" not in tray, tray
    ran = set()
    for op_name, name in list_parameters():
        value = LIST_EXAMPLES[name]
        if name == "engines":
            assert set(value) <= set(ENGINES)
            answer = sdk("matrix", bundle=crate["bundle"], engines=value)
            assert [e["engine"] for e in answer["engines"]] == value, answer  # run, each engine not set up here
        elif name == "replacements":
            answer = sdk("edit", program="programs/tray.gw.py", base=tray["source"], replacements=value)
            assert "error" not in answer, answer
        elif name == "targets":
            answer = sdk("init", path="made", targets=value)
            assert "error" not in answer, answer
        elif name == "ids":
            answer = sdk("discover", ids=value)
            assert answer["unknown"] == [], answer
        elif name == "programs":
            answer = sdk("build_many", programs=value)
            assert "error" not in answer and answer["ok"], answer
        elif op_name == "picture" and name in ("grid", "overlays", "parts"):
            kind = "parts" if name == "parts" else "sides"
            answer = sdk("picture", bundle=crate["bundle"], kind=kind, **{name: value})
            assert "error" not in answer and answer["layout"][name] == value, (name, answer)
        else:
            answer = sdk(op_name, bundle=crate["bundle"], **{name: value})
            assert "error" not in answer, (op_name, name, answer)
        ran.add((op_name, name))
    assert ran == set(list_parameters())


# Item 3: no refusal goes out with an empty next step: not at run time on any route, not in the source.

def test_the_routes_refuse_an_answer_whose_refusal_has_no_next_step():
    """helpers/three_ways.py holds every answer it is given to this, on every route: an empty step fails the test
    that met it."""
    from helpers.three_ways import blank_steps

    assert blank_steps({"error": {"code": "X", "message": "m", "next": "do this"}}) == []
    assert blank_steps({"error": {"code": "X", "message": "m", "next": "  "}})
    assert blank_steps({"error": {"code": "X", "message": "m"}})
    assert blank_steps({"ok": False, "engines": [{"engine": "godot", "error": {"code": "X", "message": "m", "next": ""}}]})
    assert blank_steps({"ok": True, "error": 0.001}) == []  # a number called error is no refusal


def _scopes(tree: ast.Module):
    """(call, the functions it sits in, innermost last) for every call in a module."""
    found = []

    def visit(node, stack):
        for child in ast.iter_child_nodes(node):
            inner = [*stack, child] if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else stack
            if isinstance(child, ast.Call):
                found.append((child, stack))
            visit(child, inner)

    visit(tree, [])
    return found


def _bindings(name: str, scopes: list) -> list[ast.expr] | None:
    """What a name is bound to in the innermost scope that binds it (a function, else the module); None for a
    parameter, whose callers give the value."""
    for scope in reversed(scopes):
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if name in [a.arg for a in (*scope.args.args, *scope.args.kwonlyargs, *scope.args.posonlyargs)]:
                return None
        bound = []
        for node in ast.walk(scope):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                bound.append(node.value)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name \
                    and node.value is not None:
                bound.append(node.value)
        if bound:
            return bound
    return []


def may_be_empty(node, scopes: list, makers: set, depth: int = 0) -> bool:
    """True when a next step written this way can be empty or blank. Words written there, a name bound only to such
    words, `x or "words"`, and a function of the source that returns only such words cannot. A value read from
    elsewhere (`e.next`, `err.get("next", ...)`, a parameter's own value is held at its callers) can."""
    if node is None or depth > 8:
        return True
    if isinstance(node, ast.Constant):
        return not (isinstance(node.value, str) and node.value.strip())
    if isinstance(node, ast.JoinedStr):
        return not any(isinstance(v, ast.Constant) and str(v.value).strip() for v in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return may_be_empty(node.left, scopes, makers, depth + 1) and may_be_empty(node.right, scopes, makers, depth + 1)
    if isinstance(node, ast.IfExp):
        return may_be_empty(node.body, scopes, makers, depth + 1) or may_be_empty(node.orelse, scopes, makers, depth + 1)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        return may_be_empty(node.values[-1], scopes, makers, depth + 1)
    if isinstance(node, ast.Name):
        bound = _bindings(node.id, scopes)
        if bound is None:
            return False  # a parameter: the callers' steps are read where they call
        return not bound or any(may_be_empty(b, scopes, makers, depth + 1) for b in bound)
    if isinstance(node, ast.Call) and called(node) in makers:
        return False
    return True


def _makers(trees) -> set:
    """The source's functions that return only words: a step made by calling one cannot be empty."""
    functions = [(fn, [tree, fn]) for _, tree in trees for fn in ast.walk(tree)
                 if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))]
    makers: set = set()
    while True:
        more = set()
        for fn, scopes in functions:
            returns = [n.value for n in ast.walk(fn) if isinstance(n, ast.Return)]
            if returns and fn.name not in makers and all(
                    r is not None and not may_be_empty(r, scopes, makers) for r in returns):
                more.add(fn.name)
        if not more:
            return makers
        makers |= more


def empty_steps(trees) -> list[str]:
    """Every refusal in these modules whose next step can be empty, by file and line."""
    makers = _makers(trees)
    found = []
    for path, tree in trees:
        passes_on = dict({name: (index, "next") for (file, name), index in WRITTEN.items() if file == path})
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names = [a.arg for a in fn.args.args]
                for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call) and called(n) in RAISED):
                    step = step_of(call, RAISED[called(call)], "next")
                    if isinstance(step, ast.Name) and step.id in names:
                        passes_on[fn.name] = (names.index(step.id), step.id)
        for call, stack in _scopes(tree):
            name = called(call)
            if name in RAISED:
                step = step_of(call, RAISED[name], "next")
            elif name in passes_on:
                step = step_of(call, *passes_on[name])
            else:
                continue
            if may_be_empty(step, [tree, *stack], makers):
                found.append(f"{path}:{call.lineno} {name}(...) takes its next step from "
                             f"{ast.unparse(step) if step is not None else 'nothing'}")
    return found


def test_no_refusal_takes_its_next_step_from_a_value_that_can_be_empty():
    """A step held in a name
    is read back to what the name is bound to; a step read from elsewhere is guarded with `or "words"`."""
    trees = source_trees()
    found = empty_steps(trees)
    assert not found, "\n".join(found)
    # The words-making helpers the table's refusals use are seen as such.
    assert {"list_next_step", "_described"} <= _makers(trees)


@pytest.mark.parametrize("text, empty", [
    ("def source(program, find=None):\n    hint = ''\n    raise GreenwareError('BAD_ARGUMENT', 'find is empty', hint)\n", True),
    ("def f(e):\n    raise GreenwareError(e.code, e.message, e.next)\n", True),
    ("def f(err):\n    raise GreenwareError('X', 'm', err.get('next', 'retry'))\n", True),
    ("def f(x):\n    raise GreenwareError('X', 'm', f'{x}')\n", True),
    ("def f(x):\n    hint = 'do this' if x else ''\n    raise GreenwareError('X', 'm', hint)\n", True),
    ("def f(e):\n    raise GreenwareError('X', 'm', e.next or 'retry')\n", False),
    ("def f(x):\n    hint = 'do this'\n    if x:\n        hint = f'do {x}'\n    raise GreenwareError('X', 'm', hint)\n", False),
    ("def words(x):\n    return f'give {x}'\n\n\ndef f(x):\n    raise GreenwareError('X', 'm', words(x))\n", False),
    ("def _refuse(m, fix):\n    raise GreenwareError('X', m, fix)\n\n\ndef f():\n    _refuse('m', '')\n", True),
])
def test_a_step_that_can_be_empty_would_be_caught(text, empty):
    assert bool(empty_steps([("planted.py", ast.parse(text))])) is empty, text



def test_params_the_program_cannot_hold_are_refused_by_name(workspace):
    """B: a value with no JSON form once ended in Python's own TypeError. NumPy's values and a read-only mapping
    are sent as their plain kind; anything else is refused by its name, with a step that works."""
    from types import MappingProxyType

    from helpers.three_ways import sdk

    refused = sdk("build", program="programs/box.gw.py", params={"width": object()})["error"]
    assert refused["code"] == "BAD_ARGUMENT" and refused["message"].startswith("params gives 'width' as <object"), refused
    assert refused["next"].startswith("give each value in params as text, a number, True or False"), refused
    # Followed: a number, as PARAMS holds it.
    assert "error" not in sdk("build", program="programs/box.gw.py", params={"width": 0.5})
    assert "error" not in sdk("build", program="programs/box.gw.py", params={"width": np.float32(0.5), "depth": np.int64(1)})
    assert "error" not in sdk("build", program="programs/box.gw.py", params=MappingProxyType({"width": 0.5}))


FLAT = ("import numpy as np\nfrom greenware import Asset, geom, mesh\n\n\ndef build(p):\n    a = Asset('sheet')\n"
        "    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0]], float)\n"
        "    p, n, i = geom.compute_normals(pos, np.array(ROWS))\n"
        "    a.part(mesh(p, i, normals=n), group='g', material='wood')\n    return a\n")


def test_a_geom_helpers_zero_area_triangle_is_named_as_mesh_names_it(workspace):
    """E: geom.compute_normals runs in the program, so its refusal is the program's, with its line; its words and its
    step are mesh()'s own."""
    (workspace / "programs" / "sheet.gw.py").write_text(FLAT.replace("ROWS", "[[0, 1, 2], [0, 1, 3]]"), encoding="utf-8")
    error = three_ways("build", program="programs/sheet.gw.py")["error"]
    by_mesh = mesh_build(workspace, [[0, 1, 2], [0, 1, 3]])["error"]
    assert error["code"] == "PROGRAM_FAILED", error
    # mesh()'s refusal is drawn at build, and names the part ("part 0 (g) cannot be drawn: ..."); the helper's is the
    # program's, and names its line instead. The words between are the same.
    words = by_mesh["message"].split("cannot be drawn: ", 1)[1]
    assert error["message"] == f"{words} (sheet.gw.py line 8, in build)", (error, by_mesh)
    assert error["next"] == by_mesh["next"] and "delete that row" in error["next"], error
    # Followed: row 1 deleted.
    (workspace / "programs" / "sheet.gw.py").write_text(FLAT.replace("ROWS", "[[0, 1, 2]]"), encoding="utf-8")
    assert "error" not in three_ways("build", program="programs/sheet.gw.py")


@pytest.mark.parametrize("count", [0, 7])
def test_a_count_of_levels_out_of_range_says_to_leave_levels_out_and_that_works(workspace, count):
    body = "    a = Asset('far')\n    a.part(box(1, 1, 1), group='b', material='wood')\n"
    error = refusal(workspace, "far", body + f"    a.levels(count={count})\n    return a\n")
    assert error["code"] == "PROGRAM_FAILED" and "takes a whole number from 2 to 6" in error["message"], error
    assert "for full detail only, leave levels() out" in error["message"], error
    assert error["next"] == "change the program as the message says, then build again", error
    (workspace / "programs" / "far.gw.py").write_text(HEAD + body + "    return a\n", encoding="utf-8")
    assert "error" not in three_ways("build", program="programs/far.gw.py")


def test_the_alpha_mode_and_simplify_refusals_carry_their_next_step(workspace):
    """Check that all three routes provide a next step with the message."""
    glass = refusal(workspace, "glass", "    a = Asset('glass')\n    a.material('pane', alpha_mode='clear')\n    return a\n")
    later = refusal(workspace, "later", "    a = Asset('later')\n    a.part(box(1, 1, 1), group='b', material='wood')\n"
                                        "    a.levels(b='simplify')\n    return a\n")
    for error in (glass, later):
        assert error["next"] == "change the program as the message says, then build again", error


# Item 5: the feature's own worked example. The author skill shows a refusal, its two lines as printed, and the
# corrected command; scripts/check_skills.py runs both (the drawing part of that run is under the drawing lock).

def checker():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "check_skills.py"
    spec = importlib.util.spec_from_file_location("check_skills_for_refusals", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_author_skill_shows_a_worked_refusal_with_its_lines_as_printed():
    from greenware.guide import read_skill
    from greenware.ops.table import load_all, unknown_argument

    (body,) = checker().worked_refusals(read_skill("greenware-author-asset"))
    refused, printed, corrected = checker().refusal_shape(body)
    assert refused[:1] == corrected[:1] == ["sheet"] and "--side" in refused and "--sides" in corrected
    # The lines are the refusal the table makes, word for word (the checker runs the command line itself).
    error = unknown_argument("sheet", load_all()["sheet"].fn, "side")
    assert printed == [f"{error.code}: {error.message}", f"next: {error.next}"], printed


def test_the_skills_checker_holds_a_worked_refusal_to_what_is_printed(tmp_path):
    """Run in an empty folder, on discover, which draws nothing: a refusal as printed holds; a changed line, a
    command that is not refused and a corrected command that fails do not."""
    from greenware.ops.table import load_all, unknown_argument

    module = checker()
    error = unknown_argument("discover", load_all()["discover"].fn, "idz")
    good = (f"$ greenware discover --idz kind:box\n{error.code}: {error.message}\nnext: {error.next}\n"
            "$ greenware discover --ids kind:box\n")
    assert module.refusal_error(good, tmp_path) is None
    assert "not the lines shown" in module.refusal_error(good.replace("next: discover", "next: build"), tmp_path)
    assert "is not refused" in module.refusal_error(good.replace("--idz", "--ids", 1), tmp_path)
    assert "does not run" in module.refusal_error(good.replace("--ids kind:box\n", "--limit 0\n"), tmp_path)
    assert "four lines" in module.refusal_shape(good.split("$ greenware discover --ids")[0])


# What follows answers the fourth M1-23 review. Its
# must-fix, text given for a list, is held by tests/test_list_steps_followed.py.


@pytest.mark.parametrize("route", ["sdk", "cli", "mcp"])
def test_each_route_calls_the_blank_step_check(workspace, monkeypatch, route):
    """Removing `_held` from one route once passed every test: the check of blank_steps() alone held nothing."""
    from helpers import three_ways as routes

    seen = []
    monkeypatch.setattr(routes, "blank_steps", lambda body, at="": seen.append(body) or ["planted"])
    if route == "cli":
        # The command line runs in a child process; its answer is held here, in this one.
        with pytest.raises(AssertionError, match="planted"):
            routes.cli("discover", ids=["nope-id"])
    else:
        with pytest.raises(AssertionError, match="planted"):
            getattr(routes, route)("discover", ids=["nope-id"])
    assert seen and isinstance(seen[0], dict)



def test_check_against_another_program_says_to_use_the_one_that_built_it(workspace):
    from helpers.three_ways import mcp, sdk

    built = sdk("build", program="programs/crate.gw.py")
    (workspace / "programs" / "plain.gw.py").write_text(
        "from greenware import Asset, box\n\n\ndef build(p):\n    a = Asset('crate')\n"
        "    a.part(box(0.6, 0.4, 0.35), group='body', material='wood')\n    return a\n", encoding="utf-8")
    refused = sdk("check", bundle=built["bundle"], program="programs/plain.gw.py")
    error = refused["error"]
    assert error["code"] == "UNKNOWN_PARAM" and "mass_kg" in error["message"] and "the bundle recorded them" in \
        error["message"], error
    assert "PARAMS" not in error["next"] and "leave program out" in error["next"], error
    assert mcp("check", bundle=built["bundle"], program="programs/plain.gw.py") == refused
    # Followed: program left out.
    assert "error" not in sdk("check", bundle=built["bundle"])
    # The author's own unknown params keep the program's own step.
    own = sdk("check", bundle=built["bundle"], params={"colour": 1})["error"]
    assert own["code"] == "UNKNOWN_PARAM" and own["next"] == "use only names in the program's PARAMS", own



def test_roblox_studios_path_is_read_as_the_five_engines_paths_are(workspace, monkeypatch):
    from greenware.errors import GreenwareError
    from greenware.ops import roblox_studio_path
    from greenware.ops.roblox_studio_path import studio_path

    monkeypatch.setattr(roblox_studio_path, "_windows_studio", lambda: None)
    config = workspace / "engines.local.json"
    program = Path(sys.executable)

    def refused() -> GreenwareError:
        with pytest.raises(GreenwareError) as e:
            studio_path()
        return e.value

    monkeypatch.delenv("GREENWARE_ROBLOX", raising=False)
    config.write_text('{"roblox": 5}', encoding="utf-8")
    error = refused()
    assert error.code == "BAD_ENGINE_FILE" and 'gives "roblox" as 5, which is not a path' in error.message, error
    # One backslash: the example names roblox's own entry, not godot's.
    config.write_text('{"roblox": "C:\\Tools\\studio.exe"}', encoding="utf-8")
    error = refused()
    assert error.code == "BAD_ENGINE_FILE" and '{"roblox": "<path>"}' in error.next and "godot" not in error.next, error
    # A folder is called a folder.
    monkeypatch.setenv("GREENWARE_ROBLOX", str(workspace / "programs"))
    assert refused().message == "GREENWARE_ROBLOX is a folder, not a program"
    # An empty variable counts as unset: the file is read.
    monkeypatch.setenv("GREENWARE_ROBLOX", "")
    config.write_text(json.dumps({"roblox": program.as_posix()}), encoding="utf-8")
    assert studio_path() == program.resolve()


def test_a_missing_program_is_named_with_its_folders(workspace):
    error = three_ways("build", program="programs/nope.gw.py")["error"]
    assert error["code"] == "NO_PROGRAM" and error["message"] == "no program at programs/nope.gw.py", error


def test_two_discover_modes_get_a_step_that_works_on_the_command_line_too(workspace):
    error = three_ways("discover", query="hinge", capabilities=True)["error"]
    step = error["next"]
    assert "discover(query='hinge')" in step and "greenware discover --query hinge" in step, step
    from greenware.ops import cli

    for line in re.findall(r"greenware (discover --\w+(?: \w+)?)", step):
        assert cli.main(line.split()) == 0, line
