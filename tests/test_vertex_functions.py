"""M2-06: colours and named values that vary over any part, from a function of the program's.

A part takes a function f(positions, normals) for each named value and for its colours. Greenware calls it in the
program's own process with the vertices each level draws, in the part's frame, and the bundle stores what it gave:
read back here from the GLBs at every level and compared with the function itself."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from greenware.bundle.frame import from_gltf
from greenware.bundle.read import read_bundle
from greenware.draw.mesh import place
from helpers.three_ways import cli_args, every_route, sdk

HEIGHT = 0.64

SLEEVE = '''import numpy as np

from greenware import Asset, bevel, box, cylinder, drop, geom, sweep

HEIGHT = 0.64


def wet(positions, normals):
    """Wetness rising up the sleeve: 0 at the cuff, 1 at the shoulder's top."""
    return positions[:, 2] / HEIGHT


def stain(positions, normals):
    up = positions[:, 2] / HEIGHT
    return np.column_stack([0.25 + 0.5 * up, np.full(len(up), 0.3), 0.75 - 0.5 * up])


def build(p):
    a = Asset("sleeve")
    path = [(0, 0, 0), (0, 0, 0.2), (0, 0.02, 0.4), (0, 0, 0.6)]
    sleeve = a.part(sweep(geom.profile_circle(0.06), path, scale=[(1, 1), (0.95, 0.9), (0.9, 0.85), (1, 0.95)],
                          round_ends=(0, 0.04)),
                    group="sleeve", material="cloth", at=(0.2, 0, 0.1), turn=(0, 0, 30),
                    values={"wet": wet, "dry": 0.2}, colors=stain)
    a.part(bevel(cylinder(0.07, 0.03), 0.006, segments=2), group="cuff", material="cloth", on=sleeve,
           values={"wet": wet})
    for i in range(3):
        a.part(box(0.012, 0.012, 0.012, at=(0, -0.065, 0.1 + 0.1 * i)), group="buttons", material="metal",
               on=sleeve, values={"wet": wet})
    a.levels(count=3, buttons=drop(from_level=1))
    return a
'''


def wet(local: np.ndarray) -> np.ndarray:
    return local[:, 2] / HEIGHT


def stain(local: np.ndarray) -> np.ndarray:
    up = local[:, 2] / HEIGHT
    return np.column_stack([0.25 + 0.5 * up, np.full(len(up), 0.3), 0.75 - 0.5 * up, np.ones(len(up))])


def channel(bundle, level: int, name: str) -> np.ndarray:
    where = bundle.sidecar["values"][name]
    return np.concatenate([p.uv_sets[where["set"]][:, "xy".index(where["channel"])] for p in bundle.levels[level][1]])


def drawn(bundle, level: int):
    """Every vertex of a level, in the program's frame at rest: positions, normals, part ids, colours."""
    rows = bundle.at_rest(level)
    pos = from_gltf(np.concatenate([p for _, p, _ in rows]))
    nrm = from_gltf(np.concatenate([n for _, _, n in rows]))
    part = np.rint(channel(bundle, level, "part")).astype(int)
    colors = [p.colors if p.colors is not None else np.ones((len(p.positions), 4)) for p, _, _ in rows]
    cols = np.concatenate([c if c.shape[1] == 4 else np.column_stack([c, np.ones(len(c))]) for c in colors])
    return pos, nrm, part, cols


def local(points: np.ndarray, world: np.ndarray) -> np.ndarray:
    inverse = np.linalg.inv(world)
    return points @ inverse[:3, :3].T + inverse[:3, 3]


SLEEVE_WORLD = place((0.2, 0, 0.1), (0, 0, 30))


@pytest.fixture
def sleeve(workspace):
    Path("programs/sleeve.gw.py").write_text(SLEEVE, encoding="utf-8")
    return "programs/sleeve.gw.py"


def test_wetness_rises_up_the_sleeve_at_every_far_level_the_same_through_every_route(sleeve):
    built = every_route("build", program=sleeve)
    assert "error" not in built, built
    bundle = read_bundle(Path(built["bundle"]))
    assert len(bundle.levels) == 3
    counts = []
    for level in range(3):
        pos, _, part, cols = drawn(bundle, level)
        mine = part == 0
        counts.append(int(mine.sum()))
        here = local(pos[mine], SLEEVE_WORLD)
        np.testing.assert_allclose(channel(bundle, level, "wet")[mine], wet(here), atol=2e-6)
        np.testing.assert_allclose(cols[mine], stain(here), atol=2e-6)
        assert np.all(channel(bundle, level, "dry")[mine] == np.float32(0.2))  # a number still goes on every vertex
        # The cuff rides on the sleeve: its function is given its own vertices, in its own frame.
        cuff = part == 1
        np.testing.assert_allclose(channel(bundle, level, "wet")[cuff], wet(local(pos[cuff], SLEEVE_WORLD)), atol=2e-6)
        # Parts with no colours of their own stay white beside the coloured sleeve.
        assert np.all(cols[~mine] == 1.0)
    # A far level draws the rounded end with fewer rings, so its function was called with fewer vertices.
    assert counts[0] > counts[2], counts
    assert not np.any(np.isin(part, (2, 3, 4)))  # the buttons are dropped from level 1
    top = float(channel(bundle, 0, "wet").max())
    assert 0.95 < top < 1.01, top  # wet at the shoulder's top, where the rounded end reaches about 0.64 m
    side = bundle.sidecar["values"]["wet"]
    assert side["range"] == [pytest.approx(0.0, abs=1e-6), pytest.approx(top)], side


def test_the_record_says_which_function_gave_each_value_and_check_rebuilds_it(sleeve):
    built = sdk("build", program=sleeve)
    record = json.loads(Path(built["bundle"], "sleeve.parts.json").read_text(encoding="utf-8"))
    assert [f["name"] for f in record["functions"]] == ["wet", "stain"]
    assert record["functions"][0] == {"name": "wet", "file": "sleeve.gw.py", "line": 8}
    sleeve_part, cuff, button = record["parts"][0], record["parts"][1], record["parts"][2]
    assert sleeve_part["values"] == {"dry": 0.2}
    assert sleeve_part["per_vertex"]["values"] == {"wet": 0} and sleeve_part["per_vertex"]["colors"] == 1
    def levels(part):
        return [record["answers"][i]["level"] for i in part["per_vertex"]["levels"]]

    assert levels(sleeve_part) == [0, 1, 2] and levels(cuff) == [0, 1, 2]
    assert levels(button) == [0]  # dropped from level 1: not called there
    assert built["timing_s"]["functions"] > 0 and list(built["timing_s"])[:2] == ["program", "functions"]
    checked = sdk("check", bundle=built["bundle"])
    assert "error" not in checked and checked["ok"], checked
    assert checked["rebuilt"] == checked["recorded"] == built["fingerprint"] and not checked["moved"], checked


def test_two_fresh_processes_give_the_same_bytes(sleeve):
    def bytes_of(out: str, seed: str) -> dict[str, bytes]:
        proc = subprocess.run(cli_args("build", program=sleeve, out=out), capture_output=True, text=True,
                              env={**os.environ, "PYTHONHASHSEED": seed}, check=True)
        folder = Path(json.loads(proc.stdout.splitlines()[-1])["bundle"])
        return {p.name: p.read_bytes() for p in folder.iterdir() if p.suffix != ".png" and ".files." not in p.name}

    one, two = bytes_of("one", "1"), bytes_of("two", "2")
    assert set(one) == set(two) and [n for n in one if one[n] != two[n]] == []


# One part of every kind the catalogue lists, each given a value and colours by a function.
KINDS = {
    "box": "box(.2, .2, .2)",
    "cylinder": "cylinder(.1, .2)",
    "loft": "loft([(.1, .1), (.05, .05)], length=.2)",
    "sphere": "sphere(.1)",
    "capsule": "capsule(.05, .2)",
    "sweep": "sweep((.05, .03), [(0, 0, 0), (0, 0, .2), (.05, 0, .3)])",
    "revolve": "revolve([(0, 0), (.08, 0), (.05, .1), (0, .2)])",
    "cut": "cut(box(.2, .2, .2), cylinder(.05, .3, at=(0, 0, -.15)))",
    "join": "join(box(.2, .2, .2), sphere(.08, at=(.1, 0, 0)))",
    "intersect": "intersect(box(.2, .2, .2), sphere(.13))",
    "bevel": "bevel(cut(box(.2, .2, .2), cylinder(.05, .3, at=(0, 0, -.15))), .01)",
    "mesh": "mesh([(0, 0, 0), (.2, 0, 0), (0, .2, 0), (0, 0, .2)], [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)])",
    "stem": "stem(.3, .02)",
    "tube": "tube(.3, .03, bend=40)",
    "ribbon": "ribbon(.2, .05, bend=30)",
    "panel": "panel((.3, .2))",
}

KINDS_PROGRAM = '''import numpy as np

from greenware import (Asset, bevel, box, capsule, cut, cylinder, intersect, join, loft, mesh, panel, revolve, ribbon,
                       sphere, stem, sweep, tube)


def slope(positions, normals):
    return positions[:, 0] + 2 * positions[:, 1] + 3 * positions[:, 2]


def facing(positions, normals):
    return np.clip((normals + 1) / 2, 0, 1)


def build(p):
    a = Asset("kinds")
{parts}
    return a
'''


def test_every_kind_the_catalogue_lists_takes_a_function(workspace):
    from greenware.guide.catalog import _live_callables

    assert set(KINDS) == {eid.split(":", 1)[1] for eid in _live_callables() if eid.startswith("kind:")}
    parts = "\n".join(f"    a.part({shape}, group='{kind}', material='stone', at=({i}, 0, 0), "
                      f"values={{'slope': slope}}, colors=facing)" for i, (kind, shape) in enumerate(KINDS.items()))
    Path("programs/kinds.gw.py").write_text(KINDS_PROGRAM.replace("{parts}", parts), encoding="utf-8")
    built = sdk("build", program="programs/kinds.gw.py")
    assert "error" not in built, built
    bundle = read_bundle(Path(built["bundle"]))
    pos, nrm, part, cols = drawn(bundle, 0)
    slope = channel(bundle, 0, "slope")
    for i, kind in enumerate(KINDS):
        mine = part == i
        assert mine.any(), kind
        here = pos[mine] - (i, 0, 0)
        np.testing.assert_allclose(slope[mine], here[:, 0] + 2 * here[:, 1] + 3 * here[:, 2], atol=1e-5, err_msg=kind)
        np.testing.assert_allclose(cols[mine][:, :3], np.clip((nrm[mine] + 1) / 2, 0, 1), atol=1e-5, err_msg=kind)


FAR = '''import numpy as np

from greenware import Asset, block, box, cylinder, drop, ribbon, stem


def wet(positions, normals):
    return positions[:, 2] * 10


def build(p):
    a = Asset("far")
    a.part(cylinder(.1, .3), group="pot", material="stone", values={"wet": wet})
    stalk = a.part(stem(.5, .02), group="stalk", material="bark", at=(0, 0, .3))
    a.parts(ribbon(.12, .04), group="leaf", material="leaf", on=stalk, along=np.linspace(.2, 1, 8),
            turn=[(60, 0, 137.5 * i) for i in range(8)], values={"wet": wet, "dry": np.linspace(0, .2, 8)})
    for i in range(4):
        a.part(box(.05, .05, .05, at=(.3 + .05 * i, 0, .025)), group="bricks", material="stone", values={"wet": wet})
    a.levels(count=4, leaf="thin", bricks=block(2))
    return a
'''


def test_a_far_level_that_thins_or_blocks_a_group_calls_the_function_on_what_it_draws(workspace):
    from greenware.draw.merge import world_transforms
    from greenware.record.schema import PartsRecord

    Path("programs/far.gw.py").write_text(FAR, encoding="utf-8")
    built = sdk("build", program="programs/far.gw.py")
    assert "error" not in built, built
    bundle = read_bundle(Path(built["bundle"]))
    raw = json.loads(Path(built["bundle"], "far.parts.json").read_text(encoding="utf-8"))
    record = PartsRecord.model_validate(raw)
    leaves = [p.id for p in record.parts if p.group == "leaf"]
    assert len({p["per_vertex"]["values"]["wet"] for p in raw["parts"] if "per_vertex" in p}) == 1  # one function
    seen = []
    for level in range(len(bundle.levels)):
        worlds = world_transforms(record, level)
        pos, _, part, _ = drawn(bundle, level)
        values = channel(bundle, level, "wet")
        for pid in sorted(set(part.tolist())):
            if record.parts[pid].group == "stalk":
                assert np.all(values[part == pid] == 0)
                continue
            here = local(pos[part == pid], worlds[pid])  # a box at level 2 and on is in its lead's frame
            np.testing.assert_allclose(values[part == pid], here[:, 2] * 10, atol=2e-5, err_msg=f"{level} {pid}")
        seen.append(sum(pid in leaves for pid in set(part.tolist())))
        if level >= 2:
            assert (part == record.parts[[p.id for p in record.parts if p.group == "bricks"][0]].id).sum() == 24
    assert seen[0] == 8 and seen[1] < 8, seen  # thinned leaves: the survivors, widened, carry their own values
    dry, part = channel(bundle, 0, "dry"), drawn(bundle, 0)[2]
    assert sorted(float(dry[part == pid][0]) for pid in leaves) == pytest.approx(np.linspace(0, .2, 8), abs=1e-6)


def test_copies_of_one_shape_each_carry_the_answer(workspace):
    Path("programs/rivets.gw.py").write_text('''import numpy as np
from greenware import Asset, box, sphere

CALLS = []

def lit(positions, normals):
    CALLS.append(len(positions))
    if len(CALLS) > 1:
        raise RuntimeError("called again for the same vertices")
    return np.clip(normals[:, 2], 0, 1)

def build(p):
    a = Asset("rivets")
    plate = a.part(box(.4, .2, .01), group="plate", material="metal")
    a.parts(sphere(.01), group="rivet", material="metal", on=plate, at=[(x, 0, .005) for x in np.linspace(-.15, .15, 6)],
            values={"lit": lit})
    return a
''', encoding="utf-8")
    built = sdk("build", program="programs/rivets.gw.py")
    assert "error" not in built, built
    bundle = read_bundle(Path(built["bundle"]))
    _, nrm, part, _ = drawn(bundle, 0)
    lit = channel(bundle, 0, "lit")
    for pid in range(1, 7):
        np.testing.assert_allclose(lit[part == pid], np.clip(nrm[part == pid][:, 2], 0, 1), atol=1e-6)
    assert np.all(lit[part == 0] == 0)
    # The six copies' identical answer is listed once in the record, and each copy names it.
    record = json.loads(Path(built["bundle"], "rivets.parts.json").read_text(encoding="utf-8"))
    assert len(record["answers"]) == 1
    assert [p["per_vertex"]["levels"] for p in record["parts"][1:]] == [[0]] * 6


def test_a_function_and_a_number_that_agree_store_the_same_values(workspace):
    one = '''from greenware import Asset, box

def build(p):
    a = Asset("NAME")
    a.part(box(.2, .2, .2), group="crate", material="wood", values={"dry": DRY})
    return a
'''
    Path("programs/plain.gw.py").write_text(one.replace("NAME", "plain").replace("DRY", "0.2"), encoding="utf-8")
    Path("programs/fn.gw.py").write_text("import numpy as np\n" + one.replace("NAME", "fn").replace(
        "DRY", "lambda positions, normals: np.full(len(positions), 0.2)"), encoding="utf-8")
    a, b = (read_bundle(Path(sdk("build", program=f"programs/{n}.gw.py")["bundle"])) for n in ("plain", "fn"))
    assert np.array_equal(channel(a, 0, "dry"), channel(b, 0, "dry"))
    assert a.sidecar["values"] == b.sidecar["values"]
    assert [p.positions.tobytes() for p in a.levels[0][1]] == [p.positions.tobytes() for p in b.levels[0][1]]


REFUSED = {
    "the wrong shape": ("values={'wet': lambda positions, normals: positions[:, :2]}", "BAD_VALUES",
                        ["part 0 (crate)", "value wet", "shape (24, 2)", "must be (24,)"]),
    "one number for the part": ("values={'wet': lambda positions, normals: 0.5}", "BAD_VALUES",
                                ["part 0 (crate)", "value wet", "shape ()"]),
    "not finite": ("values={'wet': lambda positions, normals: positions[:, 0] / 0.0}", "BAD_VALUES",
                   ["part 0 (crate)", "value wet", "not finite"]),
    "beyond a 32-bit float": ("values={'wet': lambda positions, normals: positions[:, 0] * 0 + 1e39}", "BAD_VALUES",
                              ["part 0 (crate)", "value wet", "32-bit float"]),
    "text, not numbers": ("values={'wet': lambda positions, normals: ['wet'] * len(positions)}", "BAD_VALUES",
                          ["part 0 (crate)", "value wet", "not numbers"]),
    "a colour out of range": ("colors=lambda positions, normals: positions + 1", "BAD_VALUES",
                              ["part 0 (crate)", "its colours", "outside 0 to 1"]),
    "a colour just past 1": ("colors=lambda positions, normals: positions * 0 + 1.00001", "BAD_VALUES",
                             ["part 0 (crate)", "its colours", "1.00001"]),
    "colours of the wrong shape": ("colors=lambda positions, normals: positions[:, 0]", "BAD_VALUES",
                                   ["part 0 (crate)", "its colours", "(24, 3) or (24, 4)"]),
    "a function that raises": ("values={'wet': soak}", "PROGRAM_FAILED",
                               ["part 0 (crate)", "value wet", "soak (bad.gw.py line 4)", "ZeroDivisionError",
                                "(bad.gw.py line 5, in soak)"]),
    "a function of one argument": ("values={'wet': lambda positions: positions[:, 0]}", "PROGRAM_FAILED",
                                   ["part 0 (crate): value wet", "two arguments, positions and normals",
                                    "bad.gw.py line 9"]),
    "colours that are not a function": ("colors='red'", "PROGRAM_FAILED",
                                        ["part 0 (crate)", "colors= takes a function", "'red'", "bad.gw.py line 9"]),
    "a value that is not a number or a function": ("values={'wet': 'soaked'}", "PROGRAM_FAILED",
                                                   ["value wet", "or a function of positions and normals",
                                                    "'soaked'", "bad.gw.py line 9"]),
}

BAD = '''import numpy as np
from greenware import Asset, box, mesh

def soak(positions, normals):
    return len(positions) / 0

def build(p):
    a = Asset("bad")
    a.part(box(.2, .2, .2), group="crate", material="wood", ARGUMENT)
    return a
'''


@pytest.mark.parametrize("case", REFUSED)
def test_a_wrong_function_is_refused_with_the_part_and_the_value(workspace, case):
    argument, code, words = REFUSED[case]
    Path("programs/bad.gw.py").write_text(BAD.replace("ARGUMENT", argument), encoding="utf-8")
    error = sdk("build", program="programs/bad.gw.py")["error"]
    assert error["code"] == code, error
    assert all(w in error["message"] for w in words), (words, error["message"])
    assert error["next"].strip()
    assert not Path("out").exists()


def test_a_function_for_what_a_mesh_already_carries_is_refused(workspace):
    Path("programs/bad.gw.py").write_text(BAD.replace(
        "box(.2, .2, .2), group=\"crate\", material=\"wood\", ARGUMENT",
        "mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)], values={'wet': [0, 1, 2]}), group='crate', "
        "material='wood', values={'wet': soak}"), encoding="utf-8")
    error = sdk("build", program="programs/bad.gw.py")["error"]
    assert error["code"] == "PROGRAM_FAILED" and "part 0 (crate) gives wet from a function" in error["message"], error


def test_the_recipe_lists_the_same_inputs_for_a_function_as_for_a_number(workspace):
    """Drawing the parts for the functions loads Greenware's own modules; the recipe must not take them for the
    program's. A module the function itself loads, as it runs, is the program's."""
    Path("programs/shade.py").write_text("def dark(positions):\n    return positions[:, 2] * 0 + 0.5\n", encoding="utf-8")
    body = '''import numpy as np
from greenware import Asset, bevel, box

def late(positions, normals):
    import shade
    return shade.dark(positions)

def build(p):
    a = Asset("NAME")
    a.part(bevel(box(.2, .2, .2), .01), group="crate", material="wood", values={"dark": VALUE})
    return a
'''
    recipes = {}
    for name, value in (("number", "0.5"), ("function", "late")):
        Path(f"programs/{name}.gw.py").write_text(body.replace("NAME", name).replace("VALUE", value), encoding="utf-8")
        built = sdk("build", program=f"programs/{name}.gw.py")
        assert "error" not in built, built
        recipes[name] = json.loads(Path(built["bundle"], f"{name}.recipe.json").read_text(encoding="utf-8"))
    number, function = recipes["number"], recipes["function"]
    assert function["toolchain"]["packages"] == number["toolchain"]["packages"]  # no manifold3d from the drawing
    assert function["unresolved_modules"] == number["unresolved_modules"]
    assert sorted(function["files"]) == sorted([*number["files"], "shade.py"])


def test_a_group_with_different_functions_cannot_become_one_box_and_is_told_the_plain_fix(workspace):
    Path("programs/far.gw.py").write_text(FAR.replace(
        'group="bricks", material="stone", values={"wet": wet})',
        'group="bricks", material="stone", values={"wet": wet if i else (lambda positions, normals: positions[:, 0])})'),
        encoding="utf-8")
    error = sdk("build", program="programs/far.gw.py")["error"]
    assert error["code"] == "BAD_GEOMETRY" and "different functions on one box" in error["message"], error
    assert error["next"].startswith("give every part of bricks the same function"), error


def test_a_program_stopped_at_its_time_limit_while_its_functions_run_is_told_they_count(workspace, monkeypatch):
    from greenware.run import native

    monkeypatch.setattr(native, "TIMEOUT_S", 20)
    Path("programs/slow.gw.py").write_text(BAD.replace("bad", "slow").replace(
        "ARGUMENT", "values={'wet': lambda positions, normals: __import__('time').sleep(60)}"), encoding="utf-8")
    error = sdk("build", program="programs/slow.gw.py")["error"]
    assert error["code"] == "PROGRAM_TIMEOUT" and "from a function" in error["message"], error
    assert "fewer parts a function" in error["next"] and "cheaper" in error["next"], error
