"""Issues #63 to #67: a fault names where it is, and a listed name opens its entry."""
from importlib.util import find_spec

import numpy as np
import pytest

import greenware
from greenware import geom
from greenware.errors import GreenwareError
from greenware.guide.catalog import EXPORTED_NAMES, GEOM_HELPERS, resolve_ids
from greenware.levels.guided import guided_reduce
from helpers.three_ways import every_route, sdk

needs_igl = pytest.mark.skipif(find_spec("igl") is None, reason="fairing needs the optional extra 'skin'")


def hose():
    """A hose open at both ends on two bones: 48 rings of 24 points."""
    rings, sides = 48, 24
    z, a = np.meshgrid(np.linspace(0, 1, rings), np.arange(sides) * 2 * np.pi / sides, indexing="ij")
    nrm = np.stack([np.cos(a), np.sin(a), 0 * a], -1).reshape(-1, 3)
    pos = 0.05 * nrm + np.c_[0 * z.ravel(), 0 * z.ravel(), z.ravel()]
    i, j = np.meshgrid(np.arange(rings - 1), np.arange(sides), indexing="ij")

    def at(i, j):
        return (i * sides + j % sides).ravel()

    tri = np.concatenate([np.c_[at(i, j), at(i, j + 1), at(i + 1, j + 1)],
                          np.c_[at(i, j), at(i + 1, j + 1), at(i + 1, j)]])
    upper = np.clip((z.ravel() - 0.4) / 0.2, 0, 1)
    c, s = np.cos(np.radians(50)), np.sin(np.radians(50))
    bent = [np.eye(4), [[1, 0, 0, 0], [0, c, -s, 0.5 * s], [0, s, c, 0.5 - 0.5 * c], [0, 0, 0, 1]]]
    return pos, tri, dict(normals=nrm, joints=np.tile([0, 1], (len(pos), 1)), weights=np.c_[1 - upper, upper],
                          poses=[bent], fraction=0.5)


def test_guided_reduce_refuses_a_turned_source_triangle_in_the_words_of_mesh():
    pos, tri, rest = hose()
    assert len(guided_reduce(pos, tri, **rest).indices) < len(tri)
    tri[[700, 900]] = tri[[700, 900], ::-1]
    with pytest.raises(ValueError, match=r"mesh triangles 700, 900 .*2 of 2256.*near .*face against their normals") as e:
        guided_reduce(pos, tri, **rest)
    assert "swap two of the three corners" in e.value.next


def ring(fault=None):
    around, sides = 16, 8
    a, b = np.meshgrid(np.arange(around) * 2 * np.pi / around, np.arange(sides) * 2 * np.pi / sides, indexing="ij")
    r = 0.30 + 0.10 * np.cos(b)
    pos = np.stack([r * np.cos(a), r * np.sin(a), 0.10 * np.sin(b)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(around), np.arange(sides), indexing="ij")

    def at(i, j):
        return (i % around * sides + j % sides).ravel()

    tri = np.concatenate([np.c_[at(i, j), at(i + 1, j), at(i + 1, j + 1)],
                          np.c_[at(i, j), at(i + 1, j + 1), at(i, j + 1)]])
    if fault == "touch":  # two opposite points of the inner side share one vertex in the middle
        one, other = 4, 8 * sides + 4
        pos[one] = 0
        tri[tri == other] = one
        pos, tri = np.delete(pos, other, 0), tri - (tri > other)
    if fault == "hole":
        tri = tri[1:]
    if fault == "turned":
        tri[0] = tri[0, ::-1]
    if fault == "loose":
        pos = np.vstack([pos, (0, 0, 1)])
    if fault == "two":
        pos, tri = np.vstack([pos, pos + (0, 0, 1)]), np.vstack([tri, tri + len(pos)])
    if fault == "twice":
        tri = np.vstack([tri, tri[:1]])
    return pos, tri


@needs_igl
@pytest.mark.parametrize("fault, words, step", [
    ("touch", r"touches itself at 1 vertex: vertex 4, near \(0\.000, 0\.000, 0\.000\) m", "own vertex"),
    ("hole", r"open: 3 edges have only one triangle\. Triangle \d+ is alone at the edge between vertices \d+ and \d+", "Fill"),
    ("turned", r"3 edges lie between two triangles that face opposite ways: triangles 0 and \d+ meet", "Swap"),
    ("loose", r"1 vertex is in no triangle: vertex 128, near \(0\.000, 0\.000, 1\.000\) m", "Leave out"),
    ("two", r"2 separate pieces\. Triangle 256 is not joined to triangle 0, near \(", "each piece"),
    ("twice", r"3 edges have more than two triangles: triangles 0, \d+, 256 share", "Remove the repeated"),
])
def test_each_fault_of_a_shell_has_its_own_words_and_place(fault, words, step):
    pos, tri = ring()
    assert len(geom.remesh(pos, tri, edge=0.05)[1])
    pos, tri = ring(fault)
    for edit in (lambda: geom.remesh(pos, tri, edge=0.05), lambda: geom.smooth_mesh(pos, tri)):
        with pytest.raises(ValueError, match=words) as e:
            edit()
        assert step in e.value.next


def test_every_listed_name_opens_the_entry_that_describes_it():
    for card, names in GEOM_HELPERS.items():
        for name in names:
            for asked in (name, f"geom:{name}"):
                (entry,), unknown, _ = resolve_ids([asked])
                assert (entry["id"], entry["opened_for"], unknown) == (card, [asked], []), asked
    public = [n for n in greenware.__all__ if not n.startswith("_")]
    assert [n for n in public if resolve_ids([n])[1]] == []
    assert not set(EXPORTED_NAMES) - {*public, "chamfer", "fillet"}
    assert resolve_ids(["geom:remsh"])[1][0]["requested"] == "geom:remsh"  # a slip is still unknown


def test_two_names_of_one_entry_open_it_once_on_every_route():
    answer = every_route("discover", ids=["geom:remesh", "smooth_mesh", "declare", "kind:box"])
    assert [(e["id"], e.get("opened_for")) for e in answer["entries"]] == [
        ("geom:fairing", ["geom:remesh", "smooth_mesh"]), ("api:params", ["declare"]), ("kind:box", None)]
    assert "opened for: geom:remesh, smooth_mesh" in greenware.discover(ids=["geom:remesh", "smooth_mesh"]).text()


PANELS = """from greenware import Asset, mesh


def build(p):
    asset = Asset("panels")
    asset.material("blue", base_color=(0.1, 0.2, 0.9))
    unit = [(0, 0, 0), (2, 0, 0), (0, 2, 0), (.5, .25, -1), (.5, .25, 1), (.5, 1, .1)]
    points = [(x + 4 * k, y, z) for k in range(COUNT) for x, y, z in unit]
    faces = [[i, i + 1, i + 2] for i in range(0, 6 * COUNT, 3)]
    asset.part(mesh(points, faces), group="base", material="blue")
    return asset
"""


def panels(workspace, count):
    (workspace / "programs" / "panels.gw.py").write_text(PANELS.replace("COUNT", str(count)), encoding="utf-8")
    built = sdk("build", program="programs/panels.gw.py", pictures=False)
    row, = sdk("measure", bundle=built["bundle"], detail="full")["self_crossing"]
    return row, built


def test_each_separate_place_a_part_crosses_itself_is_located(workspace):
    one, _ = panels(workspace, 1)
    assert one["pairs"] == 1 and "places" not in one and "place_count" not in one
    row, built = panels(workspace, 2)
    assert (row["pairs"], row["place_count"]) == (2, 2) and "places_not_shown" not in row
    assert [(p["pairs"], p["triangles"], p["near_m"]) for p in row["places"]] == [
        (1, [0, 1], [0.5, 0.5909, 0.0]), (1, [2, 3], [4.5, 0.5909, 0.0])]
    assert {k: row[k] for k in ("triangles", "near_m", "near_part_m")} == {
        k: row["places"][0][k] for k in ("triangles", "near_m", "near_part_m")}
    assert any("in 2 separate places" in w for w in built["warnings"])


def test_a_long_list_of_places_is_cut_and_says_so(workspace):
    row, _ = panels(workspace, 11)
    assert (row["pairs"], row["place_count"], len(row["places"]), row["places_not_shown"]) == (11, 11, 8, 3)
    assert [p["triangles"] for p in row["places"]] == [[2 * k, 2 * k + 1] for k in range(8)]


def failed(workspace, program):
    (workspace / "programs" / "panel.gw.py").write_text(program, encoding="utf-8")
    with pytest.raises(GreenwareError) as e:
        greenware.build(program="programs/panel.gw.py", pictures=False)
    assert e.value.code == "PROGRAM_FAILED"
    return e.value.message


@pytest.mark.parametrize("reuse", ["1", ""], ids=["held worker", "cold child"])
def test_a_fault_in_a_helper_names_the_helpers_line_and_its_caller(workspace, monkeypatch, reuse):
    monkeypatch.setenv("GREENWARE_TEST_REUSE_CHILD", reuse)
    (workspace / "programs" / "shades.py").write_text(
        "import json\n\n\ndef tint(data):\n    rgb = data['teal']\n    return rgb\n\n\ndef read(text):\n"
        "    return json.loads(text)\n", encoding="utf-8")
    assert failed(workspace, "from shades import tint\n\n\ndef build(p):\n    return tint({})\n") == \
        "KeyError: 'teal' (shades.py line 5, in tint; called from panel.gw.py line 5, in build)"
    # A frame of Python's own is not the author's: the last line of theirs is named.
    said = failed(workspace, "from shades import read\n\n\ndef build(p):\n    return read('{')\n")
    assert said.endswith("(shades.py line 10, in read; called from panel.gw.py line 5, in build)")
    assert failed(workspace, "def build(p):\n    return {}['x']\n") == "KeyError: 'x' (panel.gw.py line 2, in build)"
