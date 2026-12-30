"""MS-03: the same operations on a scene. `build` takes a scene program and its report gives draws and triangles for the
scene and for each asset; a missed scene target fails the build with the next step; `picture` frames a scene, and
`measure` and `check` take a scene's folder. No operation is added.

The market street (tests/fixtures/market_street) is a road placed once, a house eight times and a street lamp twelve
times. One copy of each draws 1, 2 and 1 times (one draw for each material of its full-detail mesh) and holds 12, 76
and 260 triangles, so by hand the scene draws 1 + 16 + 12 = 29 times and 12 + 608 + 3,120 = 3,740 triangles, and stores
12 + 76 + 260 = 348."""
from __future__ import annotations

import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import ROOT
from helpers import three_ways as tw

FIXTURE = ROOT / "tests" / "fixtures" / "market_street"
SCENE = "programs/market_street.scene.gw.py"
FOLDER = Path("out/market_street")
ROWS = [("road", 1, 1, 12), ("house", 8, 2, 76), ("street_lamp", 12, 1, 260)]  # placed, and one copy's figures


@pytest.fixture
def street(tmp_path, monkeypatch) -> Path:
    ws = tmp_path / "ws"
    shutil.copytree(FIXTURE, ws / "programs")
    monkeypatch.chdir(ws)
    return ws


def good(answer: dict) -> dict:
    assert "error" not in answer, answer
    return answer


def tree(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def with_targets(line: str) -> None:
    """The market street's program with this line before it returns."""
    path = Path(SCENE)
    text = path.read_text(encoding="utf-8").replace("    return scene", f"    {line}\n    return scene")
    path.write_text(text, encoding="utf-8", newline="\n")


def sidecar() -> dict:
    return json.loads((FOLDER / "market_street.scene.gw.json").read_bytes())


# The report -------------------------------------------------------------------------------------------------------

def test_the_report_gives_draws_and_triangles_for_the_scene_and_each_asset_on_all_three_routes(street):
    answer = good(tw.every_route("build", before=lambda: shutil.rmtree("out", ignore_errors=True), program=SCENE))
    assert answer["totals"] == {"draw_calls": 29, "triangles": 3740, "triangles_stored": 348}
    rows = [(a["asset"], a["placed"], a["draw_calls"], a["triangles"]) for a in answer["assets"]]
    assert rows == ROWS
    # The rows add up to the totals: each copy drawn as often as it is placed, and stored once.
    totals = answer["totals"]
    assert sum(a["placed"] * a["draw_calls"] for a in answer["assets"]) == totals["draw_calls"]
    assert sum(a["placed"] * a["triangles"] for a in answer["assets"]) == totals["triangles"]
    assert sum(a["triangles"] for a in answer["assets"]) == totals["triangles_stored"]
    # The sidecar keeps the same figures: one rule for a draw.
    assert [(a["asset"], a["placed"], a["draw_calls"], a["triangles"]) for a in sidecar()["assets"]] == ROWS
    assert "targets_checked" not in answer  # the street states no targets


def test_the_command_line_says_the_draws_and_triangles_in_words(street, capsys):
    from greenware.ops import cli

    assert cli.main(["build", "--program", SCENE]) == 0
    said = capsys.readouterr().out
    assert "29 draws   3,740 triangles drawn   348 stored" in said, said
    assert "house   2 parts   placed 8   16 draws   608 triangles drawn   76 stored" in said, said
    cost = "placed 8   16 draws   608 triangles drawn   76 stored   2 draws and 76 triangles per copy"
    assert cost in said, said
    assert cli.main(["measure", "--bundle", str(FOLDER)]) == 0
    measured = capsys.readouterr().out
    assert f"house   {cost}" in measured, measured
    assert "placed 12   12 draws   3,120 triangles drawn   260 stored   1 draw and 260 triangles per copy" in measured


# Scene targets ----------------------------------------------------------------------------------------------------

def test_a_missed_draw_target_fails_the_build_leaves_the_scene_and_says_what_to_change_on_all_three_routes(street):
    good(tw.sdk("build", program=SCENE))
    held = tree(FOLDER)
    with_targets("scene.targets(draw_calls=20)")
    for route in ("sdk", "cli", "mcp"):
        error = getattr(tw, route)("build", program=SCENE)["error"]
        assert error["code"] == "TARGET_FAILED", (route, error)
        message = error["message"]
        assert message.startswith("draw_calls: the scene draws 29 times at full detail, and its target is at most 20"), message
        assert "house 8 x 2 = 16" in message and "street_lamp 12 x 1 = 12" in message and "road 1 x 1 = 1" in message
        assert "the scene's folder is as it was" in message
        assert "scene.targets(draw_calls=29)" in error["next"], error
        assert "warn" in error["next"]
        assert tree(FOLDER) == held, route
    assert not Path("out/market_street.failed").exists()  # the refusal alone: no folder for a scene's miss
    # The step, followed word for word.
    text = Path(SCENE).read_text(encoding="utf-8").replace("scene.targets(draw_calls=20)", "scene.targets(draw_calls=29)")
    Path(SCENE).write_text(text, encoding="utf-8", newline="\n")
    answer = good(tw.sdk("build", program=SCENE))
    assert answer["targets_checked"] == [{"name": "draw_calls", "found": 29, "limit": 29, "passed": True,
                                          "warning": False,
                                          "message": "the scene draws 29 times at full detail, at most 29"}]


def test_a_missed_triangle_target_names_the_triangles_drawn(street):
    with_targets("scene.targets(draw_calls=30, triangles=3000)")
    error = tw.sdk("build", program=SCENE)["error"]
    assert error["code"] == "TARGET_FAILED", error
    assert error["message"].startswith("triangles: the scene draws 3,740 triangles at full detail, and its target is "
                                       "at most 3,000"), error
    assert "street_lamp 12 x 260 = 3,120" in error["message"]
    assert "draw_calls" not in error["message"].split(";")[0]
    assert not Path("out").exists()
    text = Path(SCENE).read_text(encoding="utf-8").replace("triangles=3000", "triangles=3740")
    Path(SCENE).write_text(text, encoding="utf-8", newline="\n")
    answer = good(tw.sdk("build", program=SCENE))
    assert [r["passed"] for r in answer["targets_checked"]] == [True, True]


def test_a_target_marked_as_a_warning_builds_and_warns(street):
    with_targets("scene.targets(draw_calls=20, triangles=60_000, warn='draw_calls')")
    answer = good(tw.three_ways("build", program=SCENE))
    rows = {r["name"]: r for r in answer["targets_checked"]}
    assert rows["draw_calls"]["passed"] is False and rows["draw_calls"]["warning"] is True
    assert rows["triangles"]["passed"] is True and rows["triangles"]["warning"] is False
    assert any(w.startswith("draw_calls: the scene draws 29 times") for w in answer["warnings"]), answer["warnings"]
    assert answer["targets"] == {"draw_calls": 20, "triangles": 60_000, "warn": ["draw_calls"]}
    record = json.loads((FOLDER / "market_street.scene.json").read_bytes())
    assert record["targets"] == {"draw_calls": 20, "triangles": 60_000, "warn": ["draw_calls"]}


def test_warn_names_a_target_given_in_the_same_scene():
    from greenware import Scene

    scene = Scene("street")
    with pytest.raises(ValueError, match="warn"):
        scene.targets(draw_calls=3, warn="triangles")
    with pytest.raises(ValueError, match="warn"):
        scene.targets(draw_calls=3, warn="meshes")
    scene.targets(draw_calls=3, warn=["draw_calls"])
    scene.targets(triangles=9, warn="triangles")
    assert scene.to_record(params={})["targets"] == {"draw_calls": 3, "triangles": 9, "warn": ["draw_calls", "triangles"]}


# picture ------------------------------------------------------------------------------------------------------------

def _image(answer: dict) -> Image.Image:
    return Image.open(answer["pictures"][0]).convert("RGB")


def _project(view: dict, point) -> tuple[float, float]:
    """A point in the scene's frame to its pixel in the view's own picture, from the camera the picture saved."""
    eye, target, up = (np.asarray(view[k], dtype=float) for k in ("eye", "target", "up"))
    back = eye - target
    back /= np.linalg.norm(back)
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    true_up = np.cross(back, right)
    d = np.asarray(point, dtype=float) - eye
    x, y, z = d @ right, d @ true_up, -(d @ back)
    width, height = view["size"]
    if "ortho_height" in view:
        scale = height / view["ortho_height"]
        return width / 2 + x * scale, height / 2 - y * scale
    f = height / 2 / np.tan(np.radians(view["fov_deg"]) / 2)
    return width / 2 + x / z * f, height / 2 - y / z * f


def _drawn_at(answer: dict, reference: dict, points) -> list[float]:
    """For each point, the largest change in the 5 by 5 pixels about it between a one-view picture and a reference
    drawn from the same camera."""
    out = []
    pictures = []
    for drawn in (answer, reference):
        (view,) = drawn["views"]
        pictures.append((np.asarray(_image(drawn), dtype=int), view))
    for point in points:
        cells = []
        for pixels, view in pictures:
            u, v = _project(view, point)
            u, v = int(round(view["rectangle"][0] + u)), int(round(view["rectangle"][1] + v))
            cells.append(pixels[v - 2:v + 3, u - 2:u + 3])
        out.append(float(np.abs(cells[0] - cells[1]).max()))
    return out


def _drawn_in(answer: dict, reference: dict, low, high) -> float:
    """The largest change between two one-view pictures from straight above, over a box's outline seen from there."""
    out = []
    for drawn in (answer, reference):
        (view,) = drawn["views"]
        x0, y0 = view["rectangle"][:2]
        (u0, v0), (u1, v1) = (_project(view, [low[0], low[1], high[2]]), _project(view, [high[0], high[1], high[2]]))
        a, b = sorted((u0, u1)), sorted((v0, v1))
        cell = (int(x0 + a[0]) - 1, int(y0 + b[0]) - 1, int(x0 + a[1]) + 2, int(y0 + b[1]) + 2)
        out.append(np.asarray(_image(drawn), dtype=int)[cell[1]:cell[3], cell[0]:cell[2]])
    return float(np.abs(out[0] - out[1]).max())


TOP = {"eye": [0, 0, 60], "target": [0, 0, 0], "up": [0, 1, 0], "ortho_height": 44, "size": [880, 880]}


def _tops(folder: Path) -> list[list[float]]:
    """Each placement's highest point, where its asset's highest vertex at rest stands in the scene: what a view from
    straight above sees of it, however thin the asset."""
    from greenware.bundle.frame import from_gltf
    from greenware.bundle.read import read_bundle
    from greenware.draw.mesh import rotation

    side = json.loads(next(folder.glob("*.scene.gw.json")).read_bytes())
    highest = []
    for row in side["assets"]:
        points = from_gltf(np.concatenate([pos for _, pos, _ in read_bundle(folder / row["bundle"]).at_rest(0)]))
        highest.append(points)
    out = []
    for p in side["placements"]:
        moved = highest[p["asset"]] @ rotation(p["turn"]).T + p["at"]
        out.append(list(moved[np.argmax(moved[:, 2])]))
    return out


def test_a_picture_of_the_scene_draws_every_placement_on_all_three_routes(street):
    good(tw.sdk("build", program=SCENE))
    answer = good(tw.every_route("picture", bundle=str(FOLDER), views=[TOP], name="top"))
    assert answer["asset"] == "market_street" and answer["level"] == 0
    assert answer["pictures"] == ["out/market_street/pictures/top.png"] and len(tw.LAST_IMAGES) == 1
    picture = _image(answer)
    assert answer["sheet_size"] == list(picture.size) and picture.size[0] >= 880
    tops = _tops(FOLDER)
    # The reference: the same camera, light and ground with the road drawn alone (a parts sheet of one placement), so
    # what differs is what the houses and lamps draw.
    road = good(tw.sdk("picture", bundle=str(FOLDER), kind="parts", parts=["road.0"], views=[TOP], name="road"))
    houses = _drawn_at(answer, road, tops[1:9])
    assert min(houses) > 40, houses  # each house's roof, where its highest point is
    # Beside the houses, away from their shadows, the ground is drawn as without them.
    assert max(_drawn_at(answer, road, [[16.0, y, 0.0] for y in (-12.0, 0.0, 12.0)])) < 5
    # The lamps against the same street with no lamps, whose houses cast the same shadows: each lamp's box seen from
    # above changes, and the same box in the street without lamps does not.
    text = Path(SCENE).read_text(encoding="utf-8").replace('"lamps": 12', '"lamps": 0')
    shutil.copytree("programs", "dark")
    Path("dark/market_street.scene.gw.py").write_text(text, encoding="utf-8", newline="\n")
    good(tw.sdk("build", program="dark/market_street.scene.gw.py", out="dark-out"))
    dark = good(tw.sdk("picture", bundle="dark-out/market_street", views=[TOP], name="top"))
    measured = good(tw.sdk("measure", bundle=str(FOLDER), detail="full"))["placements"]
    lamps = [_drawn_in(answer, dark, p["min"], p["max"]) for p in measured if p["asset"] == "street_lamp"]
    # The two are drawn alike where no lamp is (the same light, ground and houses), so any change in a lamp's box is
    # the lamp. A lamp seen from above is thin, and in a house's shadow it is grey on grey: 17 of 255 for the
    # dimmest on this machine's GPU, against nothing at all where no lamp stands.
    assert len(lamps) == 12 and min(lamps) > 10, lamps
    assert max(_drawn_at(answer, dark, [[16.0, y, 0.0] for y in (-12.0, 0.0, 12.0)] + [[0.0, 0.0, 0.0]])) < 3


def test_a_bare_picture_of_a_scene_is_the_orbit_of_the_whole_scene(street):
    good(tw.sdk("build", program=SCENE))
    answer = good(tw.sdk("picture", bundle=str(FOLDER)))
    assert answer["layout"]["kind"] == "orbit" and len(answer["views"]) == 8
    picture = _image(answer)
    for view in answer["views"]:  # each view shows something, not only the ground
        x0, y0, x1, y1 = view["rectangle"]
        cell = np.asarray(picture.crop((x0, y0, x1, y1)), dtype=int)
        assert cell.std(axis=(0, 1)).max() > 10, view["label"]


def test_a_view_aims_at_one_placement_by_its_node_name(street):
    good(tw.sdk("build", program=SCENE))
    answer = good(tw.sdk("picture", bundle=str(FOLDER), views=[{"at": "house.1", "from": "front", "fit": True}]))
    (view,) = answer["views"]
    house = sidecar()["placements"][1]
    assert abs(view["target"][0] - house["at"][0]) < 0.5 and abs(view["target"][1] - house["at"][1]) < 0.5


KINDS = '''from greenware import Scene


def build(p):
    scene = Scene("kinds")
    scene.place(scene.asset("box.gw.py"), at=(-2, 0, 0))
    scene.place(scene.asset("character.gw.py"), at=(2, 0, 0), turn=90)
    return scene
'''


def test_a_skinned_placement_is_drawn_at_rest_where_it_is_placed(workspace):
    Path("programs/kinds.scene.gw.py").write_text(KINDS, encoding="utf-8")
    good(tw.sdk("build", program="programs/kinds.scene.gw.py"))
    folder = "out/kinds"
    measured = good(tw.sdk("measure", bundle=folder, detail="full"))
    character = measured["placements"][1]
    assert character["asset"] == "character" and character["mesh_node"] is not None
    alone = good(tw.sdk("measure", bundle="out/kinds/assets/character"))["levels"][0]["bounds_m"]
    # Turned 90 degrees about +Z and moved 2 m along x: its own box, so turned, is where the scene has it.
    lo, hi = np.array(alone["min"]), np.array(alone["max"])
    expected_lo = [2 - hi[1], lo[0], lo[2]]
    expected_hi = [2 - lo[1], hi[0], hi[2]]
    assert np.allclose(character["min"], expected_lo, atol=1e-4), (character, alone)
    assert np.allclose(character["max"], expected_hi, atol=1e-4), (character, alone)
    view = {"eye": [2, -8, 1], "target": [2, 0, 1], "up": [0, 0, 1], "fov_deg": 40, "size": [256, 256]}
    answer = good(tw.three_ways("picture", bundle=folder, views=[view], name="front"))
    reference = good(tw.sdk("picture", bundle=folder, kind="parts", parts=["box.0"], views=[view], name="box"))
    middle = [(character["min"][i] + character["max"][i]) / 2 for i in range(3)]
    assert _drawn_at(answer, reference, [middle])[0] > 40


def test_a_scene_picture_refuses_what_a_scene_does_not_have_and_says_what_to_do(street):
    good(tw.sdk("build", program=SCENE))
    error = tw.three_ways("picture", bundle=str(FOLDER), views=[TOP], level=1)["error"]
    assert error["code"] == "BAD_ARGUMENT" and "full detail" in error["message"], error
    assert "out/market_street/assets/<asset>" in error["next"] and "level 0" in error["next"]
    good(tw.sdk("picture", bundle=str(FOLDER), views=[TOP], level=0))  # the step, followed
    error = tw.three_ways("picture", bundle=str(FOLDER), views=[TOP], overlays=["attachments"])["error"]
    assert error["code"] == "BAD_ARGUMENT" and "overlays" in error["message"], error
    good(tw.sdk("picture", bundle="out/market_street/assets/street_lamp", views=[TOP], overlays=["attachments"]))
    error = tw.three_ways("picture", bundle=str(FOLDER), kind="values")["error"]
    assert error["code"] == "BAD_ARGUMENT" and "orbit" in error["next"], error
    good(tw.sdk("picture", bundle=str(FOLDER), kind="sides"))


def test_a_scene_too_large_to_draw_is_refused_with_its_count(street, monkeypatch):
    from greenware.ops import scene_ops

    good(tw.sdk("build", program=SCENE))
    monkeypatch.setattr(scene_ops, "PICTURE_TRIANGLES", 3000)
    error = tw.sdk("picture", bundle=str(FOLDER))["error"]
    assert error["code"] == "SCENE_TOO_LARGE" and "3,740 triangles" in error["message"], error
    assert "at most 3,000" in error["message"] and "out/market_street/assets/<asset>" in error["next"]
    good(tw.sdk("picture", bundle="out/market_street/assets/house"))  # the step, followed


# measure --------------------------------------------------------------------------------------------------------------

def test_measure_gives_the_totals_each_asset_and_each_placement_on_all_three_routes(street):
    good(tw.sdk("build", program=SCENE))
    answer = good(tw.every_route("measure", bundle=str(FOLDER)))
    side = sidecar()
    assert answer["scene"] == "market_street" and answer["fingerprint"] == side["fingerprint"]
    assert answer["totals"] == side["totals"]
    assert [(a["asset"], a["placed"], a["draw_calls"], a["triangles"]) for a in answer["assets"]] == ROWS
    assert [a["bundle"] for a in answer["assets"]] == ["assets/road", "assets/house", "assets/street_lamp"]
    assert len(answer["placements"]) == 21 and "placements_not_shown" not in answer
    house = answer["placements"][1]
    assert (house["asset"], house["node"], house["at"], house["turn"]) == ("house", 1, [9.0, -12.0, 0.0], [0.0, 0.0, 0.0])
    own = good(tw.sdk("measure", bundle="out/market_street/assets/house"))["levels"][0]["bounds_m"]
    assert np.allclose(house["min"], np.add(own["min"], house["at"]), atol=1e-5)
    assert np.allclose(house["max"], np.add(own["max"], house["at"]), atol=1e-5)
    lows = np.array([p["min"] for p in answer["placements"]])
    highs = np.array([p["max"] for p in answer["placements"]])
    assert np.allclose(answer["bounds"]["min"], lows.min(axis=0)) and np.allclose(answer["bounds"]["max"], highs.max(axis=0))
    full = good(tw.sdk("measure", bundle=str(FOLDER), detail="full"))
    assert full["placements"] == answer["placements"] and full["size"]["rows"] == 3 + 21


BOX = '''from greenware import Asset, box


def build(p):
    a = Asset("cube")
    a.part(box(0.2, 0.2, 0.2), group="body", material="wood")
    return a
'''
MANY = '''from greenware import Scene


def build(p):
    scene = Scene("many")
    cube = scene.asset("cube.gw.py")
    for i in range(2000):
        scene.place(cube, at=(i % 50, i // 50, 0), turn=i % 360)
    return scene
'''


def test_measure_of_two_thousand_placements_keeps_to_its_limit_and_says_how_to_see_the_rest(workspace):
    from greenware.measure.report import REPORT_CHARS
    from test_contract import _within_its_limit
    from test_reading_limits import mcp_text

    Path("programs/cube.gw.py").write_text(BOX, encoding="utf-8")
    Path("programs/many.scene.gw.py").write_text(MANY, encoding="utf-8")
    good(tw.sdk("build", program="programs/many.scene.gw.py"))
    text = mcp_text("measure", bundle="out/many")
    answer = good(tw.three_ways("measure", bundle="out/many"))
    raw = json.dumps(answer, separators=(",", ":"))
    assert len(raw) <= REPORT_CHARS
    _within_its_limit("measure", text)
    shown = len(answer["placements"])
    assert 0 < shown < 2000 and answer["placements_not_shown"] == 2000 - shown
    assert 'detail="full"' in answer["rest"], answer["rest"]
    full = good(tw.sdk("measure", bundle="out/many", detail="full"))
    assert len(full["placements"]) == 2000 and full["size"]["characters"] > REPORT_CHARS


# check ----------------------------------------------------------------------------------------------------------------

def test_check_of_a_scene_rebuilds_it_and_agrees_on_all_three_routes(street):
    built = good(tw.sdk("build", program=SCENE))
    answer = good(tw.every_route("check", bundle=str(FOLDER)))
    assert answer["ok"] is True and answer["scene"] == "market_street", answer
    assert answer["recorded"] == answer["files"] == answer["rebuilt"] == built["fingerprint"]
    assert answer["source_recorded"] == answer["source_rebuilt"] == built["source"]
    assert answer["glb_recorded"] == answer["glb_files"] == answer["glb_rebuilt"]
    assert answer["integrity"] == "match" and answer["changed_files"] == []
    assert [(a["asset"], a["ok"]) for a in answer["assets"]] == [("road", True), ("house", True), ("street_lamp", True)]
    for row in answer["assets"]:
        assert row["recorded"] == row["files"] == row["rebuilt"]


def test_check_catches_a_damaged_scene_glb_and_sidecar(street):
    good(tw.sdk("build", program=SCENE))
    glb = FOLDER / "market_street.scene.glb"
    data = bytearray(glb.read_bytes())
    data[-1] ^= 0xFF  # one byte of the geometry
    glb.write_bytes(bytes(data))
    answer = good(tw.three_ways("check", bundle=str(FOLDER)))
    assert answer["ok"] is False and answer["integrity"] == "changed"
    assert answer["changed_files"] == ["market_street.scene.glb"], answer
    assert answer["glb_files"] != answer["glb_rebuilt"] == answer["glb_recorded"]
    good(tw.sdk("build", program=SCENE))  # building again mends it
    assert good(tw.sdk("check", bundle=str(FOLDER)))["ok"] is True
    side = FOLDER / "market_street.scene.gw.json"
    side.write_bytes(side.read_bytes().replace(b'"placed": 8', b'"placed": 9'))
    answer = good(tw.sdk("check", bundle=str(FOLDER)))
    assert answer["ok"] is False and answer["changed_files"] == ["market_street.scene.gw.json"], answer


def test_check_catches_a_damaged_assets_bundle_and_names_it(street):
    good(tw.sdk("build", program=SCENE))
    glb = FOLDER / "assets/house/house.glb"
    data = bytearray(glb.read_bytes())
    data[-1] ^= 0xFF
    glb.write_bytes(bytes(data))
    answer = good(tw.three_ways("check", bundle=str(FOLDER)))
    assert answer["ok"] is False
    rows = {a["asset"]: a for a in answer["assets"]}
    assert rows["house"]["ok"] is False and rows["road"]["ok"] is True
    assert "assets/house/house.glb" in answer["changed_files"], answer


def test_check_refuses_a_scene_whose_program_was_changed_and_the_step_works(street):
    good(tw.sdk("build", program=SCENE))
    program = FOLDER / "house.gw.py"
    program.write_bytes(program.read_bytes() + b"# changed\n")
    error = tw.three_ways("check", bundle=str(FOLDER))["error"]
    assert error["code"] == "BAD_BUNDLE" and "house.gw.py" in error["message"], error
    assert "build the scene again from its program" in error["next"], error
    good(tw.sdk("build", program=SCENE))  # the step, followed
    assert good(tw.sdk("check", bundle=str(FOLDER)))["ok"] is True


def test_a_scene_from_elsewhere_is_checked_only_with_trust_and_its_assets_stay_untrusted(street, tmp_path, monkeypatch):
    good(tw.sdk("build", program=SCENE))
    shutil.copytree(FOLDER, tmp_path / "got")
    monkeypatch.setenv("GREENWARE_BUILT_LIST", str(tmp_path / "nothing-built-here.txt"))
    from greenware.ops import trust

    monkeypatch.setattr(trust, "_built", set())
    error = tw.sdk("check", bundle=str(tmp_path / "got"))["error"]
    assert error["code"] == "UNTRUSTED_PROGRAM" and "trust=True" in error["next"], error
    assert good(tw.sdk("check", bundle=str(tmp_path / "got"), trust=True))["ok"] is True  # the step, followed
    # A trusted check of the scene makes none of its assets trusted, nor the scene itself.
    error = tw.sdk("check", bundle=str(tmp_path / "got/assets/house"))["error"]
    assert error["code"] == "UNTRUSTED_PROGRAM", error
    assert tw.sdk("check", bundle=str(tmp_path / "got"))["error"]["code"] == "UNTRUSTED_PROGRAM"


def test_a_scene_built_here_is_checked_without_trust_and_its_assets_stay_untrusted(street, tmp_path, monkeypatch):
    """With nothing built before it: the scene's build lets its own check run, and neither makes an asset trusted."""
    monkeypatch.setenv("GREENWARE_BUILT_LIST", str(tmp_path / "fresh.txt"))
    from greenware.ops import trust

    monkeypatch.setattr(trust, "_built", set())
    good(tw.sdk("build", program=SCENE))
    assert good(tw.sdk("check", bundle=str(FOLDER)))["ok"] is True
    error = tw.sdk("check", bundle=str(FOLDER / "assets/street_lamp"))["error"]
    assert error["code"] == "UNTRUSTED_PROGRAM" and "trust=True" in error["next"], error


def test_check_of_a_scene_takes_no_program_or_params(street):
    good(tw.sdk("build", program=SCENE))
    error = tw.three_ways("check", bundle=str(FOLDER), params={"lamps": 4})["error"]
    assert error["code"] == "BAD_ARGUMENT" and "leave" in error["next"], error


# A target that takes one asset at a time ---------------------------------------------------------------------------

def test_matrix_on_a_scene_names_an_asset_folder_that_works(street):
    good(tw.sdk("build", program=SCENE))
    error = tw.three_ways("matrix", bundle=str(FOLDER), engines=["godot"])["error"]
    assert error["code"] == "NO_BUNDLE" and "scene" in error["message"], error
    assert "out/market_street/assets/road" in error["next"] and "engines" in error["message"], error
    assert "21" in error["message"] and "Godot" in error["message"]
    assert all(word in error["next"] for word in ("key=", "stable", "rebuild", "godot")), error
    from greenware.bundle.read import read_bundle

    assert read_bundle("out/market_street/assets/road").asset == "road"  # what matrix reads first, as it says


def test_godot_repair_counts_only_the_places_that_still_need_a_key(street):
    path = Path(SCENE)
    path.write_text(path.read_text().replace("scene.place(road,", 'scene.place(road, key="avenue",'))
    good(tw.sdk("build", program=SCENE))
    error = tw.sdk("matrix", bundle=str(FOLDER), engines=["godot"])["error"]
    assert error["code"] == "NO_BUNDLE" and "20 of 21" in error["message"], error
    assert "keep existing keys" in error["next"], error


def test_no_operation_is_added():
    from greenware.ops.table import load_all

    assert sorted(load_all()) == ["build", "check", "compare_views", "discover", "edit", "importers",
                                  "init", "matrix", "measure", "picture", "qa_run", "roblox", "sheet",
                                  "source", "update"]
