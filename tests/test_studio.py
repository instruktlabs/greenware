"""The studio: two GLB files from the same cameras, and the triangle behind a pixel."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from greenware.bundle.read import accessor, parse_glb
from greenware.bundle.runtime import pack_glb
from greenware.errors import Fault, GreenwareError
from greenware.measure.studio import main, pick, study
from test_still_glb import glbs  # noqa: F401 a fixture

SIZE = 160


def knob_moved(raw, by):
    """The same file with only its knob in another place. Each part becomes a mesh and a node of its own."""
    doc, binary = parse_glb(raw)
    plate, knob = doc["meshes"][0]["primitives"]
    doc["meshes"] = [{"primitives": [plate]}, {"primitives": [knob]}]
    doc["nodes"] = [{"name": "plate", "mesh": 0}, {"name": "knob", "mesh": 1, "translation": by},
                    {"name": "twin", "mesh": 1, "scale": [-1, 1, 1], "translation": [0, 0, .02]}]
    doc["scenes"] = [{"nodes": [0, 1, 2]}]
    for extra in ("extensions", "extensionsUsed", "animations", "skins"):
        doc.pop(extra, None)
    doc["materials"][knob["material"]]["pbrMetallicRoughness"] = {"baseColorFactor": [.7, .04, .03, 1], "metallicFactor": 0}
    return pack_glb(doc, binary)


@pytest.fixture(scope="module")
def pair(glbs, tmp_path_factory):  # noqa: F811
    folder = tmp_path_factory.mktemp("pair")
    for name, by in {"old": [0, 0, 0], "new": [.03, 0, 0]}.items():
        (folder / f"{name}.glb").write_bytes(knob_moved(glbs["solids"], by))
    return folder


@pytest.fixture(scope="module")
def studied(pair):
    views = [{"at": "asset:all", "from": "front_right", "fit": True, "label": "corner"},
             {"at": "knob", "from": "top", "fit": True, "projection": "orthographic"},
             {"eye": [0, 0, -1], "target": [0, 0, 0], "up": [0, 1, 0], "label": "below"}]
    result = study(pair / "new.glb", pair / "out", reference=pair / "old.glb", views=views, size=SIZE, turn=70,
                   held_back=[{"at": "asset:all", "from": "back_left", "fit": True}])
    return result, json.loads((pair / "out/review/qa.json").read_text(encoding="utf-8"))


def test_only_the_part_that_moved_has_changed(pair, studied):
    result, report = studied
    assert {name: split["views"] for name, split in report["splits"].items()} == {"train": 3, "holdout": 1}
    corner, top, below, held = report["views"].values()
    assert corner["changed_px"] and top["changed_px"] and held["split"] == "holdout"
    assert below["changed_px"] == 0  # the plate hides the knob from there, and it has not moved
    changed = {row["label"] for row in top["objects"]["most_changed"]}
    assert any(label.startswith("knob") for label in changed) and not any(label.startswith("twin") for label in changed)
    assert not [line for line in report["warnings"] if "held-out" in line]  # it is a camera of its own
    assert Path(result.page).name == "index.html" and (pair / "out/review/overview.png").is_file()


@pytest.mark.parametrize("name, by", [("old", 0), ("new", .03)])
def test_a_pixel_leads_to_its_triangle_in_the_file(pair, studied, name, by):
    doc, binary = parse_glb((pair / f"{name}.glb").read_bytes())
    manifest = json.loads((pair / "out/capture/captures.json").read_text(encoding="utf-8"))
    side = "after" if name == "new" else "before"
    every = np.stack(np.meshgrid(*[np.arange(3, SIZE, 7)] * 2), axis=-1).reshape(-1, 2)
    nodes = set()
    for view in (1, 2):
        owners = np.asarray(Image.open(pair / f"out/capture/{side}/{view:02}-owners.png"))
        found = pick(pair / f"{name}.glb", pair / "out", view, every)
        assert [row["pixel"] for row in found] == every.tolist()
        camera, missed = manifest["metadata"]["cameras"][view - 1], 0
        for row, (x, y) in zip(found, every):
            if "node" not in row:
                missed += owners[y, x] != 0
                continue
            nodes.add(row["name"])
            assert owners[y, x] == row["node"] + 1  # each node holds one primitive here
            # The corners' shares of the file's own triangle are the place, and that place is behind the pixel.
            node = doc["nodes"][row["node"]]
            primitive = doc["meshes"][row["mesh"]]["primitives"][row["primitive"]]
            triangle = accessor(doc, binary, primitive["indices"]).reshape(-1, 3)[row["triangle"]]
            local = np.asarray(row["corners"]) @ accessor(doc, binary, primitive["attributes"]["POSITION"])[triangle]
            place = local * node.get("scale", [1, 1, 1]) + node.get("translation", [0, 0, 0])
            np.testing.assert_allclose(row["gltf_m"], place, atol=1e-6)
            np.testing.assert_allclose(on_screen(camera, place), [x + .5, y + .5], atol=2e-3)
            uv = np.asarray(row["corners"]) @ accessor(doc, binary, primitive["attributes"]["TEXCOORD_0"])[triangle]
            np.testing.assert_allclose(row["uv0"], uv, atol=1e-6)
        assert missed <= 2  # a pixel whose middle falls between two triangles at an edge
    assert nodes == {"plate", "knob", "twin"}


def on_screen(camera, place):
    from greenware.view.camera import axes

    right, up, back = axes(np.asarray(camera["eye"]), np.asarray(camera["target"]), np.asarray(camera["up"]))
    away = place - camera["eye"]
    tall = camera.get("ortho_height") or 2 * np.tan(np.radians(camera["fov_deg"] / 2)) * (away @ -back)
    width, height = camera["size"]
    return width / 2 + away @ right * height / tall, height / 2 - away @ up * height / tall


def test_one_file_is_compared_with_its_own_clay_and_can_turn_to_the_sun(pair, tmp_path):
    back = [{"at": "asset:all", "from": "back", "fit": True}]
    light = {}
    for turn in (0, 180):
        study(pair / "new.glb", tmp_path / str(turn), views=back, size=SIZE, turn=turn)
        clay, painted, mask = (np.asarray(Image.open(tmp_path / f"{turn}/capture/{name}.png"))
                               for name in ("before/01", "after/01", "after/01-mask"))
        assert np.ptp(clay[mask > 0].astype(int), axis=1).max() < 40 < np.ptp(painted[mask > 0].astype(int), axis=1).max()
        light[turn] = clay[mask > 0].mean()
    np.testing.assert_array_equal(*(np.asarray(Image.open(tmp_path / f"{t}/capture/after/01-mask.png")) for t in light))
    assert light[180] > light[0] + 20  # the same view of its back, now facing the sun


@pytest.mark.parametrize("given, message", [
    ({"hide": ["nothing"]}, "no material is named 'nothing'"),
    ({"views": [{"eye": [0, -3, 0], "target": [0, -6, 0]}]}, "shows nothing"),
    ({"views": [{"at": "handle", "from": "front", "fit": True}]}, "handle"),
    ({"reference": "missing.glb"}, "missing.glb"),
    ({"turn": float("nan")}, "turn"),
])
def test_a_refused_study_leaves_nothing_behind(pair, tmp_path, given, message):
    with pytest.raises((Fault, GreenwareError), match=message) as caught:
        study(pair / "new.glb", tmp_path / "out", size=64, **given)
    assert caught.value.next and not (tmp_path / "out").exists()


def test_a_study_whose_review_fails_leaves_nothing_behind(pair, tmp_path, monkeypatch):
    def fail(manifest, out):
        assert Path(manifest).is_file()
        raise OSError("disk full")

    monkeypatch.setattr("greenware.ops.qa_run.qa_run", fail)
    with pytest.raises(OSError, match="disk full"):
        study(pair / "new.glb", tmp_path / "out", size=64)
    assert not (tmp_path / "out").exists()


def test_a_material_can_be_hidden_when_only_one_file_has_it(pair, tmp_path):
    doc, binary = parse_glb((pair / "new.glb").read_bytes())
    doc["materials"].append({"name": "proxy"})
    doc["meshes"].append({"primitives": [{**doc["meshes"][0]["primitives"][0], "material": len(doc["materials"]) - 1}]})
    doc["nodes"].append({"name": "proxy", "mesh": 2, "scale": [2, 2, 2]})
    doc["scenes"][0]["nodes"].append(3)
    (tmp_path / "proxy.glb").write_bytes(pack_glb(doc, binary))
    study(tmp_path / "proxy.glb", tmp_path / "out", reference=pair / "new.glb", hide=["proxy"], size=64)
    report = json.loads((tmp_path / "out/review/qa.json").read_text(encoding="utf-8"))
    assert all(view["changed_px"] == 0 for view in report["views"].values())


def test_pick_refuses_what_the_study_does_not_have(pair, studied):
    out = pair / "out"
    for wrong, message in [((pair / "out/capture/captures.json", out, 1, [[1, 1]]), "not a file of this study"),
                           ((pair / "new.glb", pair, 1, [[1, 1]]), "holds no study"),
                           ((pair / "new.glb", out, 5, [[1, 1]]), "no view 5"),
                           ((pair / "new.glb", out, 1, [[SIZE, 1]]), "inside the picture"),
                           ((pair / "new.glb", out, 1, [[1.5, 1]]), "whole")]:
        with pytest.raises(Fault, match=message) as caught:
            pick(*wrong)
        assert caught.value.next


def test_the_command_says_what_is_wrong(pair, capsys):
    with pytest.raises(SystemExit) as stopped:
        main([str(pair / "none.glb"), "--out", str(pair / "x")])
    assert stopped.value.code == 1 and "next: " in capsys.readouterr().err
