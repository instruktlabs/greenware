"""Checks of actual per-row files, views and safe repetition of comparisons."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

import greenware
from greenware.errors import GreenwareError
from helpers import three_ways as tw

PROGRAM = "programs/slab.gw.py"
SLAB = """from greenware import Asset, box, declare
PARAMS = {"Height": declare.number(1.0, 0.5, 1.5), "height": declare.number(0.15, 0.05, 0.30)}

def build(p):
    a = Asset("slab")
    a.part(box(1.0, p.height, p.Height), group="wall", material="wood", at=(0, 0, p.Height / 2))
    return a
"""


@pytest.fixture
def slab(workspace):
    Path(PROGRAM).write_text(SLAB, encoding="utf-8")
    return Path("out/slab.extremes")


def test_the_sheet_reveals_both_height_and_depth_and_every_bundle_matches_its_label(slab):
    result = tw.three_ways("build", program=PROGRAM, extremes=5)
    assert result["ok"] and len(result["builds"]) == 5
    assert len({r["bundle"].casefold() for r in result["builds"]}) == 5
    for row in result["builds"]:
        side = json.loads((Path(row["bundle"]) / "slab.gw.json").read_bytes())
        params = {"Height": 1.0, "height": 0.15}
        if row["param"]:
            params[row["param"]] = row["value"]
        assert {key: decl["value"] for key, decl in side["params"].items()} == params
    cells = result["sheet_cells"]
    assert len(cells) == 6 and cells[1]["build"] == cells[4]["build"] == "default"
    with Image.open(result["pictures"][0]) as picture:
        def spans(row, axis):
            images = [np.asarray(picture.crop(c["rectangle"])) for c in row]
            sizes = []
            for image in images:
                mask = np.any(image[:, :, :3] != image[0, 0, :3], axis=2)
                sizes.append(np.count_nonzero(mask.any(axis=axis)))
            return sizes

        # Every cell has the same scale. Height is vertical, depth is visible horizontally from the side.
        assert {c["view"] for c in cells[:3]} == {"front"}
        assert {c["view"] for c in cells[3:]} == {"right"}
        low, mid, high = spans(cells[:3], 1)
        thin, normal, thick = spans(cells[3:], 0)
        assert 0 < low < mid < high and 0 < thin < normal < thick
        assert abs(mid / thick - 1 / 0.30) < .15


def test_an_empty_params_argument_is_still_two_requests(slab):
    error = tw.three_ways("build", program=PROGRAM, extremes=1, params={})["error"]
    assert error["code"] == "BAD_ARGUMENT" and "leave params out" in error["next"]


def test_a_misnamed_program_cannot_replace_another_assets_comparison(slab):
    greenware.build(PROGRAM, extremes=1)
    before = (slab / "extremes.json").read_bytes()
    Path("programs/other.gw.py").write_text(SLAB, encoding="utf-8")
    with pytest.raises(GreenwareError) as error:
        greenware.build("programs/other.gw.py", extremes=3)
    assert error.value.code == "NAME_MISMATCH"
    assert (slab / "extremes.json").read_bytes() == before


def test_only_verified_output_is_retired_and_a_lost_device_keeps_the_previous_comparison(slab, monkeypatch):
    from greenware.ops import extremes

    greenware.build(PROGRAM, extremes=2)
    greenware.sheet(bundle=str(slab / "default"))
    mine = slab / ".greenware-views/mine.txt"
    mine.write_bytes(b"local")
    prior = {p: p.read_bytes() for p in slab.rglob("*") if p.is_file()}

    def fail(*args):
        raise GreenwareError("DEVICE_LOST", "lost during redraw", "try again")

    with monkeypatch.context() as patch:
        patch.setattr(extremes, "_sheet", fail)
        with pytest.raises(GreenwareError, match="lost during redraw"):
            greenware.build(PROGRAM, extremes=1)
    assert {p: p.read_bytes() for p in slab.rglob("*") if p.is_file()} == prior
    result = greenware.build(PROGRAM, extremes=1)
    assert any("mine.txt" in w for w in result.warnings)
    assert mine.read_bytes() == b"local"
    assert not (slab / "Height-lowest").exists()

    program = slab / "default/slab.gw.py"
    program.write_bytes(b"# an author's revision")
    with pytest.raises(GreenwareError) as error:
        greenware.build(PROGRAM, extremes=2)
    assert error.value.code == "EXTREMES_FOLDER_TAKEN" and "slab.gw.py" in error.value.message
    assert program.read_bytes() == b"# an author's revision"


def test_an_inventory_cannot_add_a_local_file_to_the_removal_list(slab):
    greenware.build(PROGRAM, extremes=1)
    mine = slab / "mine.txt"
    mine.write_text("notes", encoding="utf-8")
    path = slab / "extremes.json"
    table = json.loads(path.read_bytes())
    table["written"].extend(["mine.txt", "../other.txt"])
    path.write_text(json.dumps(table), encoding="utf-8")
    with pytest.raises(GreenwareError) as error:
        greenware.build(PROGRAM, extremes=1)
    assert error.value.code == "EXTREMES_FOLDER_TAKEN"
    assert mine.read_text(encoding="utf-8") == "notes"


def test_retiring_a_row_preserves_camera_edits_renamed_copies_and_changed_images(slab):
    rows = greenware.build(PROGRAM, extremes=2)
    pic = greenware.picture(bundle=rows.builds[1].bundle, kind="sides", size=96, name="inspect", each=True)
    camera, png = Path(pic.cameras), Path(pic.pictures[0])
    data = json.loads(camera.read_bytes())
    data["views"][0]["eye"][0] += .25
    camera.write_text(json.dumps(data), encoding="utf-8")
    copy = png.with_name("client-favorite.png")
    copy.write_bytes(png.read_bytes())
    edit = png.with_name("inspect.1.png")
    edit.write_bytes(edit.read_bytes() + b"notes")
    keep = {f: f.read_bytes() for f in (copy, camera, edit)}
    again = greenware.build(PROGRAM, extremes=1)
    assert all(f.read_bytes() == data for f, data in keep.items())
    assert not png.exists() and not png.with_name("inspect.2.png").exists()
    assert any("client-favorite.png" in w for w in again.warnings)


def test_long_choices_appear_in_full_in_the_omitted_list(slab):
    options = ["industrial_" + "s" * 53 + suffix for suffix in ("blue", "green")]
    source = SLAB.replace('{"Height": declare.number(1.0, 0.5, 1.5), "height": declare.number(0.15, 0.05, 0.30)}',
                          f"""{{"style": declare.choice("plain", {["plain", *options]!r})}}""")
    Path(PROGRAM).write_text(source.replace("p.height", "0.15").replace("p.Height", "1.0"), encoding="utf-8")
    answer = greenware.build(PROGRAM, extremes=1)
    assert answer.not_built == [f"style as {s!r}" for s in options]
    assert json.loads(Path(answer.table).read_bytes())["not_built"] == answer.not_built


SUGGESTS = SLAB.replace('"height": declare.number(0.15, 0.05, 0.30)',
                        '"depth": declare.number(0.15, 0.05, 0.30, suggest=(0.10, 0.20))').replace("p.height", "p.depth")


def test_the_ends_of_a_suggested_range_are_built_between_the_limits_and_the_default(slab):
    Path(PROGRAM).write_text(SUGGESTS, encoding="utf-8")
    result = greenware.build(PROGRAM, extremes=12)
    rows = {r.build: r for r in result.builds if r.param == "depth"}
    assert {name: (r.at, r.value) for name, r in rows.items()} == {
        "depth-lowest": ("lowest", 0.05), "depth-highest": ("highest", 0.30),
        "depth-suggested-lowest": ("suggested lowest", 0.10), "depth-suggested-highest": ("suggested highest", 0.20)}
    # A limit is further out than what usually looks right, and its row says so. A suggested end is not.
    for name, row in rows.items():
        assert row.warnings == (0 if "suggested" in name else 1), name
    assert "depth is 0.05 and 0.1 to 0.2 is suggested" in rows["depth-lowest"].first_warning
    line = [c["build"] for c in result.sheet_cells][-5:]
    assert line == ["depth-lowest", "depth-suggested-lowest", "default", "depth-suggested-highest", "depth-highest"]
    assert result.combinations_left_out == 3 * 5 - 1 - 2 - 4


def test_a_suggested_end_that_is_the_default_or_a_limit_is_not_built_twice(slab):
    Path(PROGRAM).write_text(SUGGESTS.replace("(0.10, 0.20)", "(0.05, 0.15)"), encoding="utf-8")
    result = greenware.build(PROGRAM, extremes=12)
    assert [r.build for r in result.builds if r.param == "depth"] == ["depth-lowest", "depth-highest"]


def test_a_cap_keeps_a_parameters_limits_before_its_suggested_ends(slab):
    Path(PROGRAM).write_text(SUGGESTS, encoding="utf-8")
    result = greenware.build(PROGRAM, extremes=5)
    assert [r.build for r in result.builds][-2:] == ["depth-lowest", "depth-highest"]
    assert result.not_built == ["depth at its suggested lowest, 0.1", "depth at its suggested highest, 0.2"]
