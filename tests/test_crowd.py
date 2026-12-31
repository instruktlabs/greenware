"""Looks spread over many places, levels that do not flicker, and the example to bake for them."""
import os
import runpy
from pathlib import Path

import numpy as np
import pytest

from greenware import build, read
from greenware.crowd import assign, select_lods
from greenware.motion import deform

TOOLS = Path(__file__).resolve().parents[1] / "tools"


@pytest.mark.parametrize("anchors", [[[i, 0, 0] for i in range(24)], [[i % 6, 0, i // 6] for i in range(24)]])
def test_every_pair_is_used_before_one_repeats_and_equal_faces_stay_apart(anchors):
    ask = dict(faces=[f"f{i}" for i in range(8)], outfits=["red", "blue", "green"], repeat_m=1.1, seed=9)
    cast = assign(anchors, **ask)
    assert assign(anchors, **ask) == cast != assign(anchors, **{**ask, "seed": 10})
    rows = cast["instances"]
    assert [row["xyz"] for row in rows] == anchors and all(0 <= row["phase"] < 1 for row in rows)
    assert len({(row["face"], row["outfit"]) for row in rows}) == cast["combinations"] == 24
    gaps = [np.linalg.norm(np.subtract(a["xyz"], b["xyz"])) for i, a in enumerate(rows) for b in rows[:i]
            if a["face"] == b["face"]]
    assert cast["closest_repeat_m"] == pytest.approx(min(gaps)) and min(gaps) >= 1.1


def test_one_of_each_has_no_repeat():
    assert assign([[0, 0, 0], [1, 0, 0]], faces="ab", outfits="x")["closest_repeat_m"] is None


@pytest.mark.parametrize("change, words", [
    ({"repeat_m": 2}, "within 2 m of anchor 1"), ({"repeat_m": -1}, "repeat_m must be a finite number, 0 or more"),
    ({"anchors": [[0, 0, 0], [1, 0, 0], [0, 0, 0]]}, "anchors 0 and 2 are the same place"),
    ({"anchors": [[0, 0]]}, r"shape \(n, 3\)"), ({"faces": []}, "faces needs one or more"),
    ({"outfits": ["a", "a"]}, "outfits needs one or more identifiers, each listed once"), ({"seed": 1.5}, "seed"),
])
def test_a_cast_that_cannot_be_made_says_why(change, words):
    with pytest.raises(ValueError, match=words):
        assign(**{"anchors": [[0, 0, 0], [1, 0, 0]], "faces": [0], "outfits": [0], **change})


@pytest.mark.parametrize("share, changes", [
    ({"hysteresis": .25}, [(74, 1), (125, 0)]),
    ({}, [(89, 1), (111, 0)]),  # a tenth: 100 * 1.1 is a hair over 110, so 110 itself does not yet go back
])
def test_a_level_changes_only_past_its_threshold_by_the_share_given(share, changes):
    level, seen = np.array([0]), []
    for px in [*range(140, 59, -1), *range(60, 141)]:
        after = select_lods([px], [100], previous=level, **share)
        if after[0] != level[0]:
            seen.append((px, int(after[0])))
        level = after
    assert seen == changes


def test_each_size_shows_the_level_its_thresholds_give():
    assert select_lods([120, 100, 99, 40, 15], [100, 40]).tolist() == [0, 0, 1, 1, 2]
    assert select_lods([94, 106, 37, 43], [100, 40], previous=[0, 1, 1, 2]).tolist() == [0, 1, 1, 2]
    assert select_lods([0, 111, 35, 120], [100, 40], previous=[0, 1, 1, 2]).tolist() == [2, 0, 2, 0]


@pytest.mark.parametrize("change, words", [
    ({"thresholds": [40, 100]}, "must be above 0 and fall"), ({"thresholds": [0]}, "must be above 0 and fall"),
    ({"projected_px": [-1, 2]}, "0 or more"), ({"previous": [3, 0]}, "one level from 0 to 2 for each of the 2"),
    ({"previous": [0]}, "one level from 0 to 2"), ({"hysteresis": 1}, "0 or more and below 1"),
])
def test_levels_that_cannot_be_chosen_say_why(change, words):
    with pytest.raises(ValueError, match=words):
        select_lods(**{"projected_px": [10, 200], "thresholds": [100, 40], **change})


@pytest.fixture
def vane(workspace):
    return workspace / build(program=str(TOOLS / "wind_vane.gw.py"), pictures=False).bundle


def test_the_vane_s_blades_turn_about_its_axle(vane):
    model = read(str(vane))
    blade = model.group("blades")[0]
    turned = deform(blade.positions, blade.joints, blade.weights, model.pose("turn", .25))
    x, y, z = (blade.positions - [0, 0, .84]).T  # a quarter turn about the program's Y axis, through the mast's top
    np.testing.assert_allclose(turned - [0, 0, .84], np.column_stack((-z, y, x)), atol=1e-5)


@pytest.mark.skipif("GREENWARE_THREE_VAT_CLI" not in os.environ, reason="set GREENWARE_THREE_VAT_CLI to its bin.js")
def test_three_vat_bakes_the_vane_both_ways(vane, tmp_path):
    bake = runpy.run_path(str(TOOLS / "bake_instances.py"))["bake"]
    source, cli = vane / "wind_vane.glb", os.environ["GREENWARE_THREE_VAT_CLI"]
    before = source.read_bytes()
    rig, delta = (bake(source, tmp_path / f"{how}.glb", cli=cli, encoding=how, clips=["turn"])
                  for how in ("auto", "delta"))
    assert (rig["encoding"], delta["encoding"], rig["frames"], delta["frames"]) == ("rig", "delta", 30, 30)
    assert rig["texture_bytes"] < delta["texture_bytes"] and source.read_bytes() == before
    with pytest.raises(ValueError, match="must be a new .glb"):
        bake(source, tmp_path / "auto.glb", cli=cli, clips=["turn"])
    with pytest.raises(ValueError, match="from those the GLB holds: test, turn"):
        bake(source, tmp_path / "other.glb", cli=cli, clips=["spin"])
