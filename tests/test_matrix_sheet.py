"""M2-08: the matrix compares each engine's picture, taken with the sheet's camera and sun, with the sheet's own
drawing: the outline, and each part's mean colour.

The engine is stood in for by the sheet's own drawing (or a spoiled copy of it), so these run without an engine."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from greenware.bundle.read import read_bundle
from greenware.matrix import sheet
from greenware.matrix.engines import ENGINES, FRAMES
from helpers.three_ways import sdk

PANES = Path(__file__).parent / "fixtures" / "deeper_matrix" / "panes.gw.py"


@pytest.fixture
def panes(workspace):
    shutil.copyfile(PANES, workspace / "programs" / "panes.gw.py")
    return read_bundle(workspace / sdk("build", program="programs/panes.gw.py")["bundle"])


def _groups(b):
    return {int(p["id"]): p["group"] for p in b.sidecar["parts"]}


def test_the_views_are_the_sheets_side_views(panes):
    views = {v["name"]: v for v in sheet.views(panes)}
    assert list(views) == ["front", "right", "top"]
    # The front looks along the program's +Y (from -Y), the GLB's -Z; the image's up is the program's +Z.
    front = views["front"]
    back = np.asarray(front["eye"]) - np.asarray(front["target"])
    assert back[2] > 0 and abs(back[0]) < 1e-9 and abs(back[1]) < 1e-9
    assert np.allclose(front["up"], [0, 1, 0])
    # The sheet fits a side view to 1.14 times the asset's widest side across it: 0.6 m wide, 0.6 m tall plus the tab.
    assert front["height"] == pytest.approx(1.14 * 0.6, rel=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
def test_each_engine_gets_the_same_camera_in_its_own_frame(panes, engine):
    given = sheet.engine_views(engine, panes)
    frame = FRAMES[engine]
    glb = {v["name"]: v for v in sheet.views(panes)}
    for v in given["views"]:
        # Back to the program's frame, then to the GLB's, the eye is the sheet's.
        program = frame.to_program(np.asarray([v["eye"]]))[0]
        gltf = np.array([program[0], program[2], -program[1]])
        assert np.allclose(gltf, glb[v["name"]]["eye"], atol=1e-9)
        assert v["height"] == pytest.approx(glb[v["name"]]["height"] * frame.scale)
    from greenware.view.device import SUN

    sun = frame.to_program(np.asarray([given["sun"]]))[0]
    want = np.array([SUN[0], -SUN[2], SUN[1]])  # look-1's sun, in the program's frame
    assert np.allclose(sun / np.linalg.norm(sun), want / np.linalg.norm(want))
    assert given["file"].format("front") == "sheet-front.png" and given["size"] == 256


def test_the_sheets_own_drawing_matches_itself(panes):
    drawn = sheet.draw_reference(panes, device="cpu")
    for name, (pixels, ids) in drawn.items():
        found = sheet.compare_view(pixels, pixels, ids, _groups(panes))
        assert found["outline"] == 0.0, name
        assert found["parts"] and all(p["off"] == 0 for p in found["parts"].values()), found
    # The front view sees the core through the glass shell, and the blue tab.
    pixels, ids = drawn["front"]
    seen = {_groups(panes).get(int(i)) for i in np.unique(ids) if i >= 0}
    assert {"shell", "front"} <= seen


def test_glass_drawn_solid_fails_the_outline_and_the_glass_level(panes, monkeypatch):
    from greenware.view import scene

    honest = sheet.draw_reference(panes, device="cpu")
    monkeypatch.setattr(scene, "SEE_THROUGH", -1.0)  # the fault of 10 December: see-through drawn solid
    solid = sheet.draw_reference(panes, device="cpu")
    pixels, ids = honest["front"]
    found = sheet.compare_view(pixels, solid["front"][0], ids, _groups(panes), frozenset(),
                               sheet.see_through_groups(panes))
    assert found["outline"] > sheet.PICTURE_ALLOWED["outline"], found
    assert list(found["outline_where"])[0] == "shell", found
    assert found["parts"]["shell"]["level_off"] > sheet.PICTURE_ALLOWED["see_through"], found["parts"]["shell"]


def test_a_part_in_the_wrong_colour_is_named(panes):
    pixels, ids = sheet.draw_reference(panes, device="cpu")["front"]
    groups = _groups(panes)
    spoiled = pixels.copy()
    tab = np.isin(ids, [i for i, g in groups.items() if g == "front"])
    spoiled[tab, :3] = [200, 200, 30]
    found = sheet.compare_view(spoiled, pixels, ids, groups)
    assert found["outline"] == 0.0
    assert found["parts"]["front"]["off"] > sheet.PICTURE_ALLOWED["colour"]
    assert all(p["off"] <= sheet.PICTURE_ALLOWED["colour"] for g, p in found["parts"].items() if g != "front")


def test_compare_pictures_names_the_view_the_part_and_the_engine(panes, tmp_path):
    drawn = sheet.draw_reference(panes, device="cpu")
    files = {}
    for name, (pixels, ids) in drawn.items():
        out = pixels.copy()
        if name == "front":
            out[np.isin(ids, [i for i, g in _groups(panes).items() if g == "front"]), :3] = [200, 200, 30]
        Image.fromarray(out.astype(np.uint8), "RGBA").save(tmp_path / f"sheet-{name}.png")
        files[name] = f"sheet-{name}.png"
    bad, checks = sheet.compare_pictures("godot", {"sheet_views": files}, tmp_path, drawn, panes)
    # its colour, and its hue (blue to yellow): both name the view, the part and the engine
    assert bad and all(m.startswith("pictures: front part front") and "in godot" in m for m in bad), bad
    assert any(m.startswith("pictures: front part front's mean colour is") for m in bad), bad
    assert checks["worst_outline"] == 0.0 and checks["worst_colour"]["part"] == "front"
    del files["top"]
    bad, _ = sheet.compare_pictures("godot", {"sheet_views": files}, tmp_path, drawn, panes)
    assert any(m.startswith("pictures: the top view with the sheet's camera is missing from the receipt") for m in bad)


def test_a_receipt_without_the_sheets_views_is_not_compared_never_equal(panes, tmp_path):
    bad, checks = sheet.compare_pictures("blender", {}, tmp_path, None, panes)
    assert len(bad) == 1 and "not_compared" in checks
    assert "sheet_views" in bad[0] and "unverified" in bad[0] and checks["not_compared"] in bad[0]


def test_picture_checks_do_not_follow_previous_runs_even_when_the_pixels_would_pass(panes, tmp_path):
    drawn = sheet.draw_reference(panes, device="cpu")
    work = tmp_path / "current"
    work.mkdir()
    files = {}
    for name, (pixels, _) in drawn.items():
        file = f"sheet-{name}.png"
        Image.fromarray(pixels.astype(np.uint8)).save(tmp_path / file)
        files[name] = file
    for prefix in ("../", tmp_path.as_posix() + "/", ""):
        receipt = {"sheet_views": {n: prefix + f for n, f in files.items()}}
        bad, checks = sheet.compare_pictures("blender", receipt, work, drawn, panes)
        assert len(bad) == 3 and not checks["views"], bad
    for file in files.values():
        (work / file).hardlink_to(tmp_path / file)
    bad, checks = sheet.compare_pictures("blender", {"sheet_views": files}, work, drawn, panes)
    assert len(bad) == 3 and not checks["views"]
    for file in files.values():
        (work / file).unlink()
        (work / file).write_bytes(b"unfinished")
    bad, checks = sheet.compare_pictures("blender", {"sheet_views": files}, work, drawn, panes)
    assert len(bad) == 3 and all("PNG" in message for message in bad) and not checks["views"]


def test_the_views_file_is_written_for_the_engine(panes, tmp_path):
    sheet.write_views("unreal", panes, tmp_path)
    given = json.loads((tmp_path / "sheet-views.json").read_text(encoding="utf-8"))
    assert [v["name"] for v in given["views"]] == ["front", "right", "top"] and given["level"] == 0


def test_a_matrix_stage_never_waits_on_the_bundle_it_holds(workspace, monkeypatch):
    """12 December 2026: the engine stage re-opened the bundle the matrix already held, to work out the sheet's views,
    and waited out the bundle lock's two hours before going on. The views now come from the bundle held open."""
    import sys
    import threading
    import time

    from greenware.matrix import run

    built = sdk("build", program="programs/box.gw.py")
    seen = {}

    def stand_in(r, exe, bundle, root):
        seen["views"] = (r.out / "sheet-views.json").is_file()
        (r.out / "receipt.json").write_text(json.dumps({"picture": "picture.png"}), encoding="utf-8")
        Image.new("RGB", (4, 4)).save(r.out / "picture.png")

    monkeypatch.setitem(run.RUNNERS, "blender", stand_in)
    monkeypatch.setattr(run, "engine_path", lambda engine: Path(sys.executable))
    done = {}

    def go():
        t0 = time.time()
        done["result"] = sdk("matrix", bundle=built["bundle"], engines=["blender"])
        done["seconds"] = time.time() - t0

    worker = threading.Thread(target=go, daemon=True)
    worker.start()
    worker.join(120)
    assert not worker.is_alive(), "a matrix stage on the box took more than two minutes"
    assert seen == {"views": True}, "the engine was not given the sheet's camera"


# --- Greenware's own failures fail the engine; only a receipt that takes no part is "not checked" (review of
# 12 December 2026) ---------------------------------------------------------------------------------------------


@pytest.fixture
def stand_in(panes, monkeypatch):
    """A stand-in engine whose pictures are the sheet's own drawing, its other checks taken as passed: what this
    section changes is the picture check alone. `receipt` is what it hands back besides."""
    from greenware.matrix import compare as compare_module
    from greenware.matrix import run
    from greenware.ops import matrix as matrix_op

    real = sheet.draw_reference
    drawn = real(panes, device="cpu")
    monkeypatch.setattr(sheet, "draw_reference", lambda b, device="cpu": real(b, device="cpu"))
    monkeypatch.setattr(compare_module, "compare", lambda engine, receipt, bundle, roles=None: ([], {}))
    monkeypatch.setattr(matrix_op, "check_loaded", lambda loaded, want, label="loaded": ([], []))
    given = {"receipt": {"asset": "panes", "picture": "", "sheet_views": {}}}

    def run_engine(engine, bundle, work):
        receipt = dict(given["receipt"])
        if receipt.get("sheet_views") == {}:
            if not (work / sheet.VIEWS_FILE).is_file():  # an importer of M2-08 handed no views draws none
                return {**receipt, "sheet_views": None}, 0.1
            for name, (pixels, _) in drawn.items():
                Image.fromarray(pixels.astype(np.uint8), "RGBA").save(work / f"sheet-{name}.png")
            receipt["sheet_views"] = {name: f"sheet-{name}.png" for name in drawn}
        return receipt, 0.1

    monkeypatch.setattr(run, "run_engine", run_engine)
    return given


def _matrix(panes):
    from greenware.ops.matrix import matrix

    return matrix(str(panes.path), engines=["blender"])


def test_the_stand_in_engine_passes_the_picture_check(panes, stand_in):
    result = _matrix(panes)
    assert result.ok, result.engines[0].mismatches
    assert set(result.engines[0].checks["pictures"]["views"]) == {"front", "right", "top"}


def test_views_greenware_cannot_write_fail_the_engine_and_say_where(panes, stand_in, monkeypatch):
    def refuse(engine, bundle, folder):
        raise OSError("the disk is full")

    monkeypatch.setattr(sheet, "write_views", refuse)
    result = _matrix(panes)
    assert not result.ok and not result.engines[0].ok
    (said,) = [m for m in result.engines[0].mismatches if m.startswith("pictures:")]
    assert "Greenware could not work out or write the sheet's views for blender" in said
    assert "write_views" in said and "the disk is full" in said
    assert "the receipt" not in said  # Greenware's own failure, not the engine's


def test_an_error_greenware_cannot_name_is_not_caught(panes, stand_in, monkeypatch):
    def broken(engine, bundle, folder):
        raise RuntimeError("a fault in Greenware")

    monkeypatch.setattr(sheet, "write_views", broken)
    with pytest.raises(RuntimeError, match="a fault in Greenware"):
        _matrix(panes)


def test_a_sheet_greenware_cannot_draw_fails_the_engine(panes, stand_in, monkeypatch):
    from greenware.errors import GreenwareError

    def refuse(bundle, device="auto"):
        raise GreenwareError("RENDER_FAILED", "no device")

    monkeypatch.setattr(sheet, "draw_reference", refuse)
    result = _matrix(panes)
    assert not result.ok
    (said,) = [m for m in result.engines[0].mismatches if m.startswith("pictures:")]
    assert "Greenware could not draw the sheet's side" in said and "draw_reference" in said and "no device" in said


def test_an_importer_handed_the_views_that_returns_none_fails(panes, stand_in):
    stand_in["receipt"] = {"asset": "panes", "picture": "", "sheet_views": None}
    result = _matrix(panes)
    assert not result.ok
    missing = [m for m in result.engines[0].mismatches if "missing from the receipt" in m]
    assert len(missing) == 3 and all("blender was handed the sheet's views" in m for m in missing), missing


def test_a_receipt_that_takes_no_part_is_not_checked_and_not_worded_as_a_pass(panes, stand_in):
    stand_in["receipt"] = {"asset": "panes", "picture": ""}
    result = _matrix(panes)
    assert not result.ok and not result.engines[0].ok
    assert any("unverified" in m and "sheet_views" in m for m in result.engines[0].mismatches)
    text = result.text()
    assert "not checked: pictures: the receipt carries no sheet_views" in text
    assert "pictures against the sheet" not in text




@pytest.fixture
def rifle(workspace):
    return read_bundle(workspace / sdk("build", program="programs/rifle.gw.py")["bundle"])


def _faults(b, view, spoil, engine="three"):
    pixels, ids = sheet.draw_reference(b, device="cpu")[view]
    groups = _groups(b)
    spoiled = spoil(pixels.copy(), ids, groups)
    found = sheet.compare_view(spoiled, pixels, ids, groups, sheet.metal_groups(b), sheet.see_through_groups(b),
                               engine)
    return sheet.view_faults(view, engine, found), found


def _part(ids, groups, name):
    return np.isin(ids, [i for i, g in groups.items() if g == name])


def test_the_sheet_against_itself_has_no_faults_in_any_view(rifle):
    for view in sheet.VIEWS:
        bad, found = _faults(rifle, view, lambda p, ids, groups: p)
        assert bad == [], bad
        assert all(p.get("cover", 1.0) == 1.0 for p in found["parts"].values())


def test_a_part_the_engine_does_not_draw_fails(rifle):
    def hide_magazine(p, ids, groups):
        p[_part(ids, groups, "magazine")] = 0
        return p

    bad, _ = _faults(rifle, "right", hide_magazine)
    assert any(m.startswith("pictures: right part magazine is not drawn by three") for m in bad), bad


def test_a_red_and_blue_swap_fails_on_its_hue(panes):
    def swap(p, ids, groups):
        p[..., [0, 2]] = p[..., [2, 0]]
        return p

    bad, found = _faults(panes, "front", swap)
    assert any(m.startswith("pictures: front part front's hue is") for m in bad), (bad, found["parts"])


def test_a_view_drawn_far_too_dark_fails_on_its_light(rifle):
    def dark(p, ids, groups):
        p[..., :3] = p[..., :3] * 0.05
        return p

    bad, _ = _faults(rifle, "right", dark)
    assert any(m.startswith("pictures: right: three draws the whole view 0.0") and "times as bright" in m
               for m in bad), bad


def test_parts_left_out_of_a_measure_are_counted_with_why(rifle):
    _, found = _faults(rifle, "right", lambda p, ids, groups: p)
    summary = sheet.summary({"right": found})
    assert set(summary) >= {"worst_outline", "worst_cover", "worst_colour", "left_out", "light_gain"}
    for why in summary["left_out"]:
        assert why.startswith(("too small to measure", "its colour:", "its hue:", "its brightness:")), why


def _panes_at(workspace, alpha: float):
    text = PANES.read_text(encoding="utf-8").replace("(0.8, 0.9, 1.0, 0.25)", f"(0.8, 0.9, 1.0, {alpha})")
    text = text.replace('Asset("panes")', f'Asset("panes{int(alpha * 100)}")')
    (workspace / "programs" / f"panes{int(alpha * 100)}.gw.py").write_text(text, encoding="utf-8")
    return read_bundle(workspace / sdk("build", program=f"programs/panes{int(alpha * 100)}.gw.py")["bundle"])


@pytest.mark.parametrize("alpha", [0.25, 0.45, 0.6, 0.8, 0.85, 0.9])
@pytest.mark.parametrize("engine", ["three", "unity"])
def test_glass_the_sheet_draws_solid_fails_on_its_level(workspace, monkeypatch, alpha, engine):
    """The fault of 10 December at any glass alpha up to 0.9: the sheet draws a see-through part solid while the
    engine draws it see-through. The honest drawing stands in for the engine (for Unity, with its own alpha a*a)."""
    from greenware.view import scene

    b = _panes_at(workspace, alpha)
    honest = sheet.draw_reference(b, device="cpu")
    monkeypatch.setattr(scene, "SEE_THROUGH", -1.0)
    solid = sheet.draw_reference(b, device="cpu")
    glass = sheet.see_through_groups(b)
    assert glass == {"shell": alpha}
    for view in sheet.VIEWS:
        engine_pixels = honest[view][0].copy()
        if engine == "unity":
            engine_pixels[..., 3] = _unity_alpha(engine_pixels[..., 3], solid[view][1], b, alpha)
        found = sheet.compare_view(engine_pixels, solid[view][0], solid[view][1], _groups(b), frozenset(), glass,
                                   engine)
        bad = sheet.view_faults(view, engine, found)
        assert any(m.startswith(f"pictures: {view} see-through part shell covers") for m in bad), (view, found)
        # and the honest sheet passes
        found = sheet.compare_view(engine_pixels, honest[view][0], honest[view][1], _groups(b), frozenset(), glass,
                                   engine)
        assert sheet.view_faults(view, engine, found) == [], (view, found["parts"])


def _unity_alpha(alpha, ids, b, a):
    """Unity's coverage where the glass is in front: a*a over what is behind it, not a (one layer of glass)."""
    out = alpha.astype(np.float64) / 255
    shell = np.isin(ids, [i for i, g in _groups(b).items() if g == "shell"])
    behind = np.clip((out - a) / (1 - a), 0, 1)
    out[shell] = (a * a + behind * (1 - a))[shell]
    return np.rint(out * 255).astype(np.int64)


def test_an_error_in_greenwares_drawing_is_never_blamed_on_the_receipt(panes, stand_in, monkeypatch):
    def broken(bundle, device="auto"):
        raise KeyError("a fault in Greenware's drawing")

    monkeypatch.setattr(sheet, "draw_reference", broken)
    with pytest.raises(KeyError, match="a fault in Greenware's drawing"):
        _matrix(panes)


def test_glass_of_alpha_point_nine_five_or_more_drawn_solid_is_not_caught(workspace, monkeypatch):
    """The limit, as an author reads it in the spec: glass nearly opaque already, drawn solid, differs from the sheet by
    less than the allowed see-through level (5%, 0.045 at alpha 0.95, 0.087 at 0.9, which
    is caught), so it passes. Pinned here so a change is seen."""
    from greenware.view import scene

    b = _panes_at(workspace, 0.95)
    honest = sheet.draw_reference(b, device="cpu")
    monkeypatch.setattr(scene, "SEE_THROUGH", -1.0)
    solid = sheet.draw_reference(b, device="cpu")
    for view in sheet.VIEWS:
        found = sheet.compare_view(honest[view][0], solid[view][0], solid[view][1], _groups(b), frozenset(),
                                   sheet.see_through_groups(b), "three")
        assert 0.025 < found["parts"]["shell"]["level_off"] <= sheet.PICTURE_ALLOWED["see_through"], found["parts"]
        assert sheet.view_faults(view, "three", found) == []




def test_the_views_file_carries_the_light_the_sheet_draws_with(panes, monkeypatch):
    """One place defines look-1's light (greenware.view.device): the sheet's shader and the views file read the same
    numbers, and change together."""
    import math

    from greenware.view import device

    source = device.shader_source()
    assert "__SUN" not in source and "__SKY" not in source
    assert f"*nl*lit*{device.SUN_STRENGTH!r};" in source
    assert f"environment(n,{device.SKY_DIFFUSE_LOD!r})*{device.SKY_DIFFUSE!r};" in source
    for engine in ENGINES:
        light = sheet.engine_views(engine, panes)["light"]
        assert light["sun_strength"] == device.SUN_STRENGTH
        assert light["sun_lambert"] == pytest.approx(device.SUN_STRENGTH / math.pi, abs=1e-4)
        assert light["sky"]["up"] == pytest.approx(_ring(device, 1.0), abs=1e-3)
        assert light["sky"]["down"] == pytest.approx(_ring(device, -1.0), abs=1e-3)
        up = FRAMES[engine].to_program(np.asarray([light["up"]]))[0]
        assert np.allclose(up / np.linalg.norm(up), [0, 0, 1]), engine  # the program's up, in the engine's frame
    monkeypatch.setattr(device, "SUN_STRENGTH", 3.5)
    monkeypatch.setattr(device, "SKY_DIFFUSE", 0.5)
    assert "*nl*lit*3.5;" in device.shader_source() and "*0.5;" in device.shader_source()
    light = sheet.engine_views("three", panes)["light"]
    assert light["sun_strength"] == 3.5
    assert light["sky"]["up"] == pytest.approx(_ring(device, 1.0), abs=1e-3)


def _ring(device, y):
    """The sheet's sky term round the ring of normals at height y (at the poles the sky picture's top or bottom row,
    sampled all round)."""
    r = np.sqrt(max(0.0, 1 - y * y))
    return list(np.mean([device.sky_diffuse((r * np.cos(a), y, r * np.sin(a)))
                         for a in np.linspace(0, 2 * np.pi, 72, endpoint=False)], axis=0))


def test_the_sheets_sky_is_close_to_the_curve_the_engines_are_given():
    """Between up, horizon and down, the sheet's sky term follows sky(y) = h + b*y + c*y*y in the normal's height
    closely, which three.js takes exactly and Unity as Trilight."""
    from greenware.view.device import look1_light, sky_diffuse

    sky = look1_light()["sky"]
    up, h, down = (np.asarray(sky[k]) for k in ("up", "horizon", "down"))
    for y in (0.5, -0.5):
        r = np.sqrt(1 - y * y)
        ring = np.mean([sky_diffuse((r * np.cos(a), y, r * np.sin(a))) for a in np.linspace(0, 2 * np.pi, 36,
                                                                                            endpoint=False)], axis=0)
        curve = h + (up - down) / 2 * y + ((up + down) / 2 - h) * y * y
        assert np.abs(ring - curve).max() < 0.02, (y, ring, curve)


# --- What is caught once the light is the sheet's, and what is not (the stated limits) ------------------------------


@pytest.fixture
def building(workspace):
    return read_bundle(workspace / sdk("build", program="programs/building.gw.py")["bundle"])


def _caught(b, view, spoil):
    bad, _ = _faults(b, view, spoil)
    return bad


def test_a_part_not_drawn_with_the_part_behind_showing_is_caught_where_their_colours_differ(building):
    def behind(p, ids, groups):
        p[_part(ids, groups, "door_panel"), :3] = np.rint(p[_part(ids, groups, "front_cladding"), :3].mean(axis=0))
        return p

    assert any("part door_panel" in m for m in _caught(building, "front", behind))

    def same_colour(p, ids, groups):  # the east cladding not drawn, the back wall of the same paint behind it
        p[_part(ids, groups, "east_cladding"), :3] = np.rint(p[_part(ids, groups, "back"), :3].mean(axis=0))
        return p

    assert _caught(building, "right", same_colour) == []  # the stated limit: alike colours are not told apart


def test_a_red_and_blue_swap_of_a_part_with_a_clear_hue_is_caught(building):
    def swap(p, ids, groups):
        m = _part(ids, groups, "door_panel")
        p[m, :3] = p[m, :3][:, ::-1]
        return p

    assert any(m.startswith("pictures: front part door_panel's hue is") for m in _caught(building, "front", swap))


def test_a_part_painted_black_is_caught_by_its_brightness(building):
    def black(p, ids, groups):
        p[_part(ids, groups, "door_panel"), :3] = 0
        return p

    assert any(m.startswith("pictures: front part door_panel is drawn 0.00 times as bright")
               for m in _caught(building, "front", black))


def test_a_whole_view_drawn_far_brighter_is_caught_by_its_light(rifle):
    """1.8 times as bright: caught where the view's colours do not clip at white (a view of pale parts, such as the
    building's front, clips and is caught only part by part, if at all)."""
    def bright(p, ids, groups):
        p[..., :3] = np.minimum(255, p[..., :3] * 1.8)
        return p

    assert any("draws the whole view" in m for m in _caught(rifle, "right", bright))


def test_a_part_moved_over_a_part_of_its_own_colour_is_not_caught(building):
    """The stated limit: the outline is the same and the colours under each mask are the same."""
    def moved(p, ids, groups):
        m = _part(ids, groups, "west")
        ys, xs = np.nonzero(m)
        out = p.copy()
        out[ys, np.clip(xs + 12, 0, p.shape[1] - 1)] = p[ys, xs]
        return out

    assert _caught(building, "right", moved) == []


def test_one_partially_covered_pixel_does_not_swing_the_light_gain():
    """A large part identical on both sides stays in the gain fit when one of its pixels drops to alpha 249,
    instead of leaving two small brighter tabs to set the whole view's gain; a view that really is drawn
    1.6 times as bright still fails at either alpha."""
    ids = np.ones((128, 128), dtype=np.int32)
    ids[8:24, 8:24] = 2
    ids[8:24, 96:112] = 3
    groups = {1: "body", 2: "left", 3: "right"}
    reference = np.full((128, 128, 4), (108, 108, 108, 255), np.uint8)
    engine = reference.copy()
    reference[ids != 1, :3] = 50
    engine[ids != 1, :3] = 80

    for alpha in (255, 250, 249):
        reference[64, 64, 3] = alpha
        found = sheet.compare_view(engine, reference, ids, groups, engine="three")
        body = found["parts"]["body"]
        assert body["solid"] and body["opaque_pixels"] == body["sample_pixels"] - (alpha < 250)
        assert found["light_gain"] == pytest.approx(0.995, abs=0.001)
        assert sheet.view_faults("top", "three", found) == []

    engine[ids == 1, :3] = 173  # the whole view really is about 1.6 times as bright
    for alpha in (255, 249):
        reference[64, 64, 3] = alpha
        found = sheet.compare_view(engine, reference, ids, groups, engine="three")
        assert any("draws the whole view 1.60 times as bright" in fault
                   for fault in sheet.view_faults("top", "three", found))
