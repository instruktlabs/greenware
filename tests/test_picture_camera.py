"""M1-26: `picture`, a view from a camera the author chooses.

These tests hold what `picture` promises: a point lands in the picture where the returned camera says it
does; a view aimed at a named part follows the part; the saved cameras draw the same picture again; a close view
keeps its shadows; the review sheet is drawn as before; the three routes agree; and nothing here touches `check`
or the fingerprint.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

import greenware
from greenware.errors import GreenwareError
from greenware.view import asks, camera, labelled
from helpers.three_ways import LAST_IMAGES, every_route, mcp_with_images, sdk, three_ways

ROOT = Path(__file__).resolve().parents[1]

# Three small boxes of flat colours, at places no mirror and no swap of two axes maps onto each other.
MARK_PLACES = {"red": (0.6, -0.2, 0.9), "green": (-0.3, 0.5, 0.2), "pink": (0.1, 0.1, 1.4)}
COLOURS = """\
    a.material("red", base_color=(1.0, 0.0, 0.0), roughness=1.0)
    a.material("green", base_color=(0.0, 1.0, 0.0), roughness=1.0)
    a.material("pink", base_color=(1.0, 0.0, 1.0), roughness=1.0)
"""
PROGRAMS = {
    "marks": "from greenware import Asset, box\n\nPARAMS = {}\n\n\ndef build(p):\n    a = Asset('marks')\n" + COLOURS
             + "".join(f"    a.part(box(0.08, 0.08, 0.08), group='{name}_mark', material='{name}', at={place})\n"
                       for name, place in MARK_PLACES.items()) + "    return a\n",
    # A wide, a tall and a deep group, for fit.
    "forms": "from greenware import Asset, box\n\nPARAMS = {}\n\n\ndef build(p):\n    a = Asset('forms')\n" + COLOURS
             + "    a.part(box(1.2, 0.1, 0.1), group='wide', material='red', at=(0.0, -1.0, 0.5))\n"
               "    a.part(box(0.1, 0.1, 1.2), group='tall', material='green', at=(1.0, 0.0, 0.8))\n"
               "    a.part(box(0.1, 1.2, 0.1), group='deep', material='pink', at=(-1.0, 0.5, 0.3))\n"
               "    a.attach('tip', on=a.part(box(0.05, 0.05, 0.05), group='peg', material='wood', at=(0.4, 0.4, 0.1)),"
               " at=(0, 0, 0.1))\n"
               "    return a\n",
    # A bead that an edit moves, on a base that stays.
    "mover": "from greenware import Asset, box\n\nPARAMS = {'shift': 0.0}\n\n\ndef build(p):\n    a = Asset('mover')\n"
             + COLOURS
             + "    a.part(box(2.4, 1.0, 0.1), group='base', material='wood', at=(0.4, 0.0, 0.05))\n"
               "    a.part(box(0.1, 0.1, 0.1), group='bead', material='red', at=(-0.3 + p.shift, 0.1, 0.5))\n"
               "    return a\n",
    # A hall of any size with a 1 cm cyan bolt on the middle of its front face (the review's reproduction).
    "hall": "from greenware import Asset, box\n\nPARAMS = {'size': 20.0}\n\n\ndef build(p):\n    a = Asset('hall')\n"
            "    a.material('grey', base_color=(0.4, 0.4, 0.4), roughness=0.9)\n"
            "    a.material('cyan', base_color=(0.0, 1.0, 1.0), roughness=0.9)\n"
            "    s = p.size\n"
            "    a.part(box(s, s * 0.6, s * 0.2), group='hall', material='grey', at=(0, 0, s * 0.1))\n"
            "    a.part(box(0.01, 0.01, 0.01), group='bolt', material='cyan', at=(0, -s * 0.3 - 0.005, s * 0.1))\n"
            "    return a\n",
    # A red block that level 1 drops: which level was drawn shows in the pixels.
    "layered": "from greenware import Asset, box, drop\n\nPARAMS = {}\n\n\ndef build(p):\n    a = Asset('layered')\n"
               + COLOURS
               + "    a.part(box(0.6, 0.6, 0.2), group='base', material='wood', at=(0.0, 0.0, 0.1))\n"
                 "    a.part(box(0.3, 0.3, 0.3), group='red_mark', material='red', at=(0.0, 0.0, 0.35))\n"
                 "    a.levels(red_mark=drop(from_level=1))\n"
                 "    return a\n",
    # A spot on a slab, in the shadow of a plate high above it. The sun stands toward -X and -Y.
    "shade": "from greenware import Asset, box\n\nPARAMS = {'caster': 1}\n\n\ndef build(p):\n    a = Asset('shade')\n"
             "    a.material('chalk', base_color=(0.8, 0.8, 0.8), roughness=1.0)\n"
             "    a.part(box(3.0, 3.0, 0.1), group='slab', material='chalk', at=(0.6, 0.6, 0.05))\n"
             "    a.part(box(0.2, 0.2, 0.01), group='spot', material='chalk', at=(0.878, 1.037, 0.105))\n"
             "    a.part(box(0.1, 0.1, 1.6), group='post', material='chalk', at=(-0.8, -0.8, 0.9))\n"
             "    if p.caster:\n"
             "        a.part(box(1.0, 1.0, 0.04), group='plate', material='chalk', at=(0.0, 0.0, 1.6))\n"
             "    return a\n",
}


def write_programs(folder: Path, *names: str) -> None:
    (folder / "programs").mkdir(exist_ok=True)
    for name in names:
        (folder / "programs" / f"{name}.gw.py").write_text(PROGRAMS[name], encoding="utf-8", newline="\n")


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    """One workspace for the tests that only draw: the marks and the forms, built once."""
    root = tmp_path_factory.mktemp("studio")
    write_programs(root, "marks", "forms")
    before = os.getcwd()
    os.chdir(root)
    try:
        for name in ("marks", "forms"):
            greenware.build(f"programs/{name}.gw.py")
    finally:
        os.chdir(before)
    return root


@pytest.fixture
def drawn(studio, monkeypatch):
    monkeypatch.chdir(studio)
    return studio


def view_pixels(result: dict, index: int) -> np.ndarray:
    """One view's pixels, cut from the sheet at the rectangle the result gives."""
    with Image.open(result["pictures"][0]) as sheet:
        return np.asarray(sheet.convert("RGB").crop(tuple(result["views"][index]["rectangle"])))


def marks(pixels: np.ndarray) -> dict[str, np.ndarray]:
    """Where each flat colour is drawn. Light and shadow change how bright a mark is, not which channels lead."""
    r, g, b = (pixels[..., i].astype(int) for i in range(3))
    return {"red": (r > 60) & (r > 2 * g) & (r > 2 * b),
            "green": (g > 60) & (g > 2 * r) & (g > 2 * b),
            "pink": (r > 60) & (b > 60) & (r > 2 * g) & (b > 2 * g)}


def centroid(mask: np.ndarray) -> tuple[float, float]:
    rows, columns = np.nonzero(mask)
    assert len(rows) >= 12, f"only {len(rows)} pixels of the mark were drawn"
    return float(columns.mean()) + 0.5, float(rows.mean()) + 0.5


# --- Projection, without a GPU -----------------------------------------------------------------------------

def view_of(eye, target, up=(0, 0, 1), size=(200, 200), **lens) -> dict:
    return {"eye": list(eye), "target": list(target), "up": list(up), "size": list(size), **lens}


def test_a_point_lands_where_the_hand_worked_cases_say():
    """Each case is worked by hand in its comment. Pixels run right and down from the picture's top left corner.
    The frame is the asset's: Z up, front -Y. Seen from the front (an eye on -Y), the asset's +X is on the viewer's
    right and +Z is above."""
    def at(view, point):
        found = camera.project(view, point)
        return None if found is None else tuple(round(v, 9) for v in found)

    # 1. Perspective, square. Eye 4 m in front, 90 degrees: at depth 4 the frame is 8 m wide and high.
    #    (1, 0, 0) is 1 m right of centre: 1/8 of the width, 25 px right of 100. (0, 0, 1) is 25 px above.
    front = view_of((0, -4, 0), (0, 0, 0), fov_deg=90.0)
    assert at(front, (0, 0, 0)) == (100.0, 100.0, 4.0)
    assert at(front, (1, 0, 0)) == (125.0, 100.0, 4.0)   # +X: right of centre
    assert at(front, (0, 0, 1)) == (100.0, 75.0, 4.0)    # +Z: above centre
    # A point 4 m deeper is at depth 8, where the frame is 16 m wide: 1 m is 12.5 px.
    assert at(front, (1, 4, 0)) == (112.5, 100.0, 8.0)

    # 2. Perspective, 400 by 200. fov_deg is the vertical angle: 8 m high at depth 4, so 16 m wide.
    #    (2, 0, 1): 2/16 of 400 = 50 px right of 200; 1/8 of 200 = 25 px above 100.
    wide = view_of((0, -4, 0), (0, 0, 0), size=(400, 200), fov_deg=90.0)
    assert at(wide, (2, 0, 1)) == (250.0, 75.0, 4.0)

    # 3. Orthographic, 300 by 200, 2 m high: so 3 m wide, whatever the depth.
    #    (1.5, 7, -1) is on the right edge and the bottom edge, 11 m in front of the eye.
    flat = view_of((0, -4, 0), (0, 0, 0), size=(300, 200), ortho_height=2.0)
    assert at(flat, (1.5, 7, -1)) == (300.0, 200.0, 11.0)
    assert at(flat, (-1.5, -4, 1)) == (0.0, 0.0, 0.0)    # top left, in the eye's own plane

    # 4. An up that is not +Z: +X at the top of the picture. Then +Z points to the viewer's left.
    #    right = up x back = (1, 0, 0) x (0, -1, 0) = (0, 0, -1).
    turned = view_of((0, -4, 0), (0, 0, 0), up=(1, 0, 0), fov_deg=90.0)
    assert at(turned, (1, 0, 0)) == (100.0, 75.0, 4.0)
    assert at(turned, (0, 0, 1)) == (75.0, 100.0, 4.0)

    # 5. From below, looking straight up, the asset's back (+Y) at the top: +X is on the viewer's left.
    #    back = (0, 0, -1); right = (0, 1, 0) x (0, 0, -1) = (-1, 0, 0). At depth 2 the frame is 4 m wide.
    below = view_of((0, 0, -2), (0, 0, 0), up=(0, 1, 0), fov_deg=90.0)
    assert at(below, (1, 0, 0)) == (50.0, 100.0, 2.0)
    assert at(below, (0, 1, 0)) == (100.0, 50.0, 2.0)
    # From above with the same up, +X is on the right: the two are mirror pictures, as they should be.
    above = view_of((0, 0, 2), (0, 0, 0), up=(0, 1, 0), fov_deg=90.0)
    assert at(above, (1, 0, 0)) == (150.0, 100.0, 2.0)

    # 6. A point behind the camera is not drawn; nor is the eye itself.
    assert at(front, (0, -5, 0)) is None and at(front, (0, -4, 0)) is None
    assert at(flat, (0, -5, 0)) is None

    # 7. An eye off the axes: (3, -4, 0) is 5 m from the origin. tan(half the angle) = 0.5, so at depth 5 the frame
    #    is 5 m wide. (0, 0, 1) is 1/5 of 200 = 40 px above centre. (4, 3, 0) is across the view: from the eye it is
    #    (1, 7, 0), which is 5 m along right = (0.8, 0.6, 0) and 5 m deep: two half-widths right, at 300 px.
    off = view_of((3, -4, 0), (0, 0, 0), fov_deg=math.degrees(2 * math.atan(0.5)))
    assert at(off, (0, 0, 0)) == (100.0, 100.0, 5.0)
    assert at(off, (0, 0, 1)) == (100.0, 60.0, 5.0)
    assert at(off, (4, 3, 0)) == (300.0, 100.0, 5.0)


def test_the_renderers_matrix_agrees_with_the_projection():
    """`project` uses dot products; the renderer draws with `clip_matrix`. They are written apart and must agree."""
    rng = np.random.default_rng(26)
    for n in range(40):
        eye, target = rng.uniform(-3, 3, 3), rng.uniform(-1, 1, 3)
        lens = {"fov_deg": float(rng.uniform(15, 100))} if n % 2 else {"ortho_height": float(rng.uniform(0.5, 6))}
        view = view_of(eye, target, up=rng.uniform(-1, 1, 3) + (0, 0, 2), size=(int(rng.integers(64, 600)), 300), **lens)
        near, far = (0.0, 40.0) if "ortho_height" in view else (0.01, 40.0)
        matrix = camera.clip_matrix(view, near, far)
        for point in rng.uniform(-2, 2, (6, 3)):
            found = camera.project(view, point)
            clip = matrix @ np.append(point, 1.0)
            if found is None:
                assert clip[3] <= 0 or clip[2] < 0
                continue
            x = (clip[0] / clip[3] + 1) / 2 * view["size"][0]
            y = (1 - clip[1] / clip[3]) / 2 * view["size"][1]
            assert abs(x - found[0]) < 1e-6 and abs(y - found[1]) < 1e-6
            assert 0.0 <= clip[2] / clip[3] <= 1.0  # WebGPU's depth, zero at near and one at far
    # The same camera in the GLB's frame draws the same picture: (x, y, z) there is the asset's (x, z, -y).
    view = view_of((1.2, -2.0, 0.8), (0.0, 0.0, 0.4), fov_deg=40.0)
    assert camera.in_gltf(view) == {"eye": [1.2, 0.8, 2.0], "target": [0.0, 0.4, 0.0], "up": [0.0, 1.0, 0.0]}
    there = {**view, **camera.in_gltf(view)}
    assert np.allclose(camera.project(there, (0.3, 0.9, 0.5)), camera.project(view, (0.3, -0.5, 0.9)))


def test_named_directions_are_the_sheets_sides():
    """From the thing toward the camera, in the asset's frame. Right is +X."""
    assert list(camera.direction("front")) == [0, -1, 0] and list(camera.direction("right")) == [1, 0, 0]
    assert list(camera.direction("top")) == [0, 0, 1] and list(camera.direction("back")) == [0, 1, 0]
    corner = camera.direction("front_right")
    assert corner[0] > 0 and corner[1] < 0 and math.isclose(corner[0], -corner[1])
    assert math.isclose(math.degrees(math.asin(corner[2])), 25.0) and math.isclose(np.linalg.norm(corner), 1.0)
    assert set(camera.DIRECTIONS) == {"front", "back", "left", "right", "top", "bottom", "front_left", "front_right",
                                      "back_left", "back_right"}


# --- Drawn where projected --------------------------------------------------------------------------------

DRAWN_VIEWS = [
    {"eye": [2.6, -3.1, 1.9], "target": [0.1, 0.1, 0.8], "size": [420, 280], "label": "perspective"},
    {"eye": [-2.0, -2.5, 2.2], "target": [0.1, 0.1, 0.8], "ortho_height": 2.2, "size": [300, 400],
     "label": "orthographic"},
    {"eye": [0.4, 2.9, 0.3], "target": [0.1, 0.1, 0.8], "up": [0.3, 0.0, 1.0], "fov_deg": 55.0, "label": "tilted"},
    {"eye": [0.2, -0.1, -2.4], "target": [0.1, 0.1, 0.8], "up": [0.0, 1.0, 0.0], "label": "from below"},
    # An eye inside the asset's bounds, 1 m from two marks. The green mark is behind it and is not drawn.
    {"eye": [-0.2, -0.2, 0.3], "target": [0.35, -0.05, 1.15], "fov_deg": 90.0, "label": "from inside the bounds"},
]


@pytest.mark.parametrize("device", ["cpu", "auto"])
def test_each_mark_is_drawn_where_its_camera_projects_it(drawn, device):
    """A mirrored camera, a swap of Y and Z or a picture read upside down moves at least one mark far from where
    it should be: the three stand at places no such change maps onto each other."""
    result = sdk("picture", bundle="out/marks", views=DRAWN_VIEWS, device=device, name=f"where_{device}", size=320)
    assert "error" not in result, result
    assert (result["device"]["type"] == "CPU") == (device == "cpu")
    for index, view in enumerate(result["views"]):
        pixels = view_pixels(result, index)
        assert pixels.shape[:2] == (view["size"][1], view["size"][0])
        found = marks(pixels)
        seen = 0
        for name, place in MARK_PLACES.items():
            landed = camera.project(view, place)
            if landed is None:
                assert not found[name].any(), (device, view["label"], name, "is behind the eye and was drawn")
                continue
            x, y, _ = landed
            cx, cy = centroid(found[name])
            assert math.hypot(cx - x, cy - y) <= 1.0, (device, view["label"], name, (cx, cy), (x, y))
            seen += 1
        assert seen == (2 if view["label"] == "from inside the bounds" else 3), (view["label"], seen)
    low, high = (-0.34, -0.24, 0.16), (0.64, 0.54, 1.44)  # the marks' bounds
    assert all(a < e < b for a, e, b in zip(low, DRAWN_VIEWS[4]["eye"], high))


def test_a_view_is_drawn_the_same_alone_or_among_others_and_in_or_out_of_the_worker(drawn, monkeypatch):
    whole = sdk("picture", bundle="out/marks", views=DRAWN_VIEWS[:3], device="cpu", name="among", each=True)
    alone = sdk("picture", bundle="out/marks", views=DRAWN_VIEWS[1:2], device="cpu", name="alone", each=True)
    folder = Path(whole["folder"])
    with Image.open(folder / "among.2.png") as a, Image.open(folder / "alone.1.png") as b:
        assert a.size == (300, 400) and a.tobytes() == b.tobytes()
    # Each view's own file holds the pixels the sheet shows at its rectangle.
    with Image.open(folder / "among.2.png") as a:
        assert np.array_equal(np.asarray(a.convert("RGB")), view_pixels(whole, 1))
    # GREENWARE_VIEW_IN_PROCESS=1 draws in this process, as it does for sheet, and draws the same.
    script = ("import json, sys\nfrom greenware import picture\n"
              f"r = picture('out/marks', views={DRAWN_VIEWS[:3]!r}, device='cpu', name='inside')\n"
              "print(json.dumps({'wgpu': 'wgpu' in sys.modules, 'picture': r.pictures[0]}))\n")
    answers = {}
    for inside in ("1", None):
        env = {k: v for k, v in os.environ.items() if k != "GREENWARE_VIEW_IN_PROCESS"} | (
            {"GREENWARE_VIEW_IN_PROCESS": inside} if inside else {})
        done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, check=True)
        answers[inside] = json.loads(done.stdout.strip().splitlines()[-1])
        answers[inside]["bytes"] = Path(answers[inside]["picture"]).read_bytes()
    # The caller's own process stays free of the graphics library unless it was asked to draw there.
    assert answers["1"]["wgpu"] is True and answers[None]["wgpu"] is False
    assert answers["1"]["bytes"] == answers[None]["bytes"]


def test_the_worker_draws_chosen_parts_alone(drawn):
    """The request between the caller and the renderer can name the parts a view draws. Nothing an author types
    reaches it yet; it is there so a later kind of sheet needs no change to that request."""
    from greenware.bundle.read import read_bundle
    from greenware.view.pictures import draw_views

    scene = read_bundle("out/marks")
    view = {**DRAWN_VIEWS[0], "fov_deg": 40.0, "up": [0, 0, 1]}
    wire = {**{k: view[k] for k in ("fov_deg", "size")}, **camera.in_gltf(view)}
    red = next(p["id"] for p in scene.sidecar["parts"] if p["group"] == "red_mark")
    both = draw_views(scene, level=0, device="cpu", views=[wire, {**wire, "parts": [red], "ground": False}])["views"]
    full, only = (np.frombuffer(v["rgb"], np.uint8).reshape(280, 420, 3) for v in both)
    assert all(mask.sum() >= 12 for mask in marks(full).values())
    found = marks(only)
    assert found["red"].sum() >= 12 and found["green"].sum() == 0 and found["pink"].sum() == 0
    assert both[0]["device"]["type"] == "CPU" and both[0]["size"] == [420, 280]


# --- fit ----------------------------------------------------------------------------------------------------

FORMS = {"wide": ((-0.6, -1.05, 0.45), (0.6, -0.95, 0.55)), "tall": ((0.95, -0.05, 0.2), (1.05, 0.05, 1.4)),
         "deep": ((-1.05, -0.1, 0.25), (-0.95, 1.1, 0.35))}


def frame_share(view: dict, low, high) -> tuple[float, bool]:
    """The share of the frame's tighter side the box's corners reach across, and whether all are inside it."""
    corners = [camera.project(view, corner) for corner in camera.box_corners(low, high)]
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    width, height = view["size"]
    inside = min(xs) >= 0 and max(xs) <= width and min(ys) >= 0 and max(ys) <= height
    return max((max(xs) - min(xs)) / width, (max(ys) - min(ys)) / height), inside


@pytest.mark.parametrize("projection", ["perspective", "orthographic"])
def test_a_fitted_group_fills_the_frame_and_stays_inside_it(drawn, projection):
    wanted = [{"at": group, "from": toward, "fit": True, "projection": projection, "size": size}
              for group, toward, size in (("wide", "front", [320, 320]), ("tall", "front_right", [400, 240]),
                                          ("deep", "top", [240, 400]), ("wide", [0.4, -1.0, 2.0], [320, 200]),
                                          ("tall", "left", [200, 320]), ("deep", "back_left", [320, 320]))]
    result = sdk("picture", bundle="out/forms", views=wanted, device="cpu", name=f"fit_{projection}")
    assert "error" not in result, result
    colour = {"wide": "red", "tall": "green", "deep": "pink"}
    for index, (ask, view) in enumerate(zip(wanted, result["views"])):
        assert ("ortho_height" in view) == (projection == "orthographic") and ("fov_deg" in view) != ("ortho_height" in view)
        low, high = FORMS[ask["at"]]
        assert np.allclose(view["target"], (np.add(low, high) / 2), atol=1e-4)
        share, inside = frame_share(view, low, high)
        assert inside and 0.6 <= share <= 0.95, (ask, share, inside)
        # And as drawn: the group's own colour reaches across the frame, and none of it touches the edge.
        mask = marks(view_pixels(result, index))[colour[ask["at"]]]
        rows, columns = np.nonzero(mask)
        across = max((columns.max() - columns.min() + 1) / mask.shape[1], (rows.max() - rows.min() + 1) / mask.shape[0])
        assert across >= 0.55, (ask, across)
        assert not (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()), ask
        assert ask["at"] in view["label"] and "fit" in view["label"]


def test_fit_by_the_numbers_for_every_named_direction():
    """Without drawing: every named direction, three shapes, both projections and three frame shapes."""
    places = asks.Places(groups={name: (np.array(low), np.array(high)) for name, (low, high) in FORMS.items()},
                         bounds=(np.array([-1.05, -1.05, 0.2]), np.array([1.05, 1.1, 1.4])))
    for group, (low, high) in FORMS.items():
        for toward in camera.DIRECTIONS:
            for size in ([320, 320], [480, 200], [200, 480]):
                for projection in ("perspective", "orthographic"):
                    (view,) = asks.resolve([{"at": group, "from": toward, "fit": True, "projection": projection,
                                             "size": size}], places, [384, 384])
                    share, inside = frame_share(view, low, high)
                    assert inside and 0.6 <= share <= 0.9 + 1e-4, (group, toward, size, projection, share)
                    # An orthographic eye stands in front of the whole asset, so nothing in front of it is cut.
                    if projection == "orthographic":
                        depths = [camera.project(view, c)[2] for c in camera.box_corners(*places.bounds)]
                        assert min(depths) > 0


# --- A view aimed at a part follows the part --------------------------------------------------------------

def test_a_view_aimed_at_a_part_follows_it_and_a_saved_camera_does_not(workspace):
    write_programs(workspace, "mover")
    built = sdk("build", program="programs/mover.gw.py")
    views = [{"at": "bead", "from": "front_left", "distance": 2.0}, {"eye": [0.5, -4.0, 1.5], "target": [0.4, 0.0, 0.3]},
             {"at": "bead", "from": "top", "fit": True, "projection": "orthographic"}]
    first = sdk("picture", bundle=built["bundle"], views=views, device="cpu", name="bead")
    assert first["views"][0]["target"] == [-0.3, 0.1, 0.5]
    assert "straight down" in first["views"][2]["note"] and first["views"][2]["up"] == [0.0, 1.0, 0.0]

    moved = sdk("build", program="programs/mover.gw.py", params={"shift": 0.5})
    assert moved["bundle_generation"] != built["bundle_generation"]
    followed = sdk("picture", bundle=built["bundle"], cameras=first["cameras"], device="cpu", name="followed")
    kept = sdk("picture", bundle=built["bundle"], cameras=first["cameras"], follow=False, device="cpu", name="kept")
    assert followed["bundle_generation"] == kept["bundle_generation"] == moved["bundle_generation"]

    # follow=True (the default): the aimed views look at the bead where it is now, from the same side and distance.
    assert followed["views"][0]["target"] == [0.2, 0.1, 0.5]
    step = np.subtract(followed["views"][0]["eye"], first["views"][0]["eye"])
    assert np.allclose(step, [0.5, 0, 0], atol=1e-6)
    for index in (0, 2):
        view = followed["views"][index]
        cx, cy = centroid(marks(view_pixels(followed, index))["red"])
        assert math.hypot(cx - view["size"][0] / 2, cy - view["size"][1] / 2) <= 2.0, (index, cx, cy)
    # follow=False: every camera is the saved one exactly, so the bead has left the middle of the first view.
    for before, after in zip(first["views"], kept["views"]):
        assert {k: v for k, v in after.items() if k != "rectangle"} == {k: v for k, v in before.items() if k != "rectangle"}
    cx, cy = centroid(marks(view_pixels(kept, 0))["red"])
    assert math.hypot(cx - 192, cy - 192) > 40
    # A view given by eye and target never moves, followed or not.
    assert followed["views"][1] == kept["views"][1] == first["views"][1]
    # The saved file keeps each ask, so a file written by a replay can be followed again.
    again = json.loads(Path(followed["cameras"]).read_text(encoding="utf-8"))
    assert [v["ask"] for v in again["views"]] == views
    assert again["bundle_generation"] == moved["bundle_generation"] and again["asset"] == "mover"

    # A part that is gone: the refusal names the parts there are, and says how to draw the saved camera.
    (workspace / "programs" / "mover.gw.py").write_text(PROGRAMS["mover"].replace("group='bead'", "group='pearl'"),
                                                        encoding="utf-8", newline="\n")
    sdk("build", program="programs/mover.gw.py")
    gone = three_ways("picture", bundle=built["bundle"], cameras=first["cameras"], device="cpu")["error"]
    assert gone["code"] == "BAD_ARGUMENT" and "the cameras file's views[0].at names 'bead'" in gone["message"], gone
    assert "base, pearl" in gone["next"] and "follow=False (--no-follow)" in gone["next"]
    assert "error" not in sdk("picture", bundle=built["bundle"], cameras=first["cameras"], follow=False, device="cpu")


# --- Replay -------------------------------------------------------------------------------------------------

def test_the_saved_cameras_draw_the_same_picture_again(drawn):
    views = [{"at": "red_mark", "from": "front_right", "distance": 1.5}, DRAWN_VIEWS[1],
             {"at": "pink_mark", "from": [1, 1, -0.5], "fit": True, "size": [200, 260]}]
    first = sdk("picture", bundle="out/marks", views=views, device="cpu", name="replay", each=True)
    folder = Path(first["folder"])
    before = {p.name: p.read_bytes() for p in folder.glob("replay.*")}
    assert set(before) == {"replay.png", "replay.cameras.json", "replay.1.png", "replay.2.png", "replay.3.png"}
    saved = json.loads(before["replay.cameras.json"])
    assert saved["greenware"] == "cameras-3" and saved["asset"] == "marks" and saved["level"] == 0
    assert saved["bundle_generation"] == first["bundle_generation"] and saved["device"] == first["device"]
    assert saved["sheet"] == {"file": "replay.png", "size": first["sheet_size"]}
    for ask, kept, shown in zip(views, saved["views"], first["views"]):
        assert kept["ask"] == ask and kept["device"] == first["device"]
        assert {k: v for k, v in kept.items() if k not in ("ask", "gltf", "device")} == shown
        # The same camera as the GLB holds it: Y up, front +Z.
        for key in ("eye", "target", "up"):
            x, y, z = kept[key]
            assert np.allclose(kept["gltf"][key], [x, z, -y])
    for follow in (True, False):
        again = sdk("picture", bundle="out/marks", cameras=first["cameras"], follow=follow, device="cpu",
                    name="replay", each=True)
        assert again == first
        assert {p.name: p.read_bytes() for p in folder.glob("replay.*")} == before, follow
    # A second call with the same name replaces the first, and leaves no per-view file of the first behind.
    fewer = sdk("picture", bundle="out/marks", views=views[:1], device="cpu", name="replay")
    assert sorted(p.name for p in folder.glob("replay.*")) == ["replay.cameras.json", "replay.png"]
    assert fewer["sheet_size"] != first["sheet_size"]


# --- Close-ups keep their shadows ---------------------------------------------------------------------------

def test_a_close_view_of_a_part_keeps_the_shadow_another_part_casts_on_it(workspace):
    """The plate is 1.5 m above the slab and out of the close view. Its shadow falls on the spot. A shadow camera
    fitted to the close view alone would not reach the plate, and the spot would be drawn in full sun."""
    write_programs(workspace, "shade")
    close = [{"eye": [1.35, 1.5, 0.55], "target": [0.878, 1.037, 0.11], "size": [200, 200]}]
    brightness = {}
    for caster in (1, 0):
        built = sdk("build", program="programs/shade.gw.py", params={"caster": caster})
        assert built["parts"] == 3 + caster
        result = sdk("picture", bundle=built["bundle"], views=close, device="cpu", name=f"caster_{caster}")
        assert "error" not in result, result
        if caster:
            # Every corner of the 1 x 1 x .04 m plate is above the same frustum edge.
            # Merely testing that no corner is inside would miss a plate spanning the frame.
            corners = camera.box_corners((-0.5, -0.5, 1.58), (0.5, 0.5, 1.62))
            projected = [camera.project(result["views"][0], corner) for corner in corners]
            assert all(point is not None and point[1] < 0 for point in projected), projected
        image = view_pixels(result, 0).astype(float).mean(axis=2)
        # Test uniformity on the horizontal face. Its 1 cm vertical lip is legitimately darker.
        face = image[85:115, 85:115]
        assert face.std() < 12, (caster, face.std())
        # Keep the original shadow contrast check over the full region including the lip.
        brightness[caster] = float(image[60:140, 60:140].mean())
    assert brightness[1] < 0.75 * brightness[0], brightness


# --- The review sheet is drawn as before ------------------------------------------------------------------

# The commit on main before picture was added: the renderer as it was.
BEFORE = "b4458e796762cdb7944f038903aa64ab72fae9e5"
EDGE_LIGHT_BEFORE = "    let sky_spec = reflected*(f0 + (max(vec3f(1.-rough),f0)-f0)*pow(1.-nv,5.));"
EDGE_LIGHT = """\
    let kr = rough*vec4f(-1.,-0.0275,-0.572,0.022)+vec4f(1.,0.0425,1.04,-0.04);
    let ka = min(kr.x*kr.x,exp2(-9.28*nv))*kr.x+kr.y;
    let kb = vec2f(-1.04,1.04)*ka+kr.zw;
    let sky_spec = reflected*(f0*kb.x+kb.y)*(1.+f0*(1./(kb.x+kb.y)-1.));"""
SHEET_SHADOWS = "2.0 if shadows else 0.0"  # the approved receiving-plane shadows of 17 December 2026
SHEET_SHADOWS_BEFORE = "float(shadows)"
DRAW_SHEETS = """\
import hashlib, json, os, sys
from pathlib import Path
os.environ["GREENWARE_VIEW_IN_PROCESS"] = "1"
import greenware
from greenware.bundle.read import read_bundle
from greenware.view.sheets import SIDES, draw
assert Path(greenware.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()), greenware.__file__
if sys.argv[3] == "before":
    # The approved +X right convention is the only difference allowed from the historical renderer.
    assert SIDES["right"] == (-1, 0, 0) and SIDES["left"] == (1, 0, 0)
    SIDES["right"], SIDES["left"] = SIDES["left"], SIDES["right"]
scene = read_bundle(sys.argv[2])
out = {}
for name, ask in {"build": {}, "chosen": {"sides": ["back", "top"], "distances": [3.0, 40.0], "parts": ["leaf"],
                                          "values": ["part"]}, "wind": {"wind_only": True}}.items():
    info, tiles, pictures = draw(scene, device="cpu", **ask)
    assert info["type"] == "CPU"
    for file, raw in pictures.items():
        out[f"{name}/{file}"] = hashlib.sha256(raw).hexdigest()
print(json.dumps(out))
"""


def test_sheet_and_build_draw_the_same_bytes_as_before_picture(workspace, tmp_path):
    """The review sheets must not change. This draws them on the CPU device with the renderer as it was at the
    commit before picture, and with the renderer as it is, and compares every picture's bytes. `build` draws its
    sheet through the same function with no selection, which is the first case."""
    archive = subprocess.run(["git", "-C", str(ROOT), "archive", BEFORE, "src/greenware"], capture_output=True)
    if archive.returncode != 0:
        pytest.skip(f"the source at {BEFORE} is not in this checkout's history: {archive.stderr.decode()[:120]}")
    old = tmp_path / "before"
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(old, filter="data")
    assert not (old / "src" / "greenware" / "ops" / "picture.py").exists()
    # The approved edge lighting goes into the historical shader, so every other change to a sheet still shows.
    shader = old / "src" / "greenware" / "view" / "look.wgsl"
    drawn = shader.read_text(encoding="utf-8")
    assert drawn.count(EDGE_LIGHT_BEFORE) == 1
    shader.write_text(drawn.replace(EDGE_LIGHT_BEFORE, EDGE_LIGHT), encoding="utf-8")
    built = sdk("build", program="programs/potted.gw.py")
    script = tmp_path / "draw_sheets.py"
    script.write_text(DRAW_SHEETS, encoding="utf-8")
    hashes = {}
    # The approved shadows are switched off in a copy of the source under test, so every other change still shows.
    # test_sheet_shadows.py checks the shadows themselves.
    now = tmp_path / "now" / "src"
    shutil.copytree(Path(greenware.__file__).resolve().parent, now / "greenware",
                    ignore=shutil.ignore_patterns("__pycache__"))
    device = now / "greenware" / "view" / "device.py"
    text = device.read_text(encoding="utf-8")
    assert text.count(SHEET_SHADOWS) == 1
    device.write_text(text.replace(SHEET_SHADOWS, SHEET_SHADOWS_BEFORE), encoding="utf-8")
    for label, source in (("before", old / "src"), ("now", now)):
        env = {**os.environ, "PYTHONPATH": str(source)}
        done = subprocess.run([sys.executable, str(script), str(source), built["bundle"], label], capture_output=True,
                              text=True, env=env)
        assert done.returncode == 0, done.stderr[-1500:]
        hashes[label] = json.loads(done.stdout.strip().splitlines()[-1])
    assert {"build/sheet.png", "build/values.png", "chosen/sheet.png", "chosen/values.png", "wind/wind.png"} <= set(
        hashes["now"])
    assert hashes["before"] == hashes["now"]


# --- Three routes -------------------------------------------------------------------------------------------


def test_each_named_side_looks_from_its_asset_direction_and_an_old_file_can_replay(drawn):
    sides = {"front": (0, -1, 0), "back": (0, 1, 0), "right": (1, 0, 0), "left": (-1, 0, 0),
             "top": (0, 0, 1), "bottom": (0, 0, -1), "front_right": (1, -1, 1), "front_left": (-1, -1, 1),
             "back_right": (1, 1, 1), "back_left": (-1, 1, 1)}
    from greenware.view.sheets import SIDES as sheet_sides

    captures = {}
    for group, names in (("sides", list(sides)[:6]), ("corners", list(sides)[6:])):
        views = [{"at": "red_mark", "from": name, "fit": True, "size": 96} for name in names]
        result = three_ways("picture", bundle="out/marks", views=views, device="cpu", name=group)
        assert "error" not in result, result
        captures[group] = result
        for i, (name, view) in enumerate(zip(names, result["views"], strict=True)):
            x, y, z = sides[name]
            assert np.array_equal(np.sign(np.subtract(view["eye"], view["target"])), (x, y, z))
            if name in sheet_sides:
                assert sheet_sides[name] == (x, z, -y)
            if name == "right":
                assert marks(view_pixels(result, i))["red"].sum() > 100

    result = captures["sides"]
    prior = json.loads(Path(result["cameras"]).read_text(encoding="utf-8"))
    # Older versions resolved the same "right" ask to the camera now called "left".
    old = prior["views"][3]
    old["ask"]["from"] = "right"
    prior["views"] = [old]
    file = Path(result["folder"]) / "old-right.cameras.json"
    file.write_text(json.dumps(prior), encoding="utf-8")
    followed = three_ways("picture", bundle="out/marks", cameras=str(file), name="followed", device="cpu")
    assert followed["views"][0]["eye"] == result["views"][2]["eye"]
    assert any("--no-follow" in note for note in followed["notes"])
    fixed = three_ways("picture", bundle="out/marks", cameras=str(file), name="fixed", device="cpu", follow=False)
    assert fixed["views"][0]["eye"] == old["eye"]

def test_the_three_routes_give_the_same_result_and_mcp_sends_the_picture(drawn):
    views = [{"at": "red_mark", "from": "front_right", "fit": True, "label": "red_mark close_up 2"},
             {"eye": [2.6, -3.1, 1.9], "target": [0.1, 0.1, 0.8], "ortho_height": 2.0, "size": [200, 160]}]
    result = every_route("picture", bundle="out/marks", views=views, device="cpu", name="routes", each=True, size=256)
    assert "error" not in result, result
    assert result["asset"] == "marks" and result["level"] == 0 and result["device"]["type"] == "CPU"
    assert result["pictures"] == ["out/marks/pictures/routes.png"] and result["folder"] == "out/marks/pictures"
    assert result["cameras"] == "out/marks/pictures/routes.cameras.json"
    assert [v["label"] for v in result["views"]] == ["red_mark close_up 2", "eye 2.6 -3.1 1.9 > 0.1 0.1 0.8, ortho 2 m"]
    assert [v["file"] for v in result["views"]] == ["routes.1.png", "routes.2.png"]
    assert [v["size"] for v in result["views"]] == [[256, 256], [200, 160]]
    # The picture comes back over MCP as an image, the same bytes as the file.
    (image,) = LAST_IMAGES
    raw = Path(result["pictures"][0]).read_bytes()
    assert image.mime_type == "image/png" and base64.b64decode(image.data) == raw
    with Image.open(io.BytesIO(raw)) as sheet:
        assert list(sheet.size) == result["sheet_size"] and sheet.info["Greenware"] == "look-1/marks/picture/routes"
        width, height = sheet.size
    assert result["image_tokens_estimate"] == math.ceil(width / 28) * math.ceil(height / 28)
    # Readable text on the command line: short, with the paths.
    shown = subprocess.run([sys.executable, "-m", "greenware", "picture", "--bundle", "out/marks", "--cameras",
                            result["cameras"], "--device", "cpu", "--name", "routes"], capture_output=True, text=True,
                           encoding="utf-8")
    lines = shown.stdout.splitlines()
    assert shown.returncode == 0 and len(lines) == 5 and lines[0].startswith("marks   level 0   "), shown
    assert lines[1].startswith("out/marks/pictures/routes.png   ") and lines[2] == result["cameras"]
    assert lines[3] == "  1  red_mark close_up 2" and "image tokens" in lines[1]


def test_the_real_mcp_server_sends_the_json_the_picture_and_its_path(drawn):
    """Over stdio, as a harness reaches it: the result's JSON as text, the sheet as an image, and no structured
    content. A refusal comes back as the SDK gives it."""
    import asyncio

    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    good = {"bundle": "out/marks", "views": [{"at": "pink_mark", "from": "back_left", "distance": 1.2}],
            "device": "cpu", "name": "stdio"}
    bad = {"bundle": "out/marks", "views": [{"at": "pink_mark", "fov_deg": "40", "fit": True}], "device": "cpu"}

    async def ask():
        transport = StdioTransport(command=sys.executable, args=["-m", "greenware", "mcp", "--workspace", str(drawn)],
                                   env=dict(os.environ))
        async with Client(transport) as client:
            return [await client.call_tool("picture", kw, raise_on_error=False) for kw in (good, bad)]

    answer, refused = asyncio.run(ask())
    (text,) = [c.text for c in answer.content if c.type == "text"]
    (image,) = [c for c in answer.content if c.type == "image"]
    body = json.loads(text)
    assert not answer.is_error and answer.structured_content is None
    assert body["pictures"] == ["out/marks/pictures/stdio.png"] and body["views"][0]["target"] == [0.1, 0.1, 1.4]
    assert image.mime_type == "image/png"
    assert base64.b64decode(image.data) == (drawn / "out" / "marks" / "pictures" / "stdio.png").read_bytes()
    assert body == sdk("picture", **good)
    (text,) = [c.text for c in refused.content if c.type == "text"]
    assert refused.is_error and json.loads(text) == sdk("picture", **bad)
    assert json.loads(text)["error"]["message"] == "views[0].fov_deg takes a number, and got the text '40'"


OK_VIEW = {"eye": [2.0, -3.0, 1.5], "target": [0.0, 0.0, 0.5]}
REFUSALS = [
    # (what is asked, the message holds, the next step holds)
    ({"views": [{**OK_VIEW, "fov": 40}]}, "views[0] has no key 'fov'; the nearest key is 'fov_deg'",
     "a view's keys are eye, target, at, from, distance, fit, up, fov_deg, ortho_height, projection, size, label"),
    ({"views": [OK_VIEW, {**OK_VIEW, "fov_deg": "40"}]}, "views[1].fov_deg takes a number, and got the text '40'",
     'write fov_deg as a number, with no quotes: "fov_deg": 40'),
    ({"views": [{"eye": [2.0, -3.0, 1.5]}]}, "views[0] gives eye without target", "give both"),
    ({"views": [{"at": "tall"}]}, "views[0] aims at 'tall' with neither distance nor fit",
     '"distance" in metres from its centre, or "fit": true'),
    ({"views": [{**OK_VIEW, "fov_deg": 40, "ortho_height": 2}]}, "views[0] gives both fov_deg and ortho_height",
     "never both"),
    ({"views": [{"at": "lid", "fit": True}]},
     "views[0].at names 'lid', and the asset has no group and no attachment point of that name",
     "the groups are wide, tall, deep, peg; the attachment points are tip"),
    ({"views": [{"at": "point:wide", "distance": 1}]},
     "views[0].at names the attachment point 'wide', and the asset has none of that name", "the attachment points are tip"),
    ({"views": [{"eye": [1, 2, 3], "target": [1.0, 2.0, 3.0]}]}, "views[0]: the eye is at its target",
     "move the eye or the target apart"),
    ({"views": [{**OK_VIEW, "up": [2.0, -3.0, 1.0]}]}, "views[0].up runs along the view", "give an up across the view"),
    ({"views": [{"eye": [2.0, float("inf"), 1.5], "target": [0, 0, 0]}]}, "views[0].eye holds a number that is not finite",
     "give eye three ordinary numbers"),
    ({"views": [{**OK_VIEW, "fov_deg": float("nan")}]}, "views[0].fov_deg is not a finite number",
     "give fov_deg an ordinary number"),
    ({"views": [{"at": "tip", "fit": True}]},
     "views[0] asks to fit the attachment point 'tip', and a point has no size to fit", 'give "distance" in metres'),
    ({"views": [OK_VIEW], "cameras": "out/forms/forms.gw.json"}, "picture was given both views and cameras", "not both"),
    ({"kind": "camera"}, "picture needs views or cameras, and got neither", "--views '[{\"eye\": [1.2, -2, 0.8], \"target\": [0, 0, 0.4]}]'"),
    ({"cameras": "out/forms/pictures/none.cameras.json"}, "none.cameras.json cannot be read as a cameras file",
     "give the <name>.cameras.json an earlier picture wrote"),
    ({"cameras": "out/forms/forms.gw.json"}, "forms.gw.json cannot be read as a cameras file", "or give views"),
    ({"cameras": "out/marks/pictures/theirs.cameras.json"},
     "the cameras file is for the asset 'marks', and this bundle is 'forms'", "a picture of forms wrote"),
    ({"views": [OK_VIEW], "level": 3}, "the bundle has no level 3; its levels are 0 to 0", "give level from 0 to 0"),
    ({"views": [OK_VIEW] * 10}, "views holds 10 views; one picture holds 9 at most", "ask for 9 or fewer"),
    ({"views": [{**OK_VIEW, "size": [2000, 300]}]}, "views[0].size is 2000 by 300 px; each side is from 64 to 1024 px",
     "the largest size is [1024, 1024]"),
    ({"views": [OK_VIEW], "size": 32}, "size is 32 px; a view's side is from 64 to 1024 px", "the largest is 1024"),
    # Three views of 600 px and two gaps of 6 px on each side of them: 1824 px wide. A header of 34 px and three rows
    # of 600 px, each with 30 px for its label and gaps: 1924 px high.
    ({"views": [OK_VIEW] * 9, "size": 600}, "would be 1824 by 2116 px, 3,859,584 pixels; a sheet holds 2,400,000 at most",
     "the largest square size at which 9 views fit is 462 px"),
    ({"views": [OK_VIEW], "name": "a/b"}, "name takes letters, digits, _ and -", "a plain name such as lid_closeup"),
    ({"views": [{**OK_VIEW, "projection": "isometric"}]}, "views[0].projection takes 'perspective' or 'orthographic'",
     '"projection": "orthographic"'),
    ({"views": [{"at": "wide", "distance": 2, "projection": "orthographic"}]},
     "views[0] asks for an orthographic view at a distance, with no ortho_height", "or fit: true"),
    ({"views": [{**OK_VIEW, "at": "wide"}]}, "views[0] gives eye and target together with at", "not both"),
    ({"views": [{"at": "wide", "from": "above", "fit": True}]}, "views[0].from takes a direction's name or [x, y, z]",
     "front, back, left, right, top, bottom, front_left, front_right, back_left, back_right"),
    ({"views": ["front"]}, "views takes a list of dicts, and got ['front']", "give views a list of dicts"),
    ({"views": [{**OK_VIEW, "label": "x" * 81}]}, "views[0].label takes one line of text of up to 80 characters",
     "leave label out"),
    ({"views": [OK_VIEW], "follow": False}, "picture was given follow=False with views",
     "give follow=False with cameras"),
]


@pytest.mark.parametrize("asked, message, step", REFUSALS, ids=[r[1][:50] for r in REFUSALS])
def test_each_refusal_names_the_field_and_the_next_step_the_same_three_ways(drawn, asked, message, step):
    if asked.get("cameras", "").endswith("theirs.cameras.json"):
        sdk("picture", bundle="out/marks", views=[OK_VIEW], device="cpu", name="theirs")
    error = three_ways("picture", bundle="out/forms", device="cpu", **asked)["error"]
    assert error["code"] == ("BAD_CAMERAS" if "cameras file" in message else "BAD_ARGUMENT"), error
    assert message in error["message"] and step in error["next"], error
    # No validator's own words, and no absolute path.
    assert "validation error" not in error["message"] and "pydantic" not in json.dumps(error).lower()
    assert str(drawn) not in json.dumps(error) and drawn.as_posix() not in json.dumps(error)


def test_a_group_and_a_point_of_one_name_are_told_apart():
    places = asks.Places(groups={"lid": (np.zeros(3), np.ones(3))}, points={"lid": np.array([0.5, 0.5, 2.0])},
                         bounds=(np.zeros(3), np.ones(3)))
    with pytest.raises(GreenwareError) as refused:
        asks.resolve([{"at": "lid", "distance": 2.0}], places, [384, 384])
    assert "has both a group and an attachment point of that name" in refused.value.message
    assert refused.value.next == 'say which: "at": "group:lid" or "at": "point:lid"'
    group, point = asks.resolve([{"at": "group:lid", "from": "top", "distance": 2.0},
                                 {"at": "point:lid", "from": "front", "distance": 2.0}], places, [384, 384])
    assert group["target"] == [0.5, 0.5, 0.5] and group["eye"] == [0.5, 0.5, 2.5]
    assert point["target"] == [0.5, 0.5, 2.0] and point["eye"] == [0.5, -1.5, 2.0]
    assert group["label"] == "lid from top 2 m" and point["label"] == "lid from front 2 m"


def test_what_a_view_takes_by_default():
    places = asks.Places(groups={"lid": (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.5, 1.1]))},
                         bounds=(np.zeros(3), np.array([1.0, 0.5, 1.1])))
    (plain,) = asks.resolve([{"eye": [1.2, -2, 0.8], "target": [0, 0, 0.4]}], places, [384, 384])
    assert plain == {"label": "eye 1.2 -2 0.8 > 0 0 0.4", "eye": [1.2, -2.0, 0.8], "target": [0.0, 0.0, 0.4],
                     "up": [0.0, 0.0, 1.0], "fov_deg": 40.0, "size": [384, 384]}
    (aimed,) = asks.resolve([{"at": "lid", "distance": 1.5, "size": 128}], places, [384, 384])
    assert aimed["label"] == "lid from front_right 1.5 m" and aimed["size"] == [128, 128]
    assert np.allclose(np.subtract(aimed["eye"], aimed["target"]), camera.direction("front_right") * 1.5, atol=1e-6)
    # Straight down or straight up: the asset's back is at the top of the picture, and the view says so.
    for toward, word in (("top", "down"), ("bottom", "up")):
        (straight,) = asks.resolve([{"at": "lid", "from": toward, "distance": 2}], places, [384, 384])
        assert straight["up"] == [0.0, 1.0, 0.0] and f"looks straight {word}" in straight["note"]
        assert "up defaulted to +Y" in straight["note"]
    (given,) = asks.resolve([{"at": "lid", "from": "top", "distance": 2, "up": [1, 0, 0]}], places, [384, 384])
    assert given["up"] == [1.0, 0.0, 0.0] and "note" not in given


def test_sheet_given_a_camera_names_picture(drawn):
    for argument in ("eye", "target", "camera", "views", "fov_deg"):
        with pytest.raises(GreenwareError) as refused:
            greenware.sheet("out/forms", **{argument: "1"})
        assert refused.value.message == f"sheet has no argument '{argument}'"
        assert refused.value.next.startswith("sheet draws fixed sides and distances. For a camera of your own use picture")
        assert "greenware picture --bundle out/<asset> --views" in refused.value.next
        assert "greenware discover --ids api:sheet" in refused.value.next
    error = three_ways("sheet", bundle="out/forms", eye="1")["error"]
    assert "use picture" in error["next"]
    # Any other unknown argument is refused as before, with no word of picture.
    with pytest.raises(GreenwareError) as refused:
        greenware.sheet("out/forms", colour="red")
    assert "picture" not in refused.value.next


# --- check and the fingerprint ----------------------------------------------------------------------------

def test_pictures_stay_outside_check_the_fingerprint_and_the_file_inventory(workspace):
    from greenware.bundle.read import read_bundle

    write_programs(workspace, "forms")
    program = workspace / "programs" / "forms.gw.py"
    # The program reads a file of its own from a pictures folder, so the bundle already holds one.
    (workspace / "programs" / "pictures").mkdir()
    (workspace / "programs" / "pictures" / "taken.png").write_bytes(b"not a picture of Greenware's")
    program.write_text('# /// script\n# requires-python = ">=3.11"\n# dependencies = []\n# [tool.greenware]\n'
                       '# inputs = ["pictures/taken.png"]\n# ///\n'
                       + PROGRAMS["forms"], encoding="utf-8", newline="\n")
    built = sdk("build", program="programs/forms.gw.py")
    folder = Path(built["bundle"])
    inventory = (folder / "forms.files.json").read_bytes()
    assert "pictures/taken.png" in json.loads(inventory)["files"]
    before = sdk("check", bundle=built["bundle"])
    assert before["ok"] and before["integrity"] == "match"

    drawn = sdk("picture", bundle=built["bundle"], views=[{"at": "tall", "fit": True}, OK_VIEW], device="cpu",
                each=True, name="mine")
    assert "error" not in drawn, drawn
    assert sorted(p.name for p in (folder / "pictures").iterdir()) == [
        "mine.1.png", "mine.2.png", "mine.cameras.json", "mine.png", "taken.png"]
    assert drawn["bundle_generation"] == built["bundle_generation"] == read_bundle(folder).generation
    assert (folder / "forms.files.json").read_bytes() == inventory
    after = sdk("check", bundle=built["bundle"])
    assert after == before and after["recorded"] == built["fingerprint"]
    # A name that would write over one of the bundle's own files is refused, three ways.
    taken = three_ways("picture", bundle=built["bundle"], views=[OK_VIEW], device="cpu", name="taken")["error"]
    assert taken["message"] == "pictures/taken.png is one of the bundle's own files" and "another name" in taken["next"]
    assert (folder / "pictures" / "taken.png").read_bytes() == b"not a picture of Greenware's"
    # Building again leaves the pictures where they are, and the bundle is as it was.
    again = sdk("build", program="programs/forms.gw.py")
    assert again["fingerprint"] == built["fingerprint"] and again["bundle_generation"] == built["bundle_generation"]
    assert (folder / "pictures" / "mine.png").is_file() and sdk("check", bundle=built["bundle"])["ok"]
    assert "pictures/mine.png" not in again["files"] and "pictures/taken.png" in again["files"]


# --- Caps, and what MCP reads back ------------------------------------------------------------------------

def test_the_largest_size_a_refusal_names_fits_and_one_more_does_not(drawn):
    nine = [OK_VIEW] * 9
    import re

    over = sdk("picture", bundle="out/forms", views=nine, size=1024, device="cpu", name="cap")["error"]
    maximum = re.search(r"largest square size .* is (\d+) px", over["next"])
    assert "a sheet holds 2,400,000 at most" in over["message"] and maximum
    size = int(maximum.group(1))
    assert "error" not in sdk("picture", bundle="out/forms", views=nine, size=size, device="cpu", name="cap")
    one_more = sdk("picture", bundle="out/forms", views=nine, size=size + 1, device="cpu", name="cap")["error"]
    assert "a sheet holds 2,400,000 at most" in one_more["message"] and f"is {size} px" in one_more["next"]
    # The default size leaves room: nine views of 384 px are well inside the cap.
    assert labelled.layout([[384, 384]] * 9, ["x"] * 9, "h")["size"] == [1176, 1276]
    with Image.open("out/forms/pictures/cap.png") as sheet:
        assert sheet.width * sheet.height <= 2_400_000
    # One view may be as large as a view may be.
    one = sdk("picture", bundle="out/forms", views=[{**OK_VIEW, "size": [1024, 1024]}], device="cpu", name="cap")
    assert one["views"][0]["size"] == [1024, 1024] and one["sheet_size"][0] * one["sheet_size"][1] <= 2_400_000


LONG_NAME = "g" + "x" * 63  # the longest name a group may have
LONG = ("from greenware import Asset, box\n\nPARAMS = {}\n\n\ndef build(p):\n    a = Asset('" + "a" * 64 + "')\n"
        f"    a.part(box(0.2, 0.2, 0.2), group='{LONG_NAME}', material='wood', at=(0.123456, 0.123456, 0.223456))\n"
        "    return a\n")


def test_the_mcp_answer_stays_under_8192_characters_at_the_caps(tmp_path, monkeypatch):
    """The worst cases the caps allow: nine views, the longest name for the asset, the group and the files, a
    per-view file each, coordinates at their longest, and the note a straight-down view carries. One case has the
    longest label an author may type; the other the longest label picture makes for itself, which is longer. The
    bundle is outside the working folder, so every path in the answer is an absolute one."""
    program = tmp_path / "ws" / "programs" / f"{'a' * 64}.gw.py"
    program.parent.mkdir(parents=True)
    program.write_text(LONG, encoding="utf-8", newline="\n")
    built = greenware.build(str(program), out=str(tmp_path / "ws" / "out"))
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    assert Path(built.bundle).is_absolute()
    far, name = 99999.123457, "n" * 64
    typed = [{"eye": [-far, -far, far], "target": [-far, -far, -far], "ortho_height": far, "size": [64, 64],
              "label": "W" * 80} for _ in range(9)]
    made = [{"at": LONG_NAME, "from": [-1.234e-05, -1.234e-05, 12345.67], "distance": 12345.67,
             "ortho_height": 12345.67, "size": [64, 64]} for _ in range(9)]
    # A camera given by its eye and target also gets a label longer than an author may type.
    plain = [{"eye": [-12345.67, -12345.67, 12345.67], "target": [-12345.67, -12345.67, -12345.67],
              "ortho_height": 12345.67, "size": [64, 64]} for _ in range(9)]
    lengths, labels = {}, {}
    for case, views in (("typed", typed), ("plain", plain), ("made", made)):
        body, images = mcp_with_images("picture", bundle=built.bundle, views=views, device="cpu", name=name, each=True)
        assert "error" not in body, body
        assert len(body["views"]) == 9 and all("note" in v and "file" in v for v in body["views"])
        assert Path(body["pictures"][0]).is_absolute() and len(images) == 1
        # What MCP sends is the result's own JSON, so this is the length a harness receives.
        sent = greenware.picture(built.bundle, views=views, device="cpu", name=name, each=True).model_dump_json()
        assert json.loads(sent) == body
        lengths[case], labels[case] = len(sent), body["views"][0]["label"]
        # The saved cameras draw again, followed or not: a label picture made is never refused for its length.
        for follow in (True, False):
            again = sdk("picture", bundle=built.bundle, cameras=body["cameras"], follow=follow, device="cpu", name=name,
                        each=True)
            assert again == body, (case, follow, again.get("error"))
    assert labels["typed"] == "W" * 80
    assert labels["plain"] == ("eye -1.235e+04 -1.235e+04 1.235e+04 > -1.235e+04 -1.235e+04 -1.235e+04, "
                               "ortho 1.235e+04 m") and len(labels["plain"]) > 80
    assert labels["made"] == f"{LONG_NAME} from -1.234e-05 -1.234e-05 1.235e+04 1.235e+04 m, ortho 1.235e+04 m"
    assert len(labels["made"]) > len(labels["plain"])
    assert max(lengths.values()) <= 8192, lengths
    print("the longest MCP answers at the caps:", lengths)


# --- Labels -------------------------------------------------------------------------------------------------

def test_a_label_keeps_every_character_underscores_and_digits_too(drawn):
    label = "lid_2 from front_right 1.5 m"
    result = sdk("picture", bundle="out/marks", views=[{**OK_VIEW, "label": label}], device="cpu", name="label")
    x0, _, x1, y1 = result["views"][0]["rectangle"]
    with Image.open(result["pictures"][0]) as sheet:
        strip = sheet.convert("RGB").crop((x0, y1, x1, y1 + 6 + labelled.LINE))

    def direct(text: str) -> Image.Image:
        image = Image.new("RGB", strip.size, labelled.BACKGROUND)
        ImageDraw.Draw(image).text((3, 4), text, font=ImageFont.load_default(size=labelled.FONT_PX), fill=labelled.TEXT)
        return image

    assert strip.tobytes() == direct(label).tobytes()
    # The comparison sees a dropped character: without its underscores, or without a digit, the strip differs.
    assert strip.tobytes() != direct(label.replace("_", " ")).tobytes()
    assert strip.tobytes() != direct(label.replace("2", "")).tobytes()
    assert len(np.unique(np.asarray(strip).reshape(-1, 3), axis=0)) > 4, "the label strip is blank"


def test_a_long_label_wraps_and_drops_nothing():
    for text, width in (("lid_hinge_left_2 from front_right 1.25 m, ortho 0.5556 m", 64),
                        ("a_very_long_group_name_with_no_space_at_all_0123456789", 90), ("short", 300), ("W" * 80, 58)):
        lines = labelled.wrapped(text, width)
        assert "".join(lines).replace(" ", "") == text.replace(" ", "")
        assert all(labelled.font().getlength(line) <= width for line in lines) and all(lines)
    plan = labelled.layout([[64, 64], [200, 100]], ["W" * 80, "b"], "asset   /   name   /   look-1")
    (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = plan["rectangles"]
    assert (ax1 - ax0, ay1 - ay0, bx1 - bx0, by1 - by0) == (64, 64, 200, 100) and bx0 >= ax1 and ay0 == by0
    # The sheet is tall enough for every line of the longest label in the row.
    assert plan["size"][1] >= max(ay1, by1) + len(plan["labels"][0]) * labelled.LINE


# --- A far level --------------------------------------------------------------------------------------------

def test_a_far_level_is_drawn_and_recorded(workspace):
    built = sdk("build", program="programs/potted.gw.py")
    assert len(built["levels"]) > 1
    view = [{"eye": [1.5, -2.0, 1.2], "target": [0.0, 0.0, 0.4]}]
    near = sdk("picture", bundle=built["bundle"], views=view, device="cpu", name="near")
    far = sdk("picture", bundle=built["bundle"], views=view, device="cpu", level=1, name="far")
    assert near["level"] == 0 and far["level"] == 1 and near["views"] == far["views"]
    assert json.loads(Path(far["cameras"]).read_text(encoding="utf-8"))["level"] == 1
    assert Path(near["pictures"][0]).read_bytes() != Path(far["pictures"][0]).read_bytes()
    refused = sdk("picture", bundle=built["bundle"], views=view, device="cpu", level=len(built["levels"]))["error"]
    assert f"its levels are 0 to {len(built['levels']) - 1}" in refused["message"]


def red_pixels(result: dict, index: int = 0) -> int:
    return int(marks(view_pixels(result, index))["red"].sum())


def test_the_far_level_shows_in_the_pixels_and_a_replay_draws_the_files_level(workspace):
    """Level 1 of this asset has no red block, so the level drawn is seen in the view's own pixels, not in the
    sheet's header. A replay draws the level its cameras file records, unless the call names a level."""
    write_programs(workspace, "layered")
    built = sdk("build", program="programs/layered.gw.py")
    assert [level["level"] for level in built["levels"]] == [0, 1]
    view = [{"eye": [1.2, -1.6, 1.1], "target": [0.0, 0.0, 0.3], "size": 160}]
    near = sdk("picture", bundle=built["bundle"], views=view, device="cpu", name="lv0")
    far = sdk("picture", bundle=built["bundle"], views=view, device="cpu", level=1, name="lv1")
    assert near["level"] == 0 and far["level"] == 1
    assert red_pixels(near) > 1000 and red_pixels(far) == 0, (red_pixels(near), red_pixels(far))

    # No level given: the file's level, drawn the same, and said so in the result and the new file.
    again = three_ways("picture", bundle=built["bundle"], cameras=far["cameras"], device="cpu", name="again")
    assert again["level"] == 1 and again["notes"] == [] and red_pixels(again) == 0
    assert np.array_equal(view_pixels(again, 0), view_pixels(far, 0))
    assert json.loads(Path(again["cameras"]).read_text(encoding="utf-8"))["level"] == 1
    # A level given: that level, with a note that it is not the file's.
    at0 = sdk("picture", bundle=built["bundle"], cameras=far["cameras"], level=0, device="cpu", name="at0")
    assert at0["level"] == 0 and red_pixels(at0) > 1000
    assert np.array_equal(view_pixels(at0, 0), view_pixels(near, 0))
    assert at0["notes"] == ["drawn at level 0, as this call asked; the cameras file was drawn at level 1"]
    # The bundle no longer has the file's level: refused, naming it, and a level given still draws.
    (workspace / "programs" / "layered.gw.py").write_text(
        PROGRAMS["layered"].replace("    a.levels(red_mark=drop(from_level=1))\n", ""), encoding="utf-8", newline="\n")
    assert len(sdk("build", program="programs/layered.gw.py")["levels"]) == 1
    gone = three_ways("picture", bundle=built["bundle"], cameras=far["cameras"], device="cpu")["error"]
    assert gone["code"] == "BAD_CAMERAS", gone
    assert gone["message"] == "the cameras file was drawn at level 1, and this bundle's levels are 0 to 0"
    assert "give level from 0 to 0" in gone["next"]
    assert "error" not in sdk("picture", bundle=built["bundle"], cameras=far["cameras"], level=0, device="cpu")


def test_a_part_a_far_level_leaves_out_is_named_in_the_note(workspace):
    write_programs(workspace, "layered")
    built = sdk("build", program="programs/layered.gw.py")
    views = [{"at": "red_mark", "from": "front", "fit": True, "size": 96}]
    assert sdk("picture", bundle=built["bundle"], views=views, device="cpu", name="lv0")["notes"] == []
    far = sdk("picture", bundle=built["bundle"], views=views, level=1, device="cpu", name="lv1")
    assert far["notes"] == ["view 1: the part it aims at covers no pixels: level 1 may leave it out, or it is hidden "
                            "behind other parts, or too small to see from here. Give level 0 to see it at full detail"]


# --- Close-ups of small parts, and notes ------------------------------------------------------------------

def cyan(pixels: np.ndarray) -> np.ndarray:
    r, g, b = (pixels[..., i].astype(int) for i in range(3))
    return (g > 60) & (b > 60) & (2 * r < g) & (2 * r < b)


@pytest.mark.parametrize("hall_m", [5, 20, 100])
def test_a_close_up_of_a_1_cm_part_draws_it_whatever_the_size_of_the_asset(workspace, hall_m):
    """The review's hall: a 1 cm bolt on the front of a hall 5, 20 or 100 m wide. Fitted, the bolt fills the frame,
    and its drawn outline is where its corners project, within a pixel. It was a grey wall at 20 m and more."""
    write_programs(workspace, "hall")
    built = sdk("build", program="programs/hall.gw.py", params={"size": hall_m})
    centre = np.array([0.0, -hall_m * 0.3 - 0.005, hall_m * 0.1])
    corners = camera.box_corners(centre - 0.005, centre + 0.005)
    views = [{"at": "bolt", "from": "front", "fit": True, "size": 160},
             {"at": "bolt", "from": "front_right", "fit": True, "size": [200, 150]},
             {"at": "bolt", "from": "front", "fit": True, "projection": "orthographic", "size": 160}]
    result = sdk("picture", bundle=built["bundle"], views=views, device="cpu", name="bolt")
    assert "error" not in result and result["notes"] == [], result
    for index, view in enumerate(result["views"]):
        # Near and far as the renderer works them out hold the whole bolt.
        floor = camera.box_corners([-12 * hall_m, -12 * hall_m, 0], [12 * hall_m, 12 * hall_m, 0])
        near, far = camera.planes(view, floor, [view["target"], *corners])
        depths = [camera.project(view, corner)[2] for corner in corners]
        assert near < min(depths) and max(depths) < far, (hall_m, index, near, min(depths))
        mask = cyan(view_pixels(result, index))
        rows, columns = np.nonzero(mask)
        assert mask.sum() > 0.25 * mask.size, (hall_m, view["label"], int(mask.sum()))
        xs, ys = zip(*[camera.project(view, corner)[:2] for corner in corners])
        found = (columns.min(), columns.max() + 1, rows.min(), rows.max() + 1)
        wanted = (min(xs), max(xs), min(ys), max(ys))
        assert all(abs(a - b) <= 1.0 for a, b in zip(found, wanted)), (hall_m, view["label"], found, wanted)


def test_a_view_that_shows_nothing_of_its_part_says_so_and_what_to_change(workspace):
    write_programs(workspace, "hall")
    built = sdk("build", program="programs/hall.gw.py", params={"size": 5})
    views = [{"at": "bolt", "from": "back", "distance": 10, "size": 96},     # behind the hall
             {"at": "bolt", "from": "front", "distance": 3000, "size": 64},  # far smaller than a pixel
             {"at": "hall", "from": "front", "distance": 1, "size": 96},     # the eye inside the hall
             {"at": "bolt", "from": "front", "fit": True, "size": 96}]       # seen: no note
    result = three_ways("picture", bundle=built["bundle"], views=views, device="cpu", name="unseen")
    assert "error" not in result, result
    hidden = ("the part it aims at covers no pixels: it is hidden behind other parts, or too small to see from here. "
              "Give a smaller distance, or fit: true, or another from")
    inside = ("the eye is inside the box of hall, so the view may show its inside or nothing of it: to see it from "
              "outside, give a larger distance, or fit: true")
    assert f"view 1: {hidden}" in result["notes"] and f"view 2: {hidden}" in result["notes"]
    assert f"view 3: {inside}" in result["notes"]
    assert not any(note.startswith("view 4:") for note in result["notes"]), result["notes"]
    assert int(cyan(view_pixels(result, 3)).sum()) > 2000 and int(cyan(view_pixels(result, 0)).sum()) == 0
    # A replay says it again, and the command line prints the notes.
    again = sdk("picture", bundle=built["bundle"], cameras=result["cameras"], device="cpu", name="unseen")
    assert again["notes"] == result["notes"]
    shown = subprocess.run([sys.executable, "-m", "greenware", "picture", "--bundle", built["bundle"], "--cameras",
                            result["cameras"], "--device", "cpu", "--name", "unseen"], capture_output=True, text=True,
                           encoding="utf-8")
    assert shown.returncode == 0 and f"note: view 1: {hidden}" in shown.stdout.splitlines(), shown


def test_a_vietnamese_label_is_drawn_and_a_character_no_font_has_is_named(drawn):
    vietnamese, unknown = "Ống khói", "\U00013000 mark"  # the second begins with an Egyptian hieroglyph
    if labelled.missing(vietnamese):
        pytest.skip("no font on this machine has Vietnamese marks; the note below still covers it")
    assert labelled.face_for(vietnamese) is not labelled.font()  # Pillow's own font has no Vietnamese marks
    assert labelled.missing(unknown) == ["\U00013000"]
    result = sdk("picture", bundle="out/marks", views=[{**OK_VIEW, "label": vietnamese, "size": 200},
                                                       {**OK_VIEW, "label": unknown, "size": 200}],
                 device="cpu", name="fonts")
    assert result["notes"] == ["view 2: the label has characters no font here can draw, shown as boxes: \U00013000"]
    x0, _, x1, y1 = result["views"][0]["rectangle"]
    with Image.open(result["pictures"][0]) as sheet:
        strip = sheet.convert("RGB").crop((x0, y1, x1, y1 + 6 + labelled.LINE))

    def direct(face) -> bytes:
        image = Image.new("RGB", strip.size, labelled.BACKGROUND)
        ImageDraw.Draw(image).text((3, 4), vietnamese, font=face, fill=labelled.TEXT)
        return image.tobytes()

    assert strip.tobytes() == direct(labelled.face_for(vietnamese)) != direct(labelled.font())


def test_the_size_refusal_gives_a_step_that_works_when_the_views_set_their_own_size(drawn):
    big = [{**OK_VIEW, "size": [1024, 1024]}] * 3
    refused = sdk("picture", bundle="out/forms", views=big, device="cpu", name="big")["error"]
    found = re.search(r"give each view a size of (\d+) or less", refused["next"])
    assert found, refused
    # size= does not change a view that sets its own size, as the step says.
    assert "error" in sdk("picture", bundle="out/forms", views=big, size=int(found.group(1)), device="cpu", name="big")
    done = sdk("picture", bundle="out/forms", views=[{**v, "size": int(found.group(1))} for v in big], device="cpu",
               name="big")
    assert "error" not in done, done
    # Views without their own size are told to give size=, which works.
    plain = sdk("picture", bundle="out/forms", views=[OK_VIEW] * 9, size=600, device="cpu", name="big")["error"]
    assert "give size 462 or less" in plain["next"] and "each view" not in plain["next"]


def test_from_the_front_the_assets_plus_x_side_is_on_the_pictures_right(drawn):
    """Worked by hand, not through camera.project, so a mirrored camera fails here. From the front the eye is on -Y,
    looking toward +Y: the red mark (x 0.6) is right of the picture's middle, the green (x -0.3) left of it, and the
    red (z 0.9) higher than the green (z 0.2)."""
    views = [{"eye": [0.15, -5.0, 0.8], "target": [0.15, 0.0, 0.8], "size": 200},
             {"at": "pink_mark", "from": "front", "distance": 4.0, "size": 200}]
    result = sdk("picture", bundle="out/marks", views=views, device="cpu", name="mirror")
    for index in (0, 1):
        found = marks(view_pixels(result, index))
        (rx, ry), (gx, gy) = centroid(found["red"]), centroid(found["green"])
        assert rx > 100 + 10 and gx < 100 - 10 and ry < gy, (index, (rx, ry), (gx, gy))


# --- A cameras file edited by hand ------------------------------------------------------------------------

FREE = ("device", "frames", "sheet")  # what was drawn, and how: written, and not read back


def key_paths(value, path=()):
    """Every key of every level of a cameras file, as a path: the keys of each dict, and the place of each item in
    a list of numbers or text."""
    if isinstance(value, dict):
        for key, inner in value.items():
            yield path + (key,)
            yield from key_paths(inner, path + (key,))
    elif isinstance(value, list):
        for i, inner in enumerate(value):
            if isinstance(inner, dict):
                yield from key_paths(inner, path + (i,))
            else:
                yield path + (i,)


def edited(saved: dict, path: tuple, how: str) -> dict:
    copy = json.loads(json.dumps(saved))
    *above, last = path
    holder = copy
    for step in above:
        holder = holder[step]
    if how == "removed":
        del holder[last]
    elif how == "null":
        holder[last] = None
    else:
        holder[last] = 12345 if isinstance(holder[last], str) else "x"
    return copy


def expected(path: tuple, how: str) -> str:
    """What a replay of the edited file must do: refuse it, accept it as it was, or treat the ask as an author's."""
    head = path[0]
    if head in FREE and len(path) > 1:
        return "same"
    if path == ("layout", "grid") and how == "null":
        return "same"  # a camera sheet without a grid saves null there
    if head == "views" and len(path) > 3 and path[2] == "device":
        return "same"
    if head == "views" and len(path) == 3 and path[2] in ("note", "file") and how == "removed":
        return "same"
    if head == "views" and len(path) == 4 and path[2] == "ask" and how == "removed":
        return "ask"
    return "refused"


def test_every_hand_edit_of_a_cameras_file_is_refused_or_harmless(drawn):
    """For every key of every level of a real cameras file: remove it, set it to null, give it the wrong kind of
    value. Each edit is refused as BAD_CAMERAS, naming the view and the key, with nothing written; or, where the
    value is not read back, draws the same views; or, for a key of the author's ask, does what that ask does as
    views. Nothing crashes."""
    asks_given = [{"at": "pink_mark", "from": "top", "fit": True},
                  {"eye": [2.6, -3.1, 1.9], "target": [0.1, 0.1, 0.8], "ortho_height": 2.0, "size": [96, 80],
                   "label": "o"}]
    first = sdk("picture", bundle="out/marks", views=asks_given, size=96, device="cpu", name="gen", each=True)
    assert "note" in first["views"][0] and "file" in first["views"][1]
    saved = json.loads(Path(first["cameras"]).read_text(encoding="utf-8"))
    folder = Path(first["folder"])
    paths = list(key_paths(saved))
    assert len(paths) > 60 and ("views", 0, "ask", "fit") in paths and ("views", 1, "gltf", "up", 2) in paths

    def plain(views):
        return [{k: v for k, v in view.items() if k != "file"} for view in views]

    counts = {"refused": 0, "same": 0, "ask": 0}
    for path in paths:
        for how in ("removed", "null", "wrong"):
            want = expected(path, how)
            target = folder / "edit.cameras.json"
            target.write_text(json.dumps(edited(saved, path, how)), encoding="utf-8")
            before = sorted(p.name for p in folder.iterdir())
            got = sdk("picture", bundle="out/marks", cameras=str(target), device="cpu", name="edited", each=True)
            counts[want] += 1
            if want == "refused":
                error = got.get("error")
                assert error and error["code"] == "BAD_CAMERAS", (path, how, got)
                named = [str(step) for step in path if isinstance(step, str)]
                where = f"views[{path[1]}]" if path[0] == "views" and len(path) > 1 else "cameras file"
                assert where in error["message"] and named[-1] in error["message"], (path, how, error)
                assert sorted(p.name for p in folder.iterdir()) == before, (path, how)
            elif want == "same":
                assert "error" not in got, (path, how, got)
                assert plain(got["views"]) == plain(first["views"]), (path, how)
            else:
                assert "error" in got or plain(got["views"]) in (plain(first["views"]), plain(sdk(
                    "picture", bundle="out/marks", views=[view["ask"] for view in edited(saved, path, how)["views"]],
                    size=96, device="cpu", name="fresh")["views"])), (path, how, got)
                if "error" in got:
                    assert got["error"]["code"] == "BAD_CAMERAS" and f"views[{path[1]}].ask" in got["error"]["message"]
    assert counts["refused"] > 150 and counts["same"] > 10 and counts["ask"] >= 6, counts


def test_a_bad_cameras_file_is_refused_the_same_way_on_all_three_routes(drawn):
    first = sdk("picture", bundle="out/marks", views=[OK_VIEW, {"at": "red_mark", "fit": True}], size=96, device="cpu",
                name="base3")
    saved = json.loads(Path(first["cameras"]).read_text(encoding="utf-8"))
    folder = Path(first["folder"])

    def change(edit):
        copy = json.loads(json.dumps(saved))
        edit(copy)
        return copy

    cases = [
        # (the edit, the message holds)
        (lambda s: s["views"][0].pop("size"), "the cameras file's views[0] lacks size, which picture writes there"),
        (lambda s: s.update(greenware="cameras-4"), "the cameras file is in the format cameras-4, and this Greenware "
                                                    "reads cameras-3"),
        (lambda s: s["views"][1].update(label="x" * 241), "the cameras file's views[1].label takes text of 1 to 240"),
        (lambda s: s["views"][0].update(colour="red"), "the cameras file's views[0] has the key 'colour', which picture "
                                                       "does not write"),
        (lambda s: s["views"][0]["gltf"].update(eye=[9.0, 9.0, 9.0]), "the cameras file's views[0].gltf is not the "
                                                                       "same camera as its eye, target and up"),
        (lambda s: s["views"][1].update(ask=[s["views"][1]["ask"]]), "the cameras file's views[1].ask takes a dict"),
        (lambda s: s["views"][1]["ask"].update(fit="yes"), "the cameras file's views[1].ask.fit takes true or false"),
    ]
    for edit, message in cases:
        target = folder / "bad.cameras.json"
        target.write_text(json.dumps(change(edit)), encoding="utf-8")
        before = sorted(p.name for p in folder.iterdir())
        error = three_ways("picture", bundle="out/marks", cameras=str(target), device="cpu", name="bad")["error"]
        assert error["code"] == "BAD_CAMERAS" and message in error["message"], (message, error)
        assert "Traceback" not in json.dumps(error) and sorted(p.name for p in folder.iterdir()) == before
    # Another bundle generation is not a fault: an edit and a build make one, and follow is for that.
    other = change(lambda s: s.update(bundle_generation="0" * 16))
    (folder / "other.cameras.json").write_text(json.dumps(other), encoding="utf-8")
    again = sdk("picture", bundle="out/marks", cameras=str(folder / "other.cameras.json"), device="cpu", name="base3")
    assert again["views"] == first["views"]
    assert again["notes"] == ["the bundle has changed since the cameras file was drawn: views aimed at a part look at "
                              "it where it is now, and views from an eye are as saved"]



def saved_three(name: str) -> tuple[dict, dict, Path]:
    """A cameras file of three views on the marks: an eye view, a view at a part, and an orthographic eye view.
    No view's ask sets a size, so the saved size is the one read back."""
    first = sdk("picture", bundle="out/marks", views=[OK_VIEW, {"at": "red_mark", "fit": True},
                                                      {**OK_VIEW, "ortho_height": 2.0}], size=96, device="cpu", name=name)
    assert "error" not in first, first
    return first, json.loads(Path(first["cameras"]).read_text(encoding="utf-8")), Path(first["folder"])


HUGE = 10 ** 400  # a whole number JSON can carry and no float can hold
NUMBER_EDITS = [
    # (view, key, value, the message holds, the next step holds)
    (0, "size", [200, 0], "views[0].size is 200 by 0 px; each side is from 64 to 1024 px", "from 64 to 1024 px"),
    (0, "size", [0, 200], "views[0].size is 0 by 200 px", "from 64 to 1024 px"),
    (1, "size", [0, 0], "views[1].size is 0 by 0 px", "from 64 to 1024 px"),
    (2, "size", [-5, 100], "views[2].size is -5 by 100 px", "from 64 to 1024 px"),
    (0, "size", [HUGE, 100], "views[0].size is 100000000... by 100 px", "from 64 to 1024 px"),
    (0, "size", [100.5, 100], "views[0].size takes [width, height] in whole pixels", "as picture wrote it"),
    (0, "fov_deg", 0, "views[0].fov_deg is 0; it is the vertical field of view in degrees", "from 1 to 170"),
    (0, "fov_deg", 500, "views[0].fov_deg is 500", "from 1 to 170"),
    (0, "fov_deg", float("nan"), "views[0].fov_deg takes a number", "as picture wrote it"),
    (0, "fov_deg", float("inf"), "views[0].fov_deg takes a number", "as picture wrote it"),
    (0, "fov_deg", HUGE, "views[0].fov_deg takes a number", "as picture wrote it"),
    (0, "fov_deg", "40", "views[0].fov_deg takes a number, and got the text '40'", "as picture wrote it"),
    (1, "fov_deg", 500, "views[1].fov_deg is 500", "from 1 to 170"),  # a followed view's saved camera is read too
    (2, "ortho_height", 0, "views[2].ortho_height is 0 m", "from 1e-06 to 100000 m"),
    (2, "ortho_height", 1e-9, "views[2].ortho_height is 1e-09 m", "from 1e-06 to 100000 m"),
    (2, "ortho_height", -1, "views[2].ortho_height is -1 m", "from 1e-06 to 100000 m"),
    (0, "eye", [0.0, 0.0, 0.5], "views[0]: the eye is at its target", "move the eye or the target apart"),
    (0, "eye", [HUGE, 0, 0], "views[0].eye takes three numbers", "as picture wrote it"),
    (0, "eye", [1e9, 0, 0], "views[0].eye reaches past 100000 m", "within 100000 m of the origin"),
    (0, "up", [0, 0, 0], "views[0].up is [0, 0, 0], which points nowhere", "leave up out"),
    (0, "up", [2.0, -3.0, 1.0], "views[0].up runs along the view", "give an up across the view"),
    (1, "up", [0, 0, 0], "views[1].up is [0, 0, 0], which points nowhere", "leave up out"),
]


@pytest.mark.parametrize("index, key, value, message, step", NUMBER_EDITS,
                         ids=[f"{e[0]}-{e[1]}-{str(e[2])[:12]}" for e in NUMBER_EDITS])
def test_a_bad_number_in_a_cameras_file_is_refused_the_same_three_ways(drawn, index, key, value, message, step):
    """Every number a saved view carries, given a value picture never writes: a refusal with a next step on the SDK,
    the command line and MCP, nothing written, never a traceback. A zero side crashed all three before."""
    _, saved, folder = saved_three("numbers")
    saved["views"][index][key] = value
    if key in ("eye", "target", "up"):  # the glTF block is the same camera: keep it so, so the number is what is read
        x, y, z = (v if isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) < 1e300 else 0.0
                   for v in saved["views"][index][key])
        saved["views"][index]["gltf"][key] = [x, z, -y]
    target = folder / "number.cameras.json"
    target.write_text(json.dumps(saved), encoding="utf-8")
    before = sorted(p.name for p in folder.iterdir())
    error = three_ways("picture", bundle="out/marks", cameras=str(target), device="cpu", name="number")["error"]
    assert error["code"] == "BAD_CAMERAS" and message in error["message"] and step in error["next"], error
    assert "Traceback" not in json.dumps(error) and sorted(p.name for p in folder.iterdir()) == before


ASK_NUMBERS = [
    # (one view, the message holds, the next step holds)
    ({**OK_VIEW, "size": 0}, "views[0].size is 0 by 0 px", "the smallest [64, 64]"),
    ({**OK_VIEW, "size": [200, 0]}, "views[0].size is 200 by 0 px", "the smallest [64, 64]"),
    ({**OK_VIEW, "size": HUGE}, "views[0].size is 100000000... by 100000000... px", "the largest size"),
    ({**OK_VIEW, "fov_deg": 0}, "views[0].fov_deg is 0", "from 1 to 170"),
    ({**OK_VIEW, "fov_deg": HUGE}, "views[0].fov_deg is not a finite number", "an ordinary number"),
    ({**OK_VIEW, "ortho_height": 1e-9}, "views[0].ortho_height is 1e-09 m", "from 1e-06 to 100000 m"),
    ({"at": "wide", "distance": 0}, "views[0].distance is 0 m", "a distance above 0"),
    ({"at": "wide", "distance": "4"}, "views[0].distance takes a number, and got the text '4'", '"distance": 4'),
    ({"at": "wide", "distance": " 2.5 "}, "views[0].distance takes a number", '"distance": 2.5'),
    ({"at": "wide", "distance": "far"}, "views[0].distance takes a number, and got the text 'far'", '"distance": 2'),
    ({**OK_VIEW, "ortho_height": "1.5"}, "views[0].ortho_height takes a number", '"ortho_height": 1.5'),
    ({"at": "wide", "from": "front", "distance": 99_999.9}, "views[0] puts the eye past 100000 m from the origin", "give a distance of"),
    ({**OK_VIEW, "eye": [HUGE, 0, 0]}, "views[0].eye holds a number that is not finite", "three ordinary numbers"),
    ({**OK_VIEW, "up": [0, 0, 0]}, "views[0].up is [0, 0, 0], which points nowhere", "leave up out"),
]


@pytest.mark.parametrize("view, message, step", ASK_NUMBERS, ids=[a[1][:40] for a in ASK_NUMBERS])
def test_a_bad_number_in_a_view_is_refused_the_same_three_ways(drawn, view, message, step):
    error = three_ways("picture", bundle="out/forms", views=[view], device="cpu", name="asked")["error"]
    assert error["code"] == "BAD_ARGUMENT" and message in error["message"] and step in error["next"], error
    if step.startswith('"'):  # the number to write ends the step: '"distance": 4' is not '"distance": 40'
        assert error["next"].endswith(step), error


def test_a_view_far_out_draws_and_its_cameras_file_reads_back(drawn):
    """The largest distance the refusal above names draws, and picture reads back the file it wrote, followed or
    not: no saved eye reaches past what an eye may be given."""
    far = {"at": "wide", "from": "front"}
    refused = sdk("picture", bundle="out/forms", views=[{**far, "distance": 99_999.9}], device="cpu")["error"]
    distance = float(re.search(r"give a distance of ([0-9]+) m", refused["next"]).group(1))
    first = sdk("picture", bundle="out/forms", views=[{**far, "distance": distance, "size": 64}], device="cpu",
                name="far_out")
    assert "error" not in first, first
    for follow in (True, False):
        assert "error" not in sdk("picture", bundle="out/forms", cameras=first["cameras"], follow=follow, device="cpu",
                                  name="far_out"), follow


def test_a_cameras_file_whose_at_is_not_text_is_told_the_bundles_names(drawn):
    _, saved, folder = saved_three("at_number")
    saved["views"][1]["ask"]["at"] = 123
    (folder / "at.cameras.json").write_text(json.dumps(saved), encoding="utf-8")
    error = three_ways("picture", bundle="out/marks", cameras=str(folder / "at.cameras.json"), device="cpu")["error"]
    assert error["code"] == "BAD_CAMERAS", error
    assert error["message"] == ("the cameras file's views[1].ask.at takes the name of a group or an attachment point, "
                                "as text, and got 123")
    assert "give at as a name in quotes" in error["next"]
    assert "The groups are red_mark, green_mark, pink_mark; the attachment points are none" in error["next"]


def test_a_cameras_file_saved_with_a_byte_order_mark_is_read(drawn):
    """Windows PowerShell 5.1's Set-Content -Encoding UTF8 writes one."""
    first, _, folder = saved_three("marked")
    text = Path(first["cameras"]).read_text(encoding="utf-8")
    (folder / "bom.cameras.json").write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    again = three_ways("picture", bundle="out/marks", cameras=str(folder / "bom.cameras.json"), device="cpu",
                       name="marked")
    assert "error" not in again and again["views"] == first["views"] and again["notes"] == first["notes"], again


def test_a_saved_view_of_a_part_that_is_gone_says_so_when_drawn_without_follow(workspace):
    write_programs(workspace, "mover")
    built = sdk("build", program="programs/mover.gw.py")
    first = sdk("picture", bundle=built["bundle"], views=[{"at": "bead", "from": "front", "distance": 2.0},
                                                          {"at": "base", "fit": True}], size=96, device="cpu", name="gone")
    (workspace / "programs" / "mover.gw.py").write_text(PROGRAMS["mover"].replace("group='bead'", "group='pearl'"),
                                                        encoding="utf-8", newline="\n")
    sdk("build", program="programs/mover.gw.py")
    kept = three_ways("picture", bundle=built["bundle"], cameras=first["cameras"], follow=False, device="cpu",
                      name="gone_kept")  # another name, so each route reads the first file
    assert "error" not in kept, kept
    assert ("view 1: it was aimed at bead, which this bundle no longer has; the saved camera shows where it was"
            in kept["notes"]), kept["notes"]
    assert not any(note.startswith("view 2:") for note in kept["notes"]), kept["notes"]


def test_sheet_given_a_corner_as_a_side_names_picture(drawn):
    error = three_ways("sheet", bundle="out/forms", sides=["front_right"])["error"]
    assert error["code"] == "BAD_ARGUMENT" and error["message"] == "invalid sides selection", error
    assert error["next"].startswith("choose from front, right, back, left, top, bottom. For a corner such as "
                                    "front_right, or a camera of your own, use picture"), error
    assert "greenware picture --bundle out/<asset> --views" in error["next"]
    # The step's call works as printed, with a group of the asset in place of <group>.
    step = error["next"].split("on the command line, ")[1]
    views = json.loads(re.search(r"--views '(.*)'$", step).group(1).replace("<group>", "wide"))
    assert "error" not in sdk("picture", bundle="out/forms", views=views, size=64, device="cpu", name="corner")
    # Another field's refusal is as before.
    assert "picture" not in sdk("sheet", bundle="out/forms", values=["absent"])["error"]["next"]


def test_the_saved_cameras_draw_the_same_picture_again_on_the_gpu(drawn):
    views = [{"at": "red_mark", "from": "front_right", "distance": 1.5}, DRAWN_VIEWS[1],
             {"at": "pink_mark", "from": "top", "fit": True, "projection": "orthographic", "size": [200, 160]}]
    first = sdk("picture", bundle="out/marks", views=views, device="gpu", name="gpu_replay", each=True)
    assert "error" not in first and first["device"]["type"] != "CPU", first
    folder = Path(first["folder"])
    before = {p.name: p.read_bytes() for p in folder.glob("gpu_replay.*")}
    for follow in (True, False):
        again = sdk("picture", bundle="out/marks", cameras=first["cameras"], follow=follow, device="gpu",
                    name="gpu_replay", each=True)
        assert again == first, follow
        assert {p.name: p.read_bytes() for p in folder.glob("gpu_replay.*")} == before, follow


# A hall whose front wall is orange, with the 1 cm cyan bolt on it: every pixel of a close view is bolt or wall.
PROGRAMS["orange_hall"] = PROGRAMS["hall"].replace("Asset('hall')", "Asset('orange_hall')").replace(
    "a.material('grey', base_color=(0.4, 0.4, 0.4)", "a.material('grey', base_color=(1.0, 0.45, 0.0)")


def orange(pixels: np.ndarray) -> np.ndarray:
    r, g, b = (pixels[..., i].astype(int) for i in range(3))
    return (r > 60) & (r > g + 20) & (g > b + 10)


def test_the_nearest_surface_in_the_frame_is_found_however_large_its_triangles():
    view = view_of((0, -30.04, 10), (0, 0, 10), size=(128, 128), fov_deg=40.0)
    square = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    wall = square * [50, 0, 10] + [0, -30, 10]  # 100 m wide, 4 cm ahead: its corners are 50 m off
    assert camera.nearest_depth(view, wall, faces, 1.0) == pytest.approx(0.04)
    assert camera.nearest_depth(view, wall, faces, 0.03) is None  # no nearer than asked
    assert camera.nearest_depth(view, wall - [0, 1, 0], faces, 1.0) is None  # behind the eye
    beside = square * [0.005, 0, 0.005] + [-1.0, -30.03, 10]  # 1 cm ahead and 1 m to the side: out of the frame
    assert camera.nearest_depth(view, beside, faces, 1.0) is None
    # A floor 1 cm under the eye shows at the frame's bottom edge, first where the edge's rays meet it.
    floor = square[:, [0, 2, 1]] * [50, 60, 0] + [0, 0, 9.99]
    assert camera.nearest_depth(view, floor, faces, 1.0) == pytest.approx(0.01 / math.tan(math.radians(20)))
    # Near comes in only when that surface is nearer than the near plane would be: other views keep theirs.
    far_corners = camera.box_corners([-50, -30, 0], [50, 30, 20])
    plain = camera.planes(view, far_corners)
    assert camera.planes(view, far_corners, nearest=plain[0] * 1.01) == plain
    assert plain[0] > 0.005 and camera.planes(view, far_corners, nearest=0.005) == (0.0025, plain[1])
    assert camera.planes(view, far_corners, nearest=0.00001) == (camera.MIN_NEAR_M, plain[1])


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize("hall_m", [20, 100])
def test_a_close_eye_on_a_large_asset_draws_what_is_in_front_of_it(workspace, hall_m, device):
    """Hall view with the eye 3, 2, 1.5, 1 and 0.7 cm in front of the 1 cm bolt, aimed past it at the
    hall's middle, and once at the bolt. Before, near was set from the asset's size, and the bolt and the wall were
    cut away: sky and ground. Now the bolt's face is drawn where its corners project, and the wall fills the rest."""
    write_programs(workspace, "orange_hall")
    built = sdk("build", program="programs/orange_hall.gw.py", params={"size": hall_m})
    face = -hall_m * 0.3 - 0.01  # the bolt's front face; the wall's is 1 cm behind it
    gaps = [0.03, 0.02, 0.015, 0.01, 0.007, 0.007]
    views = [{"eye": [0, face - gap, hall_m * 0.1], "target": [0, 0, hall_m * 0.1], "size": 128} for gap in gaps]
    views[-1]["target"] = [0, face + 0.005, hall_m * 0.1]  # the same eye, aimed at the bolt
    result = sdk("picture", bundle=built["bundle"], views=views, device=device, name="close")
    assert "error" not in result and result["notes"] == [], result
    assert (result["device"]["type"] == "CPU") == (device == "cpu")
    corners = [[x, face, hall_m * 0.1 + z] for x in (-0.005, 0.005) for z in (-0.005, 0.005)]
    for index, view in enumerate(result["views"]):
        pixels = view_pixels(result, index)
        bolt, wall = cyan(pixels), orange(pixels)
        xs, ys = zip(*[camera.project(view, corner)[:2] for corner in corners])
        x0, x1, y0, y1 = (max(min(xs), 0), min(max(xs), 128), max(min(ys), 0), min(max(ys), 128))
        edge = 2 * ((x1 - x0) + (y1 - y0)) if (x1 - x0) < 128 else 0  # pixels the outline cuts
        assert abs(int(bolt.sum()) - (x1 - x0) * (y1 - y0)) <= edge + 1, (hall_m, index, int(bolt.sum()), (x0, x1))
        if edge:
            rows, columns = np.nonzero(bolt)
            found = (columns.min(), columns.max() + 1, rows.min(), rows.max() + 1)
            assert all(abs(a - b) <= 1.0 for a, b in zip(found, (x0, x1, y0, y1))), (hall_m, index, found)
        assert int(bolt.sum() + wall.sum()) >= 128 * 128 - edge, (hall_m, index, int(bolt.sum()), int(wall.sum()))


def test_a_surface_nearer_than_the_picture_draws_is_named_in_a_note(workspace):
    """An eye 0.05 mm from the bolt is nearer than the 0.1 mm a picture draws: the bolt is cut away, and the note
    says so, and that far surfaces may show through each other with the near plane that close."""
    write_programs(workspace, "orange_hall")
    built = sdk("build", program="programs/orange_hall.gw.py", params={"size": 100})
    face = -30.01
    views = [{"eye": [0, face - 0.00005, 10], "target": [0, 0, 10], "size": 128},
             {"eye": [0, face - 0.01, 10], "target": [0, 0, 10], "size": 128}]
    result = three_ways("picture", bundle=built["bundle"], views=views, device="cpu", name="touching")
    assert "error" not in result, result
    assert ("view 1: a surface in the frame is 0.05 mm from the eye, nearer than the 0.1 mm a picture draws: it is "
            "cut away, and what is behind it shows. Stand the eye farther from it") in result["notes"], result["notes"]
    assert any(note.startswith("view 1: the near plane is 0.1 mm from the eye, so ") and "may show through each other"
               in note for note in result["notes"]), result["notes"]
    assert not any(note.startswith("view 2:") for note in result["notes"]), result["notes"]


def test_eye_on_either_side_of_a_rounded_face_names_the_part(workspace):
    write_programs(workspace, "orange_hall")
    built = sdk("build", program="programs/orange_hall.gw.py", params={"size": 100})
    views = [{"eye": [0, -30.01 + delta, 10], "target": [0, 0, 10], "size": 96}
             for delta in (-0.000001, 0, 0.000001, -0.01)]
    result = three_ways("picture", bundle=built["bundle"], views=views, device="cpu")
    assert [view["eye"][1] for view in result["views"][:3]] == [-30.010001, -30.01, -30.009999]
    for index in (1, 2, 3):
        assert any(note.startswith(f"view {index}:") and "face" in note and "bolt" in note for note in result["notes"])
    assert not any(note.startswith("view 4:") for note in result["notes"])


def test_near_face_notes_show_a_short_sample_per_view():
    from greenware.ops.picture import _notes

    names = [f"group_{i:02d}".ljust(64, "x") for i in range(18)]
    bounds = ((0, 0, 0), (1, 1, 1))
    view = {"eye": [0, 0.5, 0.5], "label": "face"}
    single = asks.Places(groups={names[0]: bounds})
    assert _notes(view, single, None) == [
        f"the eye is on or near a face of the box of {names[0]}. A surface there can be cut away. "
        "Move the camera farther outside the box"
    ]
    shared = asks.Places(groups=dict.fromkeys(names, bounds))
    notes = [f"view {i}: {note}" for i in range(1, asks.MAX_VIEWS + 1) for note in _notes(view, shared, None)]
    assert len(notes) == asks.MAX_VIEWS
    assert len(json.dumps(notes)) < 4_000
    for note in notes:
        assert all(name in note for name in names[:4])
        assert all(name not in note for name in names[4:])
        assert "and 14 more" in note
        assert "Move the camera farther outside the box" in note


def test_the_far_surfaces_note_is_given_only_when_near_was_pulled_in():
    """A narrow lens at a large size has a coarse depth buffer for its pixels with the usual near plane too: standing
    back would not help, so no note. With near pulled in to 0.1 mm, the same numbers give the note."""
    from greenware.ops.picture import _depth_notes

    view = view_of((2.0, -2.0, 2.0), (0.1, 0.1, 1.4), size=(1024, 1024), fov_deg=2.0)
    far = 71.4
    usual = far * camera.PLANE_RATIO
    drawn = {"near": usual, "far": far, "nearest": None, "depth_step": [5.08, camera.depth_step(usual, far, 5.08)]}
    assert drawn["depth_step"][1] > 5.08 * 2 * math.tan(math.radians(1.0)) / 1024  # coarser than a pixel there
    assert _depth_notes(view, drawn) == []
    pulled = {**drawn, "near": camera.MIN_NEAR_M, "depth_step": [5.08, camera.depth_step(camera.MIN_NEAR_M, far, 5.08)]}
    (note,) = _depth_notes(view, pulled)
    assert note.startswith("the near plane is 0.1 mm from the eye, so 5.08 m away, surfaces closer together than ")


def test_a_huge_size_for_every_view_is_refused_in_short_words_the_same_three_ways(drawn):
    error = three_ways("picture", bundle="out/forms", views=[OK_VIEW], size=HUGE, device="cpu")["error"]
    assert error["message"] == "size is 100000000... px; a view's side is from 64 to 1024 px", error
