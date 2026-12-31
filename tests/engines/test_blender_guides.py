"""Guides go into a Blender scene, are edited there and come back, in Blender itself."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from greenware import geom
from greenware.matrix.engines import engine_path

pytestmark = [pytest.mark.engine, pytest.mark.blender]
BRIDGE = Path(__file__).resolve().parents[2] / "tools/blender_guides.py"
EDIT = """
import bpy
blade = bpy.data.objects["blade"]
blade.location, blade.scale = (1, 2, 3), (2, 1, .5)
knot = blade.data.splines[0].bezier_points[0]
knot.handle_right_type = "FREE"
knot.handle_right = (0, .2, .3)
bpy.ops.mesh.primitive_cube_add()
bpy.ops.wm.save_as_mainfile(filepath={path!r})
"""


def test_guides_are_drawn_edited_and_read_back(tmp_path):
    def blender(*args, refused=None):
        done = subprocess.run([str(engine_path("blender")), "--background", "--factory-startup", "--python-exit-code",
                               "1", *map(str, args)], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=120)
        log = done.stdout + done.stderr
        assert (done.returncode != 0 and refused in log) if refused else done.returncode == 0, log

    controls, scene, edited, out = (tmp_path / name for name in ("controls.json", "leaf.blend", "my edit.blend",
                                                                 "out.json"))
    controls.write_text(json.dumps({"blade": [[0, 0, 0], [.1, 0, .5], [.3, 0, .8]], "stem": [[0, 0, 0], [0, 0, 1]]}))
    export = ["--python", BRIDGE, "--", "--resolution", "8", "--out", out]
    blender(*export, "--controls", controls, "--blend", scene)
    first, saved = out.read_bytes(), scene.read_bytes()
    drawn = json.loads(first)
    assert {name: len(points) for name, points in drawn.items()} == {"blade": 17, "stem": 9}
    np.testing.assert_allclose(np.array(drawn["blade"])[[0, 8, 16]], [[0, 0, 0], [.1, 0, .5], [.3, 0, .8]], atol=1e-6)
    blender(scene, *export)
    assert out.read_bytes() == first
    blender(*export, "--controls", controls, "--blend", scene, refused="--blend must be a new .blend file")
    assert out.read_bytes() == first and scene.read_bytes() == saved

    (tmp_path / "edit.py").write_text(EDIT.format(path=str(edited)), encoding="utf-8")
    blender(scene, "--python", tmp_path / "edit.py")
    blender(edited, *export)
    moved = {name: np.array(points) for name, points in json.loads(out.read_bytes()).items()}
    np.testing.assert_allclose(moved["blade"][[0, 8, 16]], [[1, 2, 3], [1.2, 2, 3.25], [1.6, 2, 3.4]], atol=1e-6)
    # Halfway between the first two knots: (P0 + 3 P1 + 3 P2 + P3) / 8, whose y comes from the moved handle alone.
    assert moved["blade"][4, 1] == pytest.approx(2 + 3 * .2 / 8, abs=1e-6)
    np.testing.assert_array_equal(moved["stem"], drawn["stem"])
    path = geom.resample_guide(moved["blade"], 37)
    assert geom.ribbon_guide(path, [0, -1, 0], half_width=.01)[1].shape == (72, 3)

    before = out.read_bytes()
    loop = "import bpy; bpy.data.objects['blade'].data.splines[0].use_cyclic_u = True"
    blender(edited, "--python-expr", loop, *export, refused="needs one open Bezier spline")
    assert out.read_bytes() == before
