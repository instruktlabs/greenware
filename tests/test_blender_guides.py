"""Opt in with GREENWARE_BLENDER pointing to the Blender executable."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from greenware.geom.guides import read_guides, ribbon_guide

BLENDER = os.environ.get("GREENWARE_BLENDER")
SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "blender_guides.py"


@pytest.mark.skipif(not BLENDER, reason="set GREENWARE_BLENDER to run the artist round trip")
def test_artist_round_trip(tmp_path):
    def run(*args, error=None):
        result = subprocess.run(
            [BLENDER, "--background", "--factory-startup", "--disable-autoexec",
             "--python-exit-code", "1", *args],
            cwd=tmp_path, capture_output=True, timeout=90, text=True, encoding="utf-8", errors="replace",
        )
        log = result.stdout + result.stderr
        if error:
            assert result.returncode != 0 and error in log, log
        else:
            assert result.returncode == 0, log

    controls = tmp_path / "controls.json"
    blend = tmp_path / "leaf.blend"
    edited = tmp_path / "leaf edited.blend"
    output = tmp_path / "sample.json"
    controls.write_text(json.dumps({"blade": [[0, 0, 0], [.1, 0, .5], [.3, 0, .8]],
                                    "stem": [[0, 0, 0], [0, 0, 1]]}))
    export = ["--python", SCRIPT, "--", "--resolution", "8", "--out", output]
    run(*export, "--controls", controls, "--blend", blend)
    first = output.read_bytes()
    scene = blend.read_bytes()
    assert len(json.loads(first)["blade"]) == 17
    run(blend, *export)
    assert first == output.read_bytes()
    run(*export, "--controls", controls, "--blend", blend, error="Choose a new .blend")
    assert first == output.read_bytes() and scene == blend.read_bytes()

    # Simulate Edit Mode and Object Mode edits, then reopen the saved scene.
    edit = tmp_path / "edit.py"
    edit.write_text(f"""
import bpy
obj = bpy.data.objects['blade']
obj.location = (1., 2., 3.)
obj.scale = (2., 1., .5)
knot = obj.data.splines[0].bezier_points[0]
knot.handle_right_type = 'FREE'
knot.handle_right = (0., .2, .3)
bpy.ops.mesh.primitive_cube_add()
bpy.ops.wm.save_as_mainfile(filepath={str(edited)!r})
""", encoding="utf-8")
    run(blend, "--python", edit, *export)
    second = output.read_bytes()
    assert first != second and blend.read_bytes() == scene
    run(edited, *export)
    assert second == output.read_bytes()
    paths = read_guides(output, samples=37)
    assert set(paths) == {"blade", "stem"}
    np.testing.assert_allclose(paths["blade"][[0, -1]], [[1, 2, 3], [1.6, 2, 3.4]], atol=1.e-6)
    assert paths["blade"][:, 1].max() > 2.05
    assert json.loads(first)["stem"] == json.loads(second)["stem"]
    assert ribbon_guide(paths["blade"], [0, -1, 0], half_width=.01)[1].shape == (72, 3)

    cyclic = "import bpy; bpy.data.objects['blade'].data.splines[0].use_cyclic_u=True"
    run(edited, "--python-expr", cyclic, *export, error="needs one open Bezier spline")
    assert second == output.read_bytes()
