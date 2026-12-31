"""Blender repeats a mesh with nodes that stay editable, and exports the copies."""
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from greenware.bundle.read import accessor, parse_glb
from greenware.bundle.runtime import pack_glb
from greenware.matrix.engines import engine_path

pytestmark = [pytest.mark.engine, pytest.mark.blender]
TOOL = Path(__file__).resolve().parents[2] / "tools/blender_array.py"
EDIT = """
import bpy
thing = next(o for o in bpy.context.scene.objects if o.type == "MESH")
modifier, = thing.modifiers
copies = modifier.node_group.interface.items_tree["Copies"].identifier
modifier.properties.inputs[copies]["value"] = 3
thing.update_tag()
bpy.context.view_layer.update()
shown = thing.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
assert len(shown.polygons) == 3 * len(thing.data.polygons), len(shown.polygons)
"""


def test_copies_are_spaced_in_metres_and_stay_editable(tmp_path):
    def blender(*args, refused=None):
        done = subprocess.run([str(engine_path("blender")), "--background", "--factory-startup", "--python-exit-code",
                               "1", *map(str, args)], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=120)
        log = done.stdout + done.stderr
        assert (done.returncode != 0 and refused in log) if refused else done.returncode == 0, log

    # One triangle in the glTF frame, on a node that doubles it: 0.2 m wide and 0.4 m tall in the world.
    data = struct.pack("<9f", 0, 0, 0, .1, 0, 0, 0, .2, 0)
    (tmp_path / "tile.glb").write_bytes(pack_glb({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "scale": [2, 2, 2]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}], "buffers": [{"byteLength": len(data)}],
        "bufferViews": [{"buffer": 0, "byteLength": len(data)}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0],
                       "max": [.1, .2, 0]}]}, data))
    ask = ["--python", TOOL, "--", "tile.glb", "row", "--count", "4", "--offset", ".5", "0", "1"]
    blender(*ask)
    doc, binary = parse_glb((tmp_path / "row/array.glb").read_bytes())
    prim, = doc["meshes"][0]["primitives"]
    points = accessor(doc, binary, prim["attributes"]["POSITION"])
    if "indices" in prim:
        points = points[accessor(doc, binary, prim["indices"])]
    tile = np.array([[0, 0, 0], [.2, 0, 0], [0, .4, 0]])
    want = np.concatenate([tile + [.5 * i, 1. * i, 0] for i in range(4)])  # up is +Y in the file
    found, expected = (np.unique(p.astype(float).round(4) + 0., axis=0) for p in (points, want))
    np.testing.assert_allclose(found, expected, atol=1e-4)
    (tmp_path / "edit.py").write_text(EDIT, encoding="utf-8")
    blender("row/array.blend", "--python", "edit.py")
    blender(*ask, refused="out must be a new folder")
