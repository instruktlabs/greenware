"""Optional static design round trip. All external tools must already be local."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from greenware import build, readback
from greenware.optimize import optimize

TOOLS = Path(__file__).resolve().parents[1]/"tools"
ROOT = os.environ.get("GREENWARE_GLTF_TOOLS")
BLENDER = os.environ.get("GREENWARE_BLENDER")
pytestmark = pytest.mark.skipif(not ROOT, reason="Set GREENWARE_GLTF_TOOLS to a prepared npm prefix")


def bridge(path, *options, check=True):
    result = subprocess.run(["node", TOOLS/"glb_bridge.mjs", ROOT, path, *options], timeout=60,
                            capture_output=True, check=check)
    return json.loads(result.stdout) if check else result


def panel(tmp_path):
    raw = tmp_path/"panel.glb"
    subprocess.run(["node", Path(ROOT)/"node_modules/sculta-3d/bin/sculta.mjs", "eval", "--strict",
                    "--unit", "m", "--out", raw, TOOLS/"vent.sculta"], check=True, timeout=60)
    return raw


def round_trip(source, dest, count):
    assert bridge(source, dest, "panels")["parts"] == 1
    assert bridge(source, dest, "panels", check=False).returncode != 0
    result = build(program=str(dest/"panels.gw.py"), out=str(dest.parent/"delivery"), pictures=False)
    part, = readback.read(result.bundle).parts
    np.testing.assert_allclose(np.ptp(part.positions, axis=0), [.48+(count-1)*.54, .32, .024], atol=1.e-6)
    assert len(part.indices) == 640*count
    mesh = Path(result.bundle)/"panels.glb"
    out = dest.parent/"optimized"
    optimize(result.bundle, str(out), profile="exact", omit_test=True)
    before, after = [bridge(path, "--inspect") for path in (mesh, out/"panels.glb")]
    assert before["geometry"] == after["geometry"] and before["streams"] == after["streams"]
    assert after["errors"] == after["warnings"] == 0 and after["bytes"] < before["bytes"]
    assert after["extensions"] == ["EXT_meshopt_compression"]


def test_external_design_and_meshopt(tmp_path):
    source = panel(tmp_path)
    assert bridge(source, tmp_path/"unsafe", "bad name", check=False).returncode != 0
    assert not (tmp_path/"unsafe").exists()
    round_trip(source, tmp_path/"program", 1)


@pytest.mark.skipif(not BLENDER, reason="Set GREENWARE_BLENDER for the Geometry Nodes round trip")
def test_blender_repetition_and_reopen(tmp_path):
    source = panel(tmp_path)
    output = tmp_path/"array"
    blender = [BLENDER, "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1"]
    subprocess.run([*blender, "--python", TOOLS/"blender_array.py", "--", source, output, "--count", "6",
                    "--offset", ".54", "0", "0"], check=True, timeout=90)
    inspect = """import bpy
obj = next(o for o in bpy.context.scene.objects if o.type == "MESH")
modifier = obj.modifiers[0]
group = modifier.node_group
assert modifier.type == "NODES" and len(group.nodes) == 5
modifier.properties.inputs[group.interface.items_tree["Copies"].identifier]["value"] = 3
obj.update_tag()
bpy.context.view_layer.update()
evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
assert len(evaluated.data.polygons) == 3*len(obj.data.polygons)
"""
    subprocess.run([*blender, output/"array.blend", "--python-expr", inspect], check=True, timeout=90)
    round_trip(output/"array.glb", tmp_path/"program", 6)
