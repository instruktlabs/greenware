"""Headless Blender check of curve families, taper, masks and offset bake."""
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_fields as gn


def link(data):
    obj = bpy.data.objects.new("Study", data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def check():
    c = bpy.data.curves.new("Cable", "CURVE")
    c.dimensions = "3D"
    line = c.splines.new("POLY")
    line.points.add(2)
    for p, xyz in zip(line.points, [(0, 0, 0), (.1, 0, .3), (0, .1, .6)]):
        p.co = (*xyz, 1.)
    cable = link(c)
    gn.attach(cable, gn.guide_family(), Strands=5, Spread=.04)
    gn.attach(cable, gn.tapered_sweep(), Stations=24, Sides=8, **{"Tip ratio": .2})
    bpy.context.view_layer.update()
    ob = cable.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = ob.to_mesh()
    try:
        v = np.array([p.co[:] for p in mesh.vertices]).reshape(5, 24, 8, 3)
        d = np.linalg.norm(v[:, :, 0] - v[:, :, 4], axis=2)
        np.testing.assert_allclose(d[:, -1] / d[:, 0], .2, atol=.001)
        centers = v.mean(axis=2)
        assert abs(centers[:, 0]).max() < 1.e-6
        assert np.linalg.norm(centers[-1, -1] - centers[0, -1]) > .03
    finally:
        ob.to_mesh_clear()

    plate = bpy.data.meshes.new("Plate")
    plate.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (.5, .5, .1)],
                      [], [(i, (i+1) % 4, 4) for i in range(4)])
    plate.attributes.new("influence", "FLOAT", "POINT").data[4].value = 1.
    obj = link(plate)
    gn.attach(obj, gn.masked_fairing(), Strength=.6)
    delta = gn.bake_offset(obj)
    assert not delta[:4].any()
    assert -.1 < delta[4, 2] < 0.
    obj.modifiers.new("Break correspondence", "SUBSURF")
    try:
        gn.bake_offset(obj)
    except ValueError:
        pass
    else:
        raise AssertionError("Topology change escaped the bake guard")
    print("Curve family, sweep, mask, offset and topology checks passed")


if __name__ == "__main__":
    check()
