"""Round-trip a skeletal performance and two standard glTF shape channels."""

import numpy as np
import pytest

from greenware.bundle.read import parse_glb
from greenware.bundle.runtime import pack_glb
from greenware.errors import GreenwareError
from greenware.motion.interchange import animated_glb, bind_rig, performance, read_performance
from greenware.motion.morphs import morphed_glb


def panel():
    p = np.eye(3, dtype="<f4")
    mesh = {"primitives": [{"attributes": {"POSITION": 0}}]}
    source = pack_glb({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": p.nbytes}],
        "bufferViews": [{"buffer": 0, "byteLength": p.nbytes}],
        "accessors": [{"type": "VEC3", "componentType": 5126, "count": 3, "bufferView": 0}],
        "meshes": [mesh],
        "nodes": [{"name": "joint", "children": [1]}, {"name": "panel", "mesh": 0}],
        "skins": [{"joints": [0]}],
    }, p.tobytes())
    tracks = {"crease": [0., .3, .75], "release": [1., .8, .2]}
    rig = bind_rig(source, asset="signal", revision="1", rest_pose="flat",
                   roles={"root": "joint"}, controls=list(tracks))
    xyz = [[0., 0., t / 3] for t in range(3)]
    take = performance(rig, "Raise", rotations={"joint": [[0., 0., 0., 1.]] * 3},
                       translations={"joint": xyz}, center=xyz, controls=tracks)
    # Animation control order may differ from the authored shape order.
    shapes = {"release": [{"POSITION": -.1 * p}], "crease": [{"POSITION": .1 * p}]}
    return morphed_glb(animated_glb(source, take), node="panel", targets=shapes,
                       times=take.times, clip=take.name, tracks=tracks), take


def test_shape_channel_uses_its_names():
    glb, take = panel()
    restored = read_performance(glb, "Raise")
    assert restored.at(1)["controls"] == take.at(1)["controls"]
    assert restored.rig == take.rig
    np.testing.assert_allclose(restored.translations["joint"], take.translations["joint"])


@pytest.mark.parametrize("change", ["count", "target", "name", "extra", "weight", "clock", "step", "node"])
def test_reject_disagreement(change):
    glb, _ = panel()
    d, b = parse_glb(glb)
    clip = d["animations"][0]
    s = clip["samplers"][-1]
    mesh = d["meshes"][0]
    if change == "count":
        mesh["primitives"][0]["targets"].pop()
    if change == "target":
        mesh["extras"]["targetNames"].reverse()
    if change == "name":
        mesh["extras"]["targetNames"][0] = "other"
    if change == "extra":
        clip["extras"]["greenware"]["controls"]["release"][1] *= .9
    if change == "weight":
        b = bytearray(b)
        v = d["accessors"][s["output"]]["bufferView"]
        at = d["bufferViews"][v].get("byteOffset", 0)
        b[at:at+4] = bytes(4)
    if change == "clock":
        s["input"] = 0
    if change == "step":
        s["interpolation"] = "STEP"
    if change == "node":
        clip["channels"][-1]["target"]["node"] = -1
    with pytest.raises(GreenwareError):
        read_performance(pack_glb(d, bytes(b)), "Raise")
