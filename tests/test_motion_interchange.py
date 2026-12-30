"""Portable animation contract, including a nonhuman rigid linkage."""
import json

import numpy as np
import pytest

from greenware.bundle.read import parse_glb
from greenware.bundle.runtime import pack_glb
from greenware.motion.interchange import Performance, Rig, animated_glb, bind_rig, performance, read_performance


def fixture():
    # Only structural fields touched by the motion writer are needed here.
    doc = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": 4}],
           "nodes": [{"children": [2]}, {"name": "lens", "translation": [0, 2, 0]},
                     {"name": "pod", "children": [3]}, {"name": "pivot", "children": [1]}],
           "skins": [{"joints": [1, 3, 2]}],
           "materials": [{"name": "case", "pbrMetallicRoughness": {"roughnessFactor": .84}}],
           "meshes": [{"primitives": [{"targets": [{"POSITION": 0}]}]}]}
    return pack_glb(doc, b"ABCD")


def rig(source):
    return bind_rig(source, asset="camera", revision="edit-4", rest_pose="parked",
                    roles={"root": "pod", "optics": "lens"}, controls=["iris"],
                    helpers={"stabilizer": "pivot"}, lod=1, provenance={"created": "local"})


def performance_demo():
    points = np.arange(5)[:, None] * np.array([[0., 2., -1.]])/60
    turns = np.tile([0., 0., 0., 1.], (len(points), 1))
    turns[2] *= -1
    return performance(rig(fixture()), "Dive", rotations={"pod": turns, "pivot": turns},
                       translations={"pod": points}, center=points, controls={"iris": [0., .25, .1, .3, 1.]},
                       contacts={"rail": [1, .5, 0, 0, 0]}, phase=[.1, .2, None, None, None],
                       events=[{"tick": 2, "kind": "detach"}, {"tick": 2, "kind": "begin"}])


def test_program_glb_json_roundtrip():
    original = fixture()
    p = performance_demo()
    assert isinstance(Rig.model_validate_json(p.rig.model_dump_json()), Rig)
    assert Performance.model_validate_json(p.model_dump_json()) == p
    doc = json.loads(p.model_dump_json())
    assert doc["schema"] == "greenware.motion/1"
    assert doc["rig"]["schema"] == "greenware.rig/1"
    np.testing.assert_allclose(p.velocity, [[0., 2., -1.]]*5)
    assert p.at(2)["rotations"]["pod"] == [0., 0., 0., 1.]
    assert p.at(2)["phase"] is None
    assert [e["kind"] for e in p.at(2)["events"]] == ["detach", "begin"]
    assert p.at(3)["events"] == []
    glb = animated_glb(original, p)
    assert animated_glb(original, p) == glb
    restored = read_performance(glb, p.name)
    assert restored.rig == p.rig
    assert restored.events == p.events
    np.testing.assert_allclose(restored.translations["pod"], p.translations["pod"])
    assert restored.contacts == p.contacts and restored.controls == p.controls
    d, binary = parse_glb(glb)
    old, first = parse_glb(original)
    assert binary.startswith(first)
    for k in ("nodes", "skins", "meshes", "materials"):
        assert d[k] == old[k]
    assert [c["target"]["node"] for c in d["animations"][0]["channels"]] == [3, 2, 2]


@pytest.mark.parametrize("tick", [-1, 5, True, 1.75])
def test_fixed_clock(tick):
    with pytest.raises(ValueError):
        performance_demo().at(tick)


@pytest.mark.parametrize("where,value", [
    ("schema", "greenware.motion/2"), ("hz", 0), ("hz", 60.5), ("hz", True), ("contacts", {"rail": [1.14]*5}),
    ("contacts", {"rail": [1]*4}), ("phase", [-.01]*5), ("center", [[0., 0., np.nan]]*5),
    ("velocity", [[1., 2., 0.]]*5), ("events", [{"tick": 4, "kind": "b"}, {"tick": 1, "kind": "a"}]),
    ("events", [{"tick": 5, "kind": "a"}]), ("controls", {"unknown": [0.]*5}),
    ("rotations", {"pod": [[0., 0., 0., 0.]]*5}), ("translations", {"missing": [[0., 0., 0.]]*5}),
    ("rotations", {"pod": [[0., 0., 0., 1.]]*4+[[0., 0., 0., -1.]]}),
    ("role", "unrecognized"),
])
def test_bad_motion(where, value):
    d = performance_demo().model_dump()
    d[where] = value
    with pytest.raises(ValueError):
        Performance.model_validate(d)


def test_binding_rejects_duplicates_reparents_and_scaled_bones():
    original = fixture()
    d, b = parse_glb(original)
    for edit in [{"scale": [2, 1, 1]}, {"name": "pivot"}, {"children": [2]}, {"matrix": [0]*16}]:
        doc = json.loads(json.dumps(d))
        doc["nodes"][1].update(edit)
        with pytest.raises(ValueError):
            rig(pack_glb(doc, b))
    r = rig(original)
    for changes in [{"roles": {"root": "lens"}}, {"helpers": {"root": "pod"}},
                    {"roles": {"root": "pod", "other": "pod"}}, {"frame": "XYZ"}]:
        with pytest.raises(ValueError):
            Rig.model_validate({**r.model_dump(), **changes})


def test_source_identity_and_embedded_clock():
    p = performance_demo()
    d, b = parse_glb(fixture())
    with pytest.raises(ValueError, match="revision"):
        animated_glb(pack_glb(d, b"XYZ!"), p)
    glb = animated_glb(fixture(), p)
    doc, binary = parse_glb(glb)
    anim = doc["animations"][0]
    anim["extras"]["greenware"]["hz"] = 30
    anim["extras"]["greenware"]["velocity"] = [[0., 1., -.5]]*5
    with pytest.raises(ValueError, match="clock"):
        read_performance(pack_glb(doc, binary), p.name)
    with pytest.raises(ValueError):
        read_performance(glb, "Fly")
    p.contacts["rail"][1] = -2.
    with pytest.raises(ValueError):
        animated_glb(fixture(), p)
