"""A performance bound to an exported GLB: the contract's rules, and a round trip on an asset Greenware built."""
import json
import shutil

import numpy as np
import pytest

from conftest import validate_glbs
from greenware import build, read
from greenware.bundle import meshopt
from greenware.bundle.read import accessor, parse_glb
from greenware.bundle.runtime import pack_glb
from greenware.motion import Skeleton
from greenware.motion.interchange import Performance, Rig, animated_glb, bind_rig, performance, read_performance
from test_authored_clips import PROGRAM

REST = [0., 0., 0., 1.]


def camera_rig(**edits):
    """A camera on a rail: a still container, then pod, pivot and lens, listed in the skin in another order. Holds
    only what the motion writer reads. `edits` changes the lens node."""
    doc = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": 3}],
           "nodes": [{"children": [2]}, {"name": "lens", "translation": [0, 2, 0], **edits},
                     {"name": "pod", "children": [3]}, {"name": "pivot", "children": [1]}],
           "skins": [{"joints": [1, 3, 2]}], "materials": [{"name": "case"}]}
    return pack_glb(doc, b"ABC")


def bound(source):
    return bind_rig(source, asset="camera", revision="edit-4", rest_pose="parked", roles={"optics": "lens"},
                    controls=["iris"])


def dive():
    points = np.arange(5)[:, None] * np.array([[0., 2., -1.]]) / 60
    turns = np.tile(REST, (5, 1))
    turns[2] *= -1
    return performance(bound(camera_rig()), "Dive", rotations={"pod": turns, "pivot": turns},
                       translations={"pod": points}, center=points, controls={"iris": np.array([0., .25, .1, .3, 1.])},
                       contacts={"rail": [1, .5, 0, 0, 0]}, phase=[.1, .2, None, None, None],
                       events=[{"tick": 2, "kind": "detach"}, {"tick": 2, "kind": "begin", "data": {"by": "hand"}}],
                       notes={"made": "by hand"})


def test_a_take_survives_json_and_the_glb():
    source, take = camera_rig(), dive()
    assert Rig.model_validate_json(take.rig.model_dump_json()) == take.rig
    assert Performance.model_validate_json(take.model_dump_json()) == take
    assert json.loads(take.model_dump_json())["schema"] == "greenware.motion/1"
    assert take.rig.roles == {"root": "pod", "optics": "lens"}
    assert {j.name: j.parent for j in take.rig.joints} == {"lens": "pivot", "pivot": "pod", "pod": None}
    np.testing.assert_allclose(take.velocity, [[0., 2., -1.]] * 5)

    out = animated_glb(source, take)
    assert animated_glb(source, take) == out
    got = read_performance(out, "Dive")
    assert got.model_dump(exclude={"translations"}) == take.model_dump(exclude={"translations"})
    np.testing.assert_allclose(got.translations["pod"], take.translations["pod"], atol=1e-9)
    doc, binary = parse_glb(out)
    old, first = parse_glb(source)
    assert binary.startswith(first)
    assert {k: doc[k] for k in ("nodes", "skins", "materials")} == {k: old[k] for k in ("nodes", "skins", "materials")}
    assert [c["target"] for c in doc["animations"][0]["channels"]] == [
        {"node": 3, "path": "rotation"}, {"node": 2, "path": "rotation"}, {"node": 2, "path": "translation"}]


def test_a_bare_rig_without_any_buffer_takes_a_clip():
    doc, _ = parse_glb(camera_rig())
    del doc["buffers"]
    source, hold = pack_glb(doc, b""), dict(rotations={"pod": [REST] * 2}, translations={"pod": [[0, 0, 0]] * 2})
    take = performance(bound(source), "Hold", **hold, center=[[0, 0, 0]] * 2)
    assert read_performance(animated_glb(source, take), "Hold") == take


def test_one_tick_holds_everything_on_it():
    take = dive()
    tick = take.at(np.int64(2))
    assert tick["rotations"]["pod"] == REST and tick["phase"] is None and tick["controls"] == {"iris": .1}
    assert [e["kind"] for e in tick["events"]] == ["detach", "begin"] and take.at(3)["events"] == []
    for wrong in (-1, 5, True, 1.75):
        with pytest.raises(ValueError, match="tick"):
            take.at(wrong)


def _raw_tracks(doc, binary, clip):
    names = {i: node.get("name") for i, node in enumerate(doc["nodes"])}
    found = {"rotation": {}, "translation": {}}
    for channel in clip["channels"]:
        found[channel["target"]["path"]][names[channel["target"]["node"]]] = accessor(
            doc, binary, clip["samplers"][channel["sampler"]]["output"])
    return found


def _places(doc, tracks, tick):
    """Each named node's place at one tick, by glTF's own rule: a parent's transform times the node's own."""
    parent = {c: i for i, node in enumerate(doc["nodes"]) for c in node.get("children", [])}

    def world(i):
        node = doc["nodes"][i]
        name = node.get("name")
        x, y, z, w = (float(v) for v in tracks["rotation"][name][tick]) if name in tracks["rotation"] \
            else node.get("rotation", REST)
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        out = np.eye(4)
        out[:3, :3] += 2 * w * cross + 2 * cross @ cross
        out[:3, 3] = tracks["translation"][name][tick] if name in tracks["translation"] \
            else node.get("translation", [0, 0, 0])
        return world(parent[i]) @ out if i in parent else out

    return {node["name"]: world(i)[:3, 3] for i, node in enumerate(doc["nodes"])}


def test_a_take_on_a_built_asset_plays_as_the_asset_s_own_clip(workspace):
    """The tracks this contract takes are the ones the exporter writes. The asset's own clip, copied through a
    performance, has the same keys and puts each joint where Greenware's sampler puts it."""
    (workspace / "programs/signal.gw.py").write_text(PROGRAM, encoding="utf-8")
    folder = workspace / build(program="programs/signal.gw.py", pictures=False).bundle
    source = (folder / "signal.glb").read_bytes()
    doc, binary = parse_glb(source)
    own = _raw_tracks(doc, binary, doc["animations"][1])
    rig = bind_rig(source, asset="signal", revision="1", rest_pose="level")
    assert rig.roles == {"root": "post"}
    take = performance(rig, "copy", hz=2, rotations=own["rotation"], translations=own["translation"],
                       center=own["translation"]["post"])
    out = animated_glb(source, take)
    (workspace / "signal.glb").write_bytes(out)
    (report,) = validate_glbs([workspace / "signal.glb"])
    assert report["errors"] == report["warnings"] == 0, report

    made, data = parse_glb(out)
    copied = _raw_tracks(made, data, made["animations"][-1])
    for path in own:
        assert set(copied[path]) == set(own[path])
        for joint, keys in own[path].items():
            np.testing.assert_allclose(copied[path][joint], keys, atol=1e-7)
    model = read(str(folder))
    places = _places(made, copied, 1)
    for joint, (x, y, z) in zip(model.bones, Skeleton.from_built(model).joints(model.pose("signal_up", .5))):
        np.testing.assert_allclose(places[joint.name], (x, z, -y), atol=1e-6)
    assert [a["name"] for a in made["animations"]] == ["test", "signal_up", "settle", "copy"]
    assert read_performance(out, "copy").rig == rig


@pytest.mark.skipif(not shutil.which("node"), reason="mesh compression needs Node")
def test_a_compressed_source_stays_compressed_and_whole(workspace):
    (workspace / "programs/signal.gw.py").write_text(PROGRAM, encoding="utf-8")
    folder = workspace / build(program="programs/signal.gw.py", pictures=False).bundle
    source = pack_glb(*meshopt.pack(*parse_glb((folder / "signal.glb").read_bytes())))
    rest = {j.name: j for j in bind_rig(source, asset="signal", revision="1", rest_pose="level").joints}["post"]
    take = performance(bind_rig(source, asset="signal", revision="1", rest_pose="level"), "still",
                       rotations={"post": [rest.rotation] * 2}, translations={"post": [rest.translation] * 2},
                       center=[[0, 0, 0]] * 2)
    out = animated_glb(source, take)
    assert read_performance(out, "still").rig == take.rig
    before, after = (meshopt.unpack(*parse_glb(raw)) for raw in (source, out))
    for i in range(len(before[0]["accessors"])):
        np.testing.assert_array_equal(accessor(*before, i), accessor(*after, i))


@pytest.mark.parametrize("field, value, words", [
    ("schema", "greenware.motion/2", "greenware.motion/1"),
    ("extra", 1, "extra"),
    ("name", "two words", "clip name"),
    ("hz", 0, "hz"), ("hz", 60.5, "hz"), ("hz", True, "hz"),
    ("contacts", {"rail": [1.14] * 5}, "contacts"),
    ("contacts", {"rail": [1] * 4}, "contact 'rail' has 4 values and center has 5"),
    ("phase", [-.01] * 5, "phase"), ("phase", [None] * 6, "phase has 6 values"),
    ("center", [[0., 0., np.nan]] * 5, "center"),
    ("events", [{"tick": 4, "kind": "b"}, {"tick": 1, "kind": "a"}], "order of their ticks"),
    ("events", [{"tick": 5, "kind": "a"}], "tick 5 is past the last tick, 4"),
    ("controls", {"zoom": [0.] * 5}, "'zoom' is not declared"),
    ("rotations", {"pod": [[0., 0., 0., 0.]] * 5}, "'pod' needs unit xyzw"),
    ("rotations", {"pod": [REST] * 4 + [[0., 0., 0., -1.]]}, "changes sign between ticks 3 and 4"),
    ("rotations", {"pivot": [REST] * 5}, "root joint 'pod' needs a rotation track"),
    ("translations", {"pod": [[0., 0., 0.]] * 5, "hook": [[0., 0., 0.]] * 5}, "'hook' is not a joint"),
    ("translations", {"pod": [[0., 0., 1e39]] * 5}, "32-bit"),
])
def test_a_broken_record_is_refused_by_name(field, value, words):
    with pytest.raises(ValueError, match=words):
        Performance.model_validate({**dive().model_dump(), field: value})


@pytest.mark.parametrize("edits, words", [
    ({"scale": [2, 1, 1]}, "'lens' is scaled"), ({"matrix": [0] * 16}, "'lens' is scaled or holds a matrix"),
    ({"name": "pivot"}, "two joints are named 'pivot'"), ({"name": " "}, "joint node 1 has no name"),
    ({"children": [2]}, "node 2 has two parents"), ({"rotation": [0, 0, 0, 2]}, "unit xyzw rest rotation"),
])
def test_a_rig_that_cannot_be_bound_says_which_joint(edits, words):
    with pytest.raises(ValueError, match=words):
        bound(camera_rig(**edits))


def test_the_nodes_above_and_between_the_joints_must_not_move_them():
    doc, binary = parse_glb(camera_rig())
    doc["nodes"][0].update(name="stand", translation=[0, 1, 0])
    with pytest.raises(ValueError, match="'stand' moves the whole rig") as refused:
        bound(pack_glb(doc, binary))
    assert "Bake" in refused.value.next
    doc["nodes"][0]["translation"] = [0, 0, 0]
    doc["skins"][0]["joints"] = [1, 2]
    with pytest.raises(ValueError, match="sits between 'lens' and its parent joint"):
        bind_rig(pack_glb(doc, binary), asset="camera", revision="1", rest_pose="parked")


@pytest.mark.parametrize("changes, words", [
    ({"roles": {"root": "lens"}}, "root role belongs to 'pod'"),
    ({"roles": {"root": "pod", "eye": "iris"}}, "'eye' names 'iris', which is not a joint"),
    ({"roles": {"root": "pod", "base": "pod"}}, "two roles name the same joint"),
    ({"controls": ["iris", "iris"]}, "listed twice"), ({"frame": "XYZ"}, "frame"),
])
def test_a_broken_rig_is_refused(changes, words):
    with pytest.raises(ValueError, match=words):
        Rig.model_validate({**bound(camera_rig()).model_dump(), **changes})


def test_a_take_lands_only_on_the_file_it_was_made_for():
    take = dive()
    doc, _ = parse_glb(camera_rig())
    with pytest.raises(ValueError, match="not the one the performance was made for"):
        animated_glb(pack_glb(doc, b"XYZ"), take)
    twice = animated_glb(camera_rig(), take)
    again = performance(bound(twice), "dive", rotations=take.rotations, translations=take.translations,
                        center=take.center)
    with pytest.raises(ValueError, match="duplicate clip name"):
        animated_glb(twice, again)
    take.contacts["rail"][1] = -2.
    with pytest.raises(ValueError, match="contacts"):
        animated_glb(camera_rig(), take)


def test_reading_checks_the_record_against_the_file():
    good = animated_glb(camera_rig(), dive())

    def edited(change):
        doc, binary = parse_glb(good)
        change(doc)
        return pack_glb(doc, binary)

    with pytest.raises(ValueError, match="0 animations named 'Fly'") as refused:
        read_performance(good, "Fly")
    assert "Dive" in refused.value.next
    for change, words in [
        (lambda doc: doc["animations"][0]["extras"]["greenware"].update(hz=30), "30 Hz clock"),
        (lambda doc: doc["animations"][0].pop("extras"), "no greenware.motion/1 record"),
        (lambda doc: doc["nodes"][1].update(translation=[0, 3, 0]), "rest pose"),
        (lambda doc: doc["animations"][0]["samplers"][0].update(interpolation="STEP"), "LINEAR"),
    ]:
        with pytest.raises(ValueError, match=words):
            read_performance(edited(change), "Dive")


def test_samples_that_do_not_fit_name_the_track():
    rig = bound(camera_rig())
    good = dict(rotations={"pod": [REST] * 3}, translations={"pod": [[0, 0, 0]] * 3}, center=[[0, 0, 0]] * 3)
    assert performance(rig, "Hold", **good).times.tolist() == [0., 1 / 60, 2 / 60]
    for change, words in [
        ({"rotations": {"pod": [REST] * 2}}, r"'pod' must have shape \(3, 4\), got \(2, 4\)"),
        ({"rotations": [REST] * 3}, "rotations must map joint names"),
        ({"center": [[0, 0]] * 3}, r"center needs an array of shape \(n, 3\)"),
        ({"center": [[0, 0, 0]]}, "must have shape"),
        ({"contacts": {"rail": ["on"] * 3}}, "contact 'rail' needs real numbers"),
    ]:
        with pytest.raises(ValueError, match=words):
            performance(rig, "Hold", **{**good, **change})
