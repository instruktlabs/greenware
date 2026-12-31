"""Shape keys added to a built GLB: what three.js plays back from them, and what is refused."""
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest

from conftest import validate_glbs
from greenware import build
from greenware.bundle import meshopt
from greenware.bundle.read import accessor, parse_glb
from greenware.bundle.runtime import pack_glb
from greenware.motion.interchange import animated_glb, bind_rig, performance, read_performance
from greenware.motion.morphs import morphed_glb, unit_morphs
from test_authored_clips import PROGRAM

ROOT = Path(__file__).resolve().parents[1]
in_three = pytest.mark.skipif(not shutil.which("node") or not (ROOT / "node_modules/three").exists(),
                              reason="needs Node and the checkout's npm packages")

FLAG = """
import numpy as np
from greenware import Asset, box, mesh


def build(p):
    a = Asset("flag")
    u, v = (x.ravel() for x in np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, .6, 7), indexing="ij"))
    corner = (np.arange(12)[:, None] * 7 + np.arange(6)).ravel()
    faces = np.concatenate([np.c_[corner, corner + 7, corner + 8], np.c_[corner, corner + 8, corner + 1]])
    a.part(mesh(np.c_[u, 0 * u, v], faces, uv0=np.c_[u, v / .6]), group="cloth", material="cloth", at=(0, 0, 1))
    a.part(box(.04, .04, 1.7), group="pole", material="metal", at=(-.02, 0, .85))
    return a
"""
TIMES = [0., .5, 1.25, 2.]


@pytest.fixture(scope="module")
def flag(tmp_path_factory):
    """The flag's GLB, and where its cloth and its pole have their vertices."""
    folder = tmp_path_factory.mktemp("flag")
    (folder / "flag.gw.py").write_text(FLAG, encoding="utf-8")
    raw = (Path(build(folder / "flag.gw.py", out=folder / "out", pictures=False).bundle) / "flag.glb").read_bytes()
    return raw, *rest(raw)


def rest(raw):
    doc, binary = parse_glb(raw)
    (mesh,) = doc["meshes"]
    order = [doc["materials"][p["material"]]["name"] for p in mesh["primitives"]]
    assert order == ["cloth", "metal"]
    return [accessor(doc, binary, p["attributes"]["POSITION"]).astype(float) for p in mesh["primitives"]]


def changes(cloth):
    """A ripple across the cloth, and its free edge lifting. The pole does not move."""
    out = cloth[:, 0]
    ripple = {"POSITION": np.c_[0 * out, 0 * out, .1 * out * np.sin(9 * out)], "NORMAL": np.c_[-.2 * out, 0 * out, 0 * out]}
    lift = {"POSITION": np.where(out[:, None] > .8, [0., .3, 0.], 0.)}
    return {"ripple": [ripple, None], "lift": [lift, None]}


def played(raw, folder, clip="Wave", times=TIMES, node="flag"):
    file = folder / "shape.glb"
    file.write_bytes(raw)
    run = subprocess.run(["node", str(ROOT / "tests/helpers/shape_keys.mjs"), str(file), node, clip, *map(str, times)],
                         capture_output=True, text=True, encoding="utf-8", timeout=60, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    found = json.loads(run.stdout)
    return found["names"], [[np.array(m) for m in moment] for moment in found["moments"]]


@in_three
@pytest.mark.parametrize("sparse", [False, True])
def test_three_js_plays_the_weights(flag, tmp_path, sparse):
    raw, cloth, pole = flag
    shapes = changes(cloth)
    # Listed in another order than the targets, with a weight below 0 and one above 1.
    tracks = {"lift": [0., 1., .5, 0.], "ripple": [0., -1., 1.5, 0.]}
    out = morphed_glb(raw, node="flag", targets=shapes, clip="Wave", times=TIMES, tracks=tracks, sparse=sparse)
    (check,) = validate_glbs([_file(tmp_path, out)])
    assert check["errors"] == 0 and check["warnings"] == 0, check
    moments = [0., .25, .5, 1., 1.25, 2.]
    names, seen = played(out, tmp_path, times=moments)
    assert names[0] == ["ripple", "lift"]
    for t, (moved, still) in zip(moments, seen):
        want = cloth + sum(np.interp(t, TIMES, tracks[n]) * shapes[n][0]["POSITION"] for n in shapes)
        np.testing.assert_allclose(moved, want, atol=1e-6)
        np.testing.assert_allclose(still, pole, atol=1e-6)


def _file(folder, raw):
    path = folder / "check.glb"
    path.write_bytes(raw)
    return path


def test_the_source_keeps_its_bytes_and_numbers(flag):
    raw, cloth, _ = flag
    before, old = parse_glb(raw)
    out = morphed_glb(raw, node="flag", targets=changes(cloth))
    assert out == morphed_glb(raw, node="flag", targets=changes(cloth))
    doc, binary = parse_glb(out)
    assert binary.startswith(old[:before["buffers"][0]["byteLength"]])
    for table in ("bufferViews", "accessors"):
        assert doc[table][:len(before[table])] == before[table]
    for table in ("nodes", "materials", "animations"):
        assert doc.get(table) == before.get(table)
    (mesh,) = doc["meshes"]
    assert mesh["weights"] == [0., 0.] and mesh["extras"]["targetNames"] == ["ripple", "lift"]
    # Both targets of the cloth name the same attributes. What does not move takes no room in the file.
    ripple, lift = mesh["primitives"][0]["targets"]
    assert set(ripple) == set(lift) == {"POSITION", "NORMAL"}
    still = [lift["NORMAL"], *(t["POSITION"] for t in mesh["primitives"][1]["targets"])]
    assert all("bufferView" not in doc["accessors"][i] for i in still)


def test_a_sparse_file_is_smaller_only_where_little_moves(flag):
    raw, cloth, _ = flag
    shapes = changes(cloth)
    size = {(name, sparse): len(morphed_glb(raw, node="flag", targets={name: shapes[name]}, sparse=sparse))
            for name in shapes for sparse in (False, True)}
    assert size["lift", True] < size["lift", False]
    tiny = np.zeros_like(cloth)
    tiny[5] = 1e-9  # a small change is still a change
    doc, _ = parse_glb(morphed_glb(raw, node="flag", targets={"t": [{"POSITION": tiny}, None]}, sparse=True))
    changed = doc["accessors"][doc["meshes"][0]["primitives"][0]["targets"][0]["POSITION"]]
    assert changed["sparse"]["count"] == 1


@pytest.mark.parametrize("last, code", [(255, 5121), (256, 5123), (65535, 5123), (65536, 5125)])
def test_sparse_rows_use_the_smallest_number_that_fits(last, code):
    points = np.zeros((last + 9, 3), dtype="<f4")
    raw = pack_glb({"asset": {"version": "2.0"}, "buffers": [{"byteLength": points.nbytes}],
                    "bufferViews": [{"buffer": 0, "byteLength": points.nbytes}],
                    "accessors": [{"bufferView": 0, "count": len(points), "type": "VEC3", "componentType": 5126}],
                    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}], "nodes": [{"mesh": 0}]},
                   points.tobytes())
    points[[0, last]] = [[0, 1e-8, 0], [-.5, .25, 0]]
    doc, binary = parse_glb(morphed_glb(raw, node=0, targets={"bend": [{"POSITION": points}]}, sparse=True))
    stored = doc["accessors"][doc["meshes"][0]["primitives"][0]["targets"][0]["POSITION"]]
    assert stored["min"] == [-.5, 0, 0] and stored["max"] == [0, .25, 0]
    held = stored["sparse"]
    assert held["indices"]["componentType"] == code
    ids, values = (doc["bufferViews"][held[k]["bufferView"]] for k in ("indices", "values"))
    assert ids["byteOffset"] % 4 == values["byteOffset"] % 4 == 0
    kind = {5121: "u1", 5123: "<u2", 5125: "<u4"}[code]
    assert np.frombuffer(binary, kind, 2, ids["byteOffset"]).tolist() == [0, last]
    np.testing.assert_array_equal(np.frombuffer(binary, "<f4", 6, values["byteOffset"]).reshape(2, 3), points[[0, last]])


def test_another_node_with_the_same_mesh_keeps_its_shape(flag):
    raw, cloth, _ = flag
    doc, binary = parse_glb(raw)
    (index,) = [i for i, n in enumerate(doc["nodes"]) if "mesh" in n]
    doc["nodes"].append({"name": "spare", "mesh": doc["nodes"][index]["mesh"]})
    doc["scenes"][0]["nodes"].append(len(doc["nodes"]) - 1)
    out, _ = parse_glb(morphed_glb(pack_glb(doc, binary), node="spare", targets=changes(cloth)))
    assert out["meshes"][0] == doc["meshes"][0] and out["nodes"][index] == doc["nodes"][index]
    assert out["nodes"][-1]["mesh"] == 1 and len(out["meshes"][1]["primitives"][0]["targets"]) == 2


@in_three
def test_weights_from_0_to_1_give_the_same_motion(flag, tmp_path):
    raw, cloth, _ = flag
    shapes, tracks = changes(cloth), {"ripple": [0., -1., 1.5, 0.], "lift": [0., 1., .5, 0.]}
    new, bounded, ranges = unit_morphs(shapes, tracks)
    assert ranges == {"ripple": (-1., 1.5)} and list(new) == ["ripple", "lift", "morphOrigin"]
    assert all(0. <= min(t) and max(t) <= 1. for t in bounded.values())
    moments = [0., .3, .5, .9, 1.25, 2.]
    was, now = (played(morphed_glb(raw, node="flag", targets=t, clip="Wave", times=TIMES, tracks=w), tmp_path,
                       times=moments)[1] for t, w in ((shapes, tracks), (new, bounded)))
    for a, b in zip(was, now):
        np.testing.assert_allclose(b[0], a[0], atol=1e-6)
    same = {"lift": tracks["lift"]}
    kept, unchanged, none = unit_morphs({"lift": shapes["lift"]}, same)
    assert list(kept) == ["lift"] and none == {} and unchanged["lift"].tolist() == tracks["lift"]


def test_a_clip_gains_weights_only_on_its_own_times(flag):
    raw, cloth, _ = flag
    doc, binary = parse_glb(raw)
    doc["nodes"].append({"name": "spare", "mesh": 0})
    shapes, tracks = changes(cloth), {"ripple": [0, 1, 0, 0], "lift": [0, 0, 1, 0]}
    first = morphed_glb(pack_glb(doc, binary), node="flag", targets=shapes, clip="Wave", times=TIMES, tracks=tracks)
    both, _ = parse_glb(morphed_glb(first, node="spare", targets=shapes, clip="Wave", times=TIMES, tracks=tracks))
    (clip,) = [c for c in both["animations"] if c["name"] == "Wave"]
    assert len({s["input"] for s in clip["samplers"]}) == 1 and len(clip["channels"]) == 2
    with pytest.raises(ValueError, match="'Wave' has other times"):
        morphed_glb(first, node="spare", targets=shapes, clip="Wave", times=[0, .5, 1.25, 3], tracks=tracks)
    with pytest.raises(ValueError, match="duplicate clip name 'wave'"):
        morphed_glb(first, node="spare", targets=shapes, clip="wave", times=TIMES, tracks=tracks)


def test_shape_keys_follow_the_controls_of_a_take(tmp_path):
    """A take with a control, then a shape key of the same name in the same clip."""
    (tmp_path / "signal.gw.py").write_text(PROGRAM, encoding="utf-8")
    folder = Path(build(tmp_path / "signal.gw.py", out=tmp_path / "out", pictures=False).bundle)
    raw = (folder / "signal.glb").read_bytes()
    rig = bind_rig(raw, asset="signal", revision="1", rest_pose="rest", controls=["puff", "glow"])
    root = next(joint for joint in rig.joints if joint.parent is None)
    ticks = 31
    puff = np.linspace(0, .7, ticks)
    take = performance(rig, "Go", hz=30, rotations={root.name: [root.rotation] * ticks},
                       translations={root.name: [root.translation] * ticks}, center=np.zeros((ticks, 3)),
                       controls={"puff": puff, "glow": 1 - puff})
    source = animated_glb(raw, take)
    doc, _ = parse_glb(source)
    node = next(i for i, n in enumerate(doc["nodes"]) if "mesh" in n)
    counts = [doc["accessors"][p["attributes"]["POSITION"]]["count"]
              for p in doc["meshes"][doc["nodes"][node]["mesh"]]["primitives"]]
    shapes = {"puff": [{"POSITION": np.full((n, 3), .01)} for n in counts]}

    def with_weights(weights):
        return morphed_glb(source, node=node, targets=shapes, clip="Go", times=take.times, tracks={"puff": weights})

    out = with_weights(puff)
    assert read_performance(out, "Go") == read_performance(source, "Go")
    (check,) = validate_glbs([_file(tmp_path, out)])
    assert check["errors"] == 0 and check["warnings"] == 0, check
    with pytest.raises(ValueError, match="shape key 'puff' does not follow the control"):
        read_performance(with_weights(puff * .9), "Go")


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node for the meshopt encoder")
def test_compressed_meshes_stay_compressed(flag, tmp_path):
    raw, cloth, _ = flag
    doc, binary = parse_glb(raw)
    packed = meshopt.pack(doc, binary[:doc["buffers"][0]["byteLength"]])
    small = pack_glb(*packed)
    long = np.arange(400) / 60
    tracks = {"ripple": np.sin(long), "lift": np.zeros(400)}
    out = morphed_glb(small, node="flag", targets=changes(cloth), clip="Wave", times=long, tracks=tracks)
    views = parse_glb(out)[0]["bufferViews"]
    assert views[:len(packed[0]["bufferViews"])] == packed[0]["bufferViews"]
    (check,) = validate_glbs([_file(tmp_path, out)])
    assert check["errors"] == 0, check
    _, seen = played(out, tmp_path, times=[long[90]])
    np.testing.assert_allclose(seen[0][0], cloth + np.sin(long[90]) * changes(cloth)["ripple"][0]["POSITION"], atol=1e-5)


def refused(raw, cloth, **edits):
    given = {"node": "flag", "targets": changes(cloth), "clip": "Wave", "times": TIMES,
             "tracks": {"ripple": [0, 1, 0, 0], "lift": [0, 0, 1, 0]}, **edits}
    with pytest.raises(ValueError) as fault:
        morphed_glb(raw, **given)
    return f"{fault.value} {getattr(fault.value, 'next', '')}"


@pytest.mark.parametrize("edits, said", [
    ({"node": "Flag"}, "0 mesh nodes are named 'Flag' .* This GLB has: 'flag'"),
    ({"node": True}, "node True holds no mesh"),
    ({"targets": {}}, "at least one name"),
    ({"targets": {"a": [None, None]}}, "'a' moves nothing"),
    ({"targets": {"a": [{"NORMAL": [[0, 0, 1]]}, None]}}, r"a\[0\] needs a POSITION"),
    ({"targets": {"a": [{"POSITION": [[0, 0, 1]]}, None]}}, r"a\[0\] POSITION has 1 rows and the primitive \d+ vertices"),
    ({"targets": {"a": [{"POSITION": [[0, 0, 1]]}]}}, "1 entries and this mesh 2 primitives"),
    ({"targets": {" a": [None]}}, "' a' is not a target name"),
    ({"tracks": None}, "clip, times and tracks together"),
    ({"tracks": {"ripple": [0, 1, 0, 0]}}, "every target, and no other: ripple, lift"),
    ({"tracks": {"ripple": [0, 1], "lift": [0, 0, 1, 0]}}, "'ripple' has 2 weights for 4 times"),
    ({"tracks": {"ripple": [0, np.nan, 0, 0], "lift": [0, 0, 1, 0]}}, r"must be finite, got nan at index \[1\]"),
    ({"times": [1, 2, 3, 4]}, "start the clip at zero"),
    ({"times": [0, 1, 1, 2]}, "strictly increasing"),
    ({"clip": "reset"}, "reserved"),
])
def test_what_is_refused_says_why(flag, edits, said):
    raw, cloth, _ = flag
    message = refused(raw, cloth, **edits)
    assert re.search(said, message), message


def test_a_huge_change_and_two_names_alike_are_refused(flag):
    raw, cloth, _ = flag
    assert "does not fit in 32-bit" in refused(raw, cloth, targets={"a": [{"POSITION": cloth * 0 + 1e39}, None]},
                                               tracks={"a": [0, 1, 0, 0]})
    shapes = changes(cloth)
    assert "two targets are named 'Ripple'" in refused(raw, cloth, targets={**shapes, "Ripple": shapes["ripple"]})


@pytest.mark.parametrize("damage, said", [
    ("blend", "blends into the next far level.* without levels"),
    ("draco", "packed with Draco"),
    ("again", "already has shape keys"),
    ("normal", "change the NORMAL of primitive 0, which has none"),
])
def test_a_mesh_that_cannot_take_them_is_refused(flag, damage, said):
    raw, cloth, _ = flag
    doc, binary = parse_glb(raw)
    first = doc["meshes"][0]["primitives"][0]
    if damage == "blend":  # as levels(..., blend=True) writes it
        first["attributes"]["_NEXT_POSITION"] = first["attributes"]["POSITION"]
    if damage == "draco":
        first["extensions"] = {"KHR_draco_mesh_compression": {}}
    if damage == "normal":
        del first["attributes"]["NORMAL"]
    source = pack_glb(doc, binary)
    if damage == "again":
        source = morphed_glb(raw, node="flag", targets=changes(cloth))
    message = refused(source, cloth)
    assert re.search(said, message), message
