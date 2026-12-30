"""Studio capture from external files with no generated programs or sidecars."""
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from PIL import Image
import pytest

from greenware.bundle.read import parse_glb
from greenware.bundle.runtime import pack_glb
from greenware.bundle.standalone import read_static
from greenware.errors import GreenwareError
from greenware.measure.studio import _replay
from greenware.ops.qa_run import qa_run
from greenware.view.camera import in_gltf

PANEL = runpy.run_path(str(Path(__file__).parents[1] / "tools/morph_panel.py"))["panel"]


@pytest.fixture
def signal(tmp_path):
    raw, _ = PANEL()
    path = tmp_path / "signal.glb"
    path.write_bytes(raw)
    return path


def test_hierarchy_mirrors_and_flat_normals(signal):
    doc, data = parse_glb(signal.read_bytes())
    doc["nodes"].append({"translation": [3, 0, 0], "children": [0, 1]})
    doc["scenes"][0]["nodes"] = [2]
    doc["nodes"][0]["scale"] = [-1, 2, 1]
    for part in doc["meshes"][0]["primitives"]:
        for name in ("NORMAL", "TANGENT", "TEXCOORD_0"):
            part["attributes"].pop(name)
    signal.write_bytes(pack_glb(doc, data))
    bundle, receipt = read_static(signal)
    assert receipt["vertices"] == 24 and receipt["triangles"] == 8
    assert receipt["bounds"][0][0] == 2
    assert receipt["bounds"][1][0] == 5.2
    assert receipt["bounds"][1][2] == 2
    assert len(receipt["labels"]) == 4
    for primitive in bundle.levels[0][1]:
        np.testing.assert_allclose(primitive.normals, np.tile([0, 0, 1], (6, 1)))
        np.testing.assert_allclose(primitive.uv0, 0)


@pytest.mark.parametrize("damage", ["outside", "stride", "extension", "index", "alpha", "skin", "morph",
                                    "uri", "instances", "sparse", "duplicate", "cycle", "singular", "nan"])
def test_reject_unsupported_before_gpu_upload(signal, damage):
    doc, data = parse_glb(signal.read_bytes())
    node = doc["nodes"][0]
    prim = doc["meshes"][0]["primitives"][0]
    attr = doc["accessors"][prim["attributes"]["POSITION"]]
    if damage == "outside":
        attr["byteOffset"] = 96
    if damage == "stride":
        doc["bufferViews"][attr["bufferView"]]["byteStride"] = 4
    if damage == "extension":
        doc["extensionsRequired"] = ["KHR_draco_mesh_compression"]
    if damage == "index":
        data = b"\xff\xff" + data[2:]
    if damage == "alpha":
        doc["materials"][0]["alphaMode"] = "BLEND"
    if damage == "skin":
        node["skin"] = 0
    if damage == "morph":
        prim["targets"] = [{"POSITION": 1}]
    if damage == "uri":
        doc["images"] = [dict(uri="elsewhere.png")]
    if damage == "instances":
        node["extensions"] = {"EXT_mesh_gpu_instancing": {}}
    if damage == "sparse":
        attr["sparse"] = {}
    if damage == "duplicate":
        node["children"] = [1]
    if damage == "cycle":
        node["children"] = [0]
    if damage == "singular":
        node["scale"] = [1, 0, 1]
    if damage == "nan":
        offset = doc["bufferViews"][attr["bufferView"]]["byteOffset"]
        data = data[:offset] + np.asarray(np.nan, dtype="<f4").tobytes() + data[offset+4:]
    signal.write_bytes(pack_glb(doc, data))
    with pytest.raises((ValueError, GreenwareError)):
        read_static(signal)


def camera_file(root):
    v = dict(eye=[1, -3, .5], target=[1, 0, .5], up=[0, 0, 1], size=[256, 192],
             label="frontal", fov_deg=42., ask={}, device={}, rectangle=[0, 0, 256, 192])
    v["gltf"] = in_gltf(v)
    path = root / "demo.cameras.json"
    path.write_text(json.dumps(dict(greenware="cameras-3", views=[v])))
    return path


def test_replay_camera_checks(signal):
    path = camera_file(signal.parent)
    views, digest = _replay(path)
    assert digest == sha256(path.read_bytes()).hexdigest()
    assert views[0][-1]["eye"] == [1, -3, .5]
    saved = json.loads(path.read_text())
    saved["views"][0]["fov_deg"] = 199
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError):
        _replay(path)


def test_paired_static_studio_and_manifest_replay(signal, tmp_path):
    pytest.importorskip("cv2")
    doc, data = parse_glb(signal.read_bytes())
    doc["nodes"][1]["translation"][1] = .35
    candidate = tmp_path / "edit.glb"
    candidate.write_bytes(pack_glb(doc, data))
    dest = tmp_path / "inspection"
    reply = qa_run(out=dest, asset=candidate, reference=signal, holdout=True, studio={"peaks": 3})
    assert reply.splits["train"]["cameras"] == 3 and reply.splits["holdout"]["cameras"] == 1
    assert reply.splits["train"]["lights"] == 2
    manifest = dest / "capture/captures.json"
    report = json.loads((dest/"qa.json").read_text())
    assert report["metadata"]["before"]["sha256"] == sha256(signal.read_bytes()).hexdigest()
    assert 0 < report["views"]["front"]["silhouette_iou"] < 1
    assert len(report["views"]["front"]["geometry"]["owners"]) > 0
    assert set(np.unique(np.asarray(Image.open(dest/"capture/after/front-ids.png")))) == {0, 1, 2, 3, 4}
    assert qa_run(manifest, tmp_path/"replay").splits == reply.splits
    from greenware.measure.studio_hits import pick_studio
    assert "Surface candidates" in (tmp_path/"replay/index.html").read_text(encoding="utf8")
    for name, row in report["views"].items():
        samples = row["capture"]["metadata"]["surface_hits"]
        assert samples and all(p["choice"] == "peak" and p["delta"] > 0 for p in samples)
        for model, side in ((candidate, "after"), (signal, "before")):
            assert pick_studio(model, manifest, name, [p["pixel"] for p in samples],
                               side=side) == [p[side] for p in samples]
    with pytest.raises(ValueError, match="changed"):
        pick_studio(signal, manifest, "front", [[1, 1]])
    with pytest.raises(ValueError):
        pick_studio(candidate, manifest, "../front", [[1, 1]])
    stale = json.loads(manifest.read_text())
    stale["views"][0]["metadata"]["author_camera"]["eye"][0] += .01
    other = manifest.with_name("stale.json")
    other.write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="camera receipt"):
        pick_studio(candidate, other, "front", [[0, 0]])
    (dest/"capture/after/front-ids.png").write_bytes(b"stale")
    with pytest.raises(ValueError, match="receipt"):
        pick_studio(candidate, manifest, "front", [[1, 1]])


def test_studio_cli_sdk_mcp_all_render_the_saved_view(signal, tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from helpers.three_ways import cli, mcp_with_images, sdk

    monkeypatch.chdir(tmp_path)
    arguments = dict(asset=signal.name, cameras=camera_file(tmp_path).name,
                     studio={"picks": {"saved-1": [[87, 96], [0, 0]]}})
    baseline = sdk("qa_run", out="sdk", **arguments)
    terminal = cli("qa_run", out="cli", **arguments)
    tool, images = mcp_with_images("qa_run", out="tool", **arguments)
    assert len(images) == 1
    assert baseline["splits"] == terminal["splits"] == tool["splits"]
    assert "Clay versus authored materials" in tool["warnings"][0]
    assert tool["splits"]["train"]["count"] == 1
    for folder in ("sdk", "cli", "tool"):
        report = json.loads((tmp_path/folder/"qa.json").read_text())
        samples = report["views"]["saved-1"]["capture"]["metadata"]["surface_hits"]
        assert samples[1]["after"]["status"] == "background"
        projected = samples[0]["after"]
        assert projected["triangle"] == 1 and projected["material"] == 0 and projected["node"] == 0
        assert projected["depth_m"] == pytest.approx(3.)
        np.testing.assert_allclose(projected["gltf_m"], [*projected["uv0"], 0.])
        assert projected["uv0"] == pytest.approx([.514, .494], abs=.003)


@pytest.mark.parametrize("bad", [{"scene": "other"}, {"manifest": "shots.json"}, {"cameras": "missing.json"},
                                {"reference": "missing.glb"}, {"holdout": True, "cameras": "file.json"}])
def test_invalid_capture_publishes_nothing(signal, tmp_path, bad):
    pytest.importorskip("cv2")
    dest = tmp_path / "rejected"
    with pytest.raises(GreenwareError):
        qa_run(out=dest, asset=signal, **bad)
    assert not dest.exists()

def neutral_signal(signal):
    from greenware.bundle.glb import _Bin

    doc, data = parse_glb(signal.read_bytes())
    root = {"name": "pivot", "translation": [0, .75, .1], "children": [3]}
    doc["nodes"] += [root, {"name": "top", "translation": [0, .25, 0]}]
    doc["scenes"][0]["nodes"] = [0, 2]
    doc["nodes"][0].update(skin=0, translation=[.4, .3, 0])
    bind = np.repeat(np.eye(4, dtype="<f4")[None], 2, axis=0)
    bind[:, :3, 3] = [[0, -.75, -.1], [0, -1, -.1]]
    b = _Bin()
    b.data, b.views, b.accessors = bytearray(data), doc["bufferViews"], doc["accessors"]
    inv = b.add(bind.transpose(0, 2, 1), "MAT4", 5126, None)
    joint = b.add(np.tile(np.uint8([0, 1, 0, 0]), (4, 1)), "VEC4", 5121, 34962)
    weight = b.add(np.tile(np.uint8([92, 163, 0, 0]), (4, 1)), "VEC4", 5121, 34962)
    doc["accessors"][weight]["normalized"] = True
    for p in doc["meshes"][0]["primitives"]:
        p["attributes"].update(JOINTS_0=joint, WEIGHTS_0=weight)
    doc["skins"] = [dict(joints=[2, 3], skeleton=2, inverseBindMatrices=inv)]
    doc["buffers"][0]["byteLength"] = len(b.data)
    return doc, b


def test_portrait_is_marked_as_bind_only(signal, tmp_path):
    pytest.importorskip("cv2")
    doc, b = neutral_signal(signal)
    signal.write_bytes(pack_glb(doc, bytes(b.data)))
    with pytest.raises(ValueError, match="portrait"):
        read_static(signal)
    mesh, summary = read_static(signal, bind=True, focus="pivot")
    assert summary["target"] == [0, -.1, .75]
    assert summary["skins"]["0"]["joints"] == 2
    assert summary["skins"]["0"]["max_matrix_delta"] < 1.e-6
    assert summary["skins"]["0"]["max_weight_sum_error"] == 0
    # glTF ignores the mesh node's translation for skinned positions.
    np.testing.assert_allclose(mesh.levels[0][1][0].positions[0], np.zeros(3), atol=1.e-6)
    dest = tmp_path / "portrait"
    result = qa_run(out=dest, scene="portrait", asset=signal, studio=dict(focus="pivot", height=2.5))
    capture = json.loads((dest/"capture/captures.json").read_text())
    assert all(row["pose"] == "neutral bind" for row in capture["views"])
    assert not capture["metadata"]["playback"]
    assert "Neutral bind study only" in result.warnings[0]


@pytest.mark.parametrize("fault", ["pose", "sum", "joint", "format", "second", "inverse", "duplicate", "root", "singular"])
def test_reject_unverified_bind_assumptions(signal, fault):
    doc, b = neutral_signal(signal)
    skin = doc["skins"][0]
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    if fault == "pose":
        doc["nodes"][3]["translation"][1] += .01
    if fault in {"sum", "joint"}:
        acc = doc["accessors"][attrs["WEIGHTS_0" if fault == "sum" else "JOINTS_0"]]
        b.data[doc["bufferViews"][acc["bufferView"]]["byteOffset"]] = 99
    if fault == "format":
        del doc["accessors"][attrs["WEIGHTS_0"]]["normalized"]
    if fault == "second":
        attrs["JOINTS_1"] = attrs["JOINTS_0"]
    if fault == "inverse":
        doc["accessors"][skin["inverseBindMatrices"]]["count"] = 1
    if fault == "duplicate":
        skin["joints"][1] = 2
    if fault == "root":
        skin["skeleton"] = 3
    if fault == "singular":
        doc["nodes"][2]["scale"] = [0, 1, 1]
    signal.write_bytes(pack_glb(doc, bytes(b.data)))
    with pytest.raises(ValueError):
        read_static(signal, bind=True)


def test_official_octahedral_decode(signal):
    import shutil
    import subprocess

    root = Path(__file__).resolve().parents[1]
    if not shutil.which("node") or not (root / "node_modules/meshoptimizer").exists():
        pytest.skip("Requires the checkout's Node development packages")
    program = """
    import { MeshoptEncoder as m } from 'meshoptimizer'
    await m.ready
    const normals = new Float32Array([1,0,0,0, 0,-1,0,0, 0,0,1,0, 0,0,-1,0])
    const oct = m.encodeFilterOct(normals, 4, 8, 12)
    process.stdout.write(m.encodeGltfBuffer(oct, 4, 8, 'ATTRIBUTES'))
    """
    encoded = subprocess.check_output(["node", "--input-type=module", "-e", program], cwd=root, timeout=30)
    doc, data = parse_glb(signal.read_bytes())
    ext = "EXT_meshopt_compression"
    doc["extensionsRequired"] = doc["extensionsUsed"] = [ext, "KHR_mesh_quantization"]
    doc["buffers"].append(dict(byteLength=32, extensions={ext: dict(fallback=True)}))
    idx = doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"]
    doc["accessors"][idx].update(componentType=5122, normalized=True)
    doc["bufferViews"][doc["accessors"][idx]["bufferView"]] = dict(buffer=1, byteLength=32, byteStride=8,
        extensions={ext: dict(buffer=0, byteOffset=len(data), count=4, byteLength=len(encoded),
                              mode="ATTRIBUTES", filter="OCTAHEDRAL", byteStride=8)})
    data += encoded
    doc["buffers"][0]["byteLength"] = len(data)
    signal.write_bytes(pack_glb(doc, data + bytes(-len(data)%4)))
    result, _ = read_static(signal)
    np.testing.assert_allclose(result.levels[0][1][0].normals, [[1,0,0], [0,-1,0], [0,0,1], [0,0,-1]])
