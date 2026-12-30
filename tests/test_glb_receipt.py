"""Decoded GLB checks against an independent reader. No downloaded fixture."""

import json
import os
import subprocess
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from greenware.bundle.glb import _Bin
from greenware.bundle.read import parse_glb
from greenware.bundle.runtime import pack_glb
from greenware.motion.interchange import animated_glb, bind_rig, performance
from greenware.motion.morphs import morphed_glb

TOOLS = Path(__file__).resolve().parents[1] / "tools"
ROOT = os.environ.get("GREENWARE_GLTF_TOOLS")
pytestmark = pytest.mark.skipif(not ROOT, reason="Set GREENWARE_GLTF_TOOLS to a prepared npm prefix")


def run(path, *args, status=0):
    result = subprocess.run(
        ["node", TOOLS / "glb_bridge.mjs", ROOT, path, *args], check=False, timeout=60, capture_output=True
    )
    assert result.returncode == status, (result.stderr, result.stdout[:200])
    return result.stderr if status == 1 else json.loads(result.stdout)


def write(path, data):
    path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
    return path


def source(*, red=45, bend=False, mix=64, offset=(0.0, 1.0, 0.0)):
    """An articulated signal with its first joint after the arm in the skin."""
    b = _Bin()
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="<f4")
    attrs = {
        "POSITION": b.add(points, "VEC3", 5126, 34962, minmax=True),
        "TEXCOORD_0": b.add(points[:, :2], "VEC2", 5126, 34962),
        "JOINTS_0": b.add(np.tile([0, 1, 0, 0], (3, 1)).astype("u1"), "VEC4", 5121, 34962),
        "WEIGHTS_0": b.add(np.tile([mix, 255 - mix, 0, 0], (3, 1)).astype("u1"), "VEC4", 5121, 34962),
    }
    b.accessors[attrs["WEIGHTS_0"]]["normalized"] = True
    q = float(np.sqrt(0.5))
    rotation = [0.0, 0.0, q, q] if bend else [0.0, 0.0, 0.0, 1.0]
    arm = np.eye(4)
    arm[:3, 3] = offset
    if bend:
        arm[:2, :2] = [[0, -1], [1, 0]]
    bind = np.array([np.linalg.inv(arm).T, np.eye(4)], dtype="<f4")
    ibm = b.add(bind, "MAT4", 5126, None)
    image = BytesIO()
    Image.new("RGB", (2, 2), (red, 100, 180)).save(image, format="PNG")
    view = b.add_bytes(image.getvalue())
    b.data += bytes(-len(b.data) % 4)
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 2]}],
        "nodes": [
            {"name": "base", "children": [1]},
            {"name": "arm", "translation": list(offset), "rotation": rotation},
            {"name": "signal", "mesh": 0, "skin": 0},
        ],
        "skins": [{"joints": [1, 0], "skeleton": 0, "inverseBindMatrices": ibm}],
        "images": [{"mimeType": "image/png", "bufferView": view}],
        "textures": [{"source": 0}],
        "materials": [
            {
                "name": "coated",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "roughnessFactor": 0.45,
                    "metallicFactor": 0.2,
                },
            }
        ],
        "meshes": [{"primitives": [{"attributes": attrs, "material": 0}]}],
        "buffers": [{"byteLength": len(b.data)}],
        "bufferViews": b.views,
        "accessors": b.accessors,
    }
    return pack_glb(doc, bytes(b.data))


def bind(raw):
    return bind_rig(
        raw,
        asset="signal",
        revision="r2",
        rest_pose="flat",
        lod=1,
        roles={"root": "base"},
        helpers={"drive": "arm"},
        controls=["crease", "follow"],
        provenance={"note": "Do not copy this free text into the receipt"},
    )


def animate(raw, *, sparse=False, peak=0.5, delta=0.125):
    times = np.arange(4) / 60.0
    xyz = np.column_stack([times, np.zeros((4, 2))])
    tracks = {"crease": [0.0, peak, -0.25, 0.0]}
    clip = performance(
        bind(raw),
        "Bend",
        hz=60,
        rotations={"base": [[0.0, 0.0, 0.0, 1.0]] * 4},
        translations={"base": xyz},
        center=xyz,
        contacts={"pad": [1.0, 0.5, 0.0, 1.0]},
        controls={**tracks, "follow": [0.0, 0.02, 0.04, 0.0]},
        phase=[0.0, 0.5, None, None],
        events=[{"tick": 2, "kind": "clear"}],
    )
    change = [[0.0, 0.0, 0.0], [0.0, 0.0, delta], [0.0, 0.0, 0.0]]
    return morphed_glb(
        animated_glb(raw, clip),
        node="signal",
        targets={"crease": [{"POSITION": change}]},
        times=times,
        clip="Bend",
        tracks=tracks,
        sparse=sparse,
    )


def test_receipt_roles_and_rest_axes(tmp_path):
    raw = source(bend=True)
    path = write(tmp_path / "signal.glb", raw)
    metadata = write(tmp_path / "rig.json", bind(raw).model_dump())
    report = run(path, "--receipt", "--metadata", metadata)
    assert report["schema"] == "greenware.glb-receipt/1"
    assert report["identity"]["rig"]["helpers"] == {"drive": "arm"}
    assert report["identity"]["rig"]["lod"] == 1
    assert "free text" not in json.dumps(report)
    (skin,) = report["skins"]
    assert skin["joints"][0]["parent"] == 0
    np.testing.assert_allclose(skin["joints"][0]["x"], [0.0, 1.0, 0.0], atol=1.0e-9)
    assert skin["maxWorldBindResidual"] < 1.0e-10
    assert report["influences"][0]["maxActive"] == 2
    assert report["influences"][0]["maxSumError"] < 1.0e-6
    legacy = run(path, "--inspect")
    assert legacy["skins"] == 1 and "schema" not in legacy
    assert report["geometry"][0]["attributes"]["POSITION"]["sha256"] == legacy["streams"]["POSITION"][0]
    stale = write(tmp_path / "old.glb", source())
    assert b"another GLB revision" in run(stale, "--receipt", "--metadata", metadata, status=1)
    invalid = bind(raw).model_dump()
    invalid["helpers"]["drive"] = "base"
    assert b"Invalid joint roles" in run(
        path, "--receipt", "--metadata", write(metadata, invalid), status=1
    )


def test_receipt_classifies_same_counts_and_names(tmp_path):
    path = write(tmp_path / "signal.glb", source())
    before = run(path, "--receipt")
    baseline = write(tmp_path / "before.json", before)
    assert not run(path, "--compare", baseline, "--strict")["changed"]
    for raw, fields in [
        (source(bend=True), {"scene", "skins"}),
        (source(red=190), {"pbr"}),
        (source(mix=60), {"geometry"}),
    ]:
        diff = run(write(path, raw), "--compare", baseline, "--strict", status=2)
        assert set(diff["changed"]) == {"storage", *fields}
        assert not diff["sameDecodedSections"]
        expected = 90 if "skins" in fields else 0
        assert diff["jointDrift"][0]["maxAxisDegrees"] == pytest.approx(expected)
    assert path.read_bytes() == source(mix=60)
    diff = run(write(path, source(offset=(0.125, 1, -0.25))), "--compare", baseline)
    (delta,) = diff["jointDrift"][0]["largestOriginChanges"]
    assert delta["joint"] == "name/arm" and delta["xyzMm"] == [125, 0, -250]
    assert b"baseline" in run(path, "--compare", write(baseline, {}), status=1)


def test_receipt_sparse_and_animated_weights(tmp_path):
    raw = source()
    path = write(tmp_path / "signal.glb", animate(raw))
    before = run(path, "--receipt")
    assert before["validation"]["errors"] == 0
    assert before["morphs"][0]["names"] == ["crease"]
    (take,) = before["animations"]
    assert take["performance"]["hz"] == 60
    assert take["performance"]["controls"] == ["crease", "follow"]
    assert take["performance"]["contacts"] == ["pad"]
    assert take["performance"]["phaseTicks"] == 2
    assert take["performance"]["events"] == 1
    assert take["channels"][-1]["keyRanges"] == [[-0.25, 0.5]]
    baseline = write(tmp_path / "before.json", before)
    diff = run(write(path, animate(raw, sparse=True)), "--compare", baseline)
    assert diff["changed"] == ["storage"] and diff["sameDecodedSections"]
    diff = run(write(path, animate(raw, peak=0.6)), "--compare", baseline)
    assert set(diff["changed"]) == {"storage", "animations"}
    diff = run(write(path, animate(raw, delta=0.1)), "--compare", baseline)
    assert set(diff["changed"]) == {"storage", "morphs"}
    d, b = parse_glb(animate(raw))
    d["animations"][0]["extras"]["greenware"]["controls"]["crease"][1] = 0.1
    assert b"weight columns disagree" in run(write(path, pack_glb(d, b)), "--receipt", status=1)
    d, b = parse_glb(animate(raw))
    d["nodes"][1]["translation"][1] += 1.0
    assert b"rest pose mismatch" in run(write(path, pack_glb(d, b)), "--receipt", status=1)


def test_sidecar_requires_exact_bytes_and_filename(tmp_path):
    side = write(
        tmp_path / "signal.gw.json",
        {
            "greenware": "sidecar-1",
            "asset": "signal",
            "levels": [{"file": "full.glb"}, {"file": "compact.glb"}],
        },
    )
    d, b = parse_glb(source())
    d["asset"]["extras"] = {
        "greenware": {"sidecar": side.name, "sha256": sha256(side.read_bytes()).hexdigest()}
    }
    path = write(tmp_path / "compact.glb", pack_glb(d, b))
    report = run(path, "--receipt", "--metadata", side)
    assert report["identity"]["bundle"]["lod"] == 1
    side.write_bytes(side.read_bytes() + b"\n")
    assert b"exact linked" in run(path, "--receipt", "--metadata", side, status=1)
    # Supplying no explicit path must never follow or load an embedded filename.
    assert "bundle" not in run(path, "--receipt")["identity"]


def test_renamed_rig_matches_declared_roles_and_helpers(tmp_path):
    raw = source()
    path = write(tmp_path / "signal.glb", raw)
    declaration = write(tmp_path / "source.json", bind(raw).model_dump())
    before = run(path, "--receipt", "--metadata", declaration)
    baseline = write(tmp_path / "approved.json", before)
    d, b = parse_glb(raw)
    d["nodes"][0]["name"] = "socket"
    d["nodes"][1]["name"] = "lever"
    renamed = pack_glb(d, b)
    rig = bind_rig(
        renamed,
        asset="signal",
        revision="r3",
        rest_pose="flat",
        lod=1,
        roles={"root": "socket"},
        helpers={"drive": "lever"},
    )
    updated = write(tmp_path / "changed.json", rig.model_dump())
    path = write(tmp_path / "renamed.glb", renamed)
    (row,) = run(path, "--compare", baseline, "--metadata", updated)["jointDrift"]
    assert row["byDeclaration"] == row["renamed"] == 2
    assert row["maxAxisDegrees"] == row["maxOriginMm"] == 0
    assert row["unmatchedBefore"] == row["unmatchedAfter"] == 0


@pytest.mark.skipif(
    not os.environ.get("GREENWARE_BLENDER"), reason="Set GREENWARE_BLENDER for the axis test"
)
def test_blender_joint_axes(tmp_path):
    """An oblique two-joint linkage. Origins alone hide a changed animation frame."""
    path = write(tmp_path / "rig.glb", source(bend=True, offset=(0.75, 0.5, 0.25)))
    baseline = write(tmp_path / "approved.json", run(path, "--receipt"))
    code = """
import bpy, sys
from pathlib import Path
work = Path(sys.argv[-1])
for style in ("BLENDER", "TEMPERANCE", "FORTUNE"):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(work/"rig.glb"),bone_heuristic=style)
    bpy.ops.export_scene.gltf(filepath=str(work/(style+".glb")),export_format="GLB",
        export_extras=False,export_animations=False)
"""
    subprocess.run(
        [
            os.environ["GREENWARE_BLENDER"],
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python-expr",
            code,
            "--",
            tmp_path,
        ],
        timeout=90,
        check=True,
    )
    for style in ("BLENDER", "TEMPERANCE", "FORTUNE"):
        report = run(tmp_path / (style + ".glb"), "--compare", baseline)
        (row,) = report["jointDrift"]
        assert row["byName"] == 2 and row["maxOriginMm"] < 0.001
        assert row["zeroAxes"] == 0 and row["maxScaleChange"] < 1.0e-5
        # Blender's round-trip setting must preserve the animated rest frame.
        # Other options can change across versions. Report and inspect those.
        if style == "BLENDER":
            assert row["maxAxisDegrees"] < 0.001
        print(style, row)
