"""Portable shape derivatives, including quantized sources and independent playback."""

import json
import runpy
import shutil
import struct
import subprocess
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from greenware.bundle.read import accessor, parse_glb
from greenware.bundle.runtime import pack_glb
from greenware.motion.morphs import add_morphs, morphed_glb, unit_morphs

TOOLS = Path(__file__).resolve().parents[1] / "tools"
DEMO = runpy.run_path(str(TOOLS / "morph_panel.py"))


@pytest.fixture
def sample():
    raw, xyz = DEMO["panel"]()
    return raw, DEMO["action"](xyz)


def test_named_targets_and_clock_order(sample):
    raw, kwargs = sample
    source, before = parse_glb(raw)
    out = morphed_glb(raw, source_sha256=sha256(raw).hexdigest(), **kwargs)
    assert out == morphed_glb(raw, **kwargs)
    doc, binary = parse_glb(out)
    assert binary.startswith(before)
    assert doc["nodes"] == [{"name": "Active", "mesh": 1}, source["nodes"][1]]
    assert doc["meshes"][0] == source["meshes"][0]
    assert doc["materials"] == source["materials"]
    mesh = doc["meshes"][1]
    assert mesh["weights"] == [0, 0]
    assert mesh["extras"] == {"role": "signal", "targetNames": ["hinge", "lift"]}
    panel, base = mesh["primitives"]
    for field in ("POSITION", "NORMAL", "TANGENT"):
        acc = panel["targets"][0][field]
        delta = kwargs["targets"]["hinge"][0][field]
        np.testing.assert_allclose(accessor(doc, binary, acc), delta)
        assert doc["accessors"][acc]["type"] == "VEC3"
    idx = panel["targets"][1]["NORMAL"]
    assert panel["targets"][1]["TANGENT"] == idx
    assert base["targets"] == [{"POSITION": idx}] * 2
    assert "bufferView" not in doc["accessors"][idx]
    (anim,) = doc["animations"]
    assert anim["channels"] == [
        {"sampler": 0, "target": {"node": 0, "path": "weights"}}
    ]
    (sampler,) = anim["samplers"]
    for name, expected in (
        ("input", [0, 1, 2, 3]),
        ("output", [0, 0, 1, 0, 0, 1, 0, 0]),
    ):
        idx = sampler[name]
        assert doc["accessors"][idx]["type"] == "SCALAR"
        np.testing.assert_array_equal(accessor(doc, binary, idx), expected)


def test_unit_tracks_preserve_linear_motion_and_rest(sample):
    raw, args = sample
    signed = {"hinge": [-0.5, 1.25, 0.75, -1.5], "lift": [-1, 0, -2, -0.5]}
    original = args["targets"]
    shapes, weights, ranges = unit_morphs(original, signed, offset="origin")
    assert ranges == {"hinge": (-1.5, 1.25), "lift": (-2, 0)}
    assert list(weights) == list(shapes) == ["hinge", "lift", "origin"]
    assert weights["origin"] == [1] * 4 and shapes["origin"][1] is None
    assert all(0 <= min(w) <= max(w) <= 1 for w in weights.values())
    doc, data = parse_glb(
        morphed_glb(raw, **{**args, "targets": shapes, "tracks": weights})
    )
    mesh = doc["meshes"][1]
    assert mesh["weights"] == [0, 0, 0]
    sampler = doc["animations"][0]["samplers"][0]
    rows = accessor(doc, data, sampler["output"]).reshape(4, 3)
    for field in ("POSITION", "NORMAL", "TANGENT"):
        deltas = []
        for target in mesh["primitives"][0]["targets"]:
            acc = target[field]
            if "bufferView" in doc["accessors"][acc]:
                deltas.append(accessor(doc, data, acc))
            else:
                deltas.append(np.zeros((4, 3)))
        for time in (0, 0.125, 1.5, 2.75, 3):
            before = sum(
                np.interp(time, args["times"], signed[name]) * parts[0].get(field, 0)
                for name, parts in original.items()
            )
            after = sum(
                np.interp(time, args["times"], column) * delta
                for column, delta in zip(rows.T, deltas, strict=True)
            )
            np.testing.assert_allclose(after, before, atol=2e-7)


def test_unit_tracks_zero_high_and_constant_ranges():
    one = {"POSITION": np.ones((1, 3))}
    targets = {"zero": [one, None], "high": [None, one], "flex": [one, one]}
    tracks = {"zero": [0, 0], "high": [2, 4], "flex": [0.125, 0.9999999]}
    shapes, weights, ranges = unit_morphs(targets, tracks)
    assert ranges == {"high": (0, 4)}
    assert weights == {**tracks, "high": [0.5, 1]}
    assert list(shapes) == list(targets)
    np.testing.assert_array_equal(shapes["high"][1]["POSITION"], np.full((1, 3), 4))
    tracks["flex"] = [-2.0] * 2
    shapes, weights, ranges = unit_morphs(targets, tracks)
    assert weights["flex"] == [0, 0] and weights["morphOrigin"] == [1, 1]
    assert ranges["flex"] == (-2, 0)
    for part in shapes["morphOrigin"]:
        np.testing.assert_array_equal(part["POSITION"], np.full((1, 3), -2))
    np.testing.assert_array_equal(one["POSITION"], np.ones((1, 3)))
    assert tracks["high"] == [2, 4] and tracks["flex"] == [-2.0] * 2


@pytest.mark.parametrize(
    "invalid", [None, [0], [0, 1, 2], [0, np.inf], [False, True], [[0], [1]]]
)
def test_unit_track_errors(sample, invalid):
    _, args = sample
    with pytest.raises(ValueError):
        unit_morphs(args["targets"], {"hinge": invalid, "lift": [0, 1]})


def test_unit_shape_errors(sample):
    _, args = sample
    targets = args["targets"]
    with pytest.raises(ValueError, match="offset"):
        unit_morphs(targets, args["tracks"], offset="Hinge")
    with pytest.raises(ValueError, match="track names"):
        unit_morphs(targets, {})
    targets["hinge"][0]["POSITION"] = np.full((4, 3), 2e38)
    with pytest.raises(ValueError, match="finite"):
        unit_morphs(targets, {"hinge": [-1, 1], "lift": [0, 1]})
    for wrong in ((4, 2), (3, 3), (3,), (0, 3)):
        targets["hinge"][0]["POSITION"] = np.zeros(wrong)
        with pytest.raises(ValueError):
            unit_morphs(targets, args["tracks"])


def test_reuse_clock_across_nodes_and_preserve_first(sample):
    raw, args = sample
    old = morphed_glb(raw, **args)
    doc, binary = parse_glb(old)
    args["node"] = 1
    args["tracks"]["lift"] = [-1, -2, 0.5, 1.5]
    new = morphed_glb(old, **args)
    result, buf = parse_glb(new)
    assert buf.startswith(binary)
    assert result["meshes"][1] == doc["meshes"][1]
    (anim,) = result["animations"]
    assert anim["samplers"][0]["input"] == anim["samplers"][1]["input"]
    assert [c["target"]["node"] for c in anim["channels"]] == [0, 1]
    np.testing.assert_array_equal(
        accessor(result, buf, anim["samplers"][1]["output"])[1::2],
        args["tracks"]["lift"],
    )
    with pytest.raises(ValueError, match="revision"):
        morphed_glb(old, source_sha256=sha256(raw).hexdigest(), **args)
    with pytest.raises(ValueError, match="already"):
        morphed_glb(new, **args)


def test_static_and_quantized_coordinates(sample):
    raw, args = sample
    doc, data = parse_glb(raw)
    # Signed normalized positions, then node dequantization scale. A local
    # half-unit displacement gives a 1.5-unit world displacement along z.
    doc["extensionsUsed"] = doc["extensionsRequired"] = ["KHR_mesh_quantization"]
    doc["nodes"][0]["scale"] = [1, 2, 3]
    i = doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
    acc = doc["accessors"][i]
    xyz = accessor(doc, data, i)
    view = doc["bufferViews"][acc["bufferView"]]
    start = view["byteOffset"]
    padded = np.pad((xyz * 32767).astype("<i2"), ((0, 0), (0, 1))).tobytes()
    data = data[:start] + padded + data[start + len(padded) :]
    acc.update(componentType=5122, normalized=True, max=[32767, 32767, 0])
    view.update(byteStride=8, byteLength=len(padded))
    out = morphed_glb(pack_glb(doc, data), node=0, targets=args["targets"])
    result, buf = parse_glb(out)
    assert "animations" not in result
    assert result["accessors"][i] == acc and buf.startswith(data)
    target = result["meshes"][1]["primitives"][0]["targets"][0]["POSITION"]
    assert result["accessors"][target]["componentType"] == 5126
    assert accessor(result, buf, target)[1, 2] * result["nodes"][0]["scale"][2] == -1.5


@pytest.mark.parametrize(
    "times",
    [
        [0],
        [1, 2],
        [0, 0],
        [0, 1, 1 + 1e-10, 2],
        [0, np.nan],
        [0, np.inf],
        [0, 1e60],
        [[0, 1]],
        ["0", "1"],
    ],
)
def test_bad_clock(sample, times):
    raw, args = sample
    args["times"] = times
    with pytest.raises(ValueError):
        morphed_glb(raw, **args)


@pytest.mark.parametrize(
    "field,value",
    [
        ("node", -1),
        ("node", True),
        ("node", "absent"),
        ("node", 2),
        ("targets", {}),
        ("targets", {"turn": [None, None]}),
        ("targets", {"turn": [{"POSITION": [[0, 0, 1]]}]}),
        ("tracks", None),
        ("tracks", {"hinge": [0, 1]}),
        ("tracks", {"hinge": [0], "lift": [0]}),
        ("tracks", {"hinge": [1, 2, 3, np.inf], "lift": [0, 0, 0, 0]}),
        ("clip", None),
        ("clip", "unsafe/path"),
        ("clip", "reset"),
    ],
)
def test_invalid_options(sample, field, value):
    raw, args = sample
    args[field] = value
    with pytest.raises(ValueError):
        morphed_glb(raw, **args)


@pytest.mark.parametrize(
    "field,value",
    [
        ("POSITION", np.ones((3, 3))),
        ("NORMAL", np.full((4, 3), np.nan)),
        ("TANGENT", np.ones((4, 4))),
        ("COLOR_0", np.zeros((4, 3))),
        ("POSITION", np.full((4, 3), 1e50)),
        ("POSITION", np.ones((4, 3), bool)),
    ],
)
def test_invalid_delta(sample, field, value):
    raw, args = sample
    args["targets"]["hinge"][0][field] = value
    with pytest.raises(ValueError):
        morphed_glb(raw, **args)


def test_ambiguous_names(sample):
    raw, args = sample
    doc, data = parse_glb(raw)
    doc["nodes"][1]["name"] = "Active"
    with pytest.raises(ValueError, match="unique"):
        morphed_glb(pack_glb(doc, data), **args)
    args["targets"]["Hinge"] = args["targets"]["hinge"]
    with pytest.raises(ValueError, match="distinct"):
        morphed_glb(raw, **args)


def test_existing_clip_validation(sample):
    raw, args = sample
    first = morphed_glb(raw, **args)
    args["node"] = 1
    doc, data = parse_glb(first)
    doc["animations"].append(deepcopy(doc["animations"][0]))
    with pytest.raises(ValueError, match="unique"):
        morphed_glb(pack_glb(doc, data), **args)
    args["clip"] = "signal"
    with pytest.raises(ValueError, match="case-exact"):
        morphed_glb(first, **args)
    args["clip"] = "Signal"
    args["times"] = [0, 1.5, 2, 3]
    with pytest.raises(ValueError, match="time grid"):
        morphed_glb(first, **args)


@pytest.mark.parametrize(
    "damage",
    ["draco", "sparse", "count", "index", "buffer", "weights", "base", "chunk"],
)
def test_bad_source(sample, damage):
    raw, args = sample
    doc, data = parse_glb(raw)
    prim = doc["meshes"][0]["primitives"][0]
    acc = doc["accessors"][prim["attributes"]["POSITION"]]
    if damage == "draco":
        prim["extensions"] = {"KHR_draco_mesh_compression": {}}
    elif damage == "sparse":
        acc["sparse"] = {}
    elif damage == "count":
        acc["count"] += 1
    elif damage == "index":
        prim["attributes"]["POSITION"] = -1
    elif damage == "buffer":
        doc["buffers"][0]["byteLength"] -= 4
    elif damage == "weights":
        doc["nodes"][0]["weights"] = [1]
    elif damage == "base":
        del prim["attributes"]["TANGENT"]
    bad = pack_glb(doc, data)
    if damage == "chunk":
        bad = (
            bad[:8]
            + struct.pack("<I", len(bad) + 8)
            + bad[12:]
            + struct.pack("<I4s", 0, b"EXTR")
        )
    with pytest.raises(ValueError):
        morphed_glb(bad, **args)


def test_exclusive_path_receipt(sample, tmp_path):
    raw, args = sample
    src = tmp_path / "source.glb"
    src.write_bytes(raw)
    out = tmp_path / "new" / "active.glb"
    with pytest.raises(ValueError, match="revision"):
        add_morphs(src, out, **args, source_sha256="0" * 64)
    assert not out.exists()
    receipt = add_morphs(src, out, **args)
    generated = out.read_bytes()
    assert json.loads(json.dumps(receipt))["sha256"] == sha256(generated).hexdigest()
    assert receipt["targets"] == ["hinge", "lift"] and receipt["frames"] == 4
    assert generated == morphed_glb(raw, **args)
    for existing in (out, src):
        with pytest.raises(FileExistsError):
            add_morphs(src, existing, **args)
    assert src.read_bytes() == raw and out.read_bytes() == generated


@pytest.mark.skipif(
    not shutil.which("node"), reason="Needs local pinned meshopt decoder and Node"
)
def test_compressed_clock_and_existing_translation(sample):
    from greenware.bundle.glb import _Bin
    from greenware.bundle.meshopt import EXT, pack

    raw, args = sample
    doc, data = parse_glb(raw)
    b = _Bin()
    b.data, b.views, b.accessors = bytearray(data), doc["bufferViews"], doc["accessors"]
    seconds = np.arange(200, dtype="<f4")
    clock = b.add(seconds[:, None], "SCALAR", 5126, None, minmax=True)
    output = b.add(np.zeros((200, 3), dtype="<f4"), "VEC3", 5126, None)
    doc["animations"] = [
        {
            "name": "Signal",
            "samplers": [{"input": clock, "output": output}],
            "channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}}],
        }
    ]
    doc["buffers"][0]["byteLength"] = len(b.data)
    doc, data = pack(doc, bytes(b.data))
    assert (
        EXT in doc["bufferViews"][doc["accessors"][clock]["bufferView"]]["extensions"]
    )
    source = pack_glb(doc, data)
    args.update(times=seconds, tracks={"hinge": seconds / 200, "lift": seconds / 400})
    out = morphed_glb(source, **args)
    result, buf = parse_glb(out)
    assert buf.startswith(data)
    assert result["buffers"][1] == doc["buffers"][1]
    assert result["bufferViews"][: len(doc["bufferViews"])] == doc["bufferViews"]
    assert result["animations"][0]["channels"][0] == doc["animations"][0]["channels"][0]
    assert result["animations"][0]["samplers"][1]["input"] == clock
    args["times"] = seconds * 2
    with pytest.raises(ValueError, match="time grid"):
        morphed_glb(source, **args)


@pytest.mark.skipif(
    not shutil.which("node") or not (TOOLS.parent / "node_modules/three").exists(),
    reason="Requires the checkout's npm development dependencies",
)
@pytest.mark.parametrize("sparse", [False, True])
def test_independent_loader_and_validator(sample, tmp_path, sparse):
    raw, args = sample
    path = tmp_path / "panel.glb"
    path.write_bytes(morphed_glb(raw, **args, sparse=sparse))
    proc = subprocess.run(
        ["node", str(TOOLS / "check_morph_panel.mjs"), str(path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    proof = json.loads(proc.stdout)
    assert proof["issues"]["numErrors"] == proof["issues"]["numWarnings"] == 0
    assert len(proof["observations"]) == 6


@pytest.mark.parametrize(
    "last, kind, dtype",
    [(255, 5121, "u1"), (256, 5123, "<u2"), (65535, 5123, "<u2"), (65536, 5125, "<u4")],
)
def test_sparse_width_and_precision(last, kind, dtype):
    count = last + 9
    data = np.zeros((count, 3), dtype="<f4")
    raw = pack_glb(
        {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": data.nbytes}],
            "bufferViews": [{"buffer": 0, "byteLength": data.nbytes}],
            "accessors": [
                {"bufferView": 0, "count": count, "type": "VEC3", "componentType": 5126}
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "nodes": [{"mesh": 0}],
        },
        data.tobytes(),
    )
    data[0, 1] = 0.00000001
    data[last] = [-0.5, 0.25, 0]
    args = {"node": 0, "targets": {"bend": [{"POSITION": data}]}}
    packed = morphed_glb(raw, **args, sparse=True)
    assert len(packed) < len(morphed_glb(raw, **args))
    assert packed == morphed_glb(raw, **args, sparse=True)
    doc, binary = parse_glb(packed)
    primitive = doc["meshes"][0]["primitives"][0]
    acc = doc["accessors"][primitive["targets"][0]["POSITION"]]
    assert acc["min"] == [-0.5, 0, 0] and acc["max"] == [0, 0.25, 0]
    assert "bufferView" not in acc and acc["count"] == count
    sparse = acc["sparse"]
    assert sparse["indices"]["componentType"] == kind and sparse["count"] == 2

    def block(key, fmt):
        view = doc["bufferViews"][sparse[key]["bufferView"]]
        assert "target" not in view and "byteStride" not in view
        start = view["byteOffset"]
        assert start % 4 == 0
        return np.frombuffer(binary[start : start + view["byteLength"]], fmt)

    ids = block("indices", dtype)
    np.testing.assert_array_equal(ids, [0, last])
    restored = np.zeros_like(data)
    restored[ids] = block("values", "<f4").reshape(-1, 3)
    np.testing.assert_array_equal(restored, data)


def test_sparse_mixed_streams_round_trip(sample, tmp_path):
    raw, args = sample
    args["targets"]["hinge"][0]["TANGENT"].fill(0)
    src, dst = tmp_path / "base.glb", tmp_path / "sparse.glb"
    src.write_bytes(raw)
    add_morphs(src, dst, **args, sparse=True)
    assert dst.read_bytes() == morphed_glb(raw, **args, sparse=True)
    doc, binary = parse_glb(dst.read_bytes())
    assert binary.startswith(parse_glb(raw)[1])
    panel, bar = doc["meshes"][1]["primitives"]
    hinge, lift = panel["targets"]
    assert hinge["TANGENT"] == lift["NORMAL"] == bar["targets"][0]["POSITION"]
    assert "sparse" in doc["accessors"][hinge["POSITION"]]
    assert "bufferView" in doc["accessors"][hinge["NORMAL"]]
    assert "bufferView" in doc["accessors"][lift["POSITION"]]
    assert morphed_glb(raw, **args) == morphed_glb(raw, **args, sparse=False)
    with pytest.raises(TypeError, match="boolean"):
        morphed_glb(raw, **args, sparse="true")
    args["targets"]["hinge"][0]["POSITION"][0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        morphed_glb(raw, **args, sparse=True)


def test_sparse_still_checks_expanded_input_size(sample, monkeypatch):
    raw, args = sample
    from greenware.motion import morphs

    # Enough room for a sparse first stream and the second. Two dense
    # float32 VEC3 streams with four entries each require 96 bytes.
    monkeypatch.setattr(morphs, "MAX_EXPANDED", len(parse_glb(raw)[1]) + 92)
    with pytest.raises(ValueError, match="limit"):
        morphed_glb(raw, node=0, targets=args["targets"], sparse=True)
