"""Any GLB read as one still thing to draw: its corners against three.js, and what is refused or noted."""
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest

from greenware import build
from greenware.bundle.read import parse_glb
from greenware.bundle.runtime import pack_glb
from greenware.bundle.still import read_still
from test_authored_clips import PROGRAM

ROOT = Path(__file__).resolve().parents[1]
in_three = pytest.mark.skipif(not shutil.which("node") or not (ROOT / "node_modules/three").exists(),
                              reason="needs Node and the checkout's npm packages")
SOLIDS = """
from greenware import Asset, box, sphere


def build(p):
    a = Asset("solids")
    a.part(box(.4, .2, .1, radius=.01), group="plate", material="metal")
    a.part(sphere(.1), group="knob", material="red", at=(.1, 0, .15))
    return a
"""


@pytest.fixture(scope="module")
def glbs(tmp_path_factory):
    out = {}
    for name, text in {"solids": SOLIDS, "signal": PROGRAM}.items():
        folder = tmp_path_factory.mktemp(name)
        (folder / f"{name}.gw.py").write_text(text, encoding="utf-8")
        bundle = build(folder / f"{name}.gw.py", out=folder / "out", pictures=False).bundle
        out[name] = (Path(bundle) / f"{name}.glb").read_bytes()
    return out


def corners(raw):
    """Each primitive's corners and normals, in the winding the file has."""
    bundle, placed, _ = read_still(raw)
    for made, primitive in zip(placed, bundle.levels[0][1], strict=True):
        order = primitive.indices[:, ::-1] if made.mirrored else primitive.indices
        yield made, primitive.positions[order.ravel()], primitive.normals[order.ravel()]


def same_as_three(raw, folder):
    file = folder / "still.glb"
    file.write_bytes(raw)
    run = subprocess.run(["node", str(ROOT / "tests/helpers/still_corners.mjs"), str(file)], capture_output=True,
                         text=True, encoding="utf-8", timeout=60, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    theirs, ours = json.loads(run.stdout), list(corners(raw))
    assert len(theirs) == len(ours)
    for three, (made, points, normals) in zip(theirs, ours):
        np.testing.assert_allclose(points, three["points"], atol=2e-6)
        if three["normals"]:
            assert made.mirrored == three["mirrored"]
            np.testing.assert_allclose(normals, three["normals"], atol=2e-5)
        outward(points[:, None].reshape(-1, 3, 3), normals.reshape(-1, 3, 3), made.mirrored)
    return ours


def outward(points, normals, mirrored):
    a, b, c = points.transpose(1, 0, 2)
    face = np.cross(b - a, c - a) * (-1 if mirrored else 1)
    area = np.linalg.norm(face, axis=1)
    assert ((face * normals.mean(axis=1)).sum(axis=1) >= 0)[area > 1e-9].all()


@in_three
def test_nested_mirrored_and_stretched_nodes_match_three(glbs, tmp_path):
    doc, binary = parse_glb(glbs["solids"])
    (mesh,) = [n["mesh"] for n in doc["nodes"] if "mesh" in n]
    half = np.sqrt(.5)
    doc["nodes"] += [
        {"name": "group", "translation": [1, 2, 3], "rotation": [half, 0, 0, half], "scale": [2, 1, .5]},
        {"name": "mirror", "mesh": mesh, "scale": [-1, 1, 1], "rotation": [0, half, 0, half]},
        {"name": "placed", "mesh": mesh, "matrix": [0, 2, 0, 0, -1, 0, 0, 0, 0, 0, 3, 0, 3, 0, 0, 1]}]
    last = len(doc["nodes"])
    doc["nodes"][last - 3]["children"] = [last - 2, last - 1]
    doc["scenes"][0]["nodes"].append(last - 3)
    ours = same_as_three(pack_glb(doc, binary), tmp_path)
    assert [made.name for made, *_ in ours] == ["solids"] * 2 + ["mirror"] * 2 + ["placed"] * 2
    assert [made.mirrored for made, *_ in ours] == [False] * 2 + [True] * 2 + [False] * 2


@in_three
@pytest.mark.parametrize("bent", [False, True])
def test_a_rig_stands_as_the_file_leaves_it(glbs, tmp_path, bent):
    doc, binary = parse_glb(glbs["signal"])
    assert doc["skins"] and doc["animations"]
    if bent:  # the joints no longer stand where the mesh was bound, as in a file saved in the middle of a clip
        doc["nodes"][doc["skins"][0]["joints"][-1]]["rotation"] = [0, 0, .6, .8]
    same_as_three(pack_glb(doc, binary), tmp_path)


@in_three
def test_small_integers_read_as_the_numbers_they_stand_for(glbs, tmp_path):
    doc, binary = parse_glb(glbs["solids"])
    primitive = doc["meshes"][0]["primitives"][0]
    row = doc["accessors"][primitive["attributes"]["POSITION"]]
    start = doc["bufferViews"][row["bufferView"]].get("byteOffset", 0)
    points = np.frombuffer(binary, "<f4", row["count"] * 3, start).reshape(-1, 3)
    size = float(np.abs(points).max())
    small = np.zeros((len(points), 4), dtype="<i2")
    small[:, :3] = np.round(points / size * 32767)
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": small.nbytes, "byteStride": 8})
    doc["accessors"].append({**row, "bufferView": len(doc["bufferViews"]) - 1, "byteOffset": 0, "componentType": 5122,
                             "normalized": True, "min": small.min(axis=0)[:3].tolist(),
                             "max": small.max(axis=0)[:3].tolist()})
    primitive["attributes"]["POSITION"] = len(doc["accessors"]) - 1
    doc["extensionsUsed"] = doc["extensionsRequired"] = ["KHR_mesh_quantization"]
    doc["buffers"][0]["byteLength"] = len(binary) + small.nbytes
    doc["nodes"][0]["scale"] = [size] * 3
    del doc["meshes"][0]["primitives"][1:]
    ((_, read, _),) = same_as_three(pack_glb(doc, binary + small.tobytes()), tmp_path)
    assert abs(np.abs(read).max() - size) < 1e-4


def test_a_mesh_without_normals_is_flat(glbs):
    doc, binary = parse_glb(glbs["solids"])
    for primitive in doc["meshes"][0]["primitives"]:
        del primitive["attributes"]["NORMAL"]
    for (_, points, normals), (_, was, _) in zip(corners(pack_glb(doc, binary)), corners(glbs["solids"])):
        np.testing.assert_array_equal(points, was)
        a, b, c = points.reshape(-1, 3, 3).transpose(1, 0, 2)
        face = np.cross(b - a, c - a)
        size = np.linalg.norm(face, axis=1)
        some = size > 1e-9
        np.testing.assert_allclose(normals.reshape(-1, 3, 3)[some], (face / size[:, None])[some][:, None].repeat(3, 1))


def test_a_part_scaled_to_nothing_or_flat_still_reads(glbs):
    doc, binary = parse_glb(glbs["solids"])
    for scale in ([0, 0, 0], [1, 0, 1]):
        doc["nodes"][0]["scale"] = scale
        for _, points, normals in corners(pack_glb(doc, binary)):
            assert np.isfinite(points).all()
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)


def test_materials_can_be_left_out_and_owners_keep_the_files_numbers(glbs):
    _, whole, _ = read_still(glbs["solids"])
    bundle, placed, notes = read_still(glbs["solids"], hide=["metal"])
    assert [p.material_name for p in whole] == ["metal", "red"] and notes == []
    assert placed == whole[1:] and len(bundle.levels[0][1]) == 1
    with pytest.raises(ValueError, match="no material is named 'Red'") as fault:
        read_still(glbs["solids"], hide=["Red"])
    assert "'metal', 'red'" in fault.value.next


def damaged(glbs, damage):
    doc, binary = parse_glb(glbs["signal" if damage in ("joints", "bind") else "solids"])
    mesh = doc["meshes"][0]
    primitive = mesh["primitives"][0]
    position = doc["accessors"][primitive["attributes"]["POSITION"]]
    if damage == "draco":
        doc["extensionsUsed"] = doc["extensionsRequired"] = ["KHR_draco_mesh_compression"]
    if damage == "meshopt":
        doc["extensionsUsed"] = doc["extensionsRequired"] = ["EXT_meshopt_compression"]
    if damage == "copies":
        doc["nodes"][0]["extensions"] = {"EXT_mesh_gpu_instancing": {}}
    if damage == "strip":
        primitive["mode"] = 5
    if damage == "sparse":
        position["sparse"] = {"count": 1}
    if damage == "shape":
        mesh["weights"] = [0, .5]
    if damage == "joints":
        primitive["attributes"]["JOINTS_1"] = 0
    if damage == "bind":
        doc["accessors"][doc["skins"][0]["inverseBindMatrices"]]["count"] = 1
    if damage == "loop":
        doc["nodes"][0].setdefault("children", []).append(0)
    if damage == "short":
        position["count"] = 10**7
    if damage == "nan":
        start = doc["bufferViews"][position["bufferView"]].get("byteOffset", 0)
        binary = binary[:start] + np.float32(np.nan).tobytes() + binary[start + 4:]
    if damage == "empty":
        doc["scenes"][0]["nodes"] = []
    return pack_glb(doc, binary)


@pytest.mark.parametrize("damage, said", [
    ("draco", "needs KHR_draco_mesh_compression"),
    ("meshopt", "mesh compression is not as Greenware writes it"),
    ("copies", "draws many copies"),
    ("strip", "'solids' holds triangle strips"),
    ("sparse", "sparse data"),
    ("shape", "opens with a shape key at work"),
    ("joints", "more than four joints"),
    ("bind", r"joints and 1 inverse bind matrices"),
    ("loop", "node 0 has two parents"),
    ("short", "not valid glTF"),
    ("nan", "not finite"),
    ("empty", "shows no triangles"),
])
def test_what_cannot_be_read_says_why(glbs, damage, said):
    with pytest.raises(ValueError) as fault:
        read_still(damaged(glbs, damage))
    assert re.search(said, str(fault.value)) and fault.value.next.endswith(".")


def test_what_the_picture_leaves_out_is_noted(glbs):
    doc, binary = parse_glb(glbs["solids"])
    metal, red = doc["materials"]
    metal["extensions"] = {"KHR_materials_clearcoat": {}, "KHR_materials_emissive_strength": {"emissiveStrength": 2}}
    red["emissiveTexture"] = {"index": 0}
    red["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0, "texCoord": 1}
    doc["textures"], doc["samplers"] = [{"sampler": 0}], [{"wrapS": 33071}]
    doc["extensionsUsed"] = ["KHR_materials_clearcoat", "KHR_materials_emissive_strength"]
    doc["meshes"][0]["primitives"].append({**doc["meshes"][0]["primitives"][0], "mode": 1})
    _, placed, notes = read_still(pack_glb(doc, binary))
    assert len(placed) == 2
    assert notes == ["metal: KHR_materials_clearcoat is not drawn", "red: the glow map is not drawn",
                     "red: the color map is drawn on the first UV set, without its offset or scale",
                     "red: the color map is not a PNG or JPEG, so it is not drawn",
                     "red: the color map is drawn repeating and smoothed, which the file does not ask for",
                     "solids: points and lines are not drawn"]
