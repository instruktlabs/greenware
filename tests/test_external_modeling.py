"""A still mesh from another tool becomes a program. Only the first test runs without tools of its own.

GREENWARE_GLTF_TOOLS names the folder that holds the npm packages in docs/external-modeling.md.
"""
import io
import json
import os
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from greenware import build, read
from greenware.bundle import meshopt
from greenware.bundle.read import parse_glb
from greenware.bundle.runtime import pack_glb
from greenware.optimize import optimize

TOOLS = Path(__file__).resolve().parents[1] / "tools"
PACKAGES = os.environ.get("GREENWARE_GLTF_TOOLS")
with_packages = pytest.mark.skipif(not PACKAGES, reason="set GREENWARE_GLTF_TOOLS to the folder with the npm packages")


def test_the_program_turns_mirrors_and_colors_a_part_as_gltf_draws_it(workspace):
    """The expected mesh comes from glTF's own rules, with the normals taken from the placed triangles."""
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype="<f4")
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype="<u4")
    positions, local = corners[faces].reshape(-1, 3), np.arange(12, dtype="<u4").reshape(4, 3)
    flat = np.cross(positions[1::3] - positions[::3], positions[2::3] - positions[::3])
    normals = np.repeat(flat / np.linalg.norm(flat, axis=1)[:, None], 3, axis=0).astype("<f4")
    uvs = np.tile(np.array([[0, 0], [1, 0], [0, 1]], dtype="<f4"), (4, 1))
    colors = np.tile(np.array([[.2, .4, .6]], dtype="<f4"), (12, 1))
    picture = io.BytesIO()
    Image.new("RGB", (4, 4), (200, 40, 20)).save(picture, "PNG")
    world = np.eye(4)
    world[:3, :3] = [[0, -2, 0], [1, 0, 0], [0, 0, -.5]]  # a quarter turn, a stretch and a mirror
    world[:3, 3] = [3, 4, 5]
    assert np.linalg.det(world) < 0

    data, streams = bytearray(), {}
    for key, values in (("POSITION", positions), ("NORMAL", normals), ("TEXCOORD_0", uvs), ("COLOR_0", colors),
                        ("indices", local)):
        streams[key] = [len(data), *values.shape, values.dtype.str]
        data += values.tobytes()
    settings = {"base_color": [1, 1, 1, 1], "metallic": 0, "roughness": .5, "double_sided": True, "alpha_mode": "MASK",
                "alpha_cutoff": .3, "glow": [0, .1, 0], "base_map": {"image": [len(data), len(picture.getvalue())]}}
    folder = workspace / "programs/tetra"
    folder.mkdir()
    (folder / "arrays.bin").write_bytes(data + picture.getvalue())
    (folder / "parts.json").write_text(json.dumps({"asset": "tetra", "materials": {"surface0": settings}, "parts": [
        {"node": "tip", "group": "part0", "world": world.T.ravel().tolist(), "material": "surface0",
         "streams": streams}]}))
    shutil.copy(TOOLS / "static_mesh.gw.py.in", folder / "tetra.gw.py")

    model = read(build(program="programs/tetra/tetra.gw.py", pictures=False).bundle)
    part, = model.parts
    x, y, z = (corners @ world[:3, :3].T + world[:3, 3]).T
    placed = np.column_stack((x, -z, y))
    got = part.positions[part.indices]
    assert {tuple(sorted(map(tuple, t.round(4).tolist()))) for t in got} == \
        {tuple(sorted(map(tuple, t.round(4).tolist()))) for t in placed[faces]}
    outward = np.cross(got[:, 1] - got[:, 0], got[:, 2] - got[:, 0])
    assert ((got.mean(axis=1) - placed.mean(axis=0)) * outward).sum(axis=1).min() > 0
    outward /= np.linalg.norm(outward, axis=1)[:, None]
    np.testing.assert_allclose(part.normals[part.indices], np.repeat(outward[:, None], 3, axis=1), atol=.01)


def bridge(source, *args, refused=None):
    done = subprocess.run(["node", str(TOOLS / "glb_bridge.mjs"), PACKAGES, str(source), *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8", timeout=60)
    if refused:
        assert done.returncode == 1 and refused in done.stderr, done
        return None
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@with_packages
def test_a_sculta_design_is_built_and_compressed_without_loss(workspace):
    source = workspace / "vent.glb"
    subprocess.run(["node", str(Path(PACKAGES) / "node_modules/sculta-3d/bin/sculta.mjs"), "eval", "--strict", "--unit",
                    "m", "--out", str(source), str(TOOLS / "vent.sculta")], check=True, timeout=60)
    bridge(source, workspace / "programs/vents", "Bad name", refused="a name of lowercase letters")
    assert not (workspace / "programs/vents").exists()
    assert bridge(source, workspace / "programs/vents", "vents")["parts"] == 1
    bridge(source, workspace / "programs/vents", "vents", refused="exists: give a new folder")
    folder = workspace / build(program="programs/vents/vents.gw.py", pictures=False).bundle
    part, = read(str(folder)).parts
    np.testing.assert_allclose(np.ptp(part.positions, axis=0), [.48, .32, .024], atol=1e-6)

    optimize(str(folder), str(workspace / "small"), profile="exact", omit_test=True)
    plain, small = bridge(folder / "vents.glb", "--inspect"), bridge(workspace / "small/vents.glb", "--inspect")
    assert small["geometry"] == plain["geometry"] and small["warnings"] == 0 and small["bytes"] < plain["bytes"]
    assert small["extensions"] == ["EXT_meshopt_compression"]
    bridge(folder / "vents.glb", workspace / "programs/again", "again", refused="carries TEXCOORD_1")

    # The design compressed first gives the same program.
    (workspace / "packed.glb").write_bytes(pack_glb(*meshopt.pack(*parse_glb(source.read_bytes()))))
    bridge(workspace / "packed.glb", workspace / "programs/packed", "vents")
    first, second = (json.loads((workspace / "programs" / name / "parts.json").read_text(encoding="utf-8"))
                     for name in ("vents", "packed"))
    assert first["parts"] == second["parts"] and first["source"]["sha256"] == sha256(source.read_bytes()).hexdigest()
    ends = [Path(workspace, "programs", name, "arrays.bin").read_bytes() for name in ("vents", "packed")]
    start, count, size, _ = first["parts"][0]["streams"]["POSITION"]
    assert ends[0][start:start + count * size * 4] == ends[1][start:start + count * size * 4]


@with_packages
def test_a_moving_asset_is_refused(workspace):
    program = TOOLS / "wind_vane.gw.py"
    source = workspace / build(program=str(program), pictures=False).bundle / "wind_vane.glb"
    assert bridge(source, "--inspect")["clips"] == ["test", "turn"]
    bridge(source, workspace / "programs/vane", "vane", refused="the GLB has a skin")


@with_packages
def test_maps_and_placement_come_across(workspace):
    """A textured triangle without indices, on a turned node inside a moved one."""
    pictures = [io.BytesIO() for _ in range(2)]
    for picture, color in zip(pictures, ((200, 40, 20), (128, 128, 255))):
        Image.new("RGB", (4, 4), color).save(picture, "PNG")
    blocks = [np.array(rows, dtype="<f4").tobytes() for rows in (
        [[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 1]] * 3, [[0, 0], [1, 0], [0, 1]])]
    blocks += [picture.getvalue() for picture in pictures]
    data, views = bytearray(), []
    for block in blocks:
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(block)})
        data += block + bytes(-len(block) % 4)
    half = .5 ** .5
    source = workspace / "sign.glb"
    source.write_bytes(pack_glb({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"translation": [0, 0, 2], "children": [1]},
                  {"name": "sign", "rotation": [0, half, 0, half], "mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "material": 0}]}],
        "materials": [{"name": "paint", "alphaMode": "BLEND", "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0}, "roughnessFactor": .25}, "normalTexture": {"index": 1, "scale": .5}}],
        "textures": [{"source": 0}, {"source": 1}],
        "images": [{"bufferView": 3, "mimeType": "image/png"}, {"bufferView": 4, "mimeType": "image/png"}],
        "bufferViews": views, "buffers": [{"byteLength": len(data)}], "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"}]}, bytes(data)))
    bridge(source, workspace / "programs/sign", "sign")
    folder = workspace / build(program="programs/sign/sign.gw.py", pictures=False).bundle
    # In glTF the quarter turn about +Y takes +X to -Z and leaves +Y. Two metres forward is -2 on a program's Y axis.
    part, = read(str(folder)).parts
    found = {tuple(p) for p in part.positions.astype(float).round(4) + 0.}
    assert found == {(0., -2., 0.), (0., -1., 0.), (0., -2., 1.)}
    doc, binary = parse_glb((folder / "sign.glb").read_bytes())
    material, = doc["materials"]
    assert material["alphaMode"] == "BLEND" and material["normalTexture"]["scale"] == .5
    assert material["pbrMetallicRoughness"]["roughnessFactor"] == .25
    for texture, color in ((material["pbrMetallicRoughness"]["baseColorTexture"], (200, 40, 20)),
                           (material["normalTexture"], (128, 128, 255))):
        view = doc["bufferViews"][doc["images"][doc["textures"][texture["index"]]["source"]]["bufferView"]]
        picture = Image.open(io.BytesIO(binary[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]))
        assert picture.convert("RGB").getpixel((1, 1)) == color
