"""A normal map with green up the picture looks raised where it is raised, whichever way the UVs are turned (#62)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from greenware.bundle.read import read_bundle
from greenware.view.device import SUN, camera, drawing
from greenware.view.scene import level_mesh, wind_roots
from helpers.three_ways import sdk

PROGRAM = '''import numpy as np
from greenware import Asset, mesh


def dome(x, z):
    """Height of a dome in the middle of a 1 m plate, and its slope to the right and upwards."""
    d = np.maximum(np.hypot(x, z), 1e-9)
    inside = d < 0.35
    fall = -0.05 * np.pi / 0.35 * np.sin(np.pi * d / 0.35) * inside
    return 0.05 * (1 + np.cos(np.pi * d / 0.35)) * inside, fall * x / d, fall * z / d


def picture(n=256):
    """The dome as a normal map: red above 128 on its right side, green above 128 on its top side."""
    x, down = np.meshgrid((np.arange(n) + 0.5) / n - 0.5, (np.arange(n) + 0.5) / n - 0.5)
    _, right, up = dome(x, -down)
    v = np.stack([-right, -up, np.ones_like(x)], -1)
    return np.rint(127.5 + 127.5 * v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.uint8)


def solid(sign, n=64):
    """The same dome, or a dent, as real triangles."""
    x, z = [k.ravel() for k in np.meshgrid(np.linspace(-0.5, 0.5, n + 1), np.linspace(-0.5, 0.5, n + 1))]
    h, right, up = dome(x, z)
    a = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    tri = np.concatenate([np.c_[a, a + 1, a + n + 2], np.c_[a, a + n + 2, a + n + 1]])
    return mesh(np.c_[x, -sign * h, z], tri, normals=np.c_[-sign * right, -np.ones_like(x), -sign * up])


# The UV at each plate's bottom left, bottom right, top right and top left corner.
LAYOUTS = {
    "upright": [(0, 1), (1, 1), (1, 0), (0, 0)],
    "upside_down": [(0, 0), (1, 0), (1, 1), (0, 1)],
    "mirrored": [(1, 1), (0, 1), (0, 0), (1, 0)],
    "quarter_turn": [(1, 1), (1, 0), (0, 0), (0, 1)],
}


def build(p):
    asset = Asset("plates")
    asset.material("plain", base_color="#909090")
    asset.material("mapped", base_color="#909090", normal_map=picture())
    asset.part(solid(1), group="dome", material="plain")
    asset.part(solid(-1), group="dent", material="plain", at=(1, 0, 0))
    corners = [(-0.5, 0, -0.5), (0.5, 0, -0.5), (0.5, 0, 0.5), (-0.5, 0, 0.5)]
    for k, (name, uv) in enumerate(LAYOUTS.items()):
        asset.part(mesh(corners, [(0, 1, 2), (0, 2, 3)], uv0=uv), group=name, material="mapped", at=(k + 2, 0, 0))
    return asset
'''
PLATES = ("dome", "dent", "upright", "upside_down", "mirrored", "quarter_turn")


@pytest.fixture
def plates(workspace):
    (workspace / "programs" / "plates.gw.py").write_text(PROGRAM, encoding="utf-8")
    return read_bundle(Path(sdk("build", program="programs/plates.gw.py", pictures=False)["bundle"]))


@pytest.mark.parametrize("stream", [True, False], ids=["TANGENT", "no TANGENT"])
def test_a_mapped_plate_is_shaded_as_the_real_dome_is(plates, stream):
    """The sun stands above and to the left, so a map read the wrong way along either side shades unlike the dome."""
    meshes = level_mesh(plates, 0, None, wind_roots(plates))
    if not stream:
        meshes = [replace(m, tangents=None) for m in meshes]
    size = 96
    middle = np.array([2.5, 0., 0.])
    cam, eye = camera(middle, [0, 0, 1], 6, 3)
    light, _ = camera(middle, SUN, 12, 6)
    with drawing("cpu") as gpu:
        image = gpu.view([gpu.upload(m) for m in meshes], cam, eye, light, (6 * size, 6 * size), shadows=False)
    grey = np.asarray(image.convert("L"), dtype=float)[5 * size // 2:7 * size // 2]
    # Leave out each plate's edge, where its neighbour's pixels begin.
    tiles = {name: grey[8:-8, k * size + 8:(k + 1) * size - 8] for k, name in enumerate(PLATES)}
    like = {name: np.corrcoef(tiles["dome"].ravel(), tile.ravel())[0, 1] for name, tile in tiles.items()}
    assert like["dent"] < -.5, like
    assert all(like[name] > .97 for name in PLATES[2:]), like


def test_the_files_bitangent_points_up_the_picture(plates):
    """glTF gives the bitangent as cross(N, T) * w. Blender's exporter and MikkTSpace for glTF point it against +V."""
    checked = 0
    for _, prims in plates.levels:
        for p in (p for p in prims if p.tangents is not None):
            for a, b, c in p.indices:
                (u1, v1), (u2, v2) = p.uv0[b] - p.uv0[a], p.uv0[c] - p.uv0[a]
                along_v = ((p.positions[c] - p.positions[a]) * u1 - (p.positions[b] - p.positions[a]) * u2) / (u1*v2 - u2*v1)
                up = np.cross(p.normals[a], p.tangents[a, :3]) * p.tangents[a, 3]
                assert up @ along_v / np.linalg.norm(along_v) == pytest.approx(-1, abs=1e-5)
                checked += 1
    assert checked == 8
