"""Whether a baked normal map leans the way the detailed surface does.

Experimental: names and results may change between releases.

A normal map can look plausible and still be wrong: green pointing down, a picture turned over, or relief at half its
depth. This reads the map as glTF does, through the UVs of the mesh that wears it, and compares it with the detailed
mesh it stands for. Needs libigl, which the skin extra brings. Greenware calls none of this in a build.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenware._arrays import real, reals, triples, whole
from greenware._optional import needed_by

__all__ = ["MapAgreement", "normal_map_agreement"]

FEWEST = 30   # places that must lean along one side of the picture before its channel gets an answer
LEVEL = .005  # a map slope below this is level: 128, the middle of an 8-bit channel, is not quite zero
STEPS = 12    # towards the point straight out from the mesh; each at least halves what is left on slopes up to 45 degrees


@dataclass(frozen=True)
class MapAgreement:
    """How a map's slopes compare with the surface's, over the places where the surface leans enough to tell.

    `agree` is the share of them where the map leans within 45 degrees of the same way. A map that has nothing to do
    with the surface gets about a quarter. `red` and `green` are the shares where that channel leans to the right side,
    across the picture and up it, each over the places where the surface leans that way: near 1 is right, near 0 is a
    flipped channel, and about a half is the wrong picture, one in the wrong place or a level map. Either is NaN when
    too little of the surface leans that way, as on ridges that all run one way. `strength` is the map's slope over the
    surface's, at the median: 1 is the same depth, and near 0 the map is level.

    `compared`, `flat` and `missed` count the places: used, too level to tell, and without an answer because the
    detailed surface is not within reach there or the UVs have no area.
    """

    agree: float
    red: float
    green: float
    strength: float
    compared: int
    flat: int
    missed: int


def _unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(length > 0, length, 1)


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _directions(image):
    """The map's three channels as -1 to 1, one row of texels after another from the top."""
    pixels = np.asarray(image)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4) or not pixels.size:
        raise ValueError(f"image needs rows, columns and 3 or 4 channels, got shape {pixels.shape}. "
                         "A height map has to be turned into a normal map first")
    if pixels.dtype == np.uint8:
        return pixels[..., :3] / 127.5 - 1
    if pixels.dtype.kind != "f":
        raise ValueError(f"image needs uint8 values or fractions from 0 to 1, got {pixels.dtype}")
    pixels = reals(pixels[..., :3], "image")
    if pixels.min() < 0 or pixels.max() > 1:
        raise ValueError(f"image has fractions from {pixels.min():g} to {pixels.max():g}. Store a direction from -1 to 1 "
                         "as 0 to 1")
    return pixels * 2 - 1


def _spread(corners, count):
    """`count` places spread evenly over the triangles: the triangle of each, and its weights."""
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    until = np.cumsum(area)
    if until[-1] <= 0:
        raise ValueError("the triangles have no area. Check the positions")
    k = np.arange(count)
    row = np.searchsorted(until, (k + .5) / count * until[-1], side="right").clip(max=len(area) - 1)
    # Two steps that never line up, so the places fill each triangle without clumps and are the same every time.
    a, b = np.sqrt((.5 + k * .7548776662466927) % 1), (.5 + k * .5698402909980532) % 1
    return row, np.column_stack((1 - a, a * (1 - b), a * b))


def _straight_out(places, normals, points, faces, reach):
    """The detailed triangle met straight out from each place along its normal, or straight in, and -1 for none.

    Looks up the nearest point again and again, each time from the height of the last one. Where the two agree, the
    point lies on the normal.
    """
    with needed_by("normal_map_agreement"):
        import igl
    found = np.full(len(places), -1)
    height = np.zeros(len(places))
    todo = np.arange(len(places))
    for _ in range(STEPS):
        start = places[todo] + normals[todo] * height[todo, None]
        square, face, closest = igl.point_mesh_squared_distance(start, points, faces)
        height[todo] = _dot(closest - places[todo], normals[todo])
        there = square <= (1e-3 * reach) ** 2
        found[todo[there]] = face[there]
        todo = todo[~there & (np.abs(height[todo]) <= reach)]
        if not len(todo):
            break
    found[np.abs(height) > reach] = -1
    return found


def normal_map_agreement(positions, triangles, normals, uv, image, detail_positions, detail_triangles, *,
                         max_distance, normal_scale=1.0, least_deg=4.0, samples=20_000) -> MapAgreement:
    """Compare a normal map, on the mesh that wears it, with the detailed mesh it was baked from.

    The first four are the plain mesh: its vertices, triangles, vertex normals and UVs, as `greenware.read` gives
    them. `image` is the map as uint8 or as fractions from 0 to 1, its first row at V = 0. Both meshes are in the same
    place and units. From each of `samples` places the detailed surface is looked for along the normal, out and in, up
    to `max_distance`. Places where it leans less than `least_deg` from the plain mesh are left out: an 8-bit map
    cannot hold much less than half a degree.

    It compares directions, not pixels, and takes the texel nearest to each place. Each triangle's own faces give the
    detailed slope, so a detailed mesh coarser than the map counts against it.
    """
    p = reals(positions, "positions", (None, 3))
    f = triples(triangles, "triangles", len(p))
    n, t = reals(normals, "normals", (len(p), 3)), reals(uv, "uv", (len(p), 2))
    picture = _directions(image)
    q = reals(detail_positions, "detail_positions", (None, 3))
    g = triples(detail_triangles, "detail_triangles", len(q))
    reach = real(max_distance, "max_distance", above=0)
    scale = real(normal_scale, "normal_scale", above=0)
    least = np.tan(np.radians(real(least_deg, "least_deg", above=0, below=80)))
    count = whole(samples, "samples", 100)

    row, weights = _spread(p[f], count)
    ids = f[row]
    places, normal, at = (np.einsum("ij,ijk->ik", weights, v[ids]) for v in (p, n, t))
    lost = np.flatnonzero(np.linalg.norm(normal, axis=1) < 1e-6)
    if len(lost):
        raise ValueError(f"triangle {row[lost[0]]} has normals that are zero or cancel out. Give it normals of its own")
    normal = _unit(normal)

    # The frame glTF reads a map in: right along +U, and up the picture, which is against V.
    e1, e2 = p[ids[:, 1]] - p[ids[:, 0]], p[ids[:, 2]] - p[ids[:, 0]]
    d1, d2 = t[ids[:, 1]] - t[ids[:, 0]], t[ids[:, 2]] - t[ids[:, 0]]
    turn = np.sign(d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1])[:, None]
    along = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) * turn
    upward = (e1 * d2[:, :1] - e2 * d1[:, :1]) * turn
    right = _unit(along - normal * _dot(along, normal)[:, None])
    up = np.cross(normal, right)
    up *= np.where(_dot(up, upward) < 0, -1, 1)[:, None]

    hit = _straight_out(places, normal, q, g.astype(np.int64), reach)
    a, b, c = q[g[hit]].transpose(1, 0, 2)
    facing = _unit(np.cross(b - a, c - a))
    out = _dot(facing, normal)
    known = (hit >= 0) & (turn[:, 0] != 0) & (right != 0).any(axis=1) & (out > .1)
    if not known.any():
        raise ValueError(f"the detailed surface is nowhere within max_distance={reach:g} of the mesh, facing the same "
                         "way. Check that both are in the same place and units, and that the UVs have area")
    surface = np.column_stack((_dot(facing, right), _dot(facing, up)))[known] / out[known, None]
    high, wide = picture.shape[:2]
    column, line = (np.floor(at[known, k] * size).astype(np.int64) % size for k, size in enumerate((wide, high)))
    texel = picture[line, column]
    drawn = texel[:, :2] / np.maximum(texel[:, 2:], 1e-3)
    drawn = np.where(np.abs(drawn) < LEVEL, 0, drawn) * scale

    steep = np.linalg.norm(surface, axis=1)
    tell = steep >= least
    if not tell.any():
        raise ValueError(f"the detailed surface leans {least_deg:g} degrees from the mesh nowhere, so no slope can be "
                         "compared. Lower least_deg, or check that this is the detailed mesh")
    surface, drawn, steep = surface[tell], drawn[tell], steep[tell]
    depth = np.linalg.norm(drawn, axis=1)
    same = _dot(surface, drawn) >= np.cos(np.pi / 4) * steep * depth
    sides = []
    for k in range(2):
        leaning = np.abs(surface[:, k]) >= least
        # A level place is neither right nor flipped, so it counts as a half.
        sides.append(float((np.sign(surface[leaning, k] * drawn[leaning, k]) + 1).mean() / 2)
                     if np.count_nonzero(leaning) >= FEWEST else float("nan"))
    return MapAgreement(float((same & (depth > 0)).mean()), *sides, float(np.median(depth / steep)),
                        len(steep), int(known.sum()) - len(steep), count - int(known.sum()))
