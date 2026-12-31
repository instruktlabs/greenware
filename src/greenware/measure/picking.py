"""Find the place on a mesh behind a point of a picture.

Experimental: names and results may change between releases.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely

from greenware._arrays import reals, triples
from greenware.measure.patch import PatchSamples

__all__ = ["SurfaceHits", "pick_surface"]


@dataclass(frozen=True)
class SurfaceHits(PatchSamples):
    """PatchSamples with the row of the triangle hit and its depth. A miss has triangle -1 and infinite depth."""

    triangle: np.ndarray
    depth: np.ndarray


def _cross(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def pick_surface(projected, triangles, query, *, perspective=True):
    """The nearest triangle behind each `query` point (x, y) of a picture, and the place on it.

    `projected` is every vertex as the camera sees it: x and y in the picture, in the units of `query`, and the depth
    straight ahead of the camera. That is not the distance to the eye and not a depth buffer's value. All depths must
    be above 0, so cut away what lies behind the camera first. With `perspective=False` the picture is orthographic.

    Both sides of a triangle can be hit, and of two at one depth the first row is taken. Triangles seen edge on are
    passed over. Use the vertices in the very pose of the picture. The hits then fit the same mesh in any other pose.
    Anything the renderer moves, cuts out or draws from elsewhere is not known here, so check a hit against an id or
    a depth picture where there is one.
    """
    p = reals(projected, "projected", (None, 3))
    faces = triples(triangles, "triangles", len(p))
    q = reals(query, "query", (None, 2))
    if not isinstance(perspective, (bool, np.bool_)):
        raise TypeError(f"perspective must be True or False, got {perspective!r}")
    behind = np.flatnonzero(p[:, 2] <= 0)
    if len(behind):
        raise ValueError(f"vertex {behind[0]} has depth {p[behind[0], 2]:g}, and depth must be above 0. Leave out what "
                         "is behind the camera, and give the depth ahead of it as a positive number")
    xy = p[faces, :2]
    low, high = xy.min(axis=1), xy.max(axis=1)
    tree = shapely.STRtree(shapely.box(low[:, 0], low[:, 1], high[:, 0], high[:, 1]))
    first, u, v = xy[:, 0], xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    area = _cross(u, v)
    seen = np.abs(area) > np.finfo(float).eps * 16 * (high - low).max(axis=1) ** 2
    found = np.full(len(q), -1, dtype=np.intp)
    depth = np.full(len(q), np.inf)
    weights = np.zeros((len(q), 3))
    batch = max(1, min(16384, 2000000 // len(faces)))  # many stacked sheets give many candidates for each point
    for start in range(0, len(q), batch):
        point, face = tree.query(shapely.points(q[start:start + batch]))
        point, face = point[seen[face]] + start, face[seen[face]]
        offset = q[point] - first[face]
        s, t = _cross(offset, v[face]) / area[face], _cross(u[face], offset) / area[face]
        parts = np.column_stack([1.0 - s - t, s, t])
        inside = (parts >= -1e-10).all(axis=1)
        point, face, parts = point[inside], face[inside], np.maximum(0.0, parts[inside])
        z = p[faces[face], 2]
        if perspective:
            # A step across the picture covers more surface where that is further away: weigh each corner by 1 / z.
            parts = parts * (z.min(axis=1)[:, None] / z)
        parts /= parts.sum(axis=1, keepdims=True)
        ahead = (parts * z).sum(1)
        order = np.lexsort((face, ahead, point))
        nearest = order[np.diff(point[order], prepend=-1) != 0]
        rows = point[nearest]
        found[rows], depth[rows], weights[rows] = face[nearest], ahead[nearest], parts[nearest]
    return SurfaceHits(faces[np.maximum(found, 0)], weights, found >= 0, found, depth)
