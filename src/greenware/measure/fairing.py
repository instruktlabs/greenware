"""Say which vertices of a mesh are safe to smooth.

Experimental: names and results may change between releases.
"""
from __future__ import annotations

import numpy as np

from greenware._arrays import reals, triples, whole
from greenware.measure.surface import crossing_pairs

__all__ = ["fairing_mask"]


def fairing_mask(positions, triangles, *, rings=2):
    """One weight per vertex for a smoothing tool: 0 to hold it still, 1 to let it move, 0.5 next to the held ones.

    Held are the triangles that pass through each other, the vertices of open edges and of edges with more than two
    triangles, and everything within `rings` (0 to 32) triangles of those. Both sides of a UV seam are open edges.
    Positions are in metres. This looks at one pose: for a moving mesh take the lowest weight over its poses, so the
    mask does not flicker. Smoothing can make new crossings, so check again afterwards.
    """
    p = reals(positions, "positions", (None, 3))
    faces = triples(triangles, "triangles", len(p))
    rings = whole(rings, "rings", 0, 32)
    corners = p[faces]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    if (area == 0).any():
        raise ValueError(f"triangle {np.flatnonzero(area == 0)[0]} has no area. Remove it before smoothing")
    sides = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    edges, uses = np.unique(sides, axis=0, return_counts=True)
    held = np.zeros(len(p), dtype=bool)
    held[edges[uses != 2]] = True
    pairs = crossing_pairs(corners)
    if pairs is None:
        raise ValueError("too many triangles lie close together to look for crossings. Pass a smaller area")
    for first, second, *_ in pairs:
        held[faces[first]] = True
        held[faces[second]] = True
    for _ in range(rings):
        held[faces[held[faces].any(axis=1)]] = True
    mask = (~held).astype(np.float32)
    mask[faces[held[faces].any(axis=1)]] *= 0.5
    return mask
