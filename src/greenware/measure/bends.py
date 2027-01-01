"""How sharply the named areas of a surface bend, to hold a new variant against one that looks right.

Experimental: names and results may change between releases.

A variant of a good shape can gain a fold that the first one never had. `region_bends` measures both in the same places.
It finds folds, not a poor likeness: look at the picture as well.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenware._arrays import flags, real, reals, triples
from greenware.measure.patch import _joined, _sides

__all__ = ["RegionBend", "region_bends"]


@dataclass(frozen=True)
class RegionBend:
    """How sharply the edges of one region bend, in degrees: 0 on a flat surface. `bend_deg` is what most of them stay
    under, and `sharpest_deg` is the one at the place `at`."""

    bend_deg: float
    sharpest_deg: float
    at: np.ndarray
    edges: int


def region_bends(positions, triangles, regions, *, height, share=0.99):
    """Measure the finished form of named regions, to hold a new variant against one that is known to look right.

    `regions` gives each name a flag per vertex. An edge counts when both its ends are in the region. Triangles that
    stand less than `height` tall are left out, since rounding alone can turn their normals. `share` of the edges bend
    no more than `bend_deg`, so one stray edge does not decide it. Nothing is changed.
    """
    p = reals(positions, "positions", (None, 3))
    faces = triples(triangles, "triangles", len(p))
    height = real(height, "height", least=0)
    share = real(share, "share", above=0, most=1)
    if not isinstance(regions, dict) or not regions:
        raise TypeError("regions must be a dict such as {'nose': flags}, with one flag for each vertex")
    corners = p[faces]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.linalg.norm(cross, axis=1)
    longest = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2).max(axis=1)
    tall = (size > 0) & (size >= height * longest)
    faces, normal = faces[tall], cross[tall] / size[tall, None]
    a, b = _joined(faces, len(p))
    ends = _sides(faces)[a]
    bend = np.rad2deg(np.arccos((normal[a // 3] * normal[b // 3]).sum(axis=1).clip(-1, 1)))
    found = {}
    for name, chosen in regions.items():
        rows = np.flatnonzero(flags(chosen, f"regions[{name!r}]", (len(p),))[ends].all(axis=1))
        if not len(rows):
            raise ValueError(f"region {name!r} holds no edge between two triangles at least {height:g} tall. Select "
                             "more vertices, or lower height")
        k = rows[bend[rows].argmax()]
        found[name] = RegionBend(float(np.quantile(bend[rows], share)), float(bend[k]), p[ends[k]].mean(axis=0),
                                 len(rows))
    return found
