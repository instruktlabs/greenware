"""How open a place on a surface is to the space around it, by casting rays at real triangles.

Experimental: names and results may change between releases.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenware._arrays import real, reals, triples, whole
from greenware._optional import needed_by

__all__ = ["Exposure", "exposure"]


@dataclass(frozen=True)
class Exposure:
    """`visibility` is the open share of the sky over each site, 0 to 1, with what lies straight ahead counting most.

    `bent` is the unit direction the open part lies in: the site's own normal when all or nothing is open. `clearance`
    is the shortest ray that hit something within the radius, from the ray's start, and infinite when none did.
    """

    visibility: np.ndarray
    bent: np.ndarray
    clearance: np.ndarray


def exposure(vertices, triangles, sites, normals, *, radius, bias, samples=512):
    """Cast rays from each of `sites` over the half space its normal points into, and weigh what they hit.

    A hit within half of `radius` blocks its ray fully. From there it blocks less and less, and nothing at `radius`.
    Rays start `bias` along the normal, so a site on the mesh does not hit its own triangle. Both sides of a triangle
    block. `samples` directions (32 to 65,536) cover the whole sphere evenly and are the same in every run, so half
    of them count at each site. A gap narrower than their spacing can be missed: compare with more of them. All
    lengths are in the mesh's units. Needs libigl (the skin extra).
    """
    radius = real(radius, "radius", above=0)
    bias = real(bias, "bias", above=0, below=radius)
    samples = whole(samples, "samples", 32, 65536)
    v = np.ascontiguousarray(reals(vertices, "vertices", (None, 3)))
    f = np.ascontiguousarray(triples(triangles, "triangles", len(v)), dtype=np.int64)
    p = reals(sites, "sites", (None, 3))
    n = reals(normals, "normals", (len(p), 3))
    lengths = np.linalg.norm(n, axis=1)
    if (lengths <= 0).any() or not np.isfinite(lengths).all():
        raise ValueError(f"normals row {np.flatnonzero(~(lengths > 0) | np.isinf(lengths))[0]} has no direction")
    n = n / lengths[:, None]
    with needed_by("exposure"):
        import igl
    tree = igl.AABB()
    tree.init(v, f)
    # A Fibonacci sphere: equal steps in height, each turned by the golden angle.
    i = np.arange(samples, dtype=np.float64)
    z = 1 - 2 * (i + 0.5) / samples
    r = np.sqrt(1 - z * z)
    a = i * (np.pi * (3 - np.sqrt(5.0)))
    rays = np.column_stack([r * np.cos(a), r * np.sin(a), z])
    visibility = np.zeros(len(n))
    bent = n.copy()
    clearance = np.full(len(n), np.inf)
    batch = max(1, 131072 // samples)
    for k in range(0, len(p), batch):
        take = slice(k, k + batch)
        dots = n[take] @ rays.T
        site, ray = np.nonzero(dots > 0)
        hit, t, _ = tree.intersect_ray_first(v, f, p[k + site] + bias * n[k + site], rays[ray])
        blocked = (hit >= 0) & (t > 0) & (t < radius)  # t holds anything at all where a ray missed
        np.minimum.at(clearance, k + site[blocked], t[blocked])
        u = np.clip(2 * t[blocked] / radius - 1, 0, 1)
        w = dots.clip(min=0)
        total = w.sum(axis=1)
        w[site[blocked], ray[blocked]] *= u * u * (3 - 2 * u)
        visibility[take] = (w.sum(axis=1) / total).clip(0.0, 1.0)
        # Even with nothing in the way the rays' mean is a little off the normal, so an open site keeps its normal.
        mean = w @ rays
        length = np.linalg.norm(mean, axis=1)
        use = (w > 0).any(axis=1) & (visibility[take] <= 1.0 - 1e-12) & (length > 1e-12)
        bent[k + np.flatnonzero(use)] = mean[use] / length[use, None]
    for result in (visibility, bent, clearance):
        result.flags.writeable = False
    return Exposure(visibility, bent, clearance)
