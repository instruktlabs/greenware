"""Offline cosine-weighted visibility on actual triangle surfaces."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .landmarks import _count, _positive
from .patch import _real, _triangles


@dataclass(frozen=True)
class Exposure:
    """Geometric diffuse visibility and dominant open direction.

    'bent' is the normalized first moment in the same frame as the input
    normals, with the supplied normal as the fallback for full occlusion.
    'clearance' is the minimum sampled hit distance within radius or inf
    for an open hemisphere. It is not a certified mesh distance.
    """

    visibility: np.ndarray
    bent: np.ndarray
    clearance: np.ndarray


def exposure(vertices, triangles, sites, normals, *, radius, bias, samples=512):
    """Ray-trace short-range exposure at arbitrary oriented surface sites.

    radius and bias use the same units as the mesh. Sites are offset by
    bias along the supplied outward direction to avoid self-shadowing.
    Hits are two-sided. Treat open sheets and alpha-cut geometry accordingly.
    The blocking weight fades from 100% at radius/2 to 0% at radius.
    samples sets a repeatable full-sphere Fibonacci quadrature. Only rays
    in the site's positive hemisphere contribute, weighted by cosine.
    """
    if not _positive(radius) or not _positive(bias) or not 0 < bias < radius:
        raise ValueError("Supply a positive bias smaller than the finite radius")
    if not _count(samples) or not 32 <= samples <= 65536:
        raise ValueError("Expected 32 to 65536 quadrature directions")
    v = np.ascontiguousarray(_real(vertices, 3), dtype=np.float64)
    f = np.ascontiguousarray(_triangles(triangles, len(v)), dtype=np.int64)
    p = _real(sites, 3)
    n = _real(normals, 3)
    lengths = np.linalg.norm(n, axis=1)
    if (
        p.shape != n.shape
        or not len(p)
        or np.any(lengths <= 0)
        or not np.isfinite(lengths).all()
    ):
        raise ValueError("Every site needs a finite, nonzero normal")
    n = n / lengths[:, None]
    try:
        import igl
    except ImportError as exc:
        raise ImportError("Install greenware[skin] for ray visibility") from exc
    tree = igl.AABB()
    tree.init(v, f)
    i = np.arange(samples, dtype=np.float64)
    z = 1 - 2 * (i + 0.5) / samples
    r = np.sqrt(1 - z * z)
    a = i * (np.pi * (3 - np.sqrt(5.0)))
    rays = np.column_stack([r * np.cos(a), r * np.sin(a), z])
    step = max(1, 131072 // samples)
    vis = np.zeros(len(n))
    bent = n.copy()
    clearance = np.full(len(n), np.inf)
    for k in range(0, len(p), step):
        take = slice(k, k + step)
        dots = n[take] @ rays.T
        ii, jj = np.nonzero(dots > 0)
        orig = p[k + ii] + bias * n[k + ii]
        idx, t, _ = tree.intersect_ray_first(v, f, orig, rays[jj])
        # libigl leaves distance and barycentric slots unspecified on misses.
        blocked = (idx >= 0) & (t > 0) & (t < radius)
        np.minimum.at(clearance, k + ii[blocked], t[blocked])
        u = np.clip(2 * t[blocked] / radius - 1, 0, 1)
        w = dots.clip(min=0)
        total = w.sum(axis=1)
        w[ii[blocked], jj[blocked]] *= u * u * (3 - 2 * u)
        vis[take] = (w.sum(axis=1) / total).clip(0.0, 1.0)
        # Avoid quadrature offsets by preserving the supplied
        # direction on an open plane independent of its orientation.
        moment = w @ rays
        opened = (w > 0).any(axis=1)
        untouched = vis[take] > 1.0 - 1e-12
        norm = np.linalg.norm(moment, axis=1)
        use = opened & ~untouched & (norm > 1e-12)
        bent[k + np.flatnonzero(use)] = moment[use] / norm[use, None]
    for arr in (vis, bent, clearance):
        arr.flags.writeable = False
    return Exposure(vis, bent, clearance)
