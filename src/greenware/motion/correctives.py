"""Measure what a pose does to a surface: how far it stretches, and how two answers for one pose differ.

Experimental: names and results may change between releases.

Give every position in one frame that moves with the body, the pelvis for a thigh for example, so that walking and
turning do not count as deformation.
"""
from __future__ import annotations

import numpy as np

from greenware._arrays import real, reals, triples

__all__ = ["area_change", "deformation_error", "principal_stretches", "regional_residuals"]


def deformation_error(reference, candidate):
    """How far `candidate` is from `reference`, both (frames, vertices, 3) with the same vertices in the same order.

    Returns a dict in the inputs' unit: `rms` and `p95` over every vertex of every frame, `maximum`, and the `frame`
    and `vertex` where that is. Look there first: a small rms can hide one bad place.
    """
    a = reals(reference, "reference", (None, None, 3))
    b = reals(candidate, "candidate", a.shape)
    distance = np.linalg.norm(a - b, axis=2)
    frame, vertex = np.unravel_index(distance.argmax(), distance.shape)
    return {
        "rms": float(np.sqrt(np.mean(distance**2))),
        "p95": float(np.percentile(distance, 95)),
        "maximum": float(distance[frame, vertex]),
        "frame": int(frame),
        "vertex": int(vertex),
    }


def _mesh(bind, posed, triangles, minimum_area):
    a = reals(bind, "bind", (None, 3))
    b = reals(posed, "posed", a.shape)
    return a, b, triples(triangles, "triangles", len(a), loose=True), real(minimum_area, "minimum_area", least=0)


def area_change(bind, posed, triangles, *, minimum_area=1e-10):
    """Each triangle's posed area over its area at rest. NaN where the area at rest is `minimum_area` or less.

    A ratio of 1 can still hide a stretch one way and a squeeze the other: `principal_stretches` shows both. Neither
    sees a triangle turned over or a surface that passes through itself. `minimum_area` is in the square of the
    positions' unit, and its default is meant for metres.
    """
    a, b, faces, minimum_area = _mesh(bind, posed, triangles, minimum_area)

    def area(points):
        u, v, w = points[faces].transpose(1, 0, 2)
        return np.linalg.norm(np.cross(v - u, w - u), axis=1) * 0.5

    base = area(a)
    return np.divide(area(b), base, out=np.full_like(base, np.nan), where=base > minimum_area)


def principal_stretches(bind, posed, triangles, *, minimum_area=1e-10):
    """Each triangle's smallest and largest change of length in its own plane, in that order, as ratios.

    Moving and turning the triangle gives (1, 1). The two multiply to its `area_change`. A triangle whose area at
    rest is `minimum_area` or less gives two NaNs.
    """
    a, b, faces, minimum_area = _mesh(bind, posed, triangles, minimum_area)
    i, j, k = faces.T
    u, v = a[j] - a[i], a[k] - a[i]
    double_area = np.linalg.norm(np.cross(u, v), axis=1)
    keep = double_area > 2 * minimum_area
    # Where the pose takes two unit directions of the triangle at rest: one along u, the other square to it.
    e = np.linalg.norm(u[keep], axis=1, keepdims=True)
    along = np.sum(u[keep] * v[keep], axis=1, keepdims=True) / e
    height = double_area[keep, None] / e
    p, q, r = b[faces[keep]].transpose(1, 0, 2)
    x = (q - p) / e
    y = (r - p - along * x) / height
    result = np.full((len(faces), 2), np.nan)
    result[keep] = np.linalg.svd(np.stack([x, y], axis=1), compute_uv=False)[:, ::-1]
    return result


def regional_residuals(bind, posed, corrected, centres, *, radius):
    """How a correction moves each region of a pose: the median move (x, y, z) and the vertex count, as two arrays.

    A region is the vertices within `radius` of one of `centres` in the bind mesh, so it holds the same vertices in
    every pose. `posed` and `corrected` are one pose without the correction and with it. The median ignores a few
    stray vertices. It counts vertices, not area, so a densely divided part of a region weighs more. A region with
    no vertex gives NaN and a count of 0.
    """
    rest = reals(bind, "bind", (None, 3))
    delta = reals(corrected, "corrected", rest.shape) - reals(posed, "posed", rest.shape)
    places = np.zeros((0, 3)) if np.shape(centres) == (0, 3) else reals(centres, "centres", (None, 3))
    radius = real(radius, "radius", above=0)
    vectors = np.full_like(places, np.nan)
    counts = np.zeros(len(places), dtype=np.intp)
    for i, centre in enumerate(places):
        near = np.sum((rest - centre) ** 2, axis=1) <= radius**2
        counts[i] = np.count_nonzero(near)
        if counts[i]:
            vectors[i] = np.median(delta[near], axis=0)
    return vectors, counts
