"""Smooth values over a mesh along its surface, never across a gap.

Experimental: names and results may change between releases.
"""
from __future__ import annotations

import numpy as np

from greenware._arrays import real, reals, triples, whole
from greenware._optional import optional

__all__ = ["diffuse_field"]


def diffuse_field(vertices, faces, values, *, sigma, steps=4):
    """Blur `values`, one number or one row per vertex, over a distance of about `sigma` along the surface.

    On a flat, evenly meshed surface this is a Gaussian blur of standard deviation `sigma`, in the units of the
    vertices. Values travel only through triangles that share vertices: two layers in one place stay apart, and so do
    the two sides of a UV seam until you weld them. Nothing leaves over an open edge, so there values level off. The
    total, each vertex weighed by the area around it, stays the same, and no value passes the highest or lowest. More
    `steps` come closer to a true Gaussian. A vertex in no triangle keeps its value. Blurred directions get shorter
    where they disagree, so make them unit length again yourself. Needs SciPy (the runner extra).
    """
    p = reals(vertices, "vertices", (None, 3))
    f = triples(faces, "faces", len(p), loose=True)
    out = reals(values, "values").copy()
    if out.ndim not in (1, 2) or len(out) != len(p):
        raise ValueError(f"values needs one number or one row for each of the {len(p)} vertices, got shape {out.shape}")
    sigma = real(sigma, "sigma", least=0)
    steps = whole(steps, "steps", 1)
    if not len(f) or sigma == 0:
        return out
    sparse, linalg = optional("scipy.sparse", "diffuse_field"), optional("scipy.sparse.linalg", "diffuse_field")
    ids, local = np.unique(f, return_inverse=True)
    local = local.reshape(-1, 3)
    pos = p[ids]
    a, b, c = pos[local].transpose(1, 0, 2)
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    bad = np.flatnonzero(~np.isfinite(area2) | (area2 <= 0))
    if len(bad):
        raise ValueError(f"triangle {bad[0]} has no area that can be measured. Remove it or change the mesh's units")
    mass = np.bincount(local.ravel(), np.repeat(area2 / 6, 3), minlength=len(pos))
    # How well each edge conducts: half the cotangent of the angle opposite it, from both its triangles. Where the
    # two angles pass 180 degrees together the sum is below zero and would push values past their neighbours: zero.
    i, j, k = (np.roll(local, -r, axis=1).T.ravel() for r in range(3))
    conductance = ((pos[i] - pos[k]) * (pos[j] - pos[k])).sum(1) / (2 * np.tile(area2, 3))
    weights = sparse.coo_matrix((conductance, (i, j)), shape=(len(pos), len(pos))).tocsr()
    weights += weights.T
    np.maximum(weights.data, 0, out=weights.data)
    weights.eliminate_zeros()
    # Heat spreads by a variance of twice the time. Each step is implicit, which holds at any length of step.
    dt = 0.5 * sigma * sigma / steps
    diagonal = mass + dt * np.asarray(weights.sum(axis=1)).ravel()
    if not np.isfinite(diagonal).all() or (mass <= 0).any():
        raise ValueError("sigma and the mesh are too far apart in scale. Give both in the same units")
    solver = linalg.splu((sparse.diags(diagonal) - dt * weights).tocsc())
    field = out[ids].reshape(len(ids), -1)
    for _ in range(steps):
        field = solver.solve(field * mass[:, None])
    out[ids] = field.reshape(out[ids].shape)
    return out
