"""Angle-weighted tangent frames for UV0 on the final, emitted surface.

Build in each node's glTF frame. The bitangent, cross(N, T) * w, points up
the picture, against +V, so green above 128 leans that way in every reader
that follows glTF. A reflected chart needs the opposite bitangent. Split a shared vertex on that boundary and carry every other
attribute, including rig shares, to its copy. This is a local frame
generator, not an exact implementation of a particular external baker.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np


def _unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, length, out=np.zeros_like(v), where=length > 1e-20)


def _split(p, negative):
    tri = p.indices
    positive_use = np.zeros(len(p.positions), dtype=bool)
    negative_use = positive_use.copy()
    positive_use[tri[~negative]] = True
    negative_use[tri[negative]] = True
    duplicate = np.flatnonzero(positive_use & negative_use)
    if len(duplicate):
        n = len(p.positions)
        index = np.arange(n, dtype=tri.dtype)
        index[duplicate] = np.arange(n, n + len(duplicate))
        tri = tri.copy()
        tri[negative] = index[tri[negative]]

        def copy(value):
            return None if value is None else np.concatenate([value, value[duplicate]])

        p = replace(p, indices=tri, positions=copy(p.positions), normals=copy(p.normals), uv0=copy(p.uv0),
                    uv_sets={k: copy(v) for k, v in p.uv_sets.items()}, colors=copy(p.colors),
                    joints=copy(p.joints), weights=copy(p.weights),
                    next_positions=copy(p.next_positions), next_normals=copy(p.next_normals),
                    next_uv0=copy(p.next_uv0))
    sign = np.full(len(p.positions), -1.)
    sign[tri[negative]] = 1.
    return p, sign


def with_tangents(p):
    """Give even a collapsed UV triangle a finite, orthogonal fallback frame."""
    a, b, c = np.moveaxis(p.positions[p.indices].astype(np.float64), 1, 0)
    u, v, w = np.moveaxis(p.uv0[p.indices].astype(np.float64), 1, 0)
    e1, e2, du, dv = b - a, c - a, v - u, w - u
    area = du[:, 0] * dv[:, 1] - dv[:, 0] * du[:, 1]
    # Only the sign of the reciprocal matters once dP/dU is normalized.
    direction = _unit(e1 * dv[:, 1:] - e2 * du[:, 1:]) * np.sign(area)[:, None]
    p, sign = _split(p, area < 0.)
    normal = _unit(p.normals.astype(np.float64))
    tangent = np.zeros_like(normal)
    for i, (s, t) in enumerate(((e1, e2), (c - b, -e1), (-e2, b - c))):
        ids = p.indices[:, i]
        n = normal[ids]

        def plane(x):
            return x - n * np.einsum("ij,ij->i", n, x)[:, None]

        angle = np.arccos(np.clip(np.einsum("ij,ij->i", _unit(plane(s)), _unit(plane(t))), -1., 1.))
        np.add.at(tangent, ids, _unit(plane(direction)) * angle[:, None])
    tangent -= normal * np.einsum("ij,ij->i", tangent, normal)[:, None]
    empty = np.linalg.norm(tangent, axis=1) < 1.e-10
    if empty.any():
        n = normal[empty]
        axis = np.eye(3)[np.argmin(np.abs(n), axis=1)]
        tangent[empty] = np.cross(n, axis)
    frame = np.column_stack([_unit(tangent), sign]).astype(np.float32)
    return replace(p, tangents=frame)
