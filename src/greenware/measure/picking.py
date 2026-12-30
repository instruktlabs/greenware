"""Trace image-space samples into the visible triangles of an exported pose."""

from dataclasses import dataclass

import numpy as np

from .patch import PatchSamples, _real, _triangles


@dataclass(frozen=True)
class SurfaceHits(PatchSamples):
    """Nearest face index, linear depth and interpolation at each image sample.

    A miss has triangle -1 and infinite depth. Only access indices for
    covered samples. interpolate(values) fills missed rows with NaN by default.
    """

    triangle: np.ndarray
    depth: np.ndarray


def pick_surface(projected, triangles, query, *, perspective=True):
    """Resolve projected (x, y, positive eye depth) vertices at (x,y) samples.

    Use matching screen coordinates (e.g. pixel centres at i+.5, j+.5).
    Supply *linear* distances down the camera axis, never depth-buffer values
    or distances to the camera. Clip to the eye's visible half-space before
    calling. With perspective=False, linear screen weights also interpolate
    depth and attributes. Front and back faces are eligible. Exact depth ties
    go to the first supplied triangle. Degenerate projections are ignored.

    Use this for offline inspection with the exact posed triangles and any
    corresponding per-vertex values (UVs, rest positions, skin weights).
    Omitted objects, transparent cutouts, shader displacements, filtering,
    MSAA and temporal history can all disagree with an opaque surface hit.
    Cross-check material IDs and depth from the actual renderer.
    """
    import shapely

    p = _real(projected, 3)
    f = _triangles(triangles, len(p))
    q = _real(query, 2)
    if not isinstance(perspective, (bool, np.bool_)):
        raise TypeError("perspective must be a boolean")
    if np.any(p[:, 2] <= 0):
        raise ValueError("Expected positive eye depth")
    xy = p[f, :2]
    lo, hi = xy.min(axis=1), xy.max(axis=1)
    tree = shapely.STRtree(shapely.box(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1]))
    first, u, v = xy[:, 0], xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]

    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    det = cross(u, v)
    area_threshold = np.finfo(float).eps * 16 * (hi - lo).max(axis=1) ** 2
    valid = np.abs(det) > area_threshold
    ids = np.full(len(q), -1, dtype=np.intp)
    z = np.full(len(q), np.inf)
    weights = np.zeros((len(q), 3))
    # Limit the candidate table even for many stacked sheets.
    block = max(1, min(16384, 2000000 // len(f)))
    for start in range(0, len(q), block):
        sample, face = tree.query(shapely.points(q[start : start + block]))
        ok = valid[face]
        a, b = sample[ok] + start, face[ok]
        if not len(a):
            continue
        rel = q[a] - first[b]
        s = cross(rel, v[b]) / det[b]
        t = cross(u[b], rel) / det[b]
        bc = np.column_stack([1.0 - s - t, s, t])
        keep = (bc >= -1.0e-10).all(axis=1)
        a, b, bc = a[keep], b[keep], np.maximum(0.0, bc[keep])
        if not len(a):
            continue
        depth = p[f[b], 2]
        if perspective:
            # Scale per face before division to preserve precision for large Z.
            bc = bc * (depth.min(axis=1)[:, None] / depth)
        bc /= bc.sum(axis=1, keepdims=True)
        d = (bc * depth).sum(1)
        ranked = np.lexsort((b, d, a))
        front = ranked[np.r_[True, np.diff(a[ranked]) != 0]]
        dst = a[front]
        ids[dst] = b[front]
        z[dst] = d[front]
        weights[dst] = bc[front]
    covered = ids >= 0
    return SurfaceHits(f[np.maximum(ids, 0)], weights, covered, ids, z)
