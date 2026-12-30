"""Condition relative shape keys before quantization or normal generation."""

from dataclasses import dataclass

import numpy as np

from .correctives import _triangles


@dataclass(frozen=True)
class Stabilized:
    """One corrected position delta per vertex and dimensionless constraint residuals."""

    offsets: np.ndarray
    selected: int
    degenerate: int
    passes: int
    remaining: int
    peak_before: float
    peak_after: float
    max_edit: float


def stabilize_offsets(
    bind,
    offsets,
    triangles,
    *,
    movable=None,
    aspect=0.06,
    limit=0.14,
    passes=24,
    tolerance=1e-5,
) -> Stabilized:
    """Bound how fast a corrective changes across a narrow triangle.

    Supply (N,3) positions and *relative offsets* in one co-moving frame,
    with skeletal rotation already removed. A long thin tip can move almost
    imperceptibly but reverse a normal. Project only the transverse change
    relative to its longest edge, preserving translations and tangential
    variation. A deliberate fold or rotation in the offset field can also
    trigger the bound. Exclude such faces or use a different local frame.

    aspect is height / longest edge in the bind surface. limit is the allowed
    Euclidean offset residual divided by that height. By default exact zero
    offsets stay pinned. To override, give one boolean per vertex. Degenerate
    faces are counted and left unconstrained. Pinned or competing constraints
    can remain unsatisfied. Check remaining and max_edit before accepting.
    Recompute normals, then inspect the combined keys and intermediate poses.
    """
    p, delta, faces = _triangles(bind, offsets, triangles, 0)
    if (
        not isinstance(passes, (int, np.integer))
        or isinstance(passes, bool)
        or passes < 1
    ):
        raise ValueError("passes must be a positive integer")
    params = (aspect, limit, tolerance)
    if any(
        isinstance(v, (bool, np.bool_))
        or not isinstance(v, (int, float, np.integer, np.floating))
        or not np.isfinite(v)
        for v in params
    ) or not (0 < aspect <= 1 and 0 < limit < 1 and 0 <= tolerance < 1):
        raise ValueError(
            "Expected finite aspect in (0,1], limit in (0,1) and tolerance in [0,1)"
        )
    free = np.any(delta != 0, axis=1) if movable is None else np.asarray(movable)
    if free.dtype.kind != "b" or free.shape != (len(p),):
        raise ValueError("Expected one movable boolean per vertex")
    # Canonical order makes edits independent of triangle order and winding.
    tri = np.unique(np.sort(faces, axis=1), axis=0)
    edges = p[np.roll(tri, -1, axis=1)] - p[tri]
    sq = (edges * edges).sum(-1)
    order = sq.argmax(axis=1)
    row = np.arange(len(tri))
    i, j, k = (tri[row, (order + a) % 3] for a in range(3))
    edge, spoke = p[j] - p[i], p[k] - p[i]
    base = sq[row, order]
    t = np.divide((spoke * edge).sum(1), base, where=base > 0, out=np.zeros_like(base))
    height = np.linalg.norm(spoke - t[:, None] * edge, axis=1)
    flat = height <= np.sqrt(base) * (32 * np.finfo(float).eps)
    select = (~flat) & (height**2 < base * aspect**2)
    i, j, k, t, height = (a[select] for a in (i, j, k, t, height))
    # Minimum-change projection with unit inverse mass on editable vertices.
    u = 1 - t
    denom = free[k] + free[i] * u**2 + free[j] * t**2
    out = delta.copy()

    def ratios():
        residual = out[k] - u[:, None] * out[i] - t[:, None] * out[j]
        return np.linalg.norm(residual, axis=1) / height

    ratio = ratios()
    start = float(ratio.max(initial=0))
    count = 0
    threshold = limit * (1 + tolerance)
    for _ in range(passes):
        active = np.flatnonzero((ratio > threshold) & (denom > 0))
        if not len(active):
            break
        for r in active:
            # Adjacent projections can change this face within the same pass.
            diff = out[k[r]] - u[r] * out[i[r]] - t[r] * out[j[r]]
            norm = np.linalg.norm(diff)
            if norm <= height[r] * threshold:
                continue
            move = diff * ((1 - height[r] * limit / norm) / denom[r])
            if free[k[r]]:
                out[k[r]] -= move
            if free[i[r]]:
                out[i[r]] += move * u[r]
            if free[j[r]]:
                out[j[r]] += move * t[r]
        count += 1
        ratio = ratios()

    return Stabilized(
        out,
        len(i),
        int(flat.sum()),
        count,
        int((ratio > threshold).sum()),
        start,
        float(ratio.max(initial=0)),
        float(np.linalg.norm(out - delta, axis=1).max(initial=0)),
    )
