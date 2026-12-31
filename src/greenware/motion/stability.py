"""Keep a corrective shape from turning the normals of thin triangles.

Experimental: names and results may change between releases.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenware._arrays import flags, real, reals, triples, whole

__all__ = ["Stabilized", "stabilize_offsets"]


@dataclass(frozen=True)
class Stabilized:
    """The corrected offsets, and what was done.

    `selected` counts the thin triangles that were held to the limit, `degenerate` those with no height, which are
    left alone. `remaining` counts the ones still over the limit after `passes` rounds. `peak_before` and
    `peak_after` are the largest share of a triangle's height that its tip moves against its long edge. `max_edit` is
    the largest change to an offset.
    """

    offsets: np.ndarray
    selected: int
    degenerate: int
    passes: int
    remaining: int
    peak_before: float
    peak_after: float
    max_edit: float


def stabilize_offsets(bind, offsets, triangles, *, movable=None, aspect=0.06, limit=0.14, passes=24,
                      tolerance=1e-5) -> Stabilized:
    """Limit how much a corrective's offsets differ across a thin triangle.

    The tip of a long thin triangle can move by a hair and turn its normal right over. A triangle counts as thin when
    its height is below `aspect` times its longest edge. Its tip may then move at most `limit` times that height
    against the point of the long edge beneath it. Moving the triangle as a whole costs nothing.

    `offsets` are (vertices, 3) in the bind pose, with the bones' own motion taken out. A fold that is meant is held
    back as well: leave its triangles out. A vertex with no offset stays where it is, or give `movable`, True for each
    vertex that may change. Where fixed vertices stand in the way some triangles stay over the limit, so look at
    `remaining` and `max_edit`, then compute the normals again.
    """
    p = reals(bind, "bind", (None, 3))
    delta = reals(offsets, "offsets", p.shape)
    faces = triples(triangles, "triangles", len(p), loose=True)
    aspect = real(aspect, "aspect", above=0, most=1)
    limit = real(limit, "limit", above=0, below=1)
    passes = whole(passes, "passes", 1)
    tolerance = real(tolerance, "tolerance", least=0, below=1)
    free = np.any(delta != 0, axis=1) if movable is None else flags(movable, "movable", (len(p),))
    # Sorted rows, so the answer does not depend on the order or the winding of the triangles.
    tri = np.unique(np.sort(faces, axis=1), axis=0)
    edges = p[np.roll(tri, -1, axis=1)] - p[tri]
    sq = (edges * edges).sum(-1)
    longest = sq.argmax(axis=1)
    row = np.arange(len(tri))
    i, j, k = (tri[row, (longest + a) % 3] for a in range(3))  # the long edge is i to j, and the tip is k
    edge, spoke = p[j] - p[i], p[k] - p[i]
    base = sq[row, longest]
    t = np.divide((spoke * edge).sum(1), base, where=base > 0, out=np.zeros_like(base))
    height = np.linalg.norm(spoke - t[:, None] * edge, axis=1)
    flat = height <= np.sqrt(base) * (32 * np.finfo(float).eps)
    thin = ~flat & (height**2 < base * aspect**2)
    i, j, k, t, height = (a[thin] for a in (i, j, k, t, height))
    u = 1 - t
    share = free[k] + free[i] * u**2 + free[j] * t**2  # 0 where all three corners are held
    out = delta.copy()

    def ratios():
        apart = out[k] - u[:, None] * out[i] - t[:, None] * out[j]
        return np.linalg.norm(apart, axis=1) / height

    ratio = ratios()
    start = float(ratio.max(initial=0))
    done = 0
    threshold = limit * (1 + tolerance)
    for _ in range(passes):
        active = np.flatnonzero((ratio > threshold) & (share > 0))
        if not len(active):
            break
        for r in active:
            # One at a time and measured again, since a neighbour done just before can have moved this one too.
            apart = out[k[r]] - u[r] * out[i[r]] - t[r] * out[j[r]]
            size = np.linalg.norm(apart)
            if size <= height[r] * threshold:
                continue
            move = apart * ((1 - height[r] * limit / size) / share[r])  # the smallest change that meets the limit
            if free[k[r]]:
                out[k[r]] -= move
            if free[i[r]]:
                out[i[r]] += move * u[r]
            if free[j[r]]:
                out[j[r]] += move * t[r]
        done += 1
        ratio = ratios()
    return Stabilized(out, len(i), int(flat.sum()), done, int((ratio > threshold).sum()), start,
                      float(ratio.max(initial=0)), float(np.linalg.norm(out - delta, axis=1).max(initial=0)))
