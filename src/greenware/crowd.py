"""Offline placement and portrait registration for instanced background casts."""
from collections import Counter
from random import Random
import math

import numpy as np


def assign(anchors, *, faces, outfits, seed=0, repeat_m=0.):
    """Return instance rows and same-face spacing in metres, or fail at the first blocked anchor.

    Input order is priority order. Use visible seats first. This greedy assignment
    does not prove that a rejected layout is impossible.
    """
    points = np.asarray(anchors, float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Supply finite xyz anchors in metres")
    if not math.isfinite(repeat_m) or repeat_m < 0:
        raise ValueError("Expected a nonnegative repeat distance")
    faces, outfits = tuple(faces), tuple(outfits)
    for ids in (faces, outfits):
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Supply distinct identifiers for each pool")
    rng = Random(seed)
    use, pairs = Counter(), Counter()
    seen = {f: [] for f in faces}
    rows, nearest = [], math.inf
    for i, xyz in enumerate(points):
        distance = np.linalg.norm(points[:i] - xyz, axis=1)
        if np.any(distance < 1.e-6):
            raise ValueError(f"Coincident anchor at {i}")
        gap = {f: float(min(distance[seen[f]], default=math.inf)) for f in faces}
        allowed = [f for f in faces if gap[f] >= repeat_m]
        if not allowed:
            raise ValueError(f"No face satisfies the repeat distance at anchor {i}")
        face = min(allowed, key=lambda f: (use[f], -gap[f], rng.random()))
        outfit = min(outfits, key=lambda o: (pairs[face, o], rng.random()))
        rows.append(dict(xyz=xyz.tolist(), face=face, outfit=outfit, phase=rng.random()))
        seen[face].append(i)
        use[face] += 1
        pairs[face, outfit] += 1
        nearest = min(nearest, gap[face])
    return dict(instances=rows, combinations=len(pairs), closest_repeat_m=None if math.isinf(nearest) else nearest)


def portrait_uv(points, *, landmarks, tile, grid, gutter=0):
    """Map local portrait coordinates to top-left UVs. Eyes at ±0.5, nose/mouth/chin at y=1/2/3.

    landmarks = eye centre x and y, pupil separation, nose y, lip y,
    chin y, tile width and height, all in pixels. Input y increases down.
    """
    x, y, separation, nose, lip, chin, w, h = landmarks
    cols, rows = grid
    if (not all(isinstance(i, int) for i in (cols, rows, tile)) or min(cols, rows) < 1
            or not 0 <= tile < cols * rows):
        raise ValueError("Invalid atlas grid or tile")
    if (not np.isfinite([*landmarks, gutter]).all() or not 0 <= gutter < min(w, h)/2
            or not gutter <= y < nose < lip < chin < h-gutter or separation <= 0
            or x-separation/2 < gutter or x+separation/2 >= w-gutter):
        raise ValueError(f"Invalid portrait landmarks in tile {tile}")
    xy = np.asarray(points, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Supply finite pairs of portrait coordinates")
    u, v = xy.T
    px = x + u*separation
    py = np.interp(v, [0, 1, 2, 3], [y, nose, lip, chin])
    py += np.minimum(v, 0)*(nose-y) + np.maximum(v-3, 0)*(chin-lip)
    local = np.clip(np.column_stack([px, py]), gutter+.5, np.array([w, h])-gutter-.5)
    return (local/[w, h] + [tile % cols, tile // cols])/[cols, rows]


def select_lods(projected_px, thresholds, *, previous=None, hysteresis=.1):
    """Choose per-instance geometric levels from descending projected pixel thresholds.

    Level 0 is the most detailed. Apply hysteresis only after the first frame.
    Invisible instances can still retain their previous level outside this helper.
    """
    sizes, cuts = np.asarray(projected_px), np.asarray(thresholds)
    if (sizes.ndim != 1 or cuts.ndim != 1 or not cuts.size or
            any(a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in (sizes, cuts)) or
            (sizes < 0).any() or (cuts <= 0).any() or (cuts[1:] >= cuts[:-1]).any() or
            not isinstance(hysteresis, (int, float)) or not 0 <= hysteresis < 1):
        raise ValueError("Use nonnegative pixel sizes, decreasing positive cutoffs and hysteresis in [0,1)")
    if previous is None:
        return np.sum(sizes[:, None] < cuts, axis=1)
    old = np.asarray(previous)
    if old.shape != sizes.shape or old.dtype.kind not in "iu" or (old < 0).any() or (old > len(cuts)).any():
        raise ValueError("Use one valid integer level per instance")
    # To leave a coarse level, exceed its boundary by the margin. To drop
    # detail, go below the opposite margin. A camera cut may cross many levels.
    gain = np.where(np.arange(len(cuts)) < old[:, None], 1+hysteresis, 1-hysteresis)
    return np.sum(sizes[:, None] < cuts*gain, axis=1)
