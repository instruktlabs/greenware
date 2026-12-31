"""Widen triangles that are nearly a line, without changing the mesh's vertices or triangles as lists.

Experimental: names and results may change between releases.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenware._arrays import flags, real, reals, triples, whole

__all__ = ["SliverFit", "condition_slivers"]


@dataclass(frozen=True)
class SliverFit:
    """The new positions, and each triangle's height over its longest edge in the mesh's units.

    `before` and `after` are measured along the surface around the triangle, so a triangle folded over has a height
    below zero. `requested` is the height asked for, and `selected` marks the triangles that were short of it. One
    that still is has `after` below `requested`.
    """

    positions: np.ndarray
    before: np.ndarray
    after: np.ndarray
    requested: np.ndarray
    selected: np.ndarray


def _normals(points, faces):
    """Each triangle's normal, twice its area long, and the edge opposite each corner."""
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a), np.stack([b - c, c - a, a - b], 1)


def _dot(a, b):
    return (a * b).sum(1)


def _unit(a):
    length = np.linalg.norm(a, axis=1, keepdims=True)
    return np.divide(a, length, out=np.zeros_like(a), where=length > 0)


def condition_slivers(positions, triangles, movable, *, ratio, height, distance, iterations=24):
    """Widen thin triangles by moving `movable` vertices, each no further than `distance`.

    A triangle whose longest edge is L should stand `min(height, ratio * L)` tall over it, with `ratio` at most 0.5.
    Which way is up comes from the triangles around it, larger ones counting for more, so a triangle that is flat or
    has folded back opens to the side its neighbours face. Include at least one ring of sound triangles around the
    vertices you free, and wind all of them the same way.

    Keep vertices on a crease, a seam or an open edge out of `movable`: this would round or part them. The heights
    asked for can be out of reach within `distance`, so compare `after` with `requested`. A sound triangle keeps at
    least a quarter of its area. Nothing checks the surface against itself.
    """
    v = reals(positions, "positions", (None, 3))
    faces = triples(triangles, "triangles", len(v))
    free = flags(movable, "movable", (len(v),))
    ratio = real(ratio, "ratio", above=0, most=0.5)
    height = real(height, "height", above=0)
    distance = real(distance, "distance", above=0)
    iterations = whole(iterations, "iterations", 1)
    with np.errstate(invalid="ignore", over="ignore"):
        n, edges = _normals(v, faces)
        span = np.linalg.norm(edges, axis=2).max(1)
        area = np.linalg.norm(n, axis=1)
    bad = np.flatnonzero(~np.isfinite(span) | ~np.isfinite(area) | (span <= 0))
    if len(bad):
        raise ValueError(f"triangle {bad[0]} has all its corners in one place, or is too large to measure")
    # The triangles themselves give the direction. The mesh's own normals may hold the fault being mended.
    fans = np.zeros_like(v)
    np.add.at(fans, faces, n[:, None])
    up = _unit(_unit(fans)[faces].sum(1))
    target = np.minimum(height, ratio * span)
    before = _dot(n, up) / span
    eligible = (area < 2 * target * span) & free[faces].any(1)
    selected = eligible & (before < target)
    lost = np.flatnonzero(selected & (_dot(up, up) < 0.5))
    if len(lost):
        raise ValueError(f"nothing around triangle {lost[0]} says which way it faces. Include an oriented ring of "
                         "sound triangles around it")
    p = v.copy()
    scope = np.zeros(len(p), dtype=bool)
    scope[faces[selected]] = True
    scope &= free
    touched = scope[faces].any(1)
    if not touched.any():
        return SliverFit(p, before, before.copy(), target, selected)
    # A thin neighbour is held to its height as well, so mending one triangle does not spoil the next. A sound one
    # only limits a step: pulling it toward `up` would flatten a feature that is meant to be sharp.
    active = eligible & touched
    ids = faces[active]
    guide = up[active]
    need = target[active] * span[active]
    move = scope[ids]
    counts = np.bincount(ids[move], minlength=len(p))
    sound = touched & ~selected
    watch = faces[sound]
    keep = n[sound]
    floor = (area[sound] ** 2) * 0.25

    def cost(a):
        return np.sum((np.maximum(0.0, need - _dot(a, guide)) / span[active]) ** 2)

    for _ in range(iterations):
        a, edges = _normals(p, ids)
        base = cost(a)
        if base <= 1e-16 * np.sum(target[active] ** 2):
            break
        # The smallest move of its free corners that gives each triangle its height, averaged where they share one.
        grad = np.cross(edges, guide[:, None]) * move[..., None]
        size = (grad**2).sum((1, 2))
        short = np.maximum(0.0, need - _dot(a, guide))
        step = np.divide(short, size, out=np.zeros_like(short), where=size > 0)
        update = np.zeros_like(p)
        np.add.at(update, ids, grad * step[:, None, None])
        update /= np.maximum(counts[:, None], 1)
        for _attempt in range(12):
            d = p[scope] - v[scope] + update[scope]
            trial = p.copy()
            trial[scope] = v[scope] + d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True) / distance, 1)
            if (_dot(_normals(trial, watch)[0], keep) >= floor).all() and cost(_normals(trial, ids)[0]) < base:
                p = trial
                break
            update *= 0.5
        else:
            break
    after = before.copy()
    after[touched] = _dot(_normals(p, faces[touched])[0], up[touched]) / span[touched]
    return SliverFit(p, before, after, target, selected)
