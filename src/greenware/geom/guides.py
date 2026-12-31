"""Strips along an open path, for hair cards, leaves and trim that a straight ribbon() cannot follow."""
from __future__ import annotations

from typing import Any

import numpy as np

from greenware._arrays import reals, whole
from greenware.errors import Fault
from greenware.geom.curves import parallel_frames


def _path(points: Any, name: str) -> tuple[np.ndarray, np.ndarray]:
    """The path's points and how far along it each one is, in metres."""
    path = reals(points, f"{name} points", (None, 3))
    along = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if along[-1] < 1e-9:
        raise ValueError(f"{name} points need two places apart: a path of no length has no direction")
    return path, along


def resample_guide(points: Any, count: int) -> np.ndarray:
    """`count` points spaced evenly along an open 3D path. The ends are kept and repeated points skipped."""
    path, along = _path(points, "resample_guide")
    kept = np.r_[True, np.diff(along) > 0]
    at = np.linspace(0, along[-1], whole(count, "resample_guide count", 2))
    return np.column_stack([np.interp(at, along[kept], axis[kept]) for axis in path.T])


def ribbon_guide(points: Any, normal: Any, *, half_width: Any, twist: Any = 0.) -> tuple[np.ndarray, ...]:
    """A strip along an open 3D path, as (points, faces, uv) for mesh(points, faces, uv0=uv, two_sided=True).

    The strip faces `normal` at the first point and follows the path's bends from there without turning about it.
    `half_width` in metres and `twist` in radians are one number, or one per point. Each point gives two vertices,
    U is 0 and 1 across them, and V runs from 0 to 1 by distance.
    """
    path, along = _path(points, "ribbon_guide")
    runs = np.diff(along)
    if runs.min() < 1e-9:
        i = int(runs.argmin())
        raise Fault(f"ribbon_guide points {i} and {i + 1} are the same place",
                    "Give each point once, or space them with geom.resample_guide(points, 32).")
    ways = np.diff(path, axis=0) / runs[:, None]
    back = np.flatnonzero((ways[1:] * ways[:-1]).sum(axis=1) < -1 + 1e-9)
    if len(back):
        raise Fault(f"ribbon_guide turns straight back at point {back[0] + 1}", "Round that turn with more points.")
    tangent, side, up = parallel_frames(path)
    facing = reals(normal, "ribbon_guide normal", (3,))
    x, y = facing @ side[0], facing @ up[0]
    if np.hypot(x, y) < 1e-6 * np.linalg.norm(facing) or not facing.any():
        raise Fault("ribbon_guide normal runs along the path's first step, so the strip has no side to face",
                    "Give the direction the strip should face, across the path at its first point.")

    def each(value, label):
        value = reals(value, f"ribbon_guide {label}")
        if value.shape not in ((), (len(path),)):
            raise ValueError(f"ribbon_guide {label} needs one number or one for each of the {len(path)} points, "
                             f"got shape {value.shape}")
        return np.broadcast_to(value, len(path))

    width = each(half_width, "half_width")
    if width.min() <= 0:
        raise ValueError(f"ribbon_guide half_width must be above 0, got {width.min()} at point {width.argmin()}")
    angle = (np.arctan2(y, x) + each(twist, "twist"))[:, None]
    outward = side * np.cos(angle) + up * np.sin(angle)
    edge = np.cross(tangent, outward) * width[:, None]
    positions = np.stack((path - edge, path + edge), axis=1).reshape(-1, 3)
    first = np.arange(0, 2 * len(path) - 2, 2)[:, None]
    faces = np.hstack((first + [0, 1, 2], first + [1, 3, 2])).reshape(-1, 3)
    # Where a bend is tighter than the strip is wide, the inner edge runs backwards and its triangle turns over.
    a, b, c = positions[faces].transpose(1, 0, 2)
    shown = (np.cross(b - a, c - a).reshape(-1, 2, 3) * (outward[1:] + outward[:-1])[:, None]).sum(axis=2)
    over = np.flatnonzero((shown <= 0).any(axis=1))
    if len(over):
        raise Fault(f"ribbon_guide folds over itself between points {over[0]} and {over[0] + 1}",
                    "The strip is wider than the bend there or twists too fast. Make half_width smaller, ease the bend "
                    "or spread the twist over more points.")
    uv = np.column_stack((np.tile([0., 1.], len(path)), np.repeat(along / along[-1], 2)))
    return positions, faces, uv
