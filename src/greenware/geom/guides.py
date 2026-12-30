"""Root-to-tip paths from Blender, a sketch or another authoring tool."""
import json
from pathlib import Path

import numpy as np

from .curves import parallel_frames


def _numeric(value):
    data = np.asarray(value)
    if data.dtype.kind not in "fiu" or not np.isfinite(data).all():
        raise ValueError("Expected finite real coordinates")
    return data.astype(float, copy=False)


def _path(points):
    path = _numeric(points)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2:
        raise ValueError("Expected a finite 3D path with at least two points")
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if not np.isfinite(arc[-1]) or arc[-1] < 1.e-10:
        raise ValueError("Guide needs a finite, nonzero length")
    return path, arc


def resample_guide(points, count):
    """Sample an open 3D path at equal arc lengths, preserving endpoints."""
    path, arc = _path(points)
    if not isinstance(count, (int, np.integer)) or count < 2:
        raise ValueError("Expected at least two samples")
    unique = np.r_[True, np.diff(arc) > 0]
    t = np.linspace(0, arc[-1], count)
    return np.stack([np.interp(t, arc[unique], p[unique]) for p in path.T], axis=1)


def read_guides(file, *, samples=32):
    """Read named, open, world-space 3D paths, preserving each guide direction."""
    def named(pairs):
        result = {}
        for name, value in pairs:
            if not name.strip() or name in result:
                raise ValueError(f"Empty or duplicate guide name {name!r}")
            result[name] = value
        return result

    raw = json.loads(Path(file).read_text(encoding="utf-8-sig"), object_pairs_hook=named)
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Expected a nonempty object of named guides")
    paths = {}
    for name, points in raw.items():
        try:
            paths[name] = resample_guide(points, samples)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid guide {name!r}: {exc}") from exc
    return paths


def ribbon_guide(points, normal, *, half_width, twist=0.):
    """Sweep a strip along an open guide and return (points, faces, uv).

    Widths and twist angles in radians may be scalar or per station. The
    starting normal is projected perpendicular to the tangent. Parallel
    transport carries this orientation down the curve without a fixed up axis.
    """
    path, arc = _path(points)
    if np.any(np.diff(arc) <= 1.e-10):
        raise ValueError("Resample coincident stations before sweeping")
    segments = np.diff(path, axis=0) / np.diff(arc)[:, None]
    if np.any(np.linalg.norm(segments[1:] + segments[:-1], axis=1) < 1.e-10):
        raise ValueError("Smooth the reversing guide before sweeping")
    tangent, n, b = parallel_frames(path)
    axis = _numeric(normal)
    width = np.broadcast_to(_numeric(half_width), (len(path),))
    roll = np.broadcast_to(_numeric(twist), (len(path),))
    if axis.shape != (3,) or (width <= 0).any():
        raise ValueError("Expected a finite normal, finite roll and positive widths")
    x, y = axis @ n[0], axis @ b[0]
    if np.hypot(x, y) < 1.e-10:
        raise ValueError("Root normal must have a component perpendicular to the tangent")
    angle = (np.arctan2(y, x) + roll)[:, None]
    outward = n*np.cos(angle) + b*np.sin(angle)
    edge = np.cross(tangent, outward) * width[:, None]
    positions = np.stack((path-edge, path+edge), axis=1).reshape(-1, 3)
    j = np.arange(0, 2*len(path)-2, 2)[:, None]
    faces = np.vstack((j+[0, 1, 2], j+[1, 3, 2]))
    uv = np.column_stack((np.tile([0., 1.], len(path)), np.repeat(arc/arc[-1], 2)))
    return positions, faces, uv
