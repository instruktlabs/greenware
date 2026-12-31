"""Bend a strand, a feather or a card on two shape keys without making it look shorter on the way.

Experimental: names and results may change between releases.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenware._arrays import reals

__all__ = ["GuideBend", "fit_guide_bend"]


@dataclass(frozen=True)
class GuideBend:
    """The points at rest and two shapes to add to them, in the order the points were given.

    At a bend of t, add `travel` times t and `arc` times 4 t (1 - t).
    """

    rest: np.ndarray
    travel: np.ndarray
    arc: np.ndarray

    def pose(self, t):
        """The points at a bend of `t`, from 0 at rest to 1. An array of bends gives one set of points for each."""
        w = reals(t, "t")
        if np.any((w < 0.0) | (w > 1.0)):
            raise ValueError("t must be from 0 to 1")
        w = w.reshape(w.shape + (1,) * self.rest.ndim)
        return self.rest + w * self.travel + 4.0 * w * (1.0 - w) * self.arc


def _axis(value, label):
    axis = reals(value, label, (3,))
    length = np.linalg.norm(axis)
    if not 0 < length < np.inf:
        raise ValueError(f"{label} has no direction")
    return axis / length


def fit_guide_bend(points, displacement, *, direction, forward):
    """Fit the two shapes that bend a guide sideways while its segments keep their length.

    `points` is (..., samples, 3) from root to tip, in a frame fixed to the root. `displacement` says how far each
    point has moved along `direction` at the full bend, one number per point. The points come back along `forward`,
    square to `direction`, by as much as each segment's length asks for. The third direction does not change.

    Lengths are exact at rest and at the full bend. In between, a segment that turns by 45 degrees stays within 3% of
    its length and one that turns by 80 within 7%.
    Every segment must run along `forward` and never back, so split a guide that doubles back.
    """
    p = reals(points, "points")
    if p.ndim < 2 or p.shape[-1] != 3 or p.shape[-2] < 2:
        raise ValueError(f"points needs an array of shape (..., samples, 3) with 2 samples or more, got {p.shape}")
    s = reals(displacement, "displacement", p.shape[:-1])
    axis = _axis(direction, "direction")
    z = _axis(forward, "forward")
    if abs(axis @ z) > 1e-10:
        raise ValueError("direction and forward must be square to each other")
    with np.errstate(over="ignore", invalid="ignore"):
        edge = np.diff(p, axis=-2)
        a = edge @ axis
        b = edge @ z
        q = np.diff(s, axis=-1)
        length = np.hypot(a, b)
        end = a + q
        spatial = np.linalg.norm(edge, axis=-1)

    def refuse(bad, why):
        if np.any(bad):
            *guide, segment = np.argwhere(bad)[0].tolist()
            which = f"segment {segment}" + (f" of guide {', '.join(map(str, guide))}" if guide else "")
            raise ValueError(f"{which} {why}")

    refuse(~np.isfinite(spatial) | ~np.isfinite(end) | (spatial == 0), "has no length, or is too large to measure")
    refuse(b < -1e-10 * spatial, "runs back along forward. Split the guide there")
    refuse(abs(end) > length + 1e-10 * spatial, "is too short for the displacement asked of it")

    def depth(y):
        """How far a segment still reaches along `forward` when it reaches `y` along `direction`."""
        ratio = np.divide(abs(y), length, out=np.zeros_like(length), where=length > 0)
        return length * np.sqrt(np.maximum(0.0, (1.0 - ratio) * (1.0 + ratio)))

    dz = depth(end) - b
    # The arc that comes nearest to the true depth at four bends on the way.
    accum = np.zeros_like(length)
    den = 0.0
    for t in (0.2, 0.4, 0.6, 0.8):
        h = 4.0 * t * (1.0 - t)
        accum += h * (depth(a + t * q) - b - t * dz)
        den += h * h

    def lift(steps):
        out = np.zeros_like(s)
        out[..., 1:] = np.cumsum(steps, axis=-1)
        return out[..., None] * z

    return GuideBend(p.copy(), s[..., None] * axis + lift(dz), lift(accum / den))
