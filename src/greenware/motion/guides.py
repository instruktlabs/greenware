"""Two additive keys for bending guides on a rigid attachment frame."""

from dataclasses import dataclass

import numpy as np


def _numeric(value, label):
    a = np.asarray(value)
    if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"Expected finite {label}")
    return a.astype(float, copy=False)


def _axis(value, label):
    axis = _numeric(value, label)
    if axis.shape != (3,):
        raise ValueError(f"Expected a 3D {label}")
    scale = np.linalg.norm(axis)
    if scale == 0 or not np.isfinite(scale):
        raise ValueError(f"Expected a nonzero {label}")
    return axis / scale


@dataclass(frozen=True)
class GuideBend:
    """Bind positions and two relative shapes in the original point order."""

    rest: np.ndarray
    travel: np.ndarray
    arc: np.ndarray

    def pose(self, t):
        """Evaluate one pose or an array of poses with leading sample axes."""
        w = _numeric(t, "bend weights")
        if np.any((w < 0.0) | (w > 1.0)):
            raise ValueError("Expected bend weights between zero and one")
        w = w.reshape(w.shape + (1,) * self.rest.ndim)
        return self.rest + w * self.travel + 4.0 * w * (1.0 - w) * self.arc


def fit_guide_bend(points, displacement, *, direction, forward):
    """Approximate an inextensible turn with a linear key and a mid-arc.

    points is (..., samples, 3) in a rigid local frame. displacement has
    one scalar for every sample in the same units. It prescribes motion at
    full bend along direction. For each segment reconstruct positive depth
    along the perpendicular forward axis. The remaining lateral component
    stays fixed. Input guides must advance monotonically along forward.

    Positions at rest and segment lengths at full bend are exact up to
    floating-point roundoff. Four interior samples fit a quadratic depth
    correction, with the root's forward position fixed. Measure intermediate
    strain and collisions on the exported animation before accepting a fit.
    Split guides at reversals or use an articulated rig for large rotations.
    """
    p = _numeric(points, "guide points")
    if p.ndim < 2 or p.shape[-1] != 3 or p.shape[-2] < 2 or p.size == 0:
        raise ValueError("Expected at least two 3D points per guide")
    s = _numeric(displacement, "displacements")
    if s.shape != p.shape[:-1]:
        raise ValueError("Supply a displacement per guide point")
    axis = _axis(direction, "bend direction")
    z = _axis(forward, "forward direction")
    if abs(axis @ z) > 1e-10:
        raise ValueError("The bend and forward directions must be perpendicular")
    with np.errstate(over="ignore", invalid="ignore"):
        edge = np.diff(p, axis=-2)
        a = edge @ axis
        b = edge @ z
        q = np.diff(s, axis=-1)
        length = np.hypot(a, b)
        end = a + q
        spatial = np.linalg.norm(edge, axis=-1)
    if (
        not np.isfinite(spatial).all()
        or not np.isfinite(end).all()
        or (spatial == 0).any()
    ):
        raise ValueError("Invalid or collapsed guide segment")
    if np.any(b < -1e-10 * spatial):
        raise ValueError("Guides must advance along forward")
    if np.any(abs(end) > length + 1e-10 * spatial):
        raise ValueError("Requested displacement exceeds segment reach")

    def depth(y):
        # Preserve the projection length. The other axis stays fixed.
        ratio = np.divide(abs(y), length, out=np.zeros_like(length), where=length > 0)
        return length * np.sqrt(np.maximum(0.0, (1.0 - ratio) * (1.0 + ratio)))

    dz = depth(end) - b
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
