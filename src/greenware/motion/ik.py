"""Exact two-link inverse kinematics. Lengths in metres, rotations on column vectors.

Return rigid rotations around the original pivots. The parent carries its
child along. This module does not require a renderer or a physics runtime.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _array(value, label, tail):
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu" or raw.shape[-len(tail):] != tail or not raw.size:
        raise ValueError(f"{label} must have finite real coordinates ending in {tail}")
    x = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"{label} contains a non-finite coordinate")
    return x


def _vector(value, label):
    p = _array(value, label, (3,))
    if p.ndim != 1:
        raise ValueError(f"{label} must be one vector, shape (3,)")
    return p


def _unit(v):
    return v / np.linalg.norm(v)


def _perpendicular(v):
    return _unit(np.cross(v, np.eye(3)[np.argmin(np.abs(v))]))


def rotate(axis, degrees):
    """Rotate by degrees about a non-zero direction. The result is a 3 by 3 matrix."""
    v = _vector(axis, "axis")
    length = np.linalg.norm(v)
    a = np.asarray(degrees)
    if a.shape or a.dtype.kind not in "fiu" or not np.isfinite(a):
        raise ValueError("degrees must be a finite number")
    if length == 0 or not np.isfinite(length):
        raise ValueError("axis must be a non-zero direction")
    x, y, z = v / length
    w = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    r = np.deg2rad(float(a))
    return np.eye(3) + np.sin(r) * w + (1 - np.cos(r)) * (w @ w)


def _alignment(a, b, axis):
    """Shortest arc with an explicit half-turn axis for the antiparallel case."""
    a, b = _unit(a), _unit(b)
    normal = np.cross(a, b)
    sin = np.linalg.norm(normal)
    if sin > 1.e-13:
        return rotate(normal, np.rad2deg(np.arctan2(sin, a @ b)))
    if a @ b > 0:
        return np.eye(3)
    n = axis - a * (a @ axis)
    return rotate(_perpendicular(a) if np.linalg.norm(n) < 1.e-12 else n, 180.)


@dataclass(frozen=True, eq=False)
class Bend:
    """Upper and lower relative rotations, solved positions and residual distance in metres."""
    upper: np.ndarray
    lower: np.ndarray
    joint: np.ndarray
    tip: np.ndarray
    error_m: float
    fallback: bool


def _frame(along, hinge):
    y = _unit(along)
    x = _unit(hinge - y * (hinge @ y))
    return np.column_stack((x, y, np.cross(x, y)))


def two_bone(root, joint, tip, *, target, pole, hinge=None) -> Bend:
    """Aim the tip at target while bending the middle joint toward a pole point.

    Supply all five positions in one unrotated bind space. If the chain
    already has a moving ancestor, first bring target and pole through
    its inverse. Excess reach is clamped without stretching. A collinear
    pole falls back to the bind bend or a deterministic perpendicular.
    Apply upper about root and lower about joint, in that hierarchy.

    Without `hinge`, each link takes the shortest turn to its new direction. That leaves the
    upper link rolled away from the bend whenever the pole is off to one side, so the joint bends
    sideways and the skin between them is wrung. For a knee or an elbow, give `hinge`: the axis
    it bends about at rest, where a right-handed turn folds the tip link back. Both links then
    roll with the bend. The solved positions are the same.
    """
    root = _vector(root, "root")
    joint = _vector(joint, "joint")
    tip = _vector(tip, "tip")
    target = _vector(target, "target")
    pole = _vector(pole, "pole")
    first, second = joint - root, tip - joint
    a, b = np.linalg.norm(first), np.linalg.norm(second)
    if min(a, b) <= 1.e-12 or not np.isfinite(a + b):
        raise ValueError("Both links need non-zero, finite lengths")
    direction = target - root
    distance = np.linalg.norm(direction)
    if not np.isfinite(distance):
        raise ValueError("The target distance must be finite")
    fallback = distance <= 1.e-12
    if fallback:
        direction = tip - root
        if np.linalg.norm(direction) <= 1.e-12:
            direction = first
    axis = _unit(direction)
    guide = pole - root
    bend = guide - (guide @ axis) * axis
    if np.linalg.norm(bend) <= 1.e-10 * max(np.linalg.norm(guide), a + b):
        fallback = True
        bend = first - (first @ axis) * axis
        if np.linalg.norm(bend) <= 1.e-10 * a:
            bend = _perpendicular(axis)
    side = _unit(bend)
    extent = float(np.clip(distance, abs(a - b), a + b))
    if extent == 0:  # Equal links folded on themselves. Only the pole sets their direction.
        corner = root + a * (_unit(guide) if np.linalg.norm(guide) > 1.e-12 else _unit(first))
    else:
        along = ((a - b) * (a + b) / extent + extent) * .5
        height = np.sqrt(max(0., (a - along) * (a + along)))
        if extent == a + b or extent == abs(a - b):
            along, height = np.copysign(a, along), 0.
        corner = root + along * axis + height * side
    end = root + extent * axis
    normal = np.cross(axis, side)
    if hinge is not None:
        hinge = _vector(hinge, "hinge")
        if min(np.linalg.norm(np.cross(hinge, v)) / np.linalg.norm(v) for v in (first, second)) <= \
                .1 * np.linalg.norm(hinge) or not np.linalg.norm(hinge):
            raise ValueError("hinge must point across both links, not along one")
        upper = _frame(corner - root, -normal) @ _frame(first, hinge).T
        lower = upper.T @ _frame(end - corner, -normal) @ _frame(second, hinge).T
        return Bend(upper, lower, corner, end, float(np.linalg.norm(end - target)), fallback)
    upper = _alignment(first, corner - root, normal)
    lower = _alignment(second, upper.T @ (end - corner), upper.T @ normal)
    return Bend(upper, lower, corner, end, float(np.linalg.norm(end - target)), fallback)
