"""Read a posed hip and trunk in degrees, and say where a pose goes past what a person can do.

These only measure. Correct the pose before you weight, pad or sculpt around it: no skin makes an
impossible angle look natural.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bind import Skeleton
from .ik import _unit, _vector

# Where to look twice, in degrees. Resting adults reach less, and a fast kick by a trained person
# reaches further. docs/rigging.md gives the sources.
SUGGESTED_RANGE = {
    "forward": (-25., 115.),
    "out": (-25., 50.),
    "turn": (-40., 40.),
    "side": (-30., 30.),
    "trunk_turn": (-40., 40.),
}


@dataclass(frozen=True)
class HipAngles:
    """One thigh in the pelvis, in degrees. Zero is the resting pose with the thigh straight down.

    The order is the one motion labs use, forward, then out, then turn, so a figure from a paper or a
    recording compares directly. `forward` is negative behind the body. `out` is negative across the
    midline. `turn` is positive with the knee turned outward, read from the plane of the bent knee, and
    None when the knee is too straight to show one. Near straight out to the side `forward` and `turn`
    stop meaning anything, so past 75 degrees of `out` the first fades to 0 and the second is None.
    `out` never passes 90. A thigh raised higher than that to the side reads as `out` coming back down
    with `forward` near 180, so a `forward` like that means the leg is too high to the side.
    `slack` is how far the thigh bone's own roll sits from the knee's plane, which should be near zero.
    """
    forward: float
    out: float
    turn: float | None
    slack: float | None


@dataclass(frozen=True)
class TrunkAngles:
    """The chest in the pelvis, in degrees: the bend to one side and the turn."""
    side: float
    trunk_turn: float


def _degrees(a, b, axis):
    """The signed turn from a to b about a unit axis."""
    return float(np.degrees(np.arctan2(np.cross(a, b) @ axis, a @ b)))


def _square(v, axis):
    return v - axis * (v @ axis)


def _body(front, up):
    front, up = _unit(_vector(front, "front")), _unit(_vector(up, "up"))
    if abs(front @ up) > 1.e-6:
        raise ValueError("front and up must be at right angles")
    return front, up, np.cross(up, front)  # the figure's left


def hip_angles(rig: Skeleton, pose, *, pelvis: str, thigh: str, shin: str, foot: str,
               front=(0., -1., 0.), up=(0., 0., 1.)) -> HipAngles:
    """Measure one hip in a pose from `Skeleton.pose` or `greenware.read(bundle).pose(clip, t)`.

    Names are bones of `rig`. `front` and `up` are the figure's own directions at rest.
    """
    front, up, left = _body(front, up)
    at = {name: rig.names.index(name) for name in (pelvis, thigh, shin, foot)}
    hip, knee, ankle = (rig.pivots[at[name]] for name in (thigh, shin, foot))
    pose = np.asarray(pose, float)
    to = pose[at[pelvis]][:3, :3].T
    turned = [to @ pose[at[name]][:3, :3] for name in (thigh, shin)]
    along = _unit(turned[0] @ (knee - hip))
    below = _unit(turned[1] @ (ankle - knee))
    side = 1. if (hip - rig.pivots[at[pelvis]]) @ left >= 0 else -1.
    out = side * np.degrees(np.arcsin(np.clip(along @ left, -1., 1.)))
    clear = min(1., (90. - abs(out)) / 15.)
    forward = clear * np.degrees(np.arctan2(along @ front, along @ -up))
    hinge = np.cross(along, below)
    turn = slack = None
    if np.linalg.norm(hinge) > np.sin(np.radians(12.)) or along @ below < 0:
        # Going forward and then out leaves the knee's hinge level with the pelvis.
        if clear == 1.:
            turn = side * _degrees(hinge, _square(left, along), along)
        own = _square(turned[0] @ _square(left, _unit(knee - hip)), along)
        slack = _degrees(own, hinge, along)
    return HipAngles(float(forward), float(out), turn, slack)


def trunk_angles(rig: Skeleton, pose, *, pelvis: str, chest: str,
                 front=(0., -1., 0.), up=(0., 0., 1.)) -> TrunkAngles:
    """Measure the chest against the pelvis, as the parts of one turn about the front and upright axes."""
    front, up, _ = _body(front, up)
    pose = np.asarray(pose, float)
    r = pose[rig.names.index(pelvis)][:3, :3].T @ pose[rig.names.index(chest)][:3, :3]
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) * .5
    size = np.linalg.norm(axis)
    angle = np.degrees(np.arctan2(size, (np.trace(r) - 1.) * .5))
    axis = axis / size * angle if size > 1.e-12 else np.zeros(3)
    return TrunkAngles(float(axis @ front), float(axis @ up))


def past_range(angles, limits=None) -> tuple[str, ...]:
    """One line for each angle outside its suggested range. Empty means nothing to look at.

    Nothing is refused or changed. `limits` replaces any of `SUGGESTED_RANGE`, for a dancer, a robot or a bird.
    """
    limits = {**SUGGESTED_RANGE, **(limits or {})}
    found = []
    for name, value in vars(angles).items():
        if value is None or name not in limits:
            continue
        low, high = limits[name]
        if not low <= value <= high:
            found.append(f"{name} {value:.0f} degrees, suggested {low:.0f} to {high:.0f}")
    return tuple(found)
