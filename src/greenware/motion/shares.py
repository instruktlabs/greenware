"""Share one turn among several bones: the weights for a chain of them, and what each of them turns.

Experimental: names and results may change between releases.

Use it where a joint bends or twists too far for two bones. Every bone in between turns only part of the way, so the
surface passes from one to the next in small steps. Turns are from rest, about the asset's axes, as `Asset.clip` and
`Skeleton.pose` take them.
"""
from __future__ import annotations

import numpy as np

from greenware._arrays import real, reals, whole
from greenware.bundle.glb import quaternion
from greenware.bundle.skin import matrix, qmul

from .bind import _rotations

__all__ = ["part_turn", "turn_shares"]


def turn_shares(along, steps=3):
    """Weights for `steps` + 1 bones that turn 0, 1/steps, 2/steps, ... and all of the way: one row per vertex.

    `along` says how far each vertex is from the first bone to the last, 0 to 1 and held there beyond. At a bend it is
    the child's share under two-bone weights, and for a twist the distance along the limb. Each row sums to one, turns
    its vertex by `along` on average, and uses at most three bones, so there is room for one more. Between two bones
    that turn d degrees apart the surface keeps at least cos(d / 2) of its distance from the joint.
    """
    steps = whole(steps, "steps", 1)
    s = steps * np.clip(reals(along, "along", (None,)), 0, 1)
    if steps == 1:
        return np.column_stack((1 - s, s))
    k = np.clip(np.rint(s), 1, steps - 1).astype(int)
    d, row, w = s - k, np.arange(len(s)), np.zeros((len(s), steps + 1))
    w[row, k - 1], w[row, k], w[row, k + 1] = (.5 - d) ** 2 / 2, .75 - d ** 2, (.5 + d) ** 2 / 2
    start, end = s <= .5, s >= steps - .5
    w[start] = 0
    w[start, 0], w[start, 1] = 1 - s[start], s[start]
    w[end] = 0
    w[end, steps - 1], w[end, steps] = steps - s[end], s[end] - (steps - 1)
    return w


def part_turn(turns, share, *, axis=None, twist=None):
    """What a helper bone turns when it follows only a share of each turn, the short way round.

    `turns` are xyzw rows, as `Asset.clip` takes them, or 3 by 3 matrices, as `Skeleton.pose` takes them, one or many.
    The answer has the same form. A share goes from -1 to 1, and a negative one turns back.

    With `axis`, the way the bone runs at rest, each turn is split. `share` then counts for the swing, the shortest
    turn that takes the bone to its new direction, and `twist` for the turn about its own length, which comes first. So
    `share=0, twist=1/3` is a third of the twist and no bend at all. A bone that swings right round to point back along
    itself has no twist that can be told from its swing, and is refused.
    """
    share = real(share, "share", least=-1, most=1)
    if axis is None and twist is not None:
        raise ValueError("twist needs axis: give the way the bone runs at rest, such as [0, 0, 1]")
    given = reals(turns, "turns")
    if given.ndim in (2, 3) and given.shape[-2:] == (3, 3):
        rows = np.array([quaternion(r) for r in _rotations(given, "turns").reshape(-1, 3, 3)])
    elif given.ndim in (1, 2) and given.shape[-1] == 4:
        rows = given.reshape(-1, 4)
        size = np.linalg.norm(rows, axis=1, keepdims=True)
        if not size.all():
            raise ValueError(f"turns row {np.flatnonzero(size == 0)[0]} is four zeros. No turn is 0, 0, 0, 1")
        rows = rows / size
    else:
        raise ValueError("turns needs xyzw rows of shape (n, 4) or 3 by 3 matrices of shape (n, 3, 3), got shape "
                         f"{given.shape}")
    rows = np.where(rows[:, 3:] < 0, -rows, rows)
    if axis is None:
        part = _share(rows, share)
    else:
        axis = reals(axis, "axis", (3,))
        length = float(np.linalg.norm(axis))
        if length == 0:
            raise ValueError("axis needs a length: give the way the bone runs at rest")
        twist = share if twist is None else real(twist, "twist", least=-1, most=1)
        about = rows[:, :3] @ (axis / length)
        size = np.hypot(about, rows[:, 3])
        if (size < 1e-6).any():
            raise ValueError(f"turns row {np.flatnonzero(size < 1e-6)[0]} swings the bone right round, to point back "
                             "along itself, so its twist has no answer. Bind the limb further from that pose")
        own = np.column_stack((about[:, None] * (axis / length), rows[:, 3])) / size[:, None]
        swing = qmul(rows.T, (own * [-1, -1, -1, 1]).T).T
        part = qmul(_share(swing, share).T, _share(own, twist).T).T
    if given.shape[-1] == 4:
        return part.reshape(given.shape)
    return np.array([matrix((0, 0, 0), q)[:3, :3] for q in part]).reshape(given.shape)


def _share(rows, share):
    size = np.linalg.norm(rows[:, :3], axis=1, keepdims=True)
    half = share * np.arctan2(size, rows[:, 3:])
    return np.hstack((rows[:, :3] / np.maximum(size, 1e-12) * np.sin(half), np.cos(half)))
