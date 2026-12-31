"""Find the moment of another take that fits best, and move into it without a jump. Works on arrays, offline."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from greenware._arrays import real, reals, whole
from greenware.bundle.skin import qmul

__all__ = ["Match", "join", "match"]


@dataclass(frozen=True)
class Match:
    """One row of the database, its cost, and how much of that each feature block gave."""

    row: int
    cost: float
    terms: dict[str, float]


def match(database, query, *, weights=None, allowed=None, groups=None, count: int = 1) -> list[Match]:
    """The `count` rows of `database` nearest to `query`, best first. Every allowed row is compared.

    `database` maps a feature's name to one row of numbers per moment, and `query` maps the same names to the row
    wanted. A block's cost is its mean squared difference, measured in the block's own spread over the allowed rows,
    so neither its units nor its width count for more. A block that never varies is measured in its own units.

    `weights` multiplies a block's cost, 1 unless given. `allowed` marks the rows that may be chosen. `groups` labels
    each row, for example with its take, and gives at most one row per label. Equal costs keep the database's order.
    """
    if (not isinstance(database, Mapping) or not isinstance(query, Mapping) or not database
            or set(database) != set(query)):
        raise ValueError("database and query must map the same feature names to numbers")
    weights = {} if weights is None else weights
    if unknown := sorted(set(weights) - set(database)):
        raise ValueError(f"weights names {unknown[0]!r}, which is not a feature of the database")
    count = whole(count, "count", 1)
    blocks = {name: reals(rows, f"database {name!r}", (None, None)) for name, rows in database.items()}
    n = len(next(iter(blocks.values())))
    rows = np.arange(n)
    if allowed is not None:
        mask = np.asarray(allowed)
        if mask.dtype.kind != "b" or mask.shape != (n,):
            raise ValueError(f"allowed needs one True or False for each of the {n} rows")
        rows = np.flatnonzero(mask)
    terms, used = {}, 0.
    for name, block in blocks.items():
        if len(block) != n:
            raise ValueError(f"database {name!r} has {len(block)} rows and the first feature has {n}")
        goal = reals(query[name], f"query {name!r}", block.shape[1:])
        weight = real(weights.get(name, 1), f"weight {name!r}", least=0)
        used += weight
        if len(rows):
            spread = float(block[rows].std(axis=0).mean())
            terms[name] = weight * np.mean(((block[rows] - goal) / (spread if spread > 1e-8 else 1.)) ** 2, axis=1)
    if not used:
        raise ValueError("every weight is 0: give at least one feature a weight above 0")
    order = np.argsort(sum(terms.values()), kind="stable") if len(rows) else rows
    if groups is not None:
        labels = _labels(groups, n)
        first = {}
        for i in order:
            first.setdefault(labels[rows[i]], i)
        order = list(first.values())
    if len(order) < count:
        raise ValueError(f"count asks for {count} rows and only {len(order)} "
                         f"{'can be chosen' if groups is None else 'groups have a row that can be chosen'}")
    return [Match(int(rows[i]), float(sum(term[i] for term in terms.values())),
                  {name: float(term[i]) for name, term in terms.items()}) for i in order[:count]]


def _labels(groups, n: int) -> list:
    """One hashable label per row. The number 1 and the text "1" are two labels."""
    labels = groups.tolist() if isinstance(groups, np.ndarray) else groups
    if (not isinstance(labels, (list, tuple)) or len(labels) != n
            or not all(isinstance(g, str) and g.strip() or isinstance(g, Integral) and not isinstance(g, bool)
                       for g in labels)):
        raise ValueError(f"groups needs a whole number or a name for each of the {n} rows")
    return list(labels)


def join(history, destination, *, frames: int, rotations: bool = False) -> np.ndarray:
    """`destination`, entered from the pose and speed that `history` ends with. Returns as many ticks as it has.

    Both are sampled at one rate, with shape (ticks, ..., numbers). The last tick of `history` and the first of
    `destination` are the same moment. The result starts exactly on the history's last pose. The gap to the
    destination, and the difference in speed, then fade out over `frames` ticks, and from there on the result is the
    destination. With `rotations`, the last axis holds unit xyzw quaternions, and signs are kept continuous.
    """
    before, after = reals(history, "history"), reals(destination, "destination")
    if before.ndim < 2 or before.shape[1:] != after.shape[1:]:
        raise ValueError("history and destination need a time axis and then the same shape, "
                         f"got {before.shape} and {after.shape}")
    if len(before) < 2:
        raise ValueError("history needs its last two ticks, to know the speed it ends with")
    if whole(frames, "frames", 2) >= len(after):
        raise ValueError(f"frames is {frames}, and the destination ends {len(after) - 1} ticks after the join")
    ticks = np.arange(frames + 1.).reshape(-1, *(1,) * (after.ndim - 1))
    u = ticks / frames
    # Cubic Hermite weights: `gap` falls from 1 to 0 and starts and ends level. `speed` starts and ends at 0, and
    # leaves with slope 1, so it carries a speed and no distance.
    gap, speed = 1 - 3 * u**2 + 2 * u**3, ticks * (1 - u) ** 2
    out = after.copy()
    if not rotations:
        out[:frames + 1] += gap * (before[-1] - after[0]) + speed * (before[-1] - before[-2] - after[1] + after[0])
        out[0] = before[-1]
        return out
    for label, turns in (("history", before), ("destination", after)):
        if turns.shape[-1] != 4 or not np.allclose(np.linalg.norm(turns, axis=-1), 1., rtol=0, atol=1e-5):
            raise ValueError(f"{label} needs unit xyzw quaternions on its last axis when rotations=True")
    # The offset takes the destination's pose to the history's. Turns do not commute, so its change over one tick is
    # worked out from both motions: history_step * offset * inverse(destination_step) * inverse(offset).
    offset = _product(before[-1], _inverse(after[0]))
    change = _product(before[-1], _inverse(before[-2]), offset, after[0], _inverse(after[1]), _inverse(offset))
    out[:frames + 1] = _product(_turned(speed * _vector(change)), _turned(gap * _vector(offset)), after[:frames + 1])
    out[0] = before[-1]
    out /= np.linalg.norm(out, axis=-1, keepdims=True)
    signs = np.where((out[1:] * out[:-1]).sum(axis=-1, keepdims=True) < 0, -1., 1.)
    out[1:] *= np.cumprod(signs, axis=0)
    return out


def _product(*turns):
    """Quaternions multiplied left to right: the last one turns first."""
    out = np.moveaxis(turns[0], -1, 0)
    for turn in turns[1:]:
        out = qmul(out, np.moveaxis(turn, -1, 0))
    return np.moveaxis(out, 0, -1)


def _inverse(turn):
    return turn * [-1., -1., -1., 1.]


def _vector(turn):
    """The axis times the angle in radians, the short way round."""
    turn = np.where(turn[..., 3:] < 0, -turn, turn)
    size = np.linalg.norm(turn[..., :3], axis=-1, keepdims=True)
    scale = np.full_like(size, 2.)  # the limit for a turn too small to divide by
    np.divide(2 * np.arctan2(size, turn[..., 3:]), size, out=scale, where=size > 1e-12)
    return turn[..., :3] * scale


def _turned(vector):
    """The quaternion of an axis times an angle in radians."""
    angle = np.linalg.norm(vector, axis=-1, keepdims=True)
    return np.concatenate((vector * np.sinc(angle / (2 * np.pi)) / 2, np.cos(angle / 2)), axis=-1)
