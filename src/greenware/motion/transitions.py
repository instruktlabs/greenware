"""Offline motion matching and short joins. Never changes a clip's clock.

Feature blocks are application data. Typical blocks are planted positions,
end-effector velocities, planned displacement and facing in root-local space.
The search is exact over the supplied candidate rows, with no model or index.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def _values(value):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf" or not a.size or not np.isfinite(a).all():
        raise ValueError("Supply finite numeric features or poses")
    return a.astype(float, copy=False)


@dataclass(frozen=True)
class Match:
    row: int
    cost: float
    terms: dict[str, float]


def match(database, query, *, weights=None, allowed=None, count=1, groups=None):
    """Return nearest allowed rows and a cost breakdown for each.

    Normalize each semantic group by the mean component standard deviation
    of eligible data. Divide by width so a longer block has no hidden vote.
    A static component still has a cost in native units if the group is flat.

    Pass one integer or nonempty string in groups per database row to retain
    at most one match per group. Costs still use all eligible rows. Equal
    costs preserve database order before choosing the best row per group.
    """
    weights = {} if weights is None else weights
    if not database or set(database) != set(query) or set(weights) - set(database):
        raise ValueError("Use identical named feature blocks and known weights")
    if type(count) is not int or count < 1:
        raise ValueError("Expected a positive result count")
    terms = {}
    rows = n = None
    for key, block in database.items():
        x, goal = _values(block), _values(query[key])
        if x.ndim != 2 or goal.shape != (x.shape[1],) or (n is not None and len(x) != n):
            raise ValueError("Each feature block needs n rows, and a goal with the same width")
        if n is None:
            n = len(x)
            mask = np.ones(n, bool) if allowed is None else np.asarray(allowed)
            if mask.dtype.kind != "b" or mask.shape != (n,) or mask.sum() < count:
                raise ValueError("Need enough eligible candidate rows")
            rows = np.flatnonzero(mask)
        w = weights.get(key, 1.)
        if isinstance(w, bool) or not isinstance(w, (int, float)) or w < 0 or not math.isfinite(w):
            raise ValueError("Expected nonnegative finite weights")
        subset = x[rows]
        scale = float(subset.std(0).mean())
        if scale < 1.e-8:
            scale = 1.
        terms[key] = w*np.mean(((subset-goal)/scale)**2, axis=1)
    if not any(weights.get(k, 1.) for k in database):
        raise ValueError("At least one feature group must contribute")
    cost = sum(terms.values())
    if not np.isfinite(cost).all():
        raise ValueError("Feature scale exceeds numerical range")
    ranked = np.argsort(cost, kind="stable")
    nearest = ranked[:count] if groups is None else _distinct(groups, n, rows, ranked, count)
    return [Match(int(rows[i]), float(cost[i]), {k: float(t[i]) for k, t in terms.items()}) for i in nearest]


def _distinct(groups, n, rows, ranked, count):
    # Preserve type in a mixed sequence so integer 1 and string "1" stay
    # distinct. Numeric NumPy source indices need no copy or per-row check.
    if isinstance(groups, np.ndarray) and groups.dtype.kind in "iu":
        labels = groups
    else:
        labels = np.asarray(groups, dtype=object)
        if labels.ndim != 1 or any(
            not ((isinstance(g, str) and g.strip()) or
                 (isinstance(g, (int, np.integer)) and not isinstance(g, bool)))
            for g in labels
        ):
            raise ValueError("Expected integer or nonempty string group labels")
    if labels.shape != (n,):
        raise ValueError("Supply one group per database row")
    seen, selected = set(), []
    for i in ranked:
        label = labels[rows[i]]
        if label in seen:
            continue
        seen.add(label)
        selected.append(i)
        if len(selected) == count:
            return selected
    raise ValueError("Need enough distinct eligible groups")


def _rotations(q):
    from scipy.spatial.transform import Rotation
    if q.shape[-1] != 4 or not np.allclose(np.linalg.norm(q, axis=-1), 1., atol=1.e-5, rtol=0):
        raise ValueError("Use unit xyzw rotations")
    return Rotation.from_quat(q.reshape(-1, 4))


def _join(history, destination, frames, method, rotations, half_life):
    # Times are measured in ticks. Both inputs include the seam tick.
    if method not in ("inertial", "dead"):
        raise ValueError("Choose inertial or dead")
    if type(frames) is not int or not 2 <= frames <= len(destination)-1:
        raise ValueError("Choose at least two intervals within the destination")
    if isinstance(half_life, bool) or not math.isfinite(half_life) or half_life <= 0:
        raise ValueError("Half-life must be positive in ticks")
    source = history[-2:]
    dest = destination[:frames+1]
    time = np.arange(frames+1, dtype=float).reshape((-1,) + (1,)*(dest.ndim-1))
    u = time/frames
    # Zero slope at both ends. Hermite h10 preserves the incoming derivative.
    h00 = 1 - 3*u**2 + 2*u**3
    h10 = time*(1-u)**2
    decay = math.log(2)/half_life
    exposure = -np.expm1(-decay*time)/decay
    if not rotations:
        velocity = source[1]-source[0]
        if method == "inertial":
            diff = velocity-(dest[1]-dest[0])
            return dest+(source[1]-dest[0])*h00+diff*h10
        extrapolated = source[1]+velocity*exposure
        return dest+(extrapolated-dest)*h00

    from scipy.spatial.transform import Rotation

    def rotvec(q):
        return q.as_rotvec().reshape((-1,)+dest.shape[1:-1]+(3,))

    def exp(v):
        return Rotation.from_rotvec(v.reshape(-1, 3))

    def repeat(r):
        return Rotation.from_quat(np.tile(r.as_quat(), (len(dest), 1)))

    a, b = _rotations(source[0]), _rotations(source[1])
    t = _rotations(dest)
    angular = rotvec(b*a.inv())
    if method == "inertial":
        first, next_key = _rotations(dest[0]), _rotations(dest[1])
        offset = b*first.inv()
        # Estimate the derivative of the offset in its own tangent frame,
        # including the change of frame for noncommuting rotations.
        change = (b*a.inv())*offset*(first*next_key.inv())*offset.inv()
        residual = exp(rotvec(change)*h10)*exp(rotvec(offset)*h00)
    else:
        prediction = exp(angular*exposure)*repeat(b)
        residual = exp(rotvec(prediction*t.inv())*h00)
    return (residual*t).as_quat().reshape(dest.shape)


def join(history, destination, *, frames, method="inertial", rotations=False, half_life=5.):
    """Blend from two or more samples ending at tick zero into another track.

    The destination starts at the same tick. Arrays have shape (time, ..., d).
    Use rotations=True for quaternion groups (optional SciPy runner extra).
    The result starts at the incoming pose, returns exactly to the destination
    after `frames` intervals and never inserts, repeats or deletes a tick.
    Quaternion signs are made continuous. Keep event clocks independent.
    """
    a, b = _values(history), _values(destination)
    if a.ndim < 2 or a.shape[1:] != b.shape[1:] or len(a) < 2:
        raise ValueError("Use a matching history and destination with a time axis")
    result = b.copy()
    if rotations:
        _rotations(b)
    prefix = _join(a, b, frames, method, rotations, half_life)
    result[:len(prefix)] = prefix
    result[0] = a[-1]
    result[frames:] = b[frames:]
    if rotations:
        dot = np.sum(result[1:]*result[:-1], axis=-1)
        result[1:] *= np.cumprod(np.where(dot < 0, -1., 1.), axis=0)[..., None]
    return result
