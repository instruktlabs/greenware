"""Keep two hands, or one, fixed to a solid object while the object moves. Works on arrays, offline.

Experimental: names and results may change between releases.

The object leads. Its path and each hand's grip give the two wrists, and each arm is solved to its own wrist. When an
arm cannot reach, the object or the chest gives way by the least amount that will do. A hand never slides on its grip.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from greenware._arrays import real, reals, whole

from .bind import Skeleton, _rotations
from .ik import _alignment, _unit, rotate, two_bone
from .walk import _chain, _frame, _quaternions, _same_side, _tidy

__all__ = ["Arm", "Grip", "Hold", "hold", "release"]

EASE = 20.  # the object starts to give way this many degrees before an elbow reaches its least bend
_STIFF = .9  # where the pull on the chest stops growing without limit


@dataclass(frozen=True)
class Arm:
    """The bones of one arm.

    `elbow` is the way the elbow points while the arm reaches straight ahead: down and a little out, unless given. It
    swings round with the arm from there, so an arm that hangs bends back and an arm overhead bends forward. `hinge` is
    the axis the elbow bends about at rest, as `two_bone` takes it. Left out, the elbow points to the back at rest.
    """

    upper: str
    lower: str
    hand: str
    elbow: tuple[float, float, float] | None = None
    hinge: tuple[float, float, float] | None = None


@dataclass(frozen=True, eq=False)
class Grip:
    """Where a hand holds the object. `palm` is a point of the resting hand, in the rig's space, and `at` the point of
    the object it stays on, in the object's own axes. `turn` is the hand's turn from rest, a 3 by 3 matrix, while the
    object is not turned.
    """

    palm: tuple[float, float, float]
    at: tuple[float, float, float]
    turn: np.ndarray | None = None


@dataclass(frozen=True, eq=False)
class Hold:
    """The whole motion, one sample per tick. `rotations` and `translations` go to `asset.clip` or `joint_tracks`.

    `path` is where the object is in the end, `moved` how far it gave way in metres and `lean` how far the chest did in
    degrees. `error` is how far each palm is from its grip in metres, measured on the finished pose: nothing while it
    holds, and the gap while it lets go. In degrees: `elbows` is each elbow's bend, 0 when straight, `wrists` how far
    each hand tips from its rest on the forearm, and `rolls` how far it turns about the forearm's length.
    """

    rotations: dict[str, np.ndarray]
    translations: dict[str, np.ndarray]
    path: np.ndarray
    moved: np.ndarray
    lean: np.ndarray
    error: dict[str, np.ndarray]
    elbows: dict[str, np.ndarray]
    wrists: dict[str, np.ndarray]
    rolls: dict[str, np.ndarray]


def release(ticks: int, *, start: int, frames: int) -> np.ndarray:
    """A hand's share of the object for `hold`: 1 up to tick `start`, then down to 0 over `frames` ticks, without a
    jump in speed. `1 - release(...)` takes hold instead."""
    ticks, start, frames = whole(ticks, "ticks", 2), whole(start, "start", 0), whole(frames, "frames", 4)
    u = np.clip((np.arange(ticks) - start) / frames, 0., 1.)
    return 1 - u ** 3 * (10 - 15 * u + 6 * u ** 2)


def _wall(x):
    """Cost, slope and curvature of nearing a limit at x = 1. All three are 0 up to x = 0, so nothing jumps there."""
    if x <= 0:
        return 0., 0., 0.
    return -np.log1p(-x) - x - x * x / 2, x * x / (1 - x), x * (2 - x) / (1 - x) ** 2


def _slope(x):
    """The same as `_wall` up to _STIFF, then a stiff spring, so it has a value beyond the limit as well."""
    if x <= _STIFF:
        return _wall(x)
    a, b, c = _wall(_STIFF)
    d = x - _STIFF
    return a + b * d + c * d * d / 2, b + c * d, c


def _descend(cost, x, step):
    """Newton steps with halving, from `x`, until they stop getting anywhere. `step(x, d)` applies one."""
    value, gradient, curve = cost(x)
    for _ in range(80):
        d = np.linalg.solve(curve, -gradient)
        if np.abs(d).max() < 1e-11:
            break
        size = 1.
        while size > 1e-6:
            tried = step(x, size * d)
            found = cost(tried)
            if found[0] <= value + 1e-4 * size * (gradient @ d):
                break
            size /= 2
        else:
            break
        x, (value, gradient, curve) = tried, found
    return x


def _give(centres, inner, outer):
    """The least shift that brings every wrist within reach. `centres` are the shoulders as seen from the wrists."""
    def cost(shift):
        total, slope, curve = shift @ shift / 2, shift.copy(), np.eye(3)
        for centre, near, far in zip(centres, inner, outer):
            v = shift - centre
            d = np.linalg.norm(v)
            if d >= far:
                return np.inf, slope, curve
            if d <= near:
                continue
            m, n = far - near, v / d
            a, b, c = _wall((d - near) / m)
            total += m * m * a
            slope += m * b * n
            curve += c * np.outer(n, n) + m * b / d * (np.eye(3) - np.outer(n, n))
        return total, slope, curve

    start = np.zeros(3)
    if not np.isfinite(cost(start)[0]):
        # A point well inside every reach. The cost has one lowest point, so where the search starts does not matter.
        a = centres[0]
        if len(centres) == 1:
            start = a - _unit(a) * inner[0] / 2
        else:
            line = centres[1] - a
            gap = np.linalg.norm(line)
            way = line / gap if gap > 1e-9 else np.array([1., 0., 0.])
            start = a + way * (max(0., gap - outer[1]) + min(outer[0], max(gap, outer[0] / 2))) / 2
    return _descend(cost, start, lambda x, d: x + d)


def _vector_of(r):
    """A rotation matrix as its axis times its angle in radians."""
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / 2
    size = np.linalg.norm(v)
    return v * (np.arctan2(size, (np.trace(r) - 1) / 2) / size if size > 1e-12 else 1.)


def _turned(r, v):
    """`r`, then a turn given as its axis times its angle in radians."""
    size = np.linalg.norm(v)
    return rotate(v, np.degrees(size)) @ r if size > 1e-300 else r


def _lean(pivot, shoulders, wrists, inner, outer, most):
    """The least turn of the chest about `pivot` that brings the shoulders near enough, as far as `most` radians."""
    arm = max(float(np.mean([np.linalg.norm(s - pivot) for s in shoulders])), .05)

    def cost(r):
        w = _vector_of(r)
        size = np.linalg.norm(w)
        if size >= most:
            return np.inf, w, np.eye(3)
        a, b, c = _wall((size / most - .7) / .3)
        way = w / size if size > 1e-12 else w
        total = arm * arm * (w @ w / 2 + a)
        slope = arm * arm * (w + b / (.3 * most) * way)
        curve = arm * arm * (np.eye(3) + c / (.3 * most) ** 2 * np.outer(way, way)
                             + (b / (.3 * most * size) * (np.eye(3) - np.outer(way, way)) if b else 0.))
        for shoulder, wrist, near, far in zip(shoulders, wrists, inner, outer):
            out = r @ (shoulder - pivot)
            v = pivot + out - wrist
            d, m = np.linalg.norm(v), far - near
            if d <= near:
                continue
            a, b, c = _slope((d - near) / m)
            lever = np.cross(out, v / d)
            total += m * m * a
            slope = slope + m * b * lever
            goal, square = wrist - pivot, np.outer(lever, lever)
            bow = (goal @ out) * np.eye(3) - (np.outer(goal, out) + np.outer(out, goal)) / 2 - square
            curve = curve + c * square + m * b / d * bow
        sizes, ways = np.linalg.eigh(curve)
        return total, slope, (ways * np.maximum(sizes, arm * arm / 4)) @ ways.T  # always a way down

    return _descend(cost, np.eye(3), _turned)


def _spin(q):
    """Rotation matrices of xyzw quaternions."""
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), axis=1).reshape(-1, 3, 3)


def _between(free, held, share):
    """Quaternions `share` of the way from one motion to another. Each hand-over goes round one way from start to end:
    a new choice at every tick would jump when the two motions come to face away from each other."""
    free = _same_side(free / np.linalg.norm(free, axis=1, keepdims=True))
    dot = (free * held).sum(axis=1)
    part = (share > 0) & (share < 1)
    edges = np.flatnonzero(np.diff(part, prepend=False, append=False))
    for start, end in zip(edges[::2], edges[1::2]):
        if dot[start:end].sum() < 0:
            held = np.concatenate((held[:start], -held[start:end], held[end:]))
            dot[start:end] *= -1
    angle, share = np.arccos(np.clip(dot, -1., 1.))[:, None], share[:, None]
    near = np.sin(angle) < 1e-7
    size = np.where(near, 1., np.sin(angle))
    out = np.where(near, 1 - share, np.sin((1 - share) * angle) / size) * free
    out = out + np.where(near, share, np.sin(share * angle) / size) * held
    return _tidy(_same_side(out / np.linalg.norm(out, axis=1, keepdims=True)))


def hold(rig: Skeleton, path, *, chest: str, arms: Mapping[str, Arm], grips: Mapping[str, Grip], held=None,
         rotations=None, translations=None, on: str | None = None, prop: str | None = None, give: str = "object",
         bend=12., lean=25., front=(0., -1., 0.), up=(0., 0., 1.)) -> Hold:
    """Solve the arms of a figure that holds one solid object. One sample per tick, lengths in metres.

    `path` holds a 4 by 4 matrix per tick: where the object is and how it is turned, in the rig's space or, with `on`,
    in the resting axes of the bone that carries it, before any lean. `arms` and `grips` have one entry for each hand,
    under names of your own. `rotations` and `translations` are the rest of the body's motion, as `asset.clip` takes
    them, such as a `walk`. `prop` names the object's own bone in this rig, and gives it tracks. Its pivot is then the
    object's origin.

    No elbow gets straighter than `bend` degrees. Where one would, `give="object"` moves the object and
    `give="chest"` turns the chest first, up to `lean` degrees, and the object only for what is still missing.

    `held` maps a hand to its share at each tick, 1 while it holds and 0 while it does not, as `release` makes it. A
    hand with less than 1 is on its way to or from its own motion in `rotations`. One hand must always hold fully.
    """
    if not isinstance(rig, Skeleton):
        raise ValueError("hold needs a Skeleton")
    path = reals(path, "path", (None, 4, 4))
    _rotations(path[:, :3, :3], "path")
    if not np.allclose(path[:, 3], [0., 0., 0., 1.], rtol=0, atol=1e-8):
        raise ValueError("path needs 4 by 4 matrices whose last row is 0, 0, 0, 1")
    count = len(path)
    if give not in ("object", "chest"):
        raise ValueError(f"give must be 'object' or 'chest', got {give!r}")
    bend, lean = real(bend, "bend", least=1, most=60), real(lean, "lean", above=0, most=60)
    if not isinstance(arms, Mapping) or not isinstance(grips, Mapping) or not arms or set(arms) != set(grips) or \
            len(arms) > 2:
        raise ValueError("arms and grips need the same one or two names, such as 'left' and 'right'")
    axes = _frame(front, up)
    given = {"rotations": dict(rotations or {}), "translations": dict(translations or {})}
    for kind, width in (("rotations", 4), ("translations", 3)):
        for name, rows in given[kind].items():
            _chain(rig, name)
            given[kind][name] = reals(rows, f"{kind} {name!r}", (count, width))
            if kind == "rotations" and np.linalg.norm(given[kind][name], axis=1).min() < 1e-9:
                raise ValueError(f"rotations {name!r} holds a quaternion of length 0. No turn is 0, 0, 0, 1")
    turns = {name: _spin(rows) for name, rows in given["rotations"].items()}
    _chain(rig, chest)
    for name in (on, prop):
        if name is not None:
            _chain(rig, name)
    parent = dict(zip(rig.names, rig.parents))
    for side, arm in arms.items():
        if not isinstance(arm, Arm) or not isinstance(grips[side], Grip):
            raise ValueError(f"{side!r} needs an Arm in arms and a Grip in grips")
        _chain(rig, chest, arm.upper, arm.lower, arm.hand)
        if _above(parent, arm.upper, on):
            raise ValueError(f"on {on!r} is part of the {side} arm, which follows the object. Name the bone that "
                             "carries the path, such as the chest or the hips")
        if _above(parent, prop, arm.hand):
            raise ValueError(f"prop {prop!r} carries the {side} arm, so it cannot be the object")
    shares = {}
    for side in arms:
        share = reals(np.ones(count) if held is None or side not in held else held[side], f"held {side!r}", (count,))
        if share.min() < 0 or share.max() > 1:
            raise ValueError(f"held {side!r} must stay between 0 and 1")
        jump = np.flatnonzero(np.abs(np.diff(share)) > .5)
        if len(jump):
            raise ValueError(f"held {side!r} goes from {share[jump[0]]:g} to {share[jump[0] + 1]:g} in one tick, after "
                             f"tick {jump[0]}, so the hand would jump. Spread it over some ticks with release()")
        shares[side] = share
    if held is not None and (unknown := sorted(set(held) - set(arms))):
        raise ValueError(f"held names {unknown[0]!r}, which is not one of the arms")
    loose = np.flatnonzero(np.max(list(shares.values()), axis=0) < 1)
    if len(loose):
        raise ValueError(f"no hand fully holds the object at tick {loose[0]}. Let one finish taking hold before the "
                         "other starts to let go")
    index = {name: i for i, name in enumerate(rig.names)}
    plans = {side: _plan(rig, chest, arm, grips[side], side, axes, bend) for side, arm in arms.items()}

    poses = [rig.pose({k: v[i] for k, v in turns.items()}, {k: v[i] for k, v in given["translations"].items()})
             for i in range(count)]
    after = path.copy() if on is None else np.stack([pose[index[on]] for pose in poses]) @ path
    moved, leant = np.zeros(count), np.zeros(count)
    solved = {side: np.empty((3, count, 3, 3)) for side in arms}
    chests = np.empty((count, 3, 3))
    for i, pose in enumerate(poses):
        object_ = after[i]
        busy = [side for side in arms if shares[side][i] > 0]
        firm = [side for side in busy if shares[side][i] == 1]
        # A hand that is letting go pulls the object and the chest by its share of what it would pull while it holds.
        share = min(shares[side][i] for side in busy)
        wrists = {side: object_[:3, :3] @ plans[side]["wrist"] + object_[:3, 3] for side in busy}
        mounts = {side: pose[plans[side]["mount"]] for side in arms}
        near, far = ({side: plans[side][key] for side in busy} for key in ("near", "far"))
        above = pose[index[chest]]
        if give == "chest":
            pivot = _apply(above, rig.pivots[index[chest]])

            def leaning(sides):
                # Aim for where the object would not have to give way at all.
                return _lean(pivot, [_apply(mounts[k], plans[k]["joints"][0]) for k in sides],
                             [wrists[k] for k in sides], [2 * near[k] - far[k] for k in sides],
                             [near[k] for k in sides], np.radians(lean))

            turn = leaning(busy)
            if share < 1:
                alone = leaning(firm)
                turn = _turned(alone, share * _vector_of(turn @ alone.T))
            leant[i] = np.degrees(np.linalg.norm(_vector_of(turn)))
            carry = np.eye(4)
            carry[:3, :3], carry[:3, 3] = turn, pivot - turn @ pivot
            mounts = {side: carry @ m for side, m in mounts.items()}
            above = carry @ above
        chests[i] = above[:3, :3]
        centres = {side: _apply(mounts[side], plans[side]["joints"][0]) - wrists[side] for side in busy}
        if len(busy) == 2:
            both = sum(far.values())
            over = np.linalg.norm(np.subtract(*centres.values())) / both - .95
            if over > 0 and share == 1:
                raise ValueError(f"at tick {i} no place for the object suits both arms: they are {over * both:.3f} m "
                                 "too short between them. Bring the grips nearer each other, or turn the object less")
            if over > 0:  # the hand that is letting go no longer has to reach
                loose = next(side for side in busy if side not in firm)
                extra = both * (over ** 2 / .04 if over < .02 else over - .01)
                near[loose], far[loose] = near[loose] + extra, far[loose] + extra

        def giving(sides):
            return _give(*([table[k] for k in sides] for table in (centres, near, far)))

        shift = giving(busy)
        if share < 1:
            alone = giving(firm)
            shift = alone + share * (shift - alone)
        object_[:3, 3] += shift
        moved[i] = np.linalg.norm(shift)
        if moved[i] > max(plans[side]["full"] for side in busy):
            raise ValueError(f"at tick {i} the object is {moved[i]:.2f} m out of reach, more than an arm's length. "
                             "Bring path nearer, in the rig's space or the axes of the bone named by on, or move the "
                             "figure")
        for side, mount in mounts.items():
            solved[side][:, i] = _solve(plans[side], mount, object_)

    for side, arm in arms.items():
        share = shares[side]
        for name, turn in zip((arm.upper, arm.lower, arm.hand), solved[side]):
            quats = _quaternions(turn)
            if (share < 1).any():
                free = given["rotations"].get(name, np.tile([0., 0., 0., 1.], (count, 1)))
                quats = _between(free, quats, share)
            given["rotations"][name] = quats
    if give == "chest":
        base = np.stack([pose[index[parent[chest]]][:3, :3] if parent[chest] else np.eye(3) for pose in poses])
        given["rotations"][chest] = _quaternions(base.swapaxes(1, 2) @ chests)
    turns = {name: _spin(rows) for name, rows in given["rotations"].items()}
    error, elbows = ({side: np.empty(count) for side in arms} for _ in range(2))
    props = np.empty((count, 4, 4))
    for i in range(count):
        pose = rig.pose({k: v[i] for k, v in turns.items()}, {k: v[i] for k, v in given["translations"].items()})
        for side, plan in plans.items():
            upper, lower = (_apply(pose[k], a) - _apply(pose[k], b) for k, a, b in plan["links"])
            elbows[side][i] = np.degrees(np.arctan2(np.linalg.norm(np.cross(upper, lower)), upper @ lower))
            error[side][i] = np.linalg.norm(_apply(pose[index[arms[side].hand]], plan["palm"])
                                            - _apply(after[i], plan["at"]))
        if prop is not None:
            props[i] = (np.linalg.inv(pose[index[parent[prop]]]) if parent[prop] else np.eye(4)) @ after[i]
    for side in arms:
        late = np.flatnonzero((error[side] > 1e-6) & (shares[side] == 1))
        if len(late):
            raise ValueError(f"at tick {late[0]} the {side} grip is too near its shoulder for the arm to fold to it, "
                             f"by {error[side][late[0]]:.3f} m. Move the object away from the body, or the grip "
                             "along it")
    if prop is not None:
        given["rotations"][prop] = _quaternions(props[:, :3, :3])
        given["translations"][prop] = _tidy(props[:, :3, 3] - rig.pivots[index[prop]])
    wrists, rolls = {}, {}
    for side, arm in arms.items():
        q = given["rotations"][arm.hand]
        q = q * np.where(q[:, 3:] < 0, -1., 1.)
        along = q[:, :3] @ _unit(plans[side]["joints"][2] - plans[side]["joints"][1])
        rolls[side] = np.degrees(2 * np.arctan2(along, q[:, 3]))
        across = np.linalg.norm(q[:, :3], axis=1) ** 2 - along ** 2
        wrists[side] = np.degrees(2 * np.arctan2(np.sqrt(np.maximum(across, 0.)), np.hypot(along, q[:, 3])))
    return Hold(given["rotations"], given["translations"], after, moved, leant, error, elbows, wrists, rolls)


def _above(parent, high, low):
    """Whether bone `low` is `high` or hangs from it."""
    while low is not None and low != high:
        low = parent[low]
    return low is not None


def _apply(m, p):
    return m[:3, :3] @ p + m[:3, 3]


def _plan(rig, chest, arm, grip, side, axes, bend):
    """What one arm needs at every tick, checked once."""
    index = {name: i for i, name in enumerate(rig.names)}
    for above, name in ((arm.upper, arm.lower), (arm.lower, arm.hand)):
        if rig.parents[index[name]] != above:
            raise ValueError(f"{name!r} must be a child of {above!r} itself, with no bone between them")
    joints = [rig.pivots[index[name]] for name in (arm.upper, arm.lower, arm.hand)]
    a, b = (float(np.linalg.norm(q - p)) for p, q in zip(joints, joints[1:]))
    if min(a, b) < 1e-6:
        raise ValueError(f"the {side} arm has a link with no length. Give the bones at the shoulder, elbow and wrist")
    down = -axes[2]
    out = np.sign((joints[0] - rig.pivots[index[chest]]) @ axes[1]) * axes[1]
    elbow = down + .35 * out if arm.elbow is None else reals(arm.elbow, f"{side} elbow", (3,))
    elbow = elbow - axes[0] * (elbow @ axes[0])
    if np.linalg.norm(elbow) < 1e-6:
        raise ValueError(f"the {side} elbow cannot point straight ahead or back, along a reaching arm. Point it down "
                         "or out")
    # At rest the elbow points to the back, so the fold is about the axis from there to the arm.
    hinge = np.cross(-axes[0], joints[1] - joints[0]) if arm.hinge is None else reals(arm.hinge, f"{side} hinge", (3,))
    if arm.hinge is None and np.linalg.norm(hinge) < .2 * a:
        raise ValueError(f"the {side} arm points ahead or back at rest, so the way its elbow bends cannot be guessed. "
                         "Give the Arm a hinge, as two_bone takes it")
    palm, at = reals(grip.palm, f"{side} palm", (3,)), reals(grip.at, f"{side} grip at", (3,))
    label = f"{side} grip turn"
    turn = np.eye(3) if grip.turn is None else _rotations(reals(grip.turn, label, (3, 3)), label)

    def reach(degrees):
        return float(np.sqrt(a * a + b * b + 2 * a * b * np.cos(np.radians(degrees))))

    return {"joints": joints, "mount": index[rig.parents[index[arm.upper]]], "near": reach(bend + EASE),
            "far": reach(bend), "full": a + b, "front": axes[0], "elbow": _unit(elbow), "hinge": hinge, "palm": palm,
            "at": at, "turn": turn, "wrist": at + turn @ (joints[2] - palm),
            "links": ((index[arm.upper], joints[1], joints[0]), (index[arm.lower], joints[2], joints[1]))}


def _solve(plan, mount, object_):
    """The turns of the upper arm, the lower arm and the hand, for one place of the object."""
    shoulder, elbow, wrist = plan["joints"]
    back = mount[:3, :3].T
    goal = back @ (_apply(object_, plan["wrist"]) - mount[:3, 3])
    way = goal - shoulder
    distance = np.linalg.norm(way)
    way = way / distance if distance > 1e-9 else plan["front"]
    if distance > plan["far"]:  # only a hand that is letting go: follow without locking the elbow
        spare = plan["full"] - plan["far"]
        goal = shoulder + way * (plan["far"] + spare * np.tanh((distance - plan["far"]) / spare))
    # Carry the elbow's direction round from an arm that reaches ahead. Only an arm straight back has no answer.
    pole = _alignment(plan["front"], way, plan["elbow"]) @ plan["elbow"]
    found = two_bone(shoulder, elbow, wrist, target=goal, pole=shoulder + pole, hinge=plan["hinge"])
    hand = (mount[:3, :3] @ found.upper @ found.lower).T @ object_[:3, :3] @ plan["turn"]
    return found.upper, found.lower, hand
