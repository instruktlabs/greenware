"""Write a repeating walk whose planted feet roll from heel to toe and never slide. Works on arrays, offline.

Experimental: names and results may change between releases.

The feet come first. Each planted foot turns about its heel, lies flat, then turns about its toe, and the point it turns
about stays on its mark. The pelvis comes second, at a height that both legs can reach at every moment with some bend
left in the knee. The free leg comes last, between the two contacts: the foot tips a little past its push-off and then
levels, its toes straighten, and the knee folds once, as far as the sole needs to clear the floor.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from greenware._arrays import real, reals, whole

from .bind import Skeleton
from .ik import _unit, rotate, two_bone

__all__ = ["Leg", "Walk", "joint_tracks", "walk"]

# When each thing happens, in parts of one foot's cycle from its heel strike. These are choices that give a plain,
# unhurried walk, not measurements. A foot is down for about 60% of a cycle and both are down for about 10% at a time
# (Pirker and Katzenschlager 2017, pmc.ncbi.nlm.nih.gov/articles/PMC5318488).
FLAT, RISE, OFF = .08, .40, .60  # the sole lies flat, the heel leaves the floor, the toe leaves the floor
UNDER = .25  # the ankle passes under the hip
TOP = .26  # the pelvis is highest, and again half a cycle later
# The same for the free foot, in parts of its time in the air.
TIPPED, EASED = .2, .5  # the heel is highest, then the foot is a quarter as steep as it left
FOLD, HALF, REACH = .32, .62, .86  # the knee is folded, half open again, and reaching for the next strike
BENT = 56.  # the least a free knee folds, in degrees
FOLDED = 150.  # a knee bent further than this is refused, in degrees
NATURAL, LONGEST = .7, .8  # an easy step and the longest one, as shares of the height of the hips
GRAVITY = 9.81


@dataclass(frozen=True)
class Leg:
    """The bones of one leg, and the sole at rest: the back of the heel and the front point the foot rolls over.

    With a `toes` bone the foot rolls over that bone's pivot, its toes stay flat on the floor, and `toe` is their tip.
    Without one the foot is stiff and rolls over `toe` itself.
    """

    thigh: str
    shin: str
    foot: str
    heel: tuple[float, float, float]
    toe: tuple[float, float, float]
    toes: str | None = None


@dataclass(frozen=True, eq=False)
class Walk:
    """One loop of two steps. Its last sample is its first one again.

    `rotations` and `translations` are turns and shifts from rest for `asset.clip(name, times=, rotations=,
    translations=)`. The figure walks on the spot: a game moves it along `travel` once a loop, at `speed` metres a
    second. `phase` runs from 0 to 1. `contacts` is 1 while a heel or a toe is on the floor. `knees` is the bend of each
    knee in degrees, `sink` how far the hips stay below a straight leg at their lowest, and `pace` the steps a minute
    after rounding the loop to whole samples.
    """

    times: np.ndarray
    rotations: dict[str, np.ndarray]
    translations: dict[str, np.ndarray]
    phase: np.ndarray
    contacts: dict[str, np.ndarray]
    knees: dict[str, np.ndarray]
    travel: np.ndarray
    step: float
    pace: float
    speed: float
    sink: float


def _hermite(u, start, end):
    """The quintic from one value, rate and acceleration to another as u goes from 0 to 1."""
    (p, v, a), (q, w, b) = start, end
    gap = q - p
    return p + u * (v + u * (a / 2 + u * (10 * gap - 6 * v - 4 * w - 1.5 * a + b / 2 + u * (
        -15 * gap + 8 * v + 7 * w + 1.5 * a - b + u * (6 * gap - 3 * (v + w) + (b - a) / 2)))))


def _through(u, start, knots, end):
    """A curve between two such states by way of `knots`, a value at each of some moments. Four derivatives of it have
    no jumps."""
    at = np.array(list(knots))

    def powers(x):
        return np.column_stack((x ** 3, x ** 4, x ** 5, np.maximum(x[:, None] - at, 0.) ** 5))

    (p, v, a), (q, w, b) = start, end
    rest = 1 - at
    ends = [[1, 1, 1, *rest ** 5], [3, 4, 5, *5 * rest ** 4], [6, 12, 20, *20 * rest ** 3]]
    left = [*(np.array(list(knots.values())) - p - at * (v + at * a / 2)), q - p - v - a / 2, w - v - a, b - a]
    return p + u * (v + u * a / 2) + powers(u) @ np.linalg.solve(np.vstack((powers(at), ends)), left)


_NEAR = 1e-3 * np.array([-1., 0., 1.])


def _at(values, span):
    """Value, rate and acceleration at the middle of three samples _NEAR apart, per `span` of a cycle."""
    a, b, c = values
    return b, (c - a) / 2e-3 * span, (c - 2 * b + a) / 1e-6 * span ** 2


def _pitched(pitch, arm, way):
    """`arm`, in metres ahead, left and up, turned by `pitch` radians in the upright plane along the foot, whose level
    direction is `way`. A positive pitch lifts the heel."""
    c, s, along = np.cos(pitch), np.sin(pitch), arm @ way
    return np.outer((c - 1) * along + s * arm[2], way) + arm + np.outer((c - 1) * arm[2] - s * along, (0., 0., 1.))


class _Stride:
    """One leg through its own cycle. Its heel strikes at 0. Points are metres ahead, left and up."""

    def __init__(self, hip, ankle, heel, toe, pivot, way, links, hinged, *, step, line, strike, push, lift, least,
                 sockets):
        self.heel, self.toe, self.pivot, self.ankle, self.way = heel, toe, pivot, ankle, way
        self.links, self.hinged, self.lift, self.sockets = links, hinged, lift, sockets
        self.strike, self.push, self.stride = np.radians(strike), np.radians(push), 2 * step
        self.ahead = hip[0] - ankle[0] + self.stride * UNDER  # the foot's place at heel strike, from its rest
        self.line = line - ankle[1]
        self.least, self.far = least, self.squared(least)

    def squared(self, bend):
        """The squared distance from hip to ankle at a bend of the knee in degrees."""
        a, b = self.links
        return a * a + b * b + 2 * a * b * np.cos(np.radians(bend))

    def bend(self, squared):
        a, b = self.links
        return np.degrees(np.arccos(np.clip((squared - a * a - b * b) / (2 * a * b), -1., 1.)))

    # The free foot takes up the rate of both turns. A slower one leaves the knee too straight on that side, and a faster
    # one throws the foot too far round in the air, so a large turn is no faster than a middling one.
    def _landing(self, f):
        rate = min(self.strike, .32)
        return _hermite(f / FLAT, (-self.strike, 1.5 * rate, 2 * rate), (0., 0., 0.))

    def _leaving(self, f):
        rate = min(self.push, 1.)
        return _hermite((f - RISE) / (OFF - RISE), (0., 0., 0.), (self.push, 2.2 * rate, -2.4 * rate))

    def _rolled(self, f, pitch, about):
        """The ankle of a foot that turns about a fixed point of its sole, seen from the moving body."""
        out = about + _pitched(pitch, self.ankle - about, self.way)
        out[:, 0] += self.ahead - self.stride * f
        out[:, 1] += self.line
        return out

    def planted(self, f):
        """Foot pitch and ankle while the foot is down."""
        pitch = np.where(f < FLAT, self._landing(f), np.where(f > RISE, self._leaving(f), 0.))
        ankle = np.where((f < FLAT)[:, None], self._rolled(f, pitch, self.heel), self._rolled(f, pitch, self.pivot))
        return pitch, ankle

    def room(self, f):
        """How far the pelvis can rise above its rest before this planted leg is as straight as it may be."""
        gap = self.planted(f)[1] - self.sockets(f)
        flat = self.far - gap[:, 0] ** 2 - gap[:, 1] ** 2
        return np.where(flat > 0, gap[:, 2] + np.sqrt(np.maximum(flat, 0.)), -np.inf)

    def _reach(self, f, ankle, height):
        gap = ankle - self.sockets(f)
        gap[:, 2] -= height
        return gap, (gap ** 2).sum(axis=1)

    def free(self, f, height):
        """Foot pitch, toe pitch and ankle while the foot is in the air, and the least and most the knee bends there."""
        air = 1 - OFF
        ends = []
        for near, pitch, about in ((OFF + _NEAR, self._leaving, self.pivot), (_NEAR, self._landing, self.heel)):
            turn = pitch(near)
            ankle = self._rolled(near, turn, about)
            gap, squared = self._reach(near, ankle, height)
            ends.append([_at(v, air) for v in (turn, np.arctan2(gap[:, 0], -gap[:, 2]), ankle[:, 1],
                                               self.bend(squared))])
        (turn0, swing0, side0, bend0), (turn1, swing1, side1, bend1) = ends
        still = 0., 0., 0.

        def path(s):
            at = OFF + s * air
            pitch = _through(s, turn0, {TIPPED: self.push + min(.2 * self.push, .2), EASED: .25 * self.push}, turn1)
            # The toes leave the floor level and come up to the foot's own pitch.
            toes = pitch * _hermite(s, still, (1., 0., 0.)) if self.hinged else pitch
            # The knee is a curve through 0 at every knot, with one hump for the fold and one for the reach on top.
            knee = (_through(s, bend0, {FOLD: 0., HALF: 0., REACH: 0.}, bend1),
                    _through(s, still, {FOLD: 1., HALF: .5, REACH: 0.}, still),
                    _through(s, still, {FOLD: 0., HALF: .5, REACH: 1.}, still))
            return _hermite(s, swing0, swing1), _hermite(s, side0, side1), pitch, toes, self.sockets(at), knee

        def lowest(pitch, toes):
            heel, ball = (_pitched(pitch, p - self.ankle, self.way)[:, 2] for p in (self.heel, self.pivot))
            under = np.array([0., 0., min(self.toe[2] - self.pivot[2], 0.)])
            return np.min((heel, *(ball + _pitched(toes, p, self.way)[:, 2] for p in (under, self.toe - self.pivot))),
                          axis=0)

        # Each hump is just high enough that the lowest point of the sole clears the floor and the knee keeps its bend.
        s = np.linspace(0, 1, 402)[1:-1]
        swing, side, pitch, toes, socket, (base, fold, reach) = path(s)
        clear = self.heel[2] + self.lift * 64 * (s * (1 - s)) ** 3 - lowest(pitch, toes)
        drop = socket[:, 2] + height - clear
        need = self.bend((drop / np.cos(swing)) ** 2 + (side - socket[:, 1]) ** 2)
        need = np.maximum(need, np.where(s > HALF, self.least + 1, 0.)) - base
        early, late = (s > .02) & (s <= HALF), (s > HALF) & (s < .88)
        deep = reached = 0.
        for _ in range(12):  # each hump has a little of the other under it
            reached = np.max((need - deep * fold)[late] / reach[late])
            deep = max(BENT, np.max((need - reached * reach)[early] / fold[early]))
        knee = base + deep * fold + reached * reach
        least, most = float(knee.min()), float(knee.max())

        swing, side, pitch, toes, socket, (base, fold, reach) = path((f - OFF) / air)
        squared = self.squared(base + deep * fold + reached * reach)
        level = np.sqrt(np.maximum(squared - (side - socket[:, 1]) ** 2, 0.))
        ankle = np.stack((socket[:, 0] + level * np.sin(swing), side,
                          socket[:, 2] + height - level * np.cos(swing)), axis=-1)
        return pitch, toes, ankle, least, most


def _height(legs):
    """The highest pelvis both legs can follow all the way round, in metres from its rest. None when there is none."""
    high = min(float(leg.room(np.linspace(0, OFF, 401)).min()) for leg in legs)
    if not np.isfinite(high):
        return None

    def works(height):
        return all(leg.free(np.array([OFF]), height)[-2] >= leg.least - 1e-6 for leg in legs)

    if works(high):
        return high
    # A free knee would pass its least bend, just after the toe leaves or just before the heel lands.
    reach = np.sqrt(legs[0].far)
    low = next((high - drop * reach for drop in (.01, .02, .04, .08, .16) if works(high - drop * reach)), None)
    if low is None:
        return None
    for _ in range(30):
        middle = (low + high) / 2
        low, high = (middle, high) if works(middle) else (low, middle)
    return low


def _chain(rig, *names):
    """Check that each bone of `names` hangs from the one before it, directly or through others."""
    parent = dict(zip(rig.names, rig.parents))
    for name in names:
        if name not in parent:
            raise ValueError(f"{name!r} is not a bone of this rig. It has {', '.join(rig.names[:12])}")
    for above, name in zip(names, names[1:]):
        up = parent[name]
        while up is not None and up != above:
            up = parent[up]
        if up is None:
            raise ValueError(f"{name!r} does not hang from {above!r}. Give the bones from the body outwards")


def _same_side(q):
    """The same turns with signs that do not change from one tick to the next."""
    signs = np.where((q[1:] * q[:-1]).sum(axis=1) < 0, -1., 1.)
    return q * np.concatenate(([-1. if q[0, 3] < 0 else 1.], signs)).cumprod()[:, None]


def _tidy(rows):
    """Without the last few digits, so that what should be 0 is 0 on every system. A clip's numbers are part of its
    asset's fingerprint."""
    return np.round(rows, 11) + 0.


def _quaternions(turns):
    """xyzw quaternions of rotation matrices, continuous along the first axis."""
    r = np.asarray(turns)
    n = len(r)
    # The largest of the four squared parts is never small, so divide by that one.
    spread = np.einsum("nii->ni", r)
    trace = spread.sum(axis=1)
    d = np.column_stack((1 + 2 * spread - trace[:, None], 1 + trace))
    table = np.empty((n, 4, 4))
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        table[:, i, i] = d[:, i]
        table[:, i, j] = table[:, j, i] = r[:, j, i] + r[:, i, j]
        table[:, i, 3] = table[:, 3, i] = r[:, k, j] - r[:, j, k]
    table[:, 3, 3] = d[:, 3]
    q = table[np.arange(n), d.argmax(axis=1)]
    return _tidy(_same_side(q / np.linalg.norm(q, axis=1, keepdims=True)))


def _frame(front, up):
    """Unit front, left and up of the figure, as rows."""
    front, up = reals(front, "front", (3,)), reals(up, "up", (3,))
    if not (np.linalg.norm(front) and np.linalg.norm(up)) or abs(_unit(front) @ _unit(up)) > 1e-6:
        raise ValueError("front and up must be two directions at right angles")
    front, up = _unit(front), _unit(up)
    return np.stack((front, np.cross(up, front), up))


def walk(rig: Skeleton, *, pelvis: str, left: Leg, right: Leg, step=None, pace=None, width=None, sway=None, drop=4.,
         turn=5., bounce=None, lift=None, bend=6., strike=None, push=None, trunk: str | None = None, hz: int = 60,
         front=(0., -1., 0.), up=(0., 0., 1.)) -> Walk:
    """Two steps of a walk on level ground, for a figure whose feet stand flat at rest. Lengths in metres.

    `step` is the distance from one heel strike to the other foot's, and `pace` the steps a minute. `width` is the
    distance between the lines the two ankles follow. The pelvis moves `sway` towards the loaded foot, lets the free
    side `drop` by some degrees, and takes the leading hip forward by `turn` degrees. `bounce` is how far it rises above
    and falls below its middle height. `lift` is what the sole clears the floor by in mid-swing, and `bend` the least
    bend a knee keeps, in degrees. `strike` is how far the toe points up as the heel lands, and `push` how far the heel
    is up as the toe leaves, in degrees. What you leave out follows from the figure's own legs and the step.

    `trunk` names the bone above the pelvis that holds the chest. It undoes the pelvis's turns, so the chest keeps
    facing ahead. Arms, head and clothing are left to you. Nothing here checks that two shoes or two thighs stay apart.
    """
    if not isinstance(rig, Skeleton) or not isinstance(left, Leg) or not isinstance(right, Leg):
        raise ValueError("walk needs a Skeleton, and one Leg for each side")
    axes = _frame(front, up)
    at = dict(zip(rig.names, rig.pivots @ axes.T))
    sides = {"left": left, "right": right}
    marks = {}
    for side, leg in sides.items():
        _chain(rig, pelvis, leg.thigh, leg.shin, leg.foot, *([leg.toes] if leg.toes else []))
        heel, toe = (reals(p, f"{side} {name}", (3,)) @ axes.T for p, name in ((leg.heel, "heel"), (leg.toe, "toe")))
        marks[side] = heel, toe, at[leg.toes] if leg.toes else toe, (toe - heel) * (1., 1., 0.)
    if at[left.thigh][1] <= at[right.thigh][1]:
        raise ValueError("the left thigh is not on the figure's left. Swap left and right, or correct front")
    floor = min(p[2] for mark in marks.values() for p in mark[:2])
    for side, (heel, toe, ball, way) in marks.items():
        size = np.linalg.norm(way)
        if way[0] <= 0 or not heel @ way < ball @ way <= toe @ way:
            raise ValueError(f"the {side} foot must run forward from its heel, over its toe joint if it has one, to "
                             "its toe. Correct those points, or front")
        if max(heel[2], toe[2]) - floor > .02 * size:
            raise ValueError(f"the {side} sole is {1000 * (max(heel[2], toe[2]) - floor):.0f} mm off the floor that "
                             "the lowest sole point is on. Stand both feet flat at rest, heel and toe at one height")
        if at[sides[side].foot][2] <= max(heel[2], ball[2]):
            raise ValueError(f"the {side} ankle must be above its sole")
    hips = float(np.mean([at[leg.thigh][2] for leg in sides.values()])) - floor
    links = {side: [float(np.linalg.norm(at[b] - at[a])) for a, b in ((leg.thigh, leg.shin), (leg.shin, leg.foot))]
             for side, leg in sides.items()}
    if min(min(pair) for pair in links.values()) < .05 * hips:
        raise ValueError("a thigh or a shin has almost no length. Give the bones at the hip, the knee and the ankle")
    apart = at[left.thigh][1] - at[right.thigh][1]
    step = real(NATURAL * hips if step is None else step, "step", above=0)
    width = real(.6 * apart if width is None else width, "width", least=0)
    sway = real(.2 * width if sway is None else sway, "sway", least=0)
    drop, turn = real(drop, "drop", least=0, most=20), real(turn, "turn", least=0, most=30)
    bend = real(bend, "bend", least=2, most=60)
    for name, value, most in (("strike", strike, 40), ("push", push, 75), ("bounce", bounce, None),
                              ("lift", lift, None)):
        if value is not None:
            real(value, name, least=0, most=most)
    hz = whole(hz, "hz", 1, 1000)
    pace = real(110 * np.sqrt(.93 / hips) if pace is None else pace, "pace", above=0)
    half = round(60 * hz / pace)
    if half < 8:
        raise ValueError(f"pace {pace:g} leaves {half} samples a step at {hz} Hz. Give "
                         f"hz={int(np.ceil(8 * pace / 60))} or more")
    pace = 60 * hz / half
    limit = np.sqrt(GRAVITY * hips)
    if step * pace / 60 >= limit:
        raise ValueError(f"{step * pace / 60:.2f} m/s is a run for hips {hips:.2f} m high: above {limit:.2f} m/s the "
                         f"body leaves the floor. Use a pace below {60 * limit / step:.0f} or a step below "
                         f"{60 * limit / pace:.2f} m")
    middle = (at[left.thigh][1] + at[right.thigh][1]) / 2
    root = at[pelvis]

    def moved(phase, rise):
        """The pelvis at each phase: shift from rest, list and yaw in radians."""
        angle = 2 * np.pi * phase
        aside = sway * np.cos(angle - np.pi * OFF)
        above = rise * np.cos(2 * angle - 4 * np.pi * TOP)
        return (np.stack((0 * phase, aside, above), axis=-1), np.radians(drop) * np.sin(angle),
                -np.radians(turn) * np.cos(angle))

    def legs_for(step):
        easy = min(1., step / (NATURAL * hips))  # a short step needs less roll
        # The loaded hip also rises as the free side drops, so the pelvis itself needs that much less.
        rise = max(step ** 2 / (28 * hips) - np.sin(np.radians(drop)) * apart / 4, 0.) if bounce is None else bounce
        out = []
        for side, leg in sides.items():
            heel, toe, ball, way = marks[side]
            arm, later = at[leg.thigh] - root, 0. if side == "left" else .5

            def sockets(f, arm=arm, later=later):
                shift, tilt, yaw = moved(f + later, rise)
                out = np.cos(tilt) * arm[1] - np.sin(tilt) * arm[2]
                high = np.sin(tilt) * arm[1] + np.cos(tilt) * arm[2]
                return root + shift + np.stack((np.cos(yaw) * arm[0] - np.sin(yaw) * out,
                                                np.sin(yaw) * arm[0] + np.cos(yaw) * out, high), axis=-1)

            out.append(_Stride(at[leg.thigh], at[leg.foot], heel, toe, ball, _unit(way), links[side],
                               leg.toes is not None, step=step, least=bend,
                               line=middle + (.5 if side == "left" else -.5) * width,
                               lift=.016 * hips * easy if lift is None else lift,
                               strike=18 * easy if strike is None else strike,
                               push=56 * easy if push is None else push, sockets=sockets))
        return out, rise

    stand = min(at[leg.foot][2] + np.sqrt(_Stride.squared(s, bend)) - at[leg.thigh][2]
                for leg, s in zip(sides.values(), legs_for(step)[0]))

    def solved(step):
        """The legs, the pelvis's rise and its height, and what is wrong with them."""
        legs, rise = legs_for(step)
        height = _height(legs)
        said = ("cannot reach both marks" if height is None else
                f"would hold the hips {stand - height:.2f} m below a straight leg, over a tenth of their height"
                if stand - height > .1 * hips else None)
        return legs, rise, height, said

    legs, rise, height, said = solved(step)
    if said or step > LONGEST * hips:
        most = _longest(lambda x: x <= LONGEST * hips and solved(x)[-1] is None, step)
        if most is None:
            raise ValueError(f"these legs {said}, at any step. Bring width ({width:.2f} m) nearer the hips' "
                             f"{apart:.2f} m, or lower sway, drop, turn or bounce")
        if said is None:
            raise ValueError(f"a step of {step:.2f} m is over {LONGEST:g} of the height of the hips, {hips:.2f} m, and "
                             f"the legs would be too straight to swing forward. Use a step of {most:.2f} m or less")
        raise ValueError(f"at a step of {step:.2f} m these legs, {sum(links['left']):.2f} m from hip to ankle, {said}. "
                         f"Use a step of {most:.2f} m or less, let the heel rise further with push, or narrow width")
    count = 2 * half
    tick = np.arange(count)
    phase = tick / count
    shift, tilt, yaw = moved(phase, rise)
    shift[:, 2] += height
    body = np.stack([rotate(axes[2], np.degrees(y)) @ rotate(axes[0], np.degrees(t)) for y, t in zip(yaw, tilt)])
    turns = {pelvis: body}
    contacts, knees = {}, {}
    for (side, leg), plan, later in zip(sides.items(), legs, (0, half)):
        own = (tick + later) % count / count
        down = own <= OFF
        pitch, ankle = plan.planted(own)
        toes = np.where(own < FLAT, pitch, 0.)
        pitch[~down], toes[~down], ankle[~down], _, most = plan.free(own[~down], height)
        if most > FOLDED:
            raise ValueError(f"the {side} knee would fold by {min(most, 180):.0f} degrees as its foot comes forward, "
                             f"and over {FOLDED:.0f} is refused. Lower lift or push, or give the thigh and the shin "
                             "more equal lengths")
        knees[side] = plan.bend(plan._reach(own, ankle, height)[1])
        contacts[f"{side}_heel"], contacts[f"{side}_toe"] = own <= RISE, (own >= FLAT) & down
        joints = [rig.pivots[rig.names.index(name)] for name in (leg.thigh, leg.shin, leg.foot)]
        upper, lower, foot, tips = np.empty((4, count, 3, 3))
        across = np.cross((0., 0., 1.), plan.way) @ axes
        for i in range(count):
            inner = body[i].T
            origin = rig.pivots[rig.names.index(pelvis)]
            goal = origin + inner @ (ankle[i] @ axes - shift[i] @ axes - origin)
            found = two_bone(*joints, target=goal, hinge=axes[1],
                             pole=(joints[0] + goal) / 2 + inner @ axes[0] * sum(links[side]))
            upper[i], lower[i] = found.upper, found.lower
            sole = rotate(across, np.degrees(pitch[i]))
            foot[i] = (body[i] @ found.upper @ found.lower).T @ sole
            tips[i] = sole.T @ rotate(across, np.degrees(toes[i]))
        turns |= {leg.thigh: upper, leg.shin: lower, leg.foot: foot}
        if leg.toes:
            turns[leg.toes] = tips
    if trunk is not None:
        _chain(rig, pelvis, trunk)
        if trunk in turns:
            raise ValueError(f"trunk {trunk!r} is a bone of the legs. Name the bone that holds the chest")
        turns[trunk] = body.swapaxes(1, 2)

    def closed(rows):
        return np.concatenate((rows, rows[:1]))

    return Walk(times=np.arange(count + 1) / hz, rotations={name: closed(_quaternions(t)) for name, t in turns.items()},
                translations={pelvis: closed(_tidy(shift @ axes))}, phase=np.arange(count + 1) / count,
                contacts={name: closed(flag).astype(float) for name, flag in contacts.items()},
                knees={name: closed(k) for name, k in knees.items()}, travel=2 * step * axes[0], step=step, pace=pace,
                speed=step * pace / 60, sink=float(stand - height))


def _longest(works, over):
    """The longest step below `over` that works, or None."""
    low, high = 0., over
    for _ in range(24):
        middle = (low + high) / 2
        low, high = (middle, high) if works(middle) else (low, middle)
    return np.floor(low * 100) / 100 or None


def joint_tracks(rig, rotations: Mapping, translations: Mapping | None = None) -> dict:
    """The same motion for a rig that is already exported, as `performance(rig, name, **joint_tracks(...), center=...)`.

    `rotations` and `translations` are what `asset.clip` takes: xyzw turns and shifts from rest, in the program's axes.
    `rig` comes from `bind_rig`. A `performance` holds each joint's whole rotation and position in its parent joint, in
    the GLB's axes. The root gets both tracks even when it does not move.
    """
    from greenware.bundle.clips import _turn
    from greenware.bundle.frame import TO_GLTF
    from greenware.bundle.skin import matrix

    given = {"rotations": dict(rotations), "translations": dict(translations or {})}
    joints = {joint.name: joint for joint in rig.joints}
    for kind, width in (("rotations", 4), ("translations", 3)):
        for name, rows in given[kind].items():
            if name not in joints:
                raise ValueError(f"{kind} names {name!r}, which is not a joint of this rig")
            given[kind][name] = reals(rows, f"{kind} {name!r}", (None, width))
            if kind == "rotations" and np.linalg.norm(given[kind][name], axis=1).min() < 1e-9:
                raise ValueError(f"rotations {name!r} holds a quaternion of length 0. No turn is 0, 0, 0, 1")
    lengths = {len(rows) for tracks in given.values() for rows in tracks.values()}
    if len(lengths) != 1:
        raise ValueError(f"give every track one value per tick, got lengths {sorted(lengths) or 'of no tracks at all'}")
    count, root = lengths.pop(), rig.roles["root"]
    given["rotations"].setdefault(root, np.tile([0., 0., 0., 1.], (count, 1)))
    given["translations"].setdefault(root, np.zeros((count, 3)))

    def turned(name):
        """A joint's rest axes in the GLB."""
        own = matrix((0., 0., 0.), joints[name].rotation)[:3, :3]
        return turned(joints[name].parent) @ own if joints[name].parent is not None else own

    out = {"rotations": {}, "translations": {}}
    for kind, tracks in given.items():
        for name, rows in tracks.items():
            joint = joints[name]
            basis = TO_GLTF if joint.parent is None else turned(joint.parent).T @ TO_GLTF
            if kind == "rotations":
                turns = rows / np.linalg.norm(rows, axis=1, keepdims=True)
                out[kind][name] = _turn(turns, basis, np.asarray(joint.rotation))
            else:
                out[kind][name] = rows @ basis.T + joint.translation
    return out
