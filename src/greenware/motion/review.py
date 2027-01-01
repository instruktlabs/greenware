"""Read a sampled clip and say where it slides, catches or floats.

Experimental: names and results may change between releases.

Nothing here changes the clip. Each check takes the seconds of the samples, and the places or turns at each of them, so
one clip goes to all of them. Places are in metres. `up` is +Z for a built asset and +Y for a take on a GLB.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from greenware._arrays import flags, real, reals

from .bind import Skeleton, _rotations

__all__ = ["BODY_PARTS", "WALK_RANGE", "Catch", "Flight", "Stance", "beside_walk", "body_centre", "carried", "catches",
           "foot_travel", "free_fall", "from_take", "joint_bend", "places", "rebends", "touching", "turns",
           "walk_measures"]


def _clock(times, least: int, *, even: bool = False) -> np.ndarray:
    t = reals(times, "times", (None,))
    if len(t) < least:
        raise ValueError(f"times has {len(t)} samples and this check needs {least} or more")
    step = np.diff(t)
    if step.min() <= 0:
        k = int(step.argmin())
        raise ValueError(f"times must increase, and sample {k + 1} is not later than sample {k}")
    usual = float(np.median(step))
    if even and np.abs(step - usual).max() > .01 * usual:
        k = int(np.abs(step - usual).argmax())
        raise ValueError(f"times must be evenly spaced: samples {k} and {k + 1} are {step[k]:.4g} s apart and most are "
                         f"{usual:.4g} s. Sample the clip again on one fixed clock")
    return t


def _unit(value, label: str) -> np.ndarray:
    v = reals(value, label, (3,))
    size = float(np.linalg.norm(v))
    if size == 0:
        raise ValueError(f"{label} needs a direction, got {v.tolist()}")
    return v / size


def _runs(mask) -> list[tuple[int, int]]:
    """The first and last sample of each unbroken run of True."""
    edge = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False])).astype(int)))
    return [(int(a), int(b) - 1) for a, b in zip(edge[::2], edge[1::2])]


# ---- One clip, in the shapes the checks take

def _poses(rig, poses) -> np.ndarray:
    if not isinstance(rig, Skeleton):
        raise ValueError("rig needs a greenware.motion.Skeleton, such as Skeleton.from_built(asset)")
    m = reals(poses, "poses", (None, len(rig.names), 4, 4))
    if np.abs(m[:, :, 3] - [0, 0, 0, 1]).max() > 1e-6:
        raise ValueError("poses needs bind-to-posed 4x4 matrices with (0, 0, 0, 1) in the last row, such as "
                         "Skeleton.pose gives")
    return m


def _bone(rig: Skeleton, name) -> int:
    if name not in rig.names:
        raise ValueError(f"{name!r} is not a bone of this rig. It has {', '.join(rig.names[:6])}"
                         f"{' and more' if len(rig.names) > 6 else ''}")
    return rig.names.index(name)


def from_take(take) -> tuple[Skeleton, np.ndarray, np.ndarray]:
    """The skeleton, the times and the poses of a `greenware.motion.interchange.Performance`.

    They stay in the GLB's frame, so give the checks `up=(0, 1, 0)`. Bones are listed parents first, which need not be
    the order in the skin.
    """
    from .interchange import Performance

    if not isinstance(take, Performance):
        raise ValueError("take needs a Performance, such as read_performance(glb_bytes, name). For a clip in a built "
                         "asset use Skeleton.from_built(asset) and asset.pose(clip, t)")
    left, order = {joint.name: joint for joint in take.rig.joints}, []
    while left:
        ready = [name for name, joint in left.items() if joint.parent not in left]
        order += [left.pop(name) for name in ready]
    n, at = len(take.center), {joint.name: i for i, joint in enumerate(order)}
    rest, posed = np.empty((len(order), 4, 4)), np.empty((n, len(order), 4, 4))
    for i, joint in enumerate(order):
        rest[i] = _frames(joint.translation, joint.rotation)
        posed[:, i] = _frames(take.translations.get(joint.name, joint.translation),
                              take.rotations.get(joint.name, joint.rotation))
        if joint.parent is not None:
            rest[i] = rest[at[joint.parent]] @ rest[i]
            posed[:, i] = posed[:, at[joint.parent]] @ posed[:, i]
    rig = Skeleton(tuple(at), tuple(joint.parent for joint in order), rest[:, :3, 3])
    return rig, take.times, posed @ np.linalg.inv(rest)


def _frames(place, turn) -> np.ndarray:
    """4x4 matrices from places and xyzw quaternions."""
    place, q = np.asarray(place, float), np.asarray(turn, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    v, w = q[..., :3], q[..., 3]
    out = np.zeros((*q.shape[:-1], 4, 4))
    cross = np.zeros((*q.shape[:-1], 3, 3))
    cross[..., [2, 0, 1], [1, 2, 0]] = v
    cross[..., [1, 2, 0], [2, 0, 1]] = -v
    out[..., :3, :3] = np.eye(3) + 2 * (w[..., None, None] * cross + cross @ cross)
    out[..., :3, 3] = place
    out[..., 3, 3] = 1
    return out


def carried(rig: Skeleton, poses, points: Mapping) -> np.ndarray:
    """Where points fixed to bones are at each sample, shape (samples, points, 3).

    `poses` is one `Skeleton.pose` per sample. `points` maps a bone to points at rest, in the rig's own frame, such as
    the heel on the foot and the ball and the tip on the toes. The result has them in the order they were given.
    """
    m = _poses(rig, poses)
    if not isinstance(points, Mapping) or not points:
        raise ValueError("points must map bone names to rest points, such as {'foot_L': [[.1, .05, 0]]}")
    out = []
    for name, rest in points.items():
        bone, rest = m[:, _bone(rig, name)], reals(rest, f"points {name!r}", (None, 3))
        out.append(np.einsum("fij,nj->fni", bone[:, :3, :3], rest) + bone[:, None, :3, 3])
    return np.concatenate(out, axis=1)


def places(rig: Skeleton, poses, names: Mapping | None = None) -> dict[str, np.ndarray]:
    """Each joint's centre at each sample, by bone name. `names` maps the names you want to bones of the rig."""
    m = _poses(rig, poses)
    names = {name: name for name in rig.names} if names is None else names
    return {label: m[:, i, :3, :3] @ rig.pivots[i] + m[:, i, :3, 3]
            for label, i in ((label, _bone(rig, name)) for label, name in names.items())}


def turns(rig: Skeleton, poses) -> dict[str, np.ndarray]:
    """Each bone's own turn from rest at each sample, as 3x3 matrices seen from its parent.

    A fault in one joint then shows in that joint alone, and not in every bone it carries.
    """
    m = _poses(rig, poses)[:, :, :3, :3]
    return {name: m[:, i] if parent is None else m[:, rig.names.index(parent)].swapaxes(1, 2) @ m[:, i]
            for i, (name, parent) in enumerate(zip(rig.names, rig.parents))}


def joint_bend(above, joint, below) -> np.ndarray:
    """Degrees between two links at each sample, from three paths such as hip, knee and ankle. 0 is straight.

    It has no sign, so a knee that folds the wrong way also reads as a bend.
    """
    a = reals(above, "above", (None, 3))
    b, c = reals(joint, "joint", a.shape), reals(below, "below", a.shape)
    u, v = b - a, c - b
    if min(np.linalg.norm(u, axis=1).min(), np.linalg.norm(v, axis=1).min()) < 1e-9:
        raise ValueError("above, joint and below must be three separate places at every sample")
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(axis=1)))


# ---- Feet

@dataclass(frozen=True)
class Stance:
    """One foot's time on the ground, from `start` to `end` in seconds, and how far it moved over the floor meanwhile.

    `travel_mm` adds up every step, there and back, of the sole point that moved least. `net_mm` is how far that took
    it in the end. `most_mm` is the same as travel for the point that moved most: on a pivot it is large and travel
    stays small. `fastest` is the highest speed in metres a second, at the time `at`. `gap_mm` and `sink_mm` are the
    furthest the lowest point was above and below the floor. `unread` counts steps with no point down at both ends,
    which add nothing. `whole` is False when the clip starts or ends during the stance.
    """

    start: float
    end: float
    travel_mm: float
    net_mm: float
    most_mm: float
    fastest: float
    at: float
    gap_mm: float
    sink_mm: float
    unread: int
    whole: bool


def _heights(points, up, floor) -> np.ndarray:
    level = reals(floor, "floor")
    if level.ndim == 1 and level.shape == points.shape[:1]:
        level = level[:, None]
    if level.ndim and level.shape not in ((len(points), 1), points.shape[:2]):
        raise ValueError(f"floor needs one height, one for each of the {len(points)} samples, or one for each point at "
                         f"each sample, got shape {level.shape}")
    return points @ up - level


def touching(points, *, up=(0., 0., 1.), floor=0., clearance=.005) -> np.ndarray:
    """True at each sample where any of the points is within `clearance` of the floor, or below it."""
    p = reals(points, "points", (None, None, 3))
    return (_heights(p, _unit(up, "up"), floor) <= real(clearance, "clearance", above=0)).any(axis=1)


def foot_travel(times, soles, *, up=(0., 0., 1.), floor=0., clearance=.005, planted=None,
                velocity=(0., 0., 0.)) -> tuple[Stance, ...]:
    """How far one foot moves over the floor during each stance.

    `soles` holds the same few points under that foot at every sample, shape (samples, points, 3): at least the heel,
    the ball and the tip of the toes. See `carried`. A point counts as down while it is within `clearance` of the
    lowest one. While the same points stay down each keeps its own total, and the least of them counts. So a roll from
    heel to toe reads 0, a turn on the ball reads 0, and a slide reads in full.

    A stance lasts while the lowest point is within `clearance` of the floor. Give `planted`, True or False for each
    sample, to say it yourself. `floor` is a height, or one for each sample or point, as on stairs. A clip that walks in
    place needs `velocity`, the metres a second at which the game will carry it.
    """
    t = _clock(times, 2)
    p = reals(soles, "soles", (len(t), None, 3)) + t[:, None, None] * reals(velocity, "velocity", (3,))
    up, clearance = _unit(up, "up"), real(clearance, "clearance", above=0)
    height = _heights(p, up, floor)
    low = height.min(axis=1)
    on = low <= clearance if planted is None else flags(planted, "planted", (len(t),))
    down = height <= low[:, None] + clearance
    both = down[1:] & down[:-1]
    move = np.diff(p - (p @ up)[..., None] * up, axis=0) * 1000
    path, step = np.linalg.norm(move, axis=2), np.diff(t)
    found = []
    for a, b in _runs(on):
        if a == b:
            continue
        travel = most = fastest = 0.
        net, at, unread, start = np.zeros(3), float(t[a]), 0, a
        for k in range(a + 1, b + 1):  # one stretch for as long as the same points stay down
            if k < b and (both[k] == both[start]).all():
                continue
            points = np.flatnonzero(both[start])
            if not len(points):
                unread += k - start
            else:
                total = path[start:k, points].sum(axis=0)
                still = points[total.argmin()]
                travel, most = travel + total.min(), most + total.max()
                net += move[start:k, still].sum(axis=0)
                speed = path[start:k, still] / step[start:k] / 1000
                if speed.max() > fastest:
                    fastest, at = float(speed.max()), float(t[start + np.round(speed, 6).argmax() + 1])
            start = k
        found.append(Stance(float(t[a]), float(t[b]), float(travel), float(np.linalg.norm(net)), float(most), fastest,
                            at, max(0., float(low[a:b + 1].max()) * 1000), max(0., -float(low[a:b + 1].min()) * 1000),
                            unread, a > 0 and b < len(t) - 1))
    return tuple(found)


# ---- Catches

@dataclass(frozen=True)
class Catch:
    """One sharp moment: the track it is in, its time in seconds and its sample.

    - `blip`: one sample is off the line of its neighbours, and the next is back. `size` is how far, in deg or mm.
    - `jump`: the track moves to a new place within one step, with no build-up before it. `size` is the extra, in deg
      or mm.
    - `snap`: the speed changes within one step and stays changed, as it does when a strike lands or a foot hits the
      floor. `size` is that change, in deg/s or mm/s. It reads as little as half when it falls between two samples.
    - `rebend`: a knee that had begun to bend straightens again before the swing. `size` is in deg. See `rebends`.
    """

    name: str
    time: float
    sample: int
    kind: str
    size: float
    unit: str

    def __str__(self) -> str:
        return f"{self.name} at {self.time:.3f} s: {self.kind} of {self.size:.3g} {self.unit}"


def _turned(m) -> np.ndarray:
    """Each rotation matrix as its axis times its angle in degrees."""
    axis = np.stack((m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]), axis=1) / 2
    sine, cosine = np.linalg.norm(axis, axis=1), (np.trace(m, axis1=1, axis2=2) - 1) / 2
    for k in np.flatnonzero((sine < 1e-4) & (cosine < 0)):  # half a turn leaves no axis there: take it from I + m
        column = (m[k] + np.eye(3))[:, int(np.diag(m[k]).argmax())]
        axis[k] = column / np.linalg.norm(column) * (1 if column @ axis[k] >= 0 else -1) * max(sine[k], 1e-12)
        sine[k] = max(sine[k], 1e-12)
    scale = np.ones_like(sine)
    np.divide(np.arctan2(sine, cosine), sine, out=scale, where=sine > 0)
    return np.degrees(axis * scale[:, None])


def _steps(name: str, track, count: int) -> tuple[np.ndarray, str]:
    label = f"track {name!r}"
    x = reals(track, label)
    if x.ndim == 1:
        return np.diff(reals(x, label, (count,)))[:, None], "deg"
    if x.ndim == 2:
        return np.diff(reals(x, label, (count, 3)), axis=0) * 1000, "mm"
    m = _rotations(reals(x, label, (count, 3, 3)), label)
    return _turned(m[1:] @ m[:-1].swapaxes(1, 2)), "deg"


def _sudden(v) -> tuple[np.ndarray, np.ndarray]:
    """How much of each step stands out from the steps beside it, beyond the way they were already changing, and the
    direction it does so in. The first and last two steps have too few neighbours, and read 0."""
    s = np.diff(v, axis=0)
    early, before, after, late = s[:-3], s[1:-2], s[2:-1], s[3:]
    out = before - after
    size = np.linalg.norm(out, axis=1, keepdims=True)
    d = np.divide(out, size, out=np.zeros_like(out), where=size > 0)

    def along(x):
        return (x * d).sum(axis=1)

    lead = along(before) - np.maximum(along(early), 0)
    trail = -along(after) - np.maximum(-along(late), 0)
    excess, way = np.zeros(len(v)), np.zeros_like(v)
    excess[2:-2], way[2:-2] = np.maximum(np.minimum(lead, trail), 0), d
    return excess, way


def _left_out(t, leave_out) -> np.ndarray:
    """The samples that the author's times cover, to the nearest one."""
    half, out = (t[1] - t[0]) * .5001, np.zeros(len(t), bool)
    for given in leave_out:
        span = reals(given, "leave_out", None).reshape(-1)
        if len(span) not in (1, 2) or span[0] > span[-1]:
            raise ValueError(f"leave_out needs times, or (start, end) pairs, in seconds, got {given!r}")
        if span[0] < t[0] - half or span[-1] > t[-1] + half:
            raise ValueError(f"leave_out has {span.tolist()}, outside the clip's {t[0]:.3f} to {t[-1]:.3f} s")
        out |= (t >= span[0] - half) & (t <= span[-1] + half)
    return out


def catches(times, tracks: Mapping, *, leave_out=(), jump_deg=2., jump_mm=5., snap_deg=300.,
            snap_mm=1000.) -> tuple[Catch, ...]:
    """The moments when a track jumps within one sample, or changes speed within one.

    `tracks` maps names to turns of shape (samples, 3, 3) from `turns`, places of shape (samples, 3) from `places`, or
    angles in degrees, one a sample. Times must be evenly spaced, at the rate the game will show.

    A fast move that is meant gathers speed over several samples, and may lose it in one: that is a `snap`, and only
    its author knows whether it belongs. A `blip` or a `jump` gains and loses its speed within a single step.
    `leave_out` lists times to skip, in seconds, as single moments or (start, end) pairs. Nothing that uses a sample
    there is judged, which also hides the two or three samples on each side.

    The limits are places to start looking. A snap must also stand out four times above its own track's middle value,
    so that even noise does not fill the list. The first and last two steps cannot be judged. To check the seam of a
    loop, give two cycles one after the other, with the shared sample once.
    """
    t = _clock(times, 6, even=True)
    if not isinstance(tracks, Mapping) or not tracks:
        raise ValueError("tracks must map names to turns, places or angles, such as turns(rig, poses)")
    limits = {"deg": (real(jump_deg, "jump_deg", above=0), real(snap_deg, "snap_deg", above=0)),
              "mm": (real(jump_mm, "jump_mm", above=0), real(snap_mm, "snap_mm", above=0))}
    step, skip = float(t[-1] - t[0]) / (len(t) - 1), _left_out(t, leave_out)
    found = []
    for name, track in tracks.items():
        v, unit = _steps(name, track, len(t))
        jump, snap = limits[unit]
        taken: list[int] = []

        def add(sample, kind, size, unit, name=name, taken=taken):
            taken.append(sample)
            found.append(Catch(name, float(t[sample]), sample, kind, float(size), unit))

        excess, way = _sudden(v)
        for j in _largest(excess, jump):
            if skip[j - 2:j + 4].any() or any(abs(j + .5 - k) < 2 for k in taken):
                continue
            back = [k for k in (j - 1, j + 1) if excess[k] >= excess[j] / 2 and way[k] @ way[j] < -.5]
            if back:
                add(max(j, max(back, key=lambda k: excess[k])), "blip", excess[j], unit)
            else:
                add(j + 1, "jump", excess[j], unit)
        change = np.diff(v, axis=0)
        third = np.linalg.norm(np.diff(change, axis=0), axis=1) / step
        size = np.linalg.norm(change, axis=1)
        for j in _largest(third, max(snap, 4 * float(np.median(third)))):
            sample = j + 1 if size[j] > size[j + 1] else j + 2
            if not skip[j:j + 4].any() and all(abs(sample - k) > 3 for k in taken):
                add(sample, "snap", third[j], unit + "/s")
    return tuple(sorted(found, key=lambda c: (c.sample, c.name)))


def _largest(values, least: float) -> list[int]:
    """Where values reach `least`, largest first. Rounded, so that equal ones come in the same order everywhere."""
    order = np.argsort(-np.round(values, 6), kind="stable")
    return [int(k) for k in order if values[k] >= least]


def rebends(times, bend, stances, *, least=3., name="knee") -> tuple[Catch, ...]:
    """Steps where a knee bends, straightens and bends again on its way into the swing.

    `bend` is the knee in degrees at each sample, from `joint_bend`, and `stances` come from `foot_travel` for the same
    foot. Once the heel lifts, a walking knee bends without a pause until the middle of the swing. The search runs from
    the middle of each stance to the deepest bend before the next, which leaves out the small bend that takes the
    weight. `size` is the lesser of the false start and the straightening after it. This is for steps: a crouch or a
    jump bends and straightens by design.
    """
    t = _clock(times, 3)
    f = reals(bend, "bend", (len(t),))
    least, found = real(least, "least", above=0), []
    for k, stance in enumerate(stances):
        stop = stances[k + 1].start if k + 1 < len(stances) else t[-1]
        span = np.flatnonzero((t >= (stance.start + stance.end) / 2) & (t <= stop))
        if stance.end >= t[-1] or not len(span):
            continue  # the clip ends before the foot lifts
        g = f[span][:int(f[span].argmax()) + 1]
        false = np.minimum(g - np.minimum.accumulate(g), g - np.minimum.accumulate(g[::-1])[::-1])
        j = int(np.round(false, 6).argmax())
        if false[j] >= least:
            found.append(Catch(name, float(t[span[j]]), int(span[j]), "rebend", float(false[j]), "deg"))
    return tuple(found)


# ---- Jumps

# Share of the body's mass, the two ends of the part, and how far along it the part's own centre lies. Two names at one
# end mean the point halfway between them. Winter's table after Dempster (1955), as docs/motion-checks.md cites. The
# head's centre is taken at its joint.
BODY_PARTS = (
    (.081, ("head",), ("head",), 0.),
    (.497, ("left_upper_leg", "right_upper_leg"), ("left_upper_arm", "right_upper_arm"), .5),
    *((share, (f"{side}_{start}",), (f"{side}_{end}",), along) for side in ("left", "right")
      for share, start, end, along in (
          (.028, "upper_arm", "lower_arm", .436), (.016, "lower_arm", "hand", .43), (.006, "hand", "hand", 0.),
          (.1, "upper_leg", "lower_leg", .433), (.0465, "lower_leg", "foot", .433), (.0145, "foot", "toes", .5))))


def body_centre(joints: Mapping, parts=BODY_PARTS) -> np.ndarray:
    """The centre of mass at each sample, from joint centres such as `places` gives. An estimate from average adults.

    `joints` is keyed by humanoid role: head, and for left_ and right_ the upper_arm, lower_arm, hand, upper_leg,
    lower_leg, foot and toes. For another body give your own `parts`, as (mass, names at one end, names at the other,
    how far along). Only the ratio of the masses matters, so kilograms will do. Count a heavy prop or armour as a part.
    """
    if not parts:
        raise ValueError("parts needs at least one part with a mass")
    missing = sorted({name for _, a, b, _ in parts for name in (*a, *b)} - set(joints))
    if missing:
        raise ValueError(f"joints has no {missing[0]!r}. Name the bones with places(rig, poses, names={{...}}), or "
                         "give parts of your own")
    first = reals(next(iter(joints.values())), "joints", (None, 3))
    total, out = 0., np.zeros_like(first)
    for mass, start, end, along in parts:
        mass = real(mass, f"the mass of {start[0]!r}", above=0)
        a, b = (np.mean([reals(joints[name], f"joint {name!r}", first.shape) for name in names], axis=0)
                for names in (start, end))
        out += mass * (a + (b - a) * real(along, f"the centre of {start[0]!r}", least=0, most=1))
        total += mass
    return out / total


@dataclass(frozen=True)
class Flight:
    """One time in the air. `take_off` is the last sample with something on the ground and `landing` the next, so each
    is right to within one sample. They are None where the clip starts or ends in the air.

    `off_mm` is the furthest the centre strays from the true arc that fits it best, at the time `at`. `acceleration` is
    the downward pull in metres a second squared that the path itself shows. One millimetre of error in one sample can
    change it by `per_mm`. Two samples in the air are too few for `off_mm`, and three for `acceleration`: they are None.
    """

    take_off: float | None
    landing: float | None
    samples: int
    off_mm: float | None
    at: float | None
    acceleration: float | None
    per_mm: float | None


def free_fall(times, centre, airborne, *, up=(0., 0., 1.), gravity=9.81) -> tuple[Flight, ...]:
    """Compare the body's centre with a falling stone's path, each time nothing touches the ground.

    `centre` is the centre of mass at each sample, from `body_centre`. The pelvis is not a stand-in: when the legs tuck
    or the arms rise, a true jump moves the pelvis off the arc. `airborne` is True at each sample where no part of the
    body touches anything, such as `~(touching(left) | touching(right))`. Only those samples are used.

    Set `gravity` to your game's own. In the air a body can turn and fold, but its centre keeps a steady speed over the
    ground and falls at that rate, so a pause at the top or a push to one side shows in `off_mm` too.
    """
    t = _clock(times, 3)
    c, air = reals(centre, "centre", (len(t), 3)), flags(airborne, "airborne", (len(t),))
    up, gravity, found = _unit(up, "up"), real(gravity, "gravity", above=0), []
    for a, b in _runs(air):
        s, q = t[a:b + 1] - t[a:b + 1].mean(), c[a:b + 1]
        off = at = pull = per = None
        if len(s) >= 3:
            straight = q + gravity / 2 * s[:, None] ** 2 * up  # with the fall taken out, a true flight is a line
            line = np.column_stack((np.ones_like(s), s))
            stray = np.linalg.norm(straight - line @ (np.linalg.pinv(line) @ straight), axis=1) * 1000
            k = int(np.round(stray, 6).argmax())
            off, at = float(stray[k]), float(t[a + k])
        if len(s) >= 4:
            row = np.linalg.pinv(np.column_stack((np.ones_like(s), s, s ** 2)))[2]
            pull, per = float(-2 * row @ (q @ up)), float(2 * np.abs(row).max() / 1000)
        before, after = float(t[a - 1]) if a else None, float(t[b + 1]) if b + 1 < len(t) else None
        found.append(Flight(before, after, len(s), off, at, pull, per))
    return tuple(found)


# ---- A neutral walk

# The 10th, 50th and 90th of 100 people walking barefoot at the speed they chose: 138 adults without walking
# problems, aged 21 to 86, each counted once. Worked out from CC0 recordings that docs/motion-checks.md names.
WALK_RANGE = {
    "stride_s": (.97, 1.06, 1.16),
    "stance_pct": (59., 60.7, 62.9),
    "stride_m": (1.10, 1.28, 1.45),
    "speed_mps": (1.03, 1.18, 1.44),
    "knee_peak_deg": (50.7, 58.5, 65.3),
    "knee_peak_pct": (69.3, 71.2, 73.2),
    "hip_side_mm": (27.9, 37.4, 46.2),
    "hip_height_mm": (29.3, 37.1, 50.),
    "hip_turn_deg": (5.6, 9.3, 15.4),
    "shoulder_turn_deg": (5.3, 8.2, 11.4),
}


def walk_measures(times, stances, knee, hips, *, shoulders=None, up=(0., 0., 1.),
                  velocity=(0., 0., 0.)) -> dict[str, float]:
    """The numbers of `WALK_RANGE` for one leg of a straight walk, each the middle value over the clip's strides.

    `stances` come from `foot_travel` and `knee` from `joint_bend`, both for the same leg. `hips` holds the left and
    then the right hip joint at each sample, shape (samples, 2, 3), and `shoulders` likewise. A stride runs from one
    landing of the foot to its next, so the clip needs a landing after its first sample and another. Give `velocity`
    for a walk in place, as for `foot_travel`.
    """
    t = _clock(times, 3)
    up, carry = _unit(up, "up"), t[:, None, None] * reals(velocity, "velocity", (3,))
    bend = reals(knee, "knee", (len(t),))
    pairs = {"hip": reals(hips, "hips", (len(t), 2, 3)) + carry}
    if shoulders is not None:
        pairs["shoulder"] = reals(shoulders, "shoulders", (len(t), 2, 3)) + carry
    rows = []
    for stance, after in zip(stances, stances[1:]):
        if stance.start <= t[0]:
            continue  # the foot may have landed before the clip began
        a, off, b = (int(np.abs(t - when).argmin()) for when in (stance.start, stance.end, after.start))
        phase, middle = (t[a:b + 1] - t[a]) / (t[b] - t[a]), pairs["hip"][a:b + 1].mean(axis=1)
        ahead = middle[-1] - middle[0]
        ahead = ahead - ahead @ up * up
        length = float(np.linalg.norm(ahead))
        if length < .05:
            raise ValueError(f"the hips travel {length:.3f} m in the stride from {t[a]:.3f} s. Give velocity for a "
                             "clip that walks in place")
        ahead = ahead / length
        side = np.cross(up, ahead)  # the walker's left
        # The foot lands up to one sample before `start` and lifts up to one after `end`. Take half a sample for each.
        down = (t[off] + t[off + 1] - t[a - 1] - t[a]) / 2
        row = {"stride_s": t[b] - t[a], "stance_pct": 100 * down / (t[b] - t[a]),
               "stride_m": length, "speed_mps": length / (t[b] - t[a]),
               "knee_peak_deg": bend[a:b + 1][phase >= .6].max(), "knee_peak_pct": 100 * phase[bend[a:b + 1].argmax()]}
        for key, axis in (("hip_side_mm", side), ("hip_height_mm", up)):
            x = middle @ axis * 1000
            row[key] = np.ptp(x - x[0] - (x[-1] - x[0]) * phase)
        for key, pair in pairs.items():
            across = pair[a:b + 1, 0] - pair[a:b + 1, 1]
            row[f"{key}_turn_deg"] = np.ptp(np.degrees(np.arctan2(across @ ahead, across @ side)))
        rows.append(row)
    if not rows:
        raise ValueError("no whole stride: the clip needs two landings of this foot after its first sample. Sample "
                         "two cycles or more, one after the other")
    return {key: float(np.median([row[key] for row in rows])) for key in rows[0]}


def beside_walk(measures: Mapping) -> tuple[str, ...]:
    """One line for each measure outside the middle 80 of 100 people in `WALK_RANGE`. Empty means all are inside.

    A guide for a neutral walk, never a pass mark. A tired, proud, armoured or frightened walk belongs outside, and so
    do children. One ordinary person in five is outside on any one line, so look when several are, or one is far out.
    """
    found = []
    for name, value in measures.items():
        if name not in WALK_RANGE:
            raise ValueError(f"{name!r} has no range here. WALK_RANGE has {', '.join(WALK_RANGE)}")
        low, middle, high = WALK_RANGE[name]
        if not low <= real(value, f"measure {name!r}") <= high:
            found.append(f"{name} {value:.3g}, most people {low:.3g} to {high:.3g}, middle {middle:.3g}")
    return tuple(found)
