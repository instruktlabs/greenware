"""Growing things: ribbon, stem and tube, each along a curve from its foot, and places along them.

A growing part's own frame: its foot at the origin, growing along +Z. `bend` (degrees, over its whole
length) curls it toward its own -Y, the way a positive turn about X leans it, so a leaning branch with a
bend droops. Frames along the curve keep X fixed: (X, Y, T) with X x Y = T.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from greenware.draw.mesh import Mesh

BEND_STEP_DEG = 10.0  # level 0: one segment for each 10 degrees of bend
FEWER = 0.66  # each far level draws about this share of the segments and round sides of the level before it
DEFAULT_PROFILE = (0.3, 0.75, 1.0, 0.9, 0.6, 0.0)  # a leaf's width along its length, foot to tip


def curve(length: float, bend: float, s: np.ndarray):
    """Points and frames at arc lengths `s`: positions (n, 3) and frames (n, 3, 3), columns X, Y, T."""
    theta = math.radians(bend)
    n = len(s)
    if n == 1:
        s0 = float(s[0])
        if abs(theta) < 1e-9:
            pos = np.array([[0.0, 0.0, s0]], dtype=np.float64)
            sp, cp = 0.0, 1.0
        else:
            r = length / theta
            phi0 = theta * s0 / length
            cp, sp = math.cos(phi0), math.sin(phi0)
            pos = np.array([[0.0, -r * (1.0 - cp), r * sp]], dtype=np.float64)
        frames = np.array([[[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]]], dtype=np.float64)
        return pos, frames
    pos = np.zeros((n, 3), dtype=np.float64)
    if abs(theta) < 1e-9:
        pos[:, 2] = s
        cp = np.ones(n, dtype=np.float64)
        sp = np.zeros(n, dtype=np.float64)
    else:
        r = length / theta
        phi = theta * s / length
        cp = np.cos(phi)
        sp = np.sin(phi)
        pos[:, 1] = -r * (1.0 - cp)
        pos[:, 2] = r * sp
    frames = np.zeros((n, 3, 3), dtype=np.float64)
    frames[:, 0, 0] = 1.0
    frames[:, 1, 1] = cp
    frames[:, 2, 1] = sp
    frames[:, 1, 2] = -sp
    frames[:, 2, 2] = cp
    return pos, frames


def _segments(bend: float) -> int:
    return max(1, math.ceil(abs(bend) / BEND_STEP_DEG))


def _radii(radius) -> tuple[float, float]:
    if isinstance(radius, (list, tuple)):
        return float(radius[0]), float(radius[1])
    return float(radius), float(radius)


def round_sides(radius, level: int = 0) -> int:
    from greenware.draw.kinds import sides_at, sides_for

    return sides_at(sides_for(max(_radii(radius))), level)


def stations(kind: str, params: dict, level: int = 0) -> np.ndarray:
    """The shares of its length at which a growing shape is drawn, foot to tip: its mesh runs straight
    from one station to the next. A far level keeps about 0.66 as many segments as the level before it, its
    stations chosen from that level's, so the shapes nest; a ribbon keeps its foot, its tip and its widest
    station.

    A ribbon's segments are a whole number of its profile's steps, so every knot of the profile is a station
    and the blade is drawn at its authored width there."""
    bend = float(params.get("bend", 0.0))
    n = _segments(bend)
    keep, least = set(), 1
    if kind == "ribbon":
        profile = params.get("profile") or DEFAULT_PROFILE
        steps = len(profile) - 1
        n = steps * math.ceil(max(n, steps) / steps)
        v0 = np.linspace(0.0, 1.0, n + 1)
        widths = np.interp(v0, np.linspace(0.0, 1.0, len(profile)), profile)
        keep, least = {int(np.argmax(widths))}, 2
    v0 = np.linspace(0.0, 1.0, n + 1)
    idx = list(range(n + 1))
    for k in range(1, level + 1):
        m = max(least, round(n * FEWER ** k))
        if m + 1 >= len(idx):
            continue
        must = sorted({idx[0], idx[-1]} | (keep & set(idx)))
        rest = [i for i in idx if i not in must]
        extra = m + 1 - len(must)
        picks = {rest[int((j + 0.5) * len(rest) / extra)] for j in range(extra)} if extra > 0 else set()
        idx = sorted(set(must) | picks)
    return v0[idx]


def draw_ribbon(params: dict, level: int = 0) -> Mesh:
    """A blade along its curve: width across X, facing -Y, a width profile from foot to tip. A station of
    zero width is one vertex, so a pointed tip has no zero-area triangles."""
    length, width, bend = float(params["length"]), float(params["width"]), float(params.get("bend", 0.0))
    profile = np.asarray(params.get("profile") or DEFAULT_PROFILE, dtype=np.float64)
    v = stations("ribbon", params, level)
    n = len(v) - 1
    widths = width * np.interp(v, np.linspace(0.0, 1.0, len(profile)), profile)
    pos, frames = curve(length, bend, v * length)
    verts, nrm, uv, rows = [], [], [], []
    for i in range(n + 1):
        x, y = frames[i][:, 0], frames[i][:, 1]
        if widths[i] <= 1e-9:
            row = [len(verts)]
            verts.append(pos[i])
            uv.append((0.5, v[i]))
            nrm.append(-y)
        else:
            row = [len(verts), len(verts) + 1]
            verts += [pos[i] - x * widths[i] / 2, pos[i] + x * widths[i] / 2]
            uv += [(0.0, v[i]), (1.0, v[i])]
            nrm += [-y, -y]
        rows.append(row)
    tris = []
    for a, b in zip(rows, rows[1:]):
        if len(a) == 2 and len(b) == 2:
            tris += [(a[0], a[1], b[1]), (a[0], b[1], b[0])]
        elif len(a) == 2:
            tris.append((a[0], a[1], b[0]))
        elif len(b) == 2:
            tris.append((a[0], b[1], b[0]))
    return Mesh(np.array(verts), np.array(nrm), np.array(uv), np.array(tris, dtype=np.uint32))


def draw_stalk(params: dict, sides: int, level: int = 0) -> Mesh:
    """A closed stalk along its curve: `sides` around (3 for a stem, more for a round tube), tapering from
    the foot radius to the tip radius, with smooth normals and flat caps; a tip of radius 0 is a point."""
    length, bend = float(params["length"]), float(params.get("bend", 0.0))
    r0, r1 = _radii(params["radius"])
    v = stations("stem", params, level)
    n = len(v) - 1
    pos, frames = curve(length, bend, v * length)
    radii = r0 + (r1 - r0) * v
    a = np.linspace(0.0, 2 * math.pi, sides + 1)
    cos_a, sin_a = np.cos(a), np.sin(a)
    cos_a[-1], sin_a[-1] = cos_a[0], sin_a[0]  # the seam's two columns meet exactly
    slope = (r0 - r1) / length  # the side leans in by this much per metre: normals tilt toward the tip
    verts, nrm, uv = [], [], []
    for i in range(n + 1):
        x, y, t = frames[i][:, 0], frames[i][:, 1], frames[i][:, 2]
        for k in range(sides + 1):
            radial = cos_a[k] * x + sin_a[k] * y
            verts.append(pos[i] + radii[i] * radial)
            nn = radial + slope * t
            nrm.append(nn / np.linalg.norm(nn))
            uv.append((a[k] / (2 * math.pi), v[i]))
    ring = sides + 1
    tris = []
    for i in range(n):
        for k in range(sides):
            f0, f1 = i * ring + k, i * ring + k + 1
            t0, t1 = f0 + ring, f1 + ring
            if i == n - 1 and r1 <= 1e-9:
                tris.append((f0, f1, t0))  # the last ring is a point: one triangle per side
            else:
                tris += [(f0, f1, t1), (f0, t1, t0)]
    caps = [(0, -1.0)] + ([(n, 1.0)] if r1 > 1e-9 else [])
    for i, sign in caps:
        x, y, t = frames[i][:, 0], frames[i][:, 1], frames[i][:, 2]
        centre = len(verts)
        verts.append(pos[i])
        nrm.append(sign * t)
        uv.append((0.5, 0.5))
        for k in range(sides):
            c, s_ = cos_a[k], sin_a[k]
            verts.append(pos[i] + radii[i] * (c * x + s_ * y))
            nrm.append(sign * t)
            uv.append((0.5 + 0.5 * c, 0.5 + 0.5 * s_))
        for k in range(sides):
            p, q = centre + 1 + k, centre + 1 + (k + 1) % sides
            tris.append((centre, p, q) if sign > 0 else (centre, q, p))
    return Mesh(np.array(verts), np.array(nrm), np.array(uv), np.array(tris, dtype=np.uint32))


def draw_stem(params: dict, level: int = 0) -> Mesh:
    sides = params.get("sides", 3)
    return draw_stalk(params, round_sides(params["radius"], level) if sides == "round" else int(sides), level)


def draw_tube(params: dict, level: int = 0) -> Mesh:
    return draw_stalk(params, round_sides(params["radius"], level), level)


GROWING = ("ribbon", "stem", "tube")
# Each growing kind's number in the `kind` value (bundle/values.py's KINDS names them); made parts store 0.
KIND_OF = {"stem": 1, "tube": 1, "ribbon": 2}


def _freeze(v):
    if isinstance(v, bool):
        return ("b", v)
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    if isinstance(v, dict):
        return tuple((k, _freeze(val)) for k, val in sorted(v.items()))
    return v


def _unfreeze(v):
    if isinstance(v, tuple):
        if len(v) == 2 and v[0] == "b" and isinstance(v[1], bool):
            return v[1]
        return [_unfreeze(x) for x in v]
    return v


def _params_key(params: dict) -> tuple:
    """Fast hashable key for growing shape params (no JSON round-trip in hot loops)."""
    return tuple((k, _freeze(params[k])) for k in sorted(params))


@lru_cache(maxsize=1024)
def _spine_table(kind: str, params_key: tuple, level: int = 0) -> tuple[np.ndarray, np.ndarray]:
    params = {k: _unfreeze(v) for k, v in params_key}
    v = stations(kind, params, level)
    length = float(params["length"])
    pos, _ = curve(length, float(params.get("bend", 0.0)), v * length)
    return v, pos


def spine(kind: str, params: dict, t: float, level: int = 0) -> np.ndarray:
    """The point `t` of the way along a growing shape as `level` draws it: on its curve at a station, and on
    the straight line between the two stations either side of it."""
    v, pos = _spine_table(kind, _params_key(params), level)
    i = min(int(np.searchsorted(v, t, side="right")) - 1, len(v) - 2)
    f = (t - v[i]) / (v[i + 1] - v[i])
    return pos[i] + f * (pos[i + 1] - pos[i])


@lru_cache(maxsize=1024)
def _drawn_stalk(kind: str, params_key: tuple, level: int = 0):
    """A stalk's triangles at `level` in its own frame, as (corner a, edge ab, edge ac), cached per shape."""
    params = {k: _unfreeze(v) for k, v in params_key}
    mesh = draw_stem(params, level) if kind == "stem" else draw_tube(params, level)
    tri = mesh.positions.astype(np.float64)[mesh.indices.astype(np.int64)]
    return tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]


def reach(kind: str, params: dict, origin: np.ndarray, direction: np.ndarray, level: int = 0) -> float | None:
    """How far a ray from `origin` (inside the stalk) along the unit `direction` goes before it leaves
    the stalk's sides as `level` draws them; None where it starts on the surface already, as at a pointed tip."""
    a, ab, ac = _drawn_stalk(kind, _params_key(params), level)
    dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
    px = dy * ac[:, 2] - dz * ac[:, 1]
    py = dz * ac[:, 0] - dx * ac[:, 2]
    pz = dx * ac[:, 1] - dy * ac[:, 0]
    det = ab[:, 0] * px + ab[:, 1] * py + ab[:, 2] * pz
    usable = np.abs(det) > 1e-15  # a triangle edge-on to the ray, such as a cap, cannot be crossed
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=usable)
    sx = float(origin[0]) - a[:, 0]
    sy = float(origin[1]) - a[:, 1]
    sz = float(origin[2]) - a[:, 2]
    u = (sx * px + sy * py + sz * pz) * inv
    qx = sy * ab[:, 2] - sz * ab[:, 1]
    qy = sz * ab[:, 0] - sx * ab[:, 2]
    qz = sx * ab[:, 1] - sy * ab[:, 0]
    w = (qx * dx + qy * dy + qz * dz) * inv
    d = (ac[:, 0] * qx + ac[:, 1] * qy + ac[:, 2] * qz) * inv
    eps = 1e-9  # the ray often leaves through an edge or a corner: those count as hits
    hit = usable & (u >= -eps) & (w >= -eps) & (u + w <= 1 + eps) & (d > 1e-12)
    return float(d[hit].min()) if hit.any() else None


def along(shape: dict, t: float, turn, level: int = 0) -> np.ndarray:
    """Where a child placed `along=t` of this growing shape starts, in the shape's own frame: on the
    shape as `level` draws it, at that share of its length, turned by `turn` within the curve's frame there.
    A far level draws its parent with fewer segments and sides, so its children start on that coarser
    surface, not on level 0's.

    On a stem or a tube the foot moves out from the drawn centre line, in the direction the child leans,
    to where that line leaves the drawn sides: on the surface wherever it leans, a side's flat or a
    corner. A child that grows straight on, without leaning, moves out the same way toward the side it
    faces (its own -Y, where a positive turn about X would lean it), so `turn` about the parent's axis
    alone picks its side; at an end it starts on the centre line, which is on the cap or the point. A
    ribbon is a sheet, so its children start on its middle line."""
    from greenware.draw.mesh import place, rotation

    kind, params = shape["kind"], shape["params"]
    length, bend = float(params["length"]), float(params.get("bend", 0.0))
    _, frames = curve(length, bend, np.array([t * length]))
    frame = frames[0]  # the curve's own frame: smooth along the length, as the drawn normals are
    turned = frame @ rotation(turn)
    foot = spine(kind, params, t, level)
    grow = turned[:, 2]
    out = grow - frame[:, 2] * float(grow @ frame[:, 2])
    norm = float(np.linalg.norm(out))
    direction = None
    if kind in ("stem", "tube"):
        if norm > 1e-6:
            direction = out / norm
        elif 0.0 < t < 1.0:  # straight on from inside the stalk: out to the side the child faces
            front = -turned[:, 1]
            side = front - frame[:, 2] * float(front @ frame[:, 2])
            direction = side / np.linalg.norm(side)
    if direction is not None:
        distance = reach(kind, params, foot, direction, level)
        if distance is not None:
            foot = foot + distance * direction
    m = place(None, None)
    m[:3, :3] = turned
    m[:3, 3] = foot
    within = shape.get("at"), shape.get("turn")
    if within[0] is not None or within[1] is not None:
        m = place(*within) @ m
    return m
