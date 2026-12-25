"""Round parts, sweeps and revolved profiles (M1-02), drawn as closed surfaces wound outward in the part's frame.

Taken with credit from Antigravity's bad70d8: the sphere, capsule and revolve drawers, and the sweep's strips and
caps. A sweep's frames are carried along the path here, a closed sweep spreads the
frames' closing angle along its loop, and its twist must bring the outline back onto itself; a revolve's `sides`
counts a whole turn, so a part turn keeps the same spacing.

A sweep's corner is mitred, so the outline keeps its
width; a sweep whose outline would run backward between two path points is refused; a twist is stepped at a round
part's spacing; a part turn rounds its sectors up; an open profile whose two ends lie off the axis at one height
closes straight between them (a ring); a profile that, closed through the axis, crosses itself is refused; and a
part turn's flat sides are cut where the profile touches the axis. `triangles` bounds each part before drawing.

Round outlines follow the radius as a cylinder's do (sides_for) and thin at far levels (sides_at), unless the
program fixes their counts."""
from __future__ import annotations

import math

import numpy as np

from greenware.draw.crease import NoRoom, creased, shaded
from greenware.draw.freeform import crease_ring_strips
from greenware.draw.kinds import _cap, _cap_uv, _ear_clip, _outline, _to_axis, sides_at, sides_for
from greenware.draw.mesh import Mesh
from greenware.errors import Fault
from greenware.record.limits import LIMITS


def _rows(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Angles around a whole turn, the seam twice so U can run 0 to 1, and their exact cosines and sines."""
    a = np.linspace(0.0, 2.0 * math.pi, n + 1)
    c, s = np.cos(a), np.sin(a)
    c[-1], s[-1] = c[0], s[0]  # the seam's two columns meet exactly
    return a, c, s


def draw_sphere(params: dict, level: int = 0) -> Mesh:
    rx, ry, rz = (float(r) for r in params["radii"])
    segs = int(params.get("segments") or sides_at(sides_for(max(rx, ry, rz)), level))
    rings = int(params.get("rings") or max(2, segs // 2))
    lon, cl, sl = _rows(segs)
    lats = np.linspace(-math.pi / 2.0, math.pi / 2.0, rings + 1)[1:-1]  # south to north, without the poles
    pos, nrm, uv = [], [], []
    for k, phi in enumerate(lats):
        cp, sp = math.cos(phi), math.sin(phi)
        sx, sy, sz = cp * cl, cp * sl, np.full(segs + 1, sp)
        pos.append(np.column_stack([rx * sx, ry * sy, rz * sz]))
        n = np.column_stack([sx / rx, sy / ry, sz / rz])
        nrm.append(n / np.linalg.norm(n, axis=1, keepdims=True))
        uv.append(np.column_stack([lon / (2.0 * math.pi), np.full(segs + 1, (k + 1) / rings)]))
    stride, inner = segs + 1, len(lats)
    idx = []
    for r in range(inner - 1):
        b0, b1 = r * stride, (r + 1) * stride
        for j in range(segs):
            idx += [(b0 + j, b0 + j + 1, b1 + j + 1), (b0 + j, b1 + j + 1, b1 + j)]
    # Each pole: a vertex per sector, so each fan triangle has its own U.
    u_mid = (np.arange(segs) + 0.5) / segs
    south, north, top = inner * stride, inner * stride + segs, (inner - 1) * stride
    pos += [np.tile([0.0, 0.0, -rz], (segs, 1)), np.tile([0.0, 0.0, rz], (segs, 1))]
    nrm += [np.tile([0.0, 0.0, -1.0], (segs, 1)), np.tile([0.0, 0.0, 1.0], (segs, 1))]
    uv += [np.column_stack([u_mid, np.zeros(segs)]), np.column_stack([u_mid, np.ones(segs)])]
    idx += [(south + j, j + 1, j) for j in range(segs)]
    idx += [(top + j, top + j + 1, north + j) for j in range(segs)]
    return Mesh(np.concatenate(pos), np.concatenate(nrm), np.concatenate(uv), np.array(idx, dtype=np.uint32))


def draw_capsule(params: dict, level: int = 0) -> Mesh:
    r, length = float(params["radius"]), float(params["length"])
    shaft = length - 2.0 * r
    sides = int(params.get("sides") or sides_at(sides_for(r), level))
    hemi = int(params.get("rings") or max(4, sides // 4))
    lon, cl, sl = _rows(sides)
    rows = [(math.cos(p), r + r * math.sin(p), math.sin(p)) for p in np.linspace(-math.pi / 2, 0.0, hemi + 1)[1:]]
    for k, p in enumerate(np.linspace(0.0, math.pi / 2, hemi + 1)[:-1]):
        if k == 0 and shaft <= 1e-6 * r:
            continue  # no shaft worth a row of triangles: the two ends share their equator
        rows.append((math.cos(p), length - r + r * math.sin(p), math.sin(p)))
    pos, nrm, uv = [], [], []
    for c, z, s in rows:
        pos.append(np.column_stack([r * c * cl, r * c * sl, np.full(sides + 1, z)]))
        nrm.append(np.column_stack([c * cl, c * sl, np.full(sides + 1, s)]))
        uv.append(np.column_stack([lon / (2.0 * math.pi), np.full(sides + 1, z / length)]))
    stride, inner = sides + 1, len(rows)
    idx = []
    for row in range(inner - 1):
        b0, b1 = row * stride, (row + 1) * stride
        for j in range(sides):
            idx += [(b0 + j, b0 + j + 1, b1 + j + 1), (b0 + j, b1 + j + 1, b1 + j)]
    u_mid = (np.arange(sides) + 0.5) / sides
    south, north, top = inner * stride, inner * stride + sides, (inner - 1) * stride
    pos += [np.zeros((sides, 3)), np.tile([0.0, 0.0, length], (sides, 1))]
    nrm += [np.tile([0.0, 0.0, -1.0], (sides, 1)), np.tile([0.0, 0.0, 1.0], (sides, 1))]
    uv += [np.column_stack([u_mid, np.zeros(sides)]), np.column_stack([u_mid, np.ones(sides)])]
    idx += [(south + j, j + 1, j) for j in range(sides)]
    idx += [(top + j, top + j + 1, north + j) for j in range(sides)]
    mesh = Mesh(np.concatenate(pos), np.concatenate(nrm), np.concatenate(uv), np.array(idx, dtype=np.uint32))
    return _to_axis(mesh, params.get("axis", "+z"))


# Sweeps --------------------------------------------------------------------------------------------------------

def _about(v: np.ndarray, k: np.ndarray, angle: float) -> np.ndarray:
    """`v` turned `angle` radians about the unit axis `k` (Rodrigues)."""
    c, s = math.cos(angle), math.sin(angle)
    return v * c + np.cross(k, v) * s + k * float(np.dot(k, v)) * (1.0 - c)


def _carried(v: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`v` turned by the least rotation that takes unit direction `a` to unit direction `b`."""
    axis = np.cross(a, b)
    s = float(np.linalg.norm(axis))
    if s < 1e-12:
        return v.copy()
    return _about(v, axis / s, math.atan2(s, float(np.dot(a, b))))


def _frames(path: np.ndarray, closed: bool, *, kind: str = "sweep",
            up: list[float] | np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For each path point: its direction T, and the outline's x (N) and y (B) directions, with N x B = T; and
    each point's share of the path's length, from 0 (the start) to 1 (the end, or back at the start).

    The outline's y starts up (+Z), or +Y where the path starts straight up or down, as a loft's (unless `up`
    explicitly names the outline's starting y direction), and then turns only as the path bends. On a closed path
    the carried frame need not come back to itself; the angle it is short by is spread along the loop, so the
    ends meet."""
    s = len(path)
    steps = (np.roll(path, -1, axis=0) - path) if closed else np.diff(path, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    unit = steps / lengths[:, None]
    if closed:
        t = unit + np.roll(unit, 1, axis=0)
    else:
        t = np.vstack([unit[:1], unit[:-1] + unit[1:], unit[-1:]])
    size = np.linalg.norm(t, axis=1)
    if size.min() < 1e-9:
        raise ValueError(f"the {kind} path turns straight back on itself at point {int(size.argmin())}")
    t = t / size[:, None]
    if up is not None:
        up_v = np.asarray(up, dtype=np.float64)
        up_len = float(np.linalg.norm(up_v))
        if up_len <= 1e-9:
            raise ValueError(f"{kind} up must be a non-zero 3D direction")
        up_v = up_v / up_len
        b0 = up_v - np.dot(up_v, t[0]) * t[0]
        b0_len = float(np.linalg.norm(b0))
        if b0_len <= 1e-6:
            raise ValueError(f"{kind} up points along the path's starting direction; give an up direction across it")
        b0 /= b0_len
    else:
        up_v = np.array([0.0, 0.0, 1.0]) if abs(t[0, 2]) < 0.999 else np.array([0.0, 1.0, 0.0])
        b0 = up_v - np.dot(up_v, t[0]) * t[0]
        b0 /= np.linalg.norm(b0)
    n = np.empty_like(t)
    n[0] = np.cross(b0, t[0])
    for j in range(1, s):
        v = _carried(n[j - 1], t[j - 1], t[j])
        v -= np.dot(v, t[j]) * t[j]
        n[j] = v / np.linalg.norm(v)
    share = np.r_[0.0, np.cumsum(lengths)] / lengths.sum()  # s + 1 entries when closed, s when open
    if closed:
        back = _carried(n[-1], t[-1], t[0])
        short = math.atan2(float(np.dot(np.cross(n[0], back), t[0])), float(np.dot(n[0], back)))
        for j in range(1, s):
            n[j] = _about(n[j], t[j], -short * share[j])
    return t, n, np.cross(t, n), share


def _seam_shift(outline: np.ndarray, twist_deg: float) -> int | None:
    """The corner each corner lands on when a closed sweep's twist has turned the outline: m, such that
    outline[i] turned by the twist is outline[i + m]; None when the turned outline is not the outline."""
    a = math.radians(twist_deg)
    c, s = math.cos(a), math.sin(a)
    turned = outline @ np.array([[c, s], [-s, c]])
    # Loose enough for an outline typed to four decimals; the seam then joins corners at most 0.05 mm apart.
    tol = min(1e-3 * max(float(np.abs(outline).max()), 1e-6), 5e-5)
    for m in range(len(outline)):
        if np.abs(turned - np.roll(outline, -m, axis=0)).max() <= tol:
            return m
    return None


def _turns_onto_itself(outline: np.ndarray) -> float:
    """The smallest twist, in degrees, that turns the outline onto itself (360 when nothing less does)."""
    found = [360.0]
    for m in range(1, len(outline)):
        a0, a1 = (math.atan2(p[1], p[0]) for p in (outline[0], outline[m]))
        deg = math.degrees(a1 - a0) % 360.0
        if deg > 1e-6 and _seam_shift(outline, deg) is not None:
            found.append(deg)
    return min(found)


def _strip_faces(p: np.ndarray, t_uv: np.ndarray, stations: int):
    """The triangles of one outline edge's strip: corners 2j and 2j + 1 at each station j. A flat quad takes
    two triangles. A quad a twist or a turning path has bent out of flat takes four, about its centre: either
    diagonal alone would fold every quad the same way, in or out, and gain or lose volume with the twist."""
    j = np.arange(stations - 1)
    a, b, c, d = 2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2
    flat_n = np.cross(p[b] - p[a], p[c] - p[a])
    reach = np.maximum(np.linalg.norm(p[c] - p[a], axis=1), np.linalg.norm(p[d] - p[b], axis=1))
    off = np.abs(np.einsum("ij,ij->i", p[d] - p[a], flat_n)) / np.maximum(np.linalg.norm(flat_n, axis=1), 1e-300)
    bent = off > 1e-6 * reach
    faces = [np.column_stack([a, b, c])[~bent], np.column_stack([a, c, d])[~bent]]
    if bent.any():
        q = np.column_stack([a, b, c, d])[bent]
        m = len(p) + np.arange(len(q))
        p = np.vstack([p, p[q].mean(axis=1)])
        t_uv = np.vstack([t_uv, t_uv[q].mean(axis=1)])
        faces += [np.column_stack([q[:, i], q[:, (i + 1) % 4], m]) for i in range(4)]
    return p, t_uv, np.concatenate(faces).astype(np.int64)


def _sweep_input(params: dict) -> tuple[np.ndarray, np.ndarray, bool, float | list[float], np.ndarray, float]:
    """The outline, path, closed, twist, a size for each path point and the farthest the outline reaches from the path.
    A size is a scale, or the outline itself where it has a width and a depth, or a form, of its own at each point."""
    path = np.asarray(params["path"], dtype=np.float64)
    scale = params.get("scale", 1.0)
    sizes = np.asarray(scale, dtype=np.float64) if isinstance(scale, list) else np.full(len(path), float(scale))
    if "outlines" in params:
        sizes = np.array([_outline(o) for o in params["outlines"]])
    elif sizes.ndim == 2:
        sizes = sizes[:, None] * _outline(params["outline"])
    outline = _outline(params["outline"]) if sizes.ndim == 1 else sizes[0]
    reach = (float(np.linalg.norm(outline, axis=1).max()) * float(sizes.max()) if sizes.ndim == 1
             else float(np.linalg.norm(sizes, axis=2).max()))
    return outline, path, bool(params.get("closed", False)), params.get("twist", 0.0), sizes, reach


def _end_rings(params: dict, reach: float, level: int) -> list[int]:
    """How many rings each rounded end has, as many as a capsule's would; 0 for a flat end."""
    return [max(2, sides_at(sides_for(max(reach, length)), level) // 4) if length else 0
            for length in params.get("round_ends", (0.0, 0.0))]


def _station_angles(twist: list[float], closed: bool, count: int) -> np.ndarray:
    if closed and len(twist) == count:
        return np.asarray([*twist, twist[-1]])
    return np.asarray(twist)


def _twist_cuts(path: np.ndarray, closed: bool, twist: float | list[float], reach: float, level: int) -> np.ndarray:
    """How many steps each path segment takes, so no step twists the outline further than a round part of its
    reach turns between two sides: its faces then stay as close to the twisted surface as a round part's do to
    its circle. Worked out by arithmetic alone, so a huge twist is counted before anything is drawn."""
    seg = np.linalg.norm((np.roll(path, -1, axis=0) - path) if closed else np.diff(path, axis=0), axis=1)
    if seg.sum() <= 0.0 or twist == 0.0:
        return np.ones(len(seg), dtype=np.int64)
    step = 360.0 / sides_at(sides_for(reach), level)
    with np.errstate(over="ignore"):
        turn = (np.abs(np.diff(_station_angles(twist, closed, len(path)))) if isinstance(twist, list)
                else abs(twist) * seg / seg.sum())
    # Counts beyond the entire part budget will be refused before generating stations.
    return np.clip(np.ceil(turn / step - 1e-9), 1, LIMITS["part_triangles"]).astype(np.int64)


def _stepped(path: np.ndarray, sizes: np.ndarray, closed: bool, cuts: np.ndarray,
             angles: np.ndarray | None):
    """Cut each segment into equal steps and interpolate its section's size and authored angle."""
    ends = np.vstack([path, path[:1]]) if closed else path
    sc = np.concatenate([sizes, sizes[:1]]) if closed else sizes
    every = (-1, *(1,) * (sc.ndim - 1))
    f = [np.arange(c) / c for c in cuts]
    p = np.concatenate([ends[j] + f[j][:, None] * (ends[j + 1] - ends[j]) for j in range(len(cuts))])
    s = np.concatenate([sc[j] + f[j].reshape(every) * (sc[j + 1] - sc[j]) for j in range(len(cuts))])
    turn = None
    if angles is not None:
        # Retain the absolute starting angle modulo full turns without discarding any segment's rotation.
        start = np.remainder(angles[:-1], 360)
        turn = np.concatenate([start[j] + f[j] * (angles[j + 1] - angles[j]) for j in range(len(cuts))])
        if not closed:
            turn = np.r_[turn, angles[-1] % 360]
    if not closed:
        p, s = np.vstack([p, path[-1:]]), np.concatenate([s, sizes[-1:]])
    return p, s, turn


def draw_sweep(params: dict, level: int = 0, *, probe: bool = False) -> Mesh | bool:
    """A sweep at a level; with `probe`, only whether it folds at that level's own steps."""
    if params.get("fold") and not probe and not creases(params):
        params = {k: v for k, v in params.items() if k != "fold"}  # it never creases: drawn as without fold
    outline, path, closed, twist, sizes, reach = _sweep_input(params)
    if len(path) < (3 if closed else 2):
        raise ValueError(f"a {'closed ' if closed else ''}sweep path needs {3 if closed else 2} or more points")
    steps = np.linalg.norm((np.roll(path, -1, axis=0) - path) if closed else np.diff(path, axis=0), axis=1)
    own = sizes.ndim > 1  # an outline of its own at each point
    extent = max(float(np.ptp(path, axis=0).max()),
                 float(np.abs(sizes).max() if own else np.abs(outline).max() * sizes.max()))
    if steps.min() <= 1e-9 * extent:
        raise ValueError("two neighbouring sweep path points are in the same place, or nearly")
    # A sweep that creases keeps its full-detail steps at every level, so its crease is the same at each: only its
    # rounded ends thin.
    cuts = _twist_cuts(path, closed, twist, reach, 0 if params.get("fold") and not probe else level)
    end_rings = _end_rings(params, reach, level)
    if _sweep_triangles(outline, cuts, end_rings) > LIMITS["part_triangles"]:
        raise ValueError("the sweep has too many triangles; use fewer path points, fewer sides or less twist")
    angles = _station_angles(twist, closed, len(path)) if isinstance(twist, list) else None
    shift = 0
    if closed:
        total = twist if angles is None else float(angles[-1] - angles[0])
        shift = _seam_shift(outline, total)
        if shift is None:
            multiple = _turns_onto_itself(outline)
            change = "the final angle minus the first" if angles is not None else "the scalar twist"
            raise Fault(f"a closed sweep's twist of {total:g} degrees does not turn its outline onto itself, "
                        "so its ends cannot meet",
                        f"make {change} a multiple of {multiple:g} degrees for this outline")
    path, sizes, turn = _stepped(path, sizes, closed, cuts, angles)
    t, n, b, share = _frames(path, closed, up=params.get("up"))
    angle = np.radians(twist) * share[:len(path)] if turn is None else np.radians(turn)
    n, b = (np.cos(angle)[:, None] * n + np.sin(angle)[:, None] * b,
            -np.sin(angle)[:, None] * n + np.cos(angle)[:, None] * b)
    # Each segment's direction, and the directions coming into and going out of each point.
    run = (np.roll(path, -1, axis=0) - path) if closed else np.diff(path, axis=0)
    unit = run / np.linalg.norm(run, axis=1)[:, None]
    into = np.roll(unit, 1, axis=0) if closed else np.vstack([unit[:1], unit])
    out_of = unit if closed else np.vstack([unit, unit[-1:]])
    rings = []
    for j in range(len(path)):
        offset = (sizes[j][:, :1] * n[j] + sizes[j][:, 1:] * b[j] if own else
                  sizes[j] * (outline[:, :1] * n[j] + outline[:, 1:] * b[j]))
        # A mitre: the section lies across the bisector of a corner, stretched along the bend by 1 / cos(half
        # the turn), so the outline keeps its width measured across each straight run.
        bend = out_of[j] - into[j]
        size = float(np.linalg.norm(bend))
        if size > 1e-12:
            d = bend / size
            offset = offset + np.outer(offset @ d, d) * (1.0 / float(np.dot(t[j], into[j])) - 1.0)
        rings.append(path[j] + offset)
    if closed:
        rings.append(np.roll(rings[0], -shift, axis=0))  # corner i ends where corner i + shift starts
    v = np.r_[share[:len(path)], 1.0] if closed else share
    along = np.repeat(v[:, None], len(outline), axis=1)  # each corner's V
    folds = [j for j in range(len(rings) - 1)  # every corner of the outline must go forward along each segment
             if ((rings[j + 1] - rings[j]) @ unit[j]).min() <= 1e-6 * float(np.linalg.norm(run[j]))]
    if probe:
        return bool(folds)
    if folds:
        bend = folds[0] + (sum(j - i == folds[0] for i, j in enumerate(folds)) + 1) // 2  # the first one's middle station
        if not params.get("fold"):
            raise _folded(params, level, path, bend, cuts)
        try:
            rings, place = creased(np.array(rings), unit, np.linalg.norm(run, axis=1), closed=closed, shift=shift)
        except NoRoom as e:
            raise _no_crease(path, e.station + 1, cuts) from None  # the station after the first segment to fold
        laps = np.arange(-1, 2) if closed else np.zeros(1)  # a closed path's V runs on past its seam
        turns = np.concatenate([v[:len(path)] + lap for lap in laps])
        along = np.interp(place, np.arange(len(turns)) - (len(path) if closed else 0), turns)
    rings, along = list(rings), list(along)
    ends = params.get("round_ends", (0.0, 0.0))
    if any(ends):
        whole = float(np.linalg.norm(run, axis=1).sum())
        for at, way in ((0, -1.0), (-1, 1.0)):
            section = rings[at]
            middle = path[at] + _middle(sizes[at] if own else sizes[at] * outline) @ np.stack([n[at], b[at]])
            here = along[at] * whole
            for i in range(1, end_rings[at] + 1):
                turned = math.radians(90.0 * i / end_rings[at])
                left = math.cos(turned) if i < end_rings[at] else 0.0  # the last ring is one point, exactly
                ring = middle + left * (section - middle) + way * ends[at] * math.sin(turned) * t[at]
                before = rings[0 if at == 0 else -1]
                here = here + way * np.linalg.norm(ring - before, axis=1).mean()
                rings.insert(0 if at == 0 else len(rings), ring)
                along.insert(0 if at == 0 else len(along), here / whole)
        low, high = along[0].min(), along[-1].max()
        along = [(a - low) / (high - low) for a in along]
    rings, along = np.array(rings), np.array(along)
    stations, k = len(rings), len(outline)
    joined = bool(folds or any(ends))  # some corners are drawn together, so some triangles have no area
    ids = np.arange(stations * k).reshape(stations, k)
    if joined:
        ids = np.unique(rings.reshape(-1, 3), axis=0, return_inverse=True)[1].reshape(stations, k)
    elif closed:
        ids[-1] = np.roll(ids[0], -shift)
    around = np.array([_around(o) for o in sizes] if own else [_around(outline)] * len(path))
    around = np.pad(around, ((end_rings[0], end_rings[1]), (0, 0)), mode="edge")
    if closed:
        around = np.vstack([around, _around(np.roll(sizes[0], -shift, axis=0)) if own else around[:1]])
    last = 2 * (stations - 1)  # the strip's last pair of corners
    strips, normals = [], []
    for e in range(k):
        e1 = (e + 1) % k
        p = rings[:, [e, e1]].reshape(-1, 3)
        t_uv = np.column_stack([around[:, [e, e + 1]].ravel(), along[:, [e, e1]].ravel()])
        if joined:
            for row in np.flatnonzero(ids[:, e] == ids[:, e1]):  # a rounded end's point
                t_uv[2 * row:2 * row + 2, 0] = t_uv[2 * row:2 * row + 2, 0].mean()
        p, t_uv, faces = _strip_faces(p, t_uv, stations)
        if joined:
            q = p[faces]
            faces = faces[(q != np.roll(q, 1, axis=1)).any(axis=2).all(axis=1)]
        f = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
        acc = np.zeros_like(p)
        for c in range(3):
            np.add.at(acc, faces[:, c], f)
        strips.append((p, t_uv, faces))
        normals.append(acc)
    if closed:  # smooth across the seam: strip e's last pair of corners is strip (e + shift)'s first
        for e in range(k):
            o = (e + shift) % k
            both = normals[e][last:last + 2] + normals[o][:2]
            normals[e][last:last + 2], normals[o][:2] = both, both.copy()
    pos, nrm, uv, idx = [], [], [], []
    base = 0
    for (p, t_uv, faces), acc in zip(strips, normals):
        size = np.linalg.norm(acc, axis=1, keepdims=True)
        used = np.unique(faces) if joined else slice(None)
        if size[used].min() <= 1e-18:
            raise ValueError("the sweep folds onto itself: the path bends more tightly than the outline is wide")
        pos.append(p)
        nrm.append(acc / np.where(size > 1e-18, size, 1.0))
        uv.append(t_uv)
        idx.append(faces + base)
        base += len(p)
    caps = [] if closed else [at for at in (0, -1) if not ends[at]]
    for at in caps:
        section = sizes[at] if own else outline
        cap_uv = _cap_uv(section)
        tris = _ear_clip(section)
        pos.append(rings[at])
        nrm.append(np.tile(t[at] if at else -t[at], (k, 1)))
        uv.append(cap_uv)
        idx.append((tris if at else tris[:, ::-1]) + base)
        base += k
    mesh = Mesh(np.concatenate(pos), np.concatenate(nrm), np.concatenate(uv), np.concatenate(idx).astype(np.uint32))
    # The frame, cross products and accumulated unit normals can amplify
    # trig noise on thin sweeps. Set axis-aligned components to exact zero.
    mesh.normals[np.abs(mesh.normals) < 64 * np.finfo(np.float64).eps] = 0.0
    if folds or own or params.get("fold"):  # a crease, or a section that changes, may pass through itself
        _sound(mesh, path, bend if folds else None, cuts)
    crease_deg = params.get("crease_deg")
    if crease_deg is not None:
        mesh = crease_ring_strips(mesh, [len(p) for p, _, _ in strips], ids, caps, crease_deg)
    elif joined:
        used, idx = np.unique(mesh.indices, return_inverse=True)
        mesh = Mesh(mesh.positions[used], mesh.normals[used], mesh.uv0[used], idx.reshape(-1, 3).astype(np.uint32))
    return shaded(mesh) if joined or own or params.get("fold") else mesh  # as may a section that changes, or a mitre


def creases(params: dict) -> bool:
    """Whether a sweep with fold=True folds at the steps of any level it may be drawn at. Then it creases, and keeps its
    full-detail steps at every level; otherwise it is drawn as without fold."""
    from greenware.author.levels import COUNT

    _, path, closed, twist, _, reach = _sweep_input(params)
    seen = set()
    for k in range(COUNT[1]):
        cuts = tuple(_twist_cuts(path, closed, twist, reach, k))
        if cuts not in seen:
            seen.add(cuts)
            if draw_sweep(params, k, probe=True):
                return True
    return False


def full_steps(shape) -> bool:
    """Whether a shape holds a twisted sweep that creases, and so keeps its full-detail steps at far levels."""
    params = shape.params or {}
    if shape.kind == "sweep" and params.get("fold") and params.get("twist", 0.0) != 0.0 and creases(params):
        return True
    return any(full_steps(o) for o in shape.operands or ())


def _around(outline: np.ndarray) -> np.ndarray:
    """Each corner's share of the way round its outline, from 0 to 1 back at the first."""
    around = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(np.vstack([outline, outline[:1]]), axis=0), axis=1))]
    return around / around[-1]


def _middle(outline: np.ndarray) -> np.ndarray:
    """The middle of an outline's area."""
    a, b = outline, np.roll(outline, -1, axis=0)
    cross = _cross2(a, b)
    return ((a + b) * cross[:, None]).sum(axis=0) / (3.0 * cross.sum())


# Bends tighter than the outline is wide --------------------------------------------------------------------------

def _bend(path: np.ndarray, station: int, cuts: np.ndarray, at=None) -> str:
    """Where the bend at a station is, in the author's own words: its path point and place, or the place `at`."""
    station %= len(path)
    x, y, z = np.round(path[station] if at is None else at, 6) + 0.0
    point = int(np.argmin(np.abs(np.r_[0, np.cumsum(cuts)] - station))) % (len(cuts) + (len(path) > cuts.sum()))
    return f"near ({x:.4g}, {y:.4g}, {z:.4g}), by path point {point}"


def _folded(params: dict, level: int, path: np.ndarray, station: int, cuts: np.ndarray) -> Fault:
    """The refusal of a bend that folds, naming `fold` where that draws it."""
    where = _bend(path, station, cuts)
    said = (f"the sweep folds onto itself {where}: the path bends more tightly there than the outline is wide; ease the "
            "bend or make the outline narrower")
    from greenware.author.levels import COUNT

    try:  # at every level the part may be drawn at, as it creases alike at each but for its rounded ends
        for k in range(COUNT[1]):
            draw_sweep({**params, "fold": True}, k)
    except ValueError:
        return Fault(said, f"ease the bend {where}, or make the outline narrower, then build again")
    return Fault(said + ", or let it crease, as a knee does, with fold=True",
                 "write fold=True in this sweep to let the bend crease, then build again")


def _no_crease(path: np.ndarray, station: int, cuts: np.ndarray, why: str = "") -> Fault:
    where = _bend(path, station, cuts)
    return Fault(f"the sweep cannot crease {where}: " + (
        why or "the path beside the bend is too short for an outline this wide to fold there"),
        f"lengthen the path on both sides of the bend {where}, ease that bend or make the outline narrower, then build again")


def _sound(mesh: Mesh, path: np.ndarray, bend: int | None, cuts: np.ndarray) -> None:
    """Refuse a sweep that passes through itself, or a crease too fine to draw. `bend` is the station of a crease."""
    from greenware.measure.surface import Surface, self_crossings

    faces = mesh.positions[mesh.indices]
    size = np.linalg.norm(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]), axis=1)
    if bend is not None and size.min() <= 1e-12:
        raise _no_crease(path, bend, cuts, "its triangles there have no area")
    found = self_crossings(Surface(faces, mesh.uv0[mesh.indices]))
    if not (found and found["checked"]):
        return
    if bend is not None:
        raise _no_crease(path, bend, cuts, "its two sides pass through each other there")
    near = found["near"]
    where = _bend(path, int(np.argmin(np.linalg.norm(path - near, axis=1))), cuts, near)
    raise Fault(f"the sweep passes through itself {where}: its outline is too wide for the bend there, or changes too "
                "quickly", f"ease the bend {where}, make the outline narrower or change it more gradually there, then "
                "build again")


# Sizes ---------------------------------------------------------------------------------------------------------

def _sweep_triangles(outline: np.ndarray, cuts: np.ndarray, end_rings: list[int]) -> int:
    stations = int(cuts.sum()) + 1 + sum(end_rings)
    return 4 * len(outline) * stations + 2 * len(outline)  # a bent quad takes four triangles; two caps


def triangles(kind: str, params: dict) -> int:
    """How many triangles, at most, the drawer makes of a part at level 0, its finest, worked out from its
    arguments alone, so a part too big to draw is refused before anything is drawn."""
    if kind == "sphere":
        segs = int(params.get("segments") or sides_for(max(float(r) for r in params["radii"])))
        rings = int(params.get("rings") or max(2, segs // 2))
        return 2 * segs * max(rings - 1, 1)
    if kind == "capsule":
        sides = int(params.get("sides") or sides_for(float(params["radius"])))
        hemi = int(params.get("rings") or max(4, sides // 4))
        return 2 * sides * (2 * hemi + 1)
    if kind == "revolve":
        profile = params["profile"]
        whole = int(params.get("sides") or sides_for(max(float(p[0]) for p in profile)))
        angle = float(params.get("angle", 360.0))
        sectors = whole if angle >= 360.0 else max(1, math.ceil(whole * angle / 360.0 - 1e-9))
        n = len(profile) + 2  # with the lines to the axis that close it
        return 2 * n * sectors + 2 * whole + 2 * n
    if kind == "sweep":
        outline, path, closed, twist, _, reach = _sweep_input(params)
        return _sweep_triangles(outline, _twist_cuts(path, closed, twist, reach, 0), _end_rings(params, reach, 0))
    return 0


# Revolved profiles ---------------------------------------------------------------------------------------------

def _cross2(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _check_loop(loop: np.ndarray, on_axis: np.ndarray, size: float) -> None:
    """Refuse a loop, in (r, z), whose edges off the axis cross or touch, other than neighbours meeting at their
    shared corner, or whose neighbours fold back along each other. Edges along the axis turn into nothing, so
    they may lie anywhere on it."""
    n = len(loop)
    a, b = loop, np.roll(loop, -1, axis=0)
    keep = ~(on_axis & np.roll(on_axis, -1))
    ids = np.flatnonzero(keep)
    area_eps, len_eps = 1e-12 * size * size, 1e-9 * size
    message = "the revolve profile, closed through the axis at its ends, crosses itself"
    for i in ids:  # neighbours folding back along each other
        j = (i + 1) % n
        if keep[j]:
            u, v = b[i] - a[i], b[j] - a[j]
            if abs(_cross2(u, v)) <= 1e-12 * np.linalg.norm(u) * np.linalg.norm(v) and np.dot(u, v) < 0:
                raise ValueError(message)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    for x, i in enumerate(ids[:-1]):
        js = ids[x + 1:]
        js = js[(js != (i + 1) % n) & ((js + 1) % n != i)]  # not its neighbours
        if len(js) == 0:
            continue
        p, q, c, d = a[i], b[i], a[js], b[js]
        d1, d2 = _cross2(d - c, p - c), _cross2(d - c, q - c)
        d3, d4 = _cross2(q - p, c - p), _cross2(q - p, d - p)
        proper = (((d1 < -area_eps) & (d2 > area_eps)) | ((d1 > area_eps) & (d2 < -area_eps))) & \
                 (((d3 < -area_eps) & (d4 > area_eps)) | ((d3 > area_eps) & (d4 < -area_eps)))

        def within(pt, l, h):
            return np.all((pt >= l - len_eps) & (pt <= h + len_eps), axis=-1)

        touch = ((np.abs(d1) <= area_eps) & within(p, lo[js], hi[js])) | \
                ((np.abs(d2) <= area_eps) & within(q, lo[js], hi[js])) | \
                ((np.abs(d3) <= area_eps) & within(c, lo[i], hi[i])) | \
                ((np.abs(d4) <= area_eps) & within(d, lo[i], hi[i]))
        if np.any(proper | touch):
            raise ValueError(message)


def _pieces(loop: np.ndarray, on_axis: np.ndarray) -> list[np.ndarray]:
    """The loop cut where it touches the axis: each piece runs from the axis out and back to it, and is closed
    by the axis. A loop that touches the axis at most once is one piece."""
    at = np.flatnonzero(on_axis)
    if len(at) < 2:
        return [loop]
    n, out = len(loop), []
    for s, e in zip(at, np.r_[at[1:], at[0] + n]):
        piece = loop[np.arange(s, e + 1) % n]
        if len(piece) > 2:  # two corners only: a run along the axis, which turns into nothing
            out.append(piece)
    spans = sorted((min(p[0, 1], p[-1, 1]), max(p[0, 1], p[-1, 1])) for p in out)
    for (_, top), (bottom, _) in zip(spans, spans[1:]):
        if bottom < top - 1e-12:
            raise ValueError("the revolve profile, closed through the axis at its ends, crosses itself")
    return out


def draw_revolve(params: dict, level: int = 0) -> Mesh:
    raw = np.asarray(params["profile"], dtype=np.float64)
    is_closed = len(raw) >= 3 and bool(np.allclose(raw[0], raw[-1], atol=1e-9))
    pts = [raw[0]]
    for pt in raw[1:]:  # drop repeated points
        if float(np.linalg.norm(pt - pts[-1])) > 1e-12:
            pts.append(pt)
    profile = np.asarray(pts, dtype=np.float64)
    if len(profile) < 2:
        raise ValueError("the revolve profile has only one point")
    size = float(np.abs(profile).max())
    # An open profile whose ends both lie off the axis at one height: closed through the axis, the two closing
    # lines run back over each other, so it closes straight from its last point to its first, a ring's flat end.
    if (not is_closed and len(profile) >= 3 and min(profile[0, 0], profile[-1, 0]) > 1e-12
            and abs(profile[0, 1] - profile[-1, 1]) <= 1e-12 * max(size, 1.0)):
        is_closed = True
    if is_closed and float(np.linalg.norm(profile[-1] - profile[0])) > 1e-12:
        profile = np.vstack([profile, profile[:1]])
    # The region the profile closes with the axis, counter-clockwise in (r, z), so the surface faces out.
    if is_closed:
        loop = profile[:-1]
    else:
        ends = [np.array([0.0, profile[-1, 1]])] if profile[-1, 0] > 1e-12 else []
        ends += [np.array([0.0, profile[0, 1]])] if profile[0, 0] > 1e-12 else []
        loop = np.asarray(list(profile) + ends)
    area = 0.5 * float(np.sum(loop[:, 0] * np.roll(loop[:, 1], -1) - np.roll(loop[:, 0], -1) * loop[:, 1]))
    if len(loop) < 3 or abs(area) <= 1e-15:
        raise ValueError("the revolve profile encloses no area with the axis")
    if area < 0.0:
        profile, loop = profile[::-1].copy(), loop[::-1].copy()
    on_axis = loop[:, 0] <= 1e-12
    _check_loop(loop, on_axis, size)
    pieces = _pieces(loop, on_axis)
    for piece in pieces:
        if _cross2(piece, np.roll(piece, -1, axis=0)).sum() <= 0.0:  # a piece wound backward doubles back
            raise ValueError("the revolve profile, closed through the axis at its ends, crosses itself")

    angle = float(params.get("angle", 360.0))
    full = abs(angle - 360.0) <= 1e-9
    if not full and not is_closed:  # a part turn closes its profile to the axis, for its flat sides
        if profile[0, 0] > 1e-12:
            profile = np.vstack([[0.0, profile[0, 1]], profile])
        if profile[-1, 0] > 1e-12:
            profile = np.vstack([profile, [0.0, profile[-1, 1]]])
    whole = int(params.get("sides") or sides_at(sides_for(float(profile[:, 0].max())), level))
    # A part turn rounds up, so its sides are never spaced wider than the whole turn's.
    sectors = whole if full else max(1, math.ceil(whole * angle / 360.0 - 1e-9))
    ang = np.linspace(0.0, math.radians(angle), sectors + 1)
    ca, sa = np.cos(ang), np.sin(ang)
    if full:
        ca[-1], sa[-1] = ca[0], sa[0]

    # Along the profile: each segment's outward normal, smoothed across joins gentler than 45 degrees.
    seg = np.diff(profile, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    v_at = np.r_[0.0, np.cumsum(seg_len)] / seg_len.sum()
    out2d = np.column_stack([seg[:, 1], -seg[:, 0]]) / seg_len[:, None]
    n_seg, gentle = len(seg), math.cos(math.radians(45.0))

    def corner_normal(i: int, end: int) -> np.ndarray:
        other = i - 1 if end == 0 else i + 1
        if other < 0 or other >= n_seg:
            other = (other % n_seg) if is_closed else -1
        if other >= 0 and float(np.dot(out2d[i], out2d[other])) >= gentle:
            mean = out2d[i] + out2d[other]
            return mean / np.linalg.norm(mean)
        return out2d[i]

    pos, nrm, uv, idx = [], [], [], []
    base = 0
    u_row, u_mid = ang / math.radians(angle), (np.arange(sectors) + 0.5) / sectors
    mid = (ang[:-1] + ang[1:]) / 2.0
    for i in range(n_seg):
        (r0, z0), (r1, z1) = profile[i], profile[i + 1]
        if r0 <= 1e-12 and r1 <= 1e-12:
            continue  # along the axis: nothing to turn
        n0, n1 = corner_normal(i, 0), corner_normal(i, 1)

        def ring(r, z, nn, v):
            return (np.column_stack([r * ca, r * sa, np.full(sectors + 1, z)]),
                    np.column_stack([nn[0] * ca, nn[0] * sa, np.full(sectors + 1, nn[1])]),
                    np.column_stack([u_row, np.full(sectors + 1, v)]))

        def pole(z, nn, v):
            # One corner per sector, its normal the profile's turned to the middle of that sector: at a pinch or
            # a cone's tip that leans the way the sector's face does, where a plain +Z or -Z would not.
            return (np.tile([0.0, 0.0, z], (sectors, 1)),
                    np.column_stack([nn[0] * np.cos(mid), nn[0] * np.sin(mid), np.full(sectors, nn[1])]),
                    np.column_stack([u_mid, np.full(sectors, v)]))

        if r0 <= 1e-12:  # from a pole out to a ring
            parts = [pole(z0, n0, v_at[i]), ring(r1, z1, n1, v_at[i + 1])]
            tris = [(base + j, base + sectors + j + 1, base + sectors + j) for j in range(sectors)]
        elif r1 <= 1e-12:  # from a ring in to a pole
            parts = [ring(r0, z0, n0, v_at[i]), pole(z1, n1, v_at[i + 1])]
            tris = [(base + j, base + j + 1, base + sectors + 1 + j) for j in range(sectors)]
        else:
            parts = [ring(r0, z0, n0, v_at[i]), ring(r1, z1, n1, v_at[i + 1])]
            up = base + sectors + 1
            tris = [t for j in range(sectors) for t in ((base + j, base + j + 1, up + j + 1), (base + j, up + j + 1, up + j))]
        for p, nn, tt in parts:
            pos.append(p)
            nrm.append(nn)
            uv.append(tt)
            base += len(p)
        idx.append(np.array(tris, dtype=np.int64))

    if full and not is_closed:  # flat caps on the ends that are off the axis
        circle = np.column_stack([ca[:-1], sa[:-1]])
        for r, z, up in ((profile[0, 0], profile[0, 1], False), (profile[-1, 0], profile[-1, 1], True)):
            if r > 1e-12:
                p, nn, tt, tris = _cap(r * circle, float(z), up, base)
                pos.append(p)
                nrm.append(nn)
                uv.append(tt)
                idx.append(tris)
                base += len(p)
    elif not full:  # flat sides where the turn starts and ends, a piece at a time between the axis's touches
        lo, hi = loop.min(axis=0), loop.max(axis=0)
        c, s = float(ca[-1]), float(sa[-1])
        for piece in pieces:
            tris = _ear_clip(piece)
            side_uv = (piece - lo) / np.where(hi - lo > 0, hi - lo, 1.0)
            for p, normal, faces in ((np.column_stack([piece[:, 0], np.zeros(len(piece)), piece[:, 1]]),
                                      (0.0, -1.0, 0.0), tris),
                                     (np.column_stack([piece[:, 0] * c, piece[:, 0] * s, piece[:, 1]]), (-s, c, 0.0),
                                      tris[:, ::-1])):
                pos.append(p)
                nrm.append(np.tile(normal, (len(piece), 1)))
                uv.append(side_uv)
                idx.append(faces + base)
                base += len(piece)

    mesh = Mesh(np.concatenate(pos), np.concatenate(nrm), np.concatenate(uv), np.concatenate(idx).astype(np.uint32))
    crease = params.get("crease_deg")
    if crease is not None:
        from greenware.draw.freeform import compute_normals_with_map

        # Weld coincident vertices (seam, caps, profile joints) for dihedral grouping, then preserve UV splits.
        _, first_idx, topology = np.unique(np.round(mesh.positions, 11), axis=0, return_index=True, return_inverse=True)
        welded_pos = mesh.positions[first_idx]
        _, normals, faces, _ = compute_normals_with_map(welded_pos, topology[mesh.indices], crease_deg=float(crease))
        corners = np.column_stack([mesh.indices.ravel(), faces.ravel()])
        render, lookup = np.unique(corners, axis=0, return_inverse=True)
        mesh = Mesh(mesh.positions[render[:, 0]], normals[render[:, 1]], mesh.uv0[render[:, 0]],
                    lookup.reshape(mesh.indices.shape).astype(np.uint32))
    return _to_axis(mesh, params.get("axis", "+z"))
