"""A few simple contact shapes for a part that one box or capsule does not follow: a bent handle, a flat plate.

Experimental: names and results may change between releases. So to keep a build the same after an upgrade, print the
pieces once and write their numbers in your program.

Each function gives a list of pieces. A piece holds the shape=, at= and turn= that `asset.collider` takes, so
`asset.collider(**piece, name="handle_0")` places it. Lengths are in metres. Nothing here is called in a build.
"""
from __future__ import annotations

import math

import numpy as np

from greenware._arrays import real, reals

__all__ = ["fill_outline", "fit_boxes", "fit_capsules"]

HAIR = 1e-6  # a strip of the plate narrower than twice this is only rounding
LEAST = .001  # asset.collider refuses anything thinner
POINTS = 500  # a path's points: every pair of them is tried as the ends of a piece
PIECES = 64  # boxes in one plate
CELLS = 96  # cells along a plate's longer side, where its boxes are first looked for
DIRECTIONS = 8  # ways a plate's boxes may be turned: along its longest edges


def _path(path, closed: bool) -> np.ndarray:
    if not isinstance(closed, bool):
        raise ValueError("closed must be True or False")
    p = reals(path, "path", (None, 3))
    if closed and len(p) > 3 and np.linalg.norm(p[-1] - p[0]) < 1e-9:
        p = p[:-1]
    if len(p) < (3 if closed else 2):
        raise ValueError(f"path needs {3 if closed else 2} or more points, got {len(p)}")
    if len(p) > POINTS:
        raise ValueError(f"path has {len(p)} points, and {POINTS} is the most. Leave some out")
    steps = np.linalg.norm(np.diff(np.vstack((p, p[:1])) if closed else p, axis=0), axis=1)
    if steps.min() < 1e-9:
        k = int(steps.argmin())
        raise ValueError(f"path points {k} and {(k + 1) % len(p)} are in the same place. Leave one out")
    return p


def _each(value, label: str, count: int, width: int, closed: bool) -> np.ndarray:
    """A size for every path point, from one for them all or one each."""
    each = reals(value, label)
    if each.size == width and each.ndim < 2:
        each = np.tile(each.reshape(1, width), (count, 1))
    elif each.shape not in ((count, width), (count,) if width == 1 else ()):
        raise ValueError(f"{label} needs one size, or one for each of the {count} path points, got shape {each.shape}")
    each = each.reshape(count, width)
    return np.vstack((each, each[:1])) if closed else each


def _fewest(cost) -> list[tuple[int, int]]:
    """The fewest pieces from the first point to the last, and of those the ones that stray least. `cost[i, j]` is how
    far a piece from point i to point j strays, and infinite where it may not be used."""
    n = len(cost)
    count, worst, came = np.full(n, n), np.full(n, np.inf), np.zeros(n, int)
    count[0], worst[0] = 0, 0
    for j in range(1, n):
        i = np.flatnonzero(np.isfinite(cost[:j, j]) & (count[:j] < n))
        if len(i):
            i = i[count[i] == count[i].min()]
            strays = np.maximum(worst[i], cost[i, j]).round(9)  # so that a tie is one on every system
            k = int(strays.argmin())
            count[j], worst[j], came[j] = count[i[k]] + 1, strays[k], i[k]
    if count[-1] == n:
        return []
    out, j = [], n - 1
    while j:
        out.append((int(came[j]), j))
        j = int(came[j])
    return out[::-1]


def _piece(shape, at, turn) -> dict:
    return {"shape": shape, "at": tuple(round(float(x), 6) + 0. for x in at),
            "turn": tuple(round(float(x), 6) + 0. for x in turn)}


def _size(x) -> float:
    return max(LEAST, round(float(x), 6))


def fit_capsules(path, radius, *, within, closed=False, round_ends=False) -> list[dict]:
    """The fewest capsules along a round part that bends, such as a handle, a hose or a horn.

    `path` is the line through its middle, as sweep() takes it, and `radius` its radius: one number, or one for each
    point. At every point of the path, the distance to the nearest capsule's own line and the difference between the
    two radii together come to at most `within`. Each capsule runs from one point of the path to another, so give a
    curve enough points, and none is left out without need: no choice of points gives fewer. A `closed` path starts
    at its first point.

    The tips stop at the path's two ends, inside a part that ends flat. With `round_ends=True` they pass them by the
    radius, as a capsule's own do. A part that narrows suddenly is better fitted a stretch at a time, since the round
    end of each capsule runs on into the next.
    """
    from greenware.author import capsule

    p = _path(path, closed)
    within = real(within, "within", above=0)
    if not isinstance(round_ends, bool):
        raise ValueError("round_ends must be True or False")
    r = _each(radius, "radius", len(p), 1, closed)[:, 0]
    if r.min() < LEAST / 2:
        raise ValueError(f"radius must be {LEAST / 2} or more everywhere, as asset.collider() needs, got {r.min():g}")
    p = np.vstack((p, p[:1])) if closed else p
    n = len(p)
    cost, fitted = np.full((n, n), np.inf), np.zeros((n, n))
    for i in range(n - 1):
        line, points = p[i + 1:] - p[i], p[i:] - p[i]
        size = (line ** 2).sum(axis=1)
        t = np.clip(line @ points.T / np.maximum(size, 1e-300)[:, None], 0, 1)
        off = np.linalg.norm(points[None] - t[..., None] * line[:, None], axis=2)
        past = np.arange(i, n)[None] > np.arange(i + 1, n)[:, None]  # points beyond the piece's own end
        high, low = np.where(past, -np.inf, r[i:] + off).max(axis=1), np.where(past, np.inf, r[i:] - off).min(axis=1)
        fitted[i, i + 1:] = np.maximum((high + low) / 2, LEAST / 2)
        cost[i, i + 1:] = (high - low) / 2
    cost[cost > within + 1e-9] = np.inf
    step = np.flatnonzero(np.isinf(cost[np.arange(n - 1), np.arange(1, n)]))
    if len(step):
        k = int(step[0])
        raise ValueError(f"radius changes by {abs(r[k + 1] - r[k]):g} between path points {k} and "
                         f"{(k + 1) % (n - closed)}, more than twice within. Add points between them, or fit each side "
                         "on its own")
    flat = not closed and not round_ends
    if flat:  # a tip that stops at the end of the path needs room for the round end behind it
        length = np.linalg.norm(p[None] - p[:, None], axis=2) + 1e-9
        cost[0, :-1][length[0, :-1] < fitted[0, :-1]] = np.inf
        cost[1:, -1][length[1:, -1] < fitted[1:, -1]] = np.inf
        if length[0, -1] < 2 * fitted[0, -1]:
            cost[0, -1] = np.inf
    pieces = _fewest(cost)
    if not pieces:
        raise ValueError("the path is too short, or turns too soon at an end, for a round end that stops there. Give "
                         "round_ends=True to let it pass the end, raise within, or use fit_boxes()")
    out = []
    for i, j in pieces:
        size = round(float(fitted[i, j]), 6)
        way = p[j] - p[i]
        length = float(np.linalg.norm(way))
        way = way / length if length > 0 else np.array([0., 0., 1.])
        tips = [0. if flat and k in (0, n - 1) else size for k in (i, j)]  # how far each tip passes its point
        turn = 0., math.atan2(math.hypot(way[0], way[1]), way[2]), math.atan2(way[1], way[0])
        out.append(_piece(capsule(size, max(2 * size, round(length + sum(tips), 6))), p[i] - way * tips[0],
                          np.degrees(turn)))
    return out


def fit_boxes(path, size, *, within, up=None, closed=False) -> list[dict]:
    """The fewest boxes along a bent bar, such as a bent strap, a curb or an arch.

    `path`, `up` and `closed` are as sweep() takes them, and so is `size`, the bar's (width, height): one pair, or one
    for each point. At every point of the path, the four corners that sweep() draws are at most `within` from the long
    edges of a box. Each box runs from one point of the path to another, and no choice of points gives fewer. Where two
    meet at a bend, both run on until their outer edges meet.
    """
    from greenware.author import box
    from greenware.draw.curved import _frames
    from greenware.geom.ops import _matrix_to_turn_deg

    p = _path(path, closed)
    within = real(within, "within", above=0)
    half = _each(size, "size", len(p), 2, closed) / 2
    if half.min() < LEAST / 2:
        raise ValueError(f"size must be {LEAST} or more everywhere, as asset.collider() needs, got {2 * half.min():g}")
    along, across, over = _frames(p, closed, kind="fit_boxes", up=up)[:3]
    if closed:
        p, along, across, over = (np.vstack((v, v[:1])) for v in (p, along, across, over))
    n = len(p)
    sides = half[:, None] * [[1, 1], [1, -1], [-1, 1], [-1, -1]]
    corners = sides[..., :1] * across[:, None] + sides[..., 1:] * over[:, None]
    # sweep() mitres each bend: it stretches the section there, so that the bar keeps its width along each side.
    run = np.diff(p, axis=0)
    run /= np.linalg.norm(run, axis=1)[:, None]
    into = np.vstack((run[-1:] if closed else run[:1], run))
    bend = into - along * (along * into).sum(axis=1, keepdims=True)
    size = np.linalg.norm(bend, axis=1, keepdims=True)
    bend = np.divide(bend, size, out=np.zeros_like(bend), where=size > 1e-12)
    stretch = 1 / (along * into).sum(axis=1) - 1
    corners = p[:, None] + corners + np.einsum("ikx,ix,i,iy->iky", corners, bend, stretch, bend)
    cost, fitted = np.full((n, n), np.inf), np.zeros((n, n, 2))
    turned = np.zeros((n, n, 3, 3))
    for i in range(n - 1):
        way = p[i + 1:] - p[i]
        length = np.linalg.norm(way, axis=1, keepdims=True)
        way = np.divide(way, length, out=np.zeros_like(way), where=length > 0)
        x = across[i] + across[i + 1:]
        x = x - (x * way).sum(axis=1, keepdims=True) * way
        size_x = np.linalg.norm(x, axis=1, keepdims=True)
        usable = (length[:, 0] > 0) & (size_x[:, 0] > 1e-6)
        x = np.divide(x, size_x, out=np.zeros_like(x), where=size_x > 1e-6)
        y = np.cross(way, x)
        past = np.arange(i, n)[None] > np.arange(i + 1, n)[:, None]
        off = corners[i:] - p[i]
        seen = [np.abs(np.einsum("jx,kcx->jkc", axis, off)) for axis in (x, y)]
        for k, v in enumerate(seen):
            high, low = np.where(past[..., None], -np.inf, v), np.where(past[..., None], np.inf, v)
            fitted[i, i + 1:, k] = (high.max(axis=(1, 2)) + low.min(axis=(1, 2))) / 2
        strays = np.hypot(*(v - fitted[i, i + 1:, k, None, None] for k, v in enumerate(seen)))
        cost[i, i + 1:] = np.where(usable, np.where(past[..., None], 0, strays).max(axis=(1, 2)), np.inf)
        turned[i, i + 1:] = np.stack((x, y, way), axis=2)
    cost[cost > within + 1e-9] = np.inf
    pieces = _fewest(cost)
    if not pieces:
        step = np.flatnonzero(np.isinf(cost[np.arange(n - 1), np.arange(1, n)]))
        k = int(step[0]) if len(step) else 0
        raise ValueError(f"no box follows the bar from path point {k} to {(k + 1) % (n - closed)} within {within:g}: "
                         "it turns or changes size there. Add points between them, or raise within")
    out = []
    for at, (i, j) in enumerate(pieces):
        frame, (w, h) = turned[i, j], fitted[i, j]
        past = [0., 0.]
        for end, other in ((0, at - 1), (1, at + 1)):
            if closed or 0 <= other < len(pieces):
                i2, j2 = pieces[other % len(pieces)]
                bend = turned[i2, j2][:, 2] - frame[:, 2]
                chord = float(np.linalg.norm(bend))
                if chord > 1e-9:  # two unit directions this far apart are 2 asin(chord / 2) apart
                    side = bend @ frame[:, :2]
                    reach = np.abs(side) @ (w, h) / max(float(np.linalg.norm(side)), 1e-12)
                    past[end] = reach * math.tan(min(math.asin(min(1., chord / 2)), math.pi / 4))
        length = float(np.linalg.norm(p[j] - p[i]))
        middle = (p[i] + p[j]) / 2 + frame[:, 2] * (past[1] - past[0]) / 2
        shape = box(_size(2 * w), _size(2 * h), _size(length + sum(past)))
        out.append(_piece(shape, middle, _matrix_to_turn_deg(frame)))
    return out


def _directions(outline) -> list[float]:
    """The ways the outline's longest edges run, in degrees from 0 up to 90."""
    step = np.roll(outline, -1, axis=0) - outline
    way = np.degrees(np.arctan2(step[:, 1], step[:, 0])).round(5) % 90
    ways, which = np.unique(way, return_inverse=True)
    total = np.bincount(which.reshape(-1), np.linalg.norm(step, axis=1)).round(6)
    return ways[np.argsort(-total, kind="stable")][:DIRECTIONS].tolist()


def _best_cells(room, need):
    """The block of cells, all in `room`, that holds the most of `need`: how much, and its rows and columns."""
    best = 0, None
    for top in range(len(room)):
        free = np.logical_and.accumulate(room[top:], axis=0)
        held = np.cumsum(np.cumsum(need[top:], axis=0), axis=1)
        before = np.maximum.accumulate(np.where(free, 0, held), axis=1)  # what lies before the run a cell is in
        run = np.where(free, held - before, 0)
        most = int(run.max())
        if most > best[0]:
            row, right = np.unravel_index(run.argmax(), run.shape)
            blocked = np.flatnonzero(~free[row, :right])
            left = int(blocked[-1]) + 1 if len(blocked) else 0
            free_on = np.flatnonzero(~free[row, right:])
            right = right + int(free_on[0]) if len(free_on) else free.shape[1]
            best = most, (top, top + int(row) + 1, left, int(right))
    return best


def fill_outline(outline, thickness, *, within, axis="+z") -> list[dict]:
    """A few boxes that fill a flat part, such as an L-shaped bracket or a round table top.

    `outline` is the part's (x, y) outline in order, without holes. The part runs `thickness` metres from it along
    `axis`, as loft([outline], thickness, axis=axis) draws it. No box reaches more than `within` outside the outline,
    and no spot of the part is farther than `within` from a box. It takes the box that fills most of what is left, again
    and again, so there are few boxes, though not always the fewest there could be.
    """
    import shapely
    from shapely.affinity import rotate

    from greenware.author import box
    from greenware.author.kinds import AXES
    from greenware.draw.kinds import axis_frame
    from greenware.draw.mesh import rotation
    from greenware.geom.ops import _matrix_to_turn_deg

    q = reals(outline, "outline", (None, 2))
    thickness = real(thickness, "thickness", least=LEAST)
    within = real(within, "within", above=0)
    if axis not in AXES:
        raise ValueError(f"axis must be one of {', '.join(AXES)}, got {axis!r}")
    plate = shapely.Polygon(q) if len(q) > 2 else None
    if plate is None or not plate.is_valid or plate.area <= 0:
        raise ValueError("outline must be three or more points that go round an area once, without crossing themselves")
    room = plate.buffer(within)
    ways = [(way, *(rotate(shape, -way, origin=(0, 0)) for shape in (plate, room)))
            for way in _directions(q)]
    need, rows = plate, []
    while True:
        need = shapely.MultiPolygon([g for g in getattr(need, "geoms", [need])
                                     if g.geom_type == "Polygon" and not g.buffer(-HAIR).is_empty])
        if need.is_empty:
            break
        if len(rows) == PIECES:
            raise ValueError(f"this outline needs more than {PIECES} boxes to stay within {within:g}. Raise within, or "
                             "split the outline")
        best = None
        for way, flat, space in ways:
            left = rotate(need, -way, origin=(0, 0))
            low, high = np.reshape(space.bounds, (2, 2))
            cell = max(float((high - low).max()) / CELLS, within / 2)
            count = np.maximum(np.ceil((high - low) / cell).astype(int), 1)
            x, y = (np.linspace(low[k], high[k], count[k] + 1) for k in (0, 1))
            inside = shapely.contains_xy(space, *np.meshgrid(x, y))
            free = inside[:-1, :-1] & inside[1:, :-1] & inside[:-1, 1:] & inside[1:, 1:]
            held = shapely.contains_xy(left, *np.meshgrid((x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2))
            most, cells = _best_cells(free, held & free)
            area = round(float(most * (x[1] - x[0]) * (y[1] - y[0])), 9)
            if cells is not None and (best is None or area > best[0]):
                top, bottom, first, last = cells
                best = area, way, flat, space, 2 * max(cell, within), [x[first], y[top], x[last], y[bottom]]
        if best is None:  # what is left is smaller than a cell: start from a spot in it
            way, flat, space = ways[0]
            spot = rotate(need, -way, origin=(0, 0)).representative_point()
            sides = [spot.x - within / 2, spot.y - within / 2, spot.x + within / 2, spot.y + within / 2]
            best = 0., way, flat, space, 2 * max(cell, within), sides
        _, way, flat, space, reach, sides = best
        sides = _grown(sides, flat, space, reach)
        rows.append((way, sides))
        need = need.difference(rotate(shapely.box(*sides), way, origin=(0, 0)).buffer(within))
    return [_piece(*_plate_box(way, sides, thickness, axis_frame(axis), rotation, box, _matrix_to_turn_deg))
            for way, sides in _trimmed(_needed(rows, plate, within), plate)]


def _grown(sides, flat, space, reach) -> list[float]:
    """The box with each side pushed out as far as there is room, then drawn back to the part's own edge."""
    import shapely

    sides = [float(v) for v in sides]
    for _ in range(2):  # a side drawn back can free another to grow
        for k, way in enumerate((-1, -1, 1, 1)):
            low, high = 0., reach
            for _ in range(20):
                tried = list(sides)
                tried[k] += way * (low + high) / 2
                low, high = ((low + high) / 2, high) if space.contains(shapely.box(*tried)) else (low, (low + high) / 2)
            sides[k] += way * low
        held = shapely.box(*sides).intersection(flat).bounds
        sides = [max(a, b) if k < 2 else min(a, b) for k, (a, b) in enumerate(zip(sides, held))]
    return sides


def _needed(rows, plate, within) -> list:
    """The boxes, without those that the others make up for, the smallest looked at first."""
    import shapely
    from shapely.affinity import rotate

    covers = [rotate(shapely.box(*sides), way, origin=(0, 0)).buffer(within) for way, sides in rows]
    kept = list(range(len(rows)))
    for k in sorted(kept, key=lambda k: (round(covers[k].area, 9), -k)):
        others = [covers[i] for i in kept if i != k]
        if others and plate.difference(shapely.union_all(others)).buffer(-HAIR).is_empty:
            kept.remove(k)
    return [rows[k] for k in kept]


def _trimmed(rows, plate) -> list:
    """The boxes, with a strip along a side taken off where most of it lies outside the plate and the other boxes fill
    the rest."""
    import shapely
    from shapely.affinity import rotate

    rows = list(rows)
    for at, (way, sides) in enumerate(rows):
        others = [rotate(shapely.box(*b), turn, origin=(0, 0)) for k, (turn, b) in enumerate(rows) if k != at]
        own = plate.difference(shapely.union_all(others))
        flat, own = (rotate(shape, -way, origin=(0, 0)) for shape in (plate, own))
        sides = list(sides)
        for k in range(4):
            held = shapely.box(*sides).intersection(own).buffer(-HAIR)
            if held.is_empty:
                break
            edge = held.bounds[k] + (HAIR if k > 1 else -HAIR)
            strip = list(sides)
            strip[(k + 2) % 4] = edge
            strip = shapely.box(*strip)
            if strip.difference(flat).area > strip.area / 2:
                sides[k] = edge
        rows[at] = way, sides
    return rows


def _plate_box(way, sides, thickness, frame, rotation, box, turn_of):
    x0, y0, x1, y1 = sides
    turned = rotation((0, 0, way))
    middle = turned @ [(x0 + x1) / 2, (y0 + y1) / 2, thickness / 2]
    return box(_size(x1 - x0), _size(y1 - y0), _size(thickness)), frame @ middle, turn_of(frame @ turned)
