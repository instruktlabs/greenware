"""Break a closed solid in two, so that the pieces fit back together.

Experimental: names and results may change between releases.

`break_apart` makes a rough sheet across the solid and gives it to `cut` and `intersect`, so the pieces keep what those
keep. The two answers agree on where the sheet passes, but they divide the broken face into different triangles. So the
face is taken from the first piece, and turned over for the second.

Every number in the sheet comes from adding, multiplying, dividing and square roots, one value at a time, and from a
named stream's `random()`. Those give the same bits on every system. Sizes read from the solid are first rounded to
coarse steps, because a round shape's own corners can differ in their last bits. Where the sheet meets the solid is
manifold3d's work, as in any `cut`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from greenware._arrays import real, reals, whole
from greenware.errors import Fault, GreenwareError

if TYPE_CHECKING:
    from greenware.author.kinds import Shape

__all__ = ["BrokenPiece", "break_apart"]

MOST_FACETS = 64
JITTER = .2  # of a facet's width. From .25 two neighbours could trade places and fold the sheet
LEAST_GRAIN = .5  # the grain's share along the break's direction: 60 degrees away from it
ON_EDGE = 2e-6  # of the solid's size: how far from an edge a corner may lie and still be on it
TOO_THIN = "the break leaves a face too thin to draw, or parts that touch only along an edge"
NUDGE = "move at= by 0.001 m in the direction of along=, or choose another seed="


@dataclass(frozen=True)
class BrokenPiece:
    """One of the two pieces, as shapes for `Asset.part()`, in the frame of the solid they came from.

    `solid` is the closed piece, for a single material. `outside` and `broken` are the same triangles in two open
    shapes: what was already the solid's surface, and the broken face. Draw those two in place of `solid` to give the
    broken face a material of its own. `volume` is in cubic metres, to six figures.
    """

    solid: Shape
    outside: Shape
    broken: Shape
    volume: float


def break_apart(solid, *, at, along, rough, grain=None, facets=8, seed=0) -> tuple[BrokenPiece, BrokenPiece]:
    """Two closed pieces of a closed solid, whose broken faces are each other's exact reverse.

    - `at`: a point the break goes through. The break crosses the whole solid there, as a plane would.
    - `along`: the direction square to the break. The first piece lies behind it, and the second ahead.
    - `rough`: how far the broken face stands off that plane at most, either way, in metres. 0 breaks it flat.
    - `grain`: the direction the grain runs, for a break across long splinters. Without it the face is coarse and
      faceted, as in stone.
    - `facets`: about how many facets go across the widest side of the break, from 2 to 64.
    - `seed`: a whole number. Another one gives another break.

    Returns (the piece behind, the piece ahead). Both are drawn at full detail.
    """
    from greenware.author.kinds import Shape, mesh
    from greenware.readback import draw

    if not isinstance(solid, Shape):
        raise TypeError("break_apart() takes a shape such as box(...)")
    if _weighted(solid):
        raise Fault("break_apart() takes a solid without weights, and this mesh() has its own",
                    "break it first, then give weights= to a mesh() of each piece")
    at = reals(at, "break_apart at", (3,))
    w = _unit(along, "break_apart along")
    rough = real(rough, "break_apart rough", least=0)
    facets = whole(facets, "break_apart facets", 2, MOST_FACETS)
    lean = w
    if grain is not None:
        lean = _unit(grain, "break_apart grain")
        share = float(_dot(lean, w))
        if abs(share) < LEAST_GRAIN:
            raise Fault("break_apart grain= runs more than 60 degrees away from along=, so the splinters would lie in "
                        "the break", "leave out grain= for a split along the grain, or turn along= towards the grain")
        lean = lean / share  # one metre of this is one metre along the break's direction

    whole_solid, positions = _drawn(solid)
    depth = _dot(positions - at, w)
    low, high = float(depth.min()), float(depth.max())
    span = high - low
    if not low < 0 < high or min(-low, high) < ON_EDGE * span:
        digits = 4 - math.floor(math.log10(span))
        middle = np.round(at + w * (low + high) / 2, digits)
        low, high = round(low, digits), round(high, digits)
        raise Fault(f"the break misses the solid, which lies from {low + 0.0:.4g} m to {high + 0.0:.4g} m from at=, "
                    "measured along along=", f"move the break onto the solid: at={_place(middle)} is half way")
    if rough >= min(-low, high):
        raise Fault(f"the solid ends {min(-low, high):.4g} m from the break, and rough={rough:g} would run past that "
                    f"end", f"use rough={_short(min(-low, high) / 2)}, or move at= further from the end")
    base = mesh(positions, whole_solid.indices, normals=whole_solid.normals, uv0=whole_solid.uv0,
                colors=whole_solid.colors, values=whole_solid.values or None)

    def halves(rough):
        sheet = _sheet(positions, whole_solid.indices, at, w, lean, rough, grain is not None, facets, seed)
        pair = _halves(base, positions, whole_solid, sheet, at, w)
        try:
            return pair, sum(_bodies(np.concatenate([side.corners for side in piece])) for piece in pair)
        except Fault as e:
            raise Fault(TOO_THIN, NUDGE) from e

    def fits(rough) -> bool:
        try:
            return halves(rough)[1] == 2
        except Fault:
            return False

    pair, bodies = halves(rough)
    if bodies > 2:
        smoother = [float(_short(rough / 2 ** k)) for k in range(1, 8)] if rough else []
        less = next((x for x in smoother if fits(x)), None)
        if less is not None:
            raise Fault(f"rough={rough:g} breaks the solid into {bodies} pieces, not two",
                        f"use rough={less:g}, which leaves two, or move at= to where the solid is plainer")
        raise Fault(f"the break leaves {bodies} pieces, not two, and a smoother one would too: it crosses the solid in "
                    "more than one place", "move at= or turn along= so that it crosses once, or break that part of the "
                    "solid before you join() it to the rest")
    pieces = tuple(_piece(*piece, list(whole_solid.values), whole_solid.colors is not None) for piece in pair)
    try:
        for piece in pieces:
            draw(piece.solid)  # as the build will
    except GreenwareError as e:
        raise Fault(TOO_THIN, NUDGE) from e
    return pieces


def _weighted(shape) -> bool:
    return "weights" in (shape._binary or {}) or any(_weighted(s) for s in shape.operands)


def _dot(a, b):
    """Each row's dot product, one product at a time: a matrix product may round its last bit its own way."""
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _unit(value, label) -> np.ndarray:
    v = reals(value, label, (3,))
    most = np.abs(v).max()
    if not most > 0:
        raise ValueError(f"{label} must be a direction other than (0, 0, 0)")
    v = v / most
    return v / np.sqrt(_dot(v, v)) + 0.0


def _place(point) -> str:
    return "(" + ", ".join(f"{x + 0.0:.4g}" for x in point) + ")"


def _short(x: float) -> str:
    return f"{x:.2g}"


def _step(size: float, parts: int) -> float:
    """A power of two, at least 1/`parts` of a size. 1.37 keeps the change from one power to the next away from sizes
    people choose, where a last bit could decide it."""
    return 2.0 ** (math.frexp(1.37 * size)[1] - int(math.log2(parts)))


def _snapped(positions, like=None) -> np.ndarray:
    """Corners as 32-bit floats hold them. Close to zero those are finer than the solid can use, so take a fixed step,
    from the furthest corner here or in `like`: both pieces need the same one."""
    step = _step(float(np.abs(positions if like is None else like).max()), 2 ** 26)
    return np.rint(positions.astype(np.float32).astype(np.float64) / step) * step + 0.0


def _drawn(solid):
    """The solid as it is drawn, and its corners as both pieces will hold them."""
    from greenware.measure.proportions import enclosed_volume
    from greenware.readback import draw

    drawn = draw(solid)
    positions = _snapped(drawn.positions)
    try:
        enclosed_volume(positions, drawn.indices)
    except ValueError as e:
        raise Fault(f"break_apart() takes a closed solid: {e}",
                    "close the solid, or write an open sheet as a thin closed shape such as loft()") from None
    bodies = _bodies(positions[drawn.indices])
    if bodies != 1:
        raise Fault(f"break_apart() takes one solid, and this shape is {bodies} separate ones",
                    "break each of them on its own, or overlap them in the join()")
    return drawn, positions


# The sheet ---------------------------------------------------------------------------------------------------------

def _across(w) -> tuple[np.ndarray, np.ndarray]:
    """Two directions in the break's plane, square to each other: u x v is w."""
    axis = np.zeros(3)
    axis[int(np.argmin(np.round(np.abs(w), 6)))] = 1.0  # rounded, so that two equal shares do not swap
    u = _unit(np.cross(w, axis), "along")
    return u, np.cross(w, u) + 0.0


def _section(positions, triangles, at, w, lean, rough) -> np.ndarray:
    """The rectangle, as [[low, high], [low, high]] across the break, that holds the solid wherever the rough face can
    reach. Places are taken back along the grain to the plane."""
    u, v = _across(w)
    p = positions[triangles] - at
    q = np.roll(p, -1, axis=1)
    start, run = _dot(p, w), _dot(q, w) - _dot(p, w)
    rough = max(rough, ON_EDGE * float(np.ptp(start)))
    level = run == 0
    one, two = (np.divide(side - start, run, out=np.zeros_like(run), where=~level) for side in (-rough, rough))
    first = np.where(level, 0.0, np.maximum(np.minimum(one, two), 0))
    last = np.where(level, 1.0, np.minimum(np.maximum(one, two), 1))
    near = np.where(level, np.abs(start) <= rough, first <= last)
    out = []
    for axis in (u, v):
        slide = float(_dot(lean, axis))
        reach = np.stack([(_dot(p, axis) + t * (_dot(q, axis) - _dot(p, axis)) - slide * (start + t * run))[near]
                          for t in (first, last)])
        out.append((float(reach.min()), float(reach.max())))
    return np.array(out)


def _sheet(positions, triangles, at, w, lean, rough, splinters, facets, seed) -> np.ndarray:
    """A closed block ahead of the break. Its near side is the rough face, and its other sides clear the solid."""
    from greenware.author.streams import streams

    u, v = _across(w)
    section = _section(positions, triangles, at, w, lean, rough)
    everything = [(float(d.min()), float(d.max())) for d in (_dot(positions - at, axis) for axis in (u, v, w))]
    lines = []
    for (low, high), (least, most) in zip(section, everything):
        step = _step(high - low, 512)
        low, high = (np.rint(low / step) - 2) * step, (np.rint(high / step) + 2) * step
        step = _step(most - least + 16 * rough, 8)  # a corner can move twice `rough` sideways along the grain
        clear = (np.rint(min(low, least) / step) - 2) * step, (np.rint(max(high, most) / step) + 2) * step
        lines.append([clear[0], low, high, clear[1]])
    step = _step(everything[2][1], 8)
    far = (np.rint(everything[2][1] / step) + 2) * step
    widths = [b[2] - b[1] for b in lines]
    counts = [max(2, int(np.rint(facets * (x / max(widths))))) for x in widths] if rough else [0, 0]
    a, b = (np.concatenate([[c[0]], c[1] + (c[2] - c[1]) * (np.arange(n + 1) / n) if n else [], [c[3]]])
            for c, n in zip(lines, counts))
    a, b = np.meshgrid(a, b, indexing="ij")
    height = np.zeros(a.shape)
    pick = streams(seed)("break")
    if rough:
        inner = slice(2, -2), slice(2, -2)
        for grid, x, n in zip((a, b), widths, counts):
            grid[inner] += (pick.random(a.shape)[inner] * 2 - 1) * (JITTER * x / n)
        rise = pick.random((counts[0] + 1, counts[1] + 1)) * 2 - 1
        if splinters:  # each corner goes its own way, and most go far
            rise = np.sign(rise) * np.sqrt(np.abs(rise))
        else:  # neighbours rise together
            for _ in range(2):
                wide = np.concatenate([rise[:1], rise, rise[-1:]])
                rise = ((wide[:-2] + wide[2:]) * .5 + rise).T
        height[1:-1, 1:-1] = rise * (rough / np.abs(rise).max())
    top = (at + a[..., None] * u + b[..., None] * v + height[..., None] * lean).reshape(-1, 3)
    n, m = a.shape
    i, j = (x.ravel() for x in np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij"))
    p00, p10 = i * m + j, (i + 1) * m + j
    p01, p11 = p00 + 1, p10 + 1
    turn = (pick.random(len(i)) < .5)[:, None]
    near = np.stack([np.where(turn, np.column_stack([p00, p11, p10]), np.column_stack([p00, p01, p10])),
                     np.where(turn, np.column_stack([p00, p01, p11]), np.column_stack([p10, p01, p11]))], axis=1)
    rim = np.concatenate([np.arange(n - 1) * m, (n - 1) * m + np.arange(m - 1), np.arange(n - 1, 0, -1) * m + m - 1,
                          np.arange(m - 1, 0, -1)])
    back = top[rim] + (far - _dot(top[rim] - at, w))[:, None] * w
    k = len(rim)
    low, high, after = rim, len(top) + np.arange(k), np.roll(np.arange(k), -1)
    points = np.concatenate([top, back, [at + far * w]])
    walls = np.concatenate([np.column_stack([low, low[after], high[after]]), np.column_stack([low, high[after], high]),
                            np.column_stack([np.full(k, len(points) - 1), high, high[after]])])
    return _snapped(points)[np.concatenate([near.reshape(-1, 3), walls])]


# The pieces --------------------------------------------------------------------------------------------------------

@dataclass
class _Side:
    """Some of a piece's triangles. `rows` holds each corner's place, then its normal, UVs, values and colours."""

    rows: np.ndarray
    triangles: np.ndarray

    @property
    def corners(self) -> np.ndarray:
        return self.rows[self.triangles, :3]

    def split(self, start, end, place) -> None:
        """Put a corner on the border edge that runs from `start` to `end`, in the one triangle that has it."""
        corners = self.corners
        here = (corners == start).all(axis=2) & (np.roll(corners, -1, axis=1) == end).all(axis=2)
        row, k = (int(x[0]) for x in np.nonzero(here))
        a, b, c = (int(self.triangles[row, (k + i) % 3]) for i in range(3))
        edge = end - start
        t = float(_dot(place - start, edge) / _dot(edge, edge))
        new = self.rows[a] + t * (self.rows[b] - self.rows[a])
        new[:3] = place
        self.rows = np.vstack([self.rows, new])
        d = len(self.rows) - 1
        self.triangles = np.concatenate([self.triangles[:row], [[a, d, c], [d, b, c]], self.triangles[row + 1:]])


def _border(side: _Side) -> list[tuple[bytes, bytes]]:
    """The edges one triangle alone has, each as it runs, in the order of the triangles."""
    corners = side.corners
    names = [[x.tobytes() for x in t] for t in corners]
    edges = [(t[k], t[(k + 1) % 3]) for t in names for k in range(3)]
    have = set(edges)
    return [e for e in edges if e[::-1] not in have]


def _halves(base, positions, drawn, sheet, at, w):
    """Both pieces, each as (its outside, its broken face)."""
    from greenware.author.kinds import cut, intersect, mesh
    from greenware.geom.ops import box_project_uv
    from greenware.readback import draw

    mark = "broken"
    while mark in drawn.values:
        mark += "_"
    across = np.cross(sheet[:, 1] - sheet[:, 0], sheet[:, 2] - sheet[:, 0])
    flat = across / np.sqrt(_dot(across, across))[:, None]
    count = 3 * len(sheet)
    block = mesh(sheet.reshape(-1, 3), np.arange(count).reshape(-1, 3), normals=np.repeat(flat, 3, axis=0),
                 uv0=np.zeros((count, 2)), values={mark: np.ones(count)})
    sides = []
    for op in (cut, intersect):
        try:
            out = draw(op(base, block))
        except GreenwareError as e:
            raise Fault(TOO_THIN, NUDGE) from e
        columns = [_snapped(out.positions, positions), out.normals, out.uv0]
        columns += [out.values.get(name, np.zeros(len(out.positions)))[:, None] for name in drawn.values]
        if drawn.colors is not None:
            columns.append(out.colors if out.colors is not None else np.ones((len(out.positions), 4)))
        rows = np.column_stack(columns)
        broken = out.values[mark][out.indices].sum(axis=1) > 1.5
        for part in (~broken, broken):
            used, triangles = np.unique(out.indices[part], return_inverse=True)
            sides.append(_Side(rows[used], triangles.reshape(-1, 3)))
    behind, face, ahead, _ = sides
    _match(behind, face, ahead)
    axes = (*_across(w), w)
    place, normal = (np.column_stack([_dot(x, axis) for axis in axes])
                     for x in (face.rows[:, :3] - at, face.rows[:, 3:6]))
    face.rows[:, 6:8] = box_project_uv(place, normal)
    other = _Side(face.rows.copy(), face.triangles[:, ::-1].copy())
    other.rows[:, 3:6] = 0.0 - other.rows[:, 3:6]
    return (behind, face), (ahead, other)


def _match(behind: _Side, face: _Side, ahead: _Side) -> None:
    """Make the broken face's border and the other piece's the same. `cut` and `intersect` each leave out corners that
    lie on a straight edge, and not always the same ones."""
    def place(name):
        return np.frombuffer(name)

    size = float(np.ptp(behind.corners.reshape(-1, 3), axis=0).max())
    for _ in range(len(face.rows) + len(ahead.rows)):
        ours, theirs = _border(face), _border(ahead)
        if set(ours) == set(theirs):
            return
        mine, other = {a for a, _ in ours}, {a for a, _ in theirs}
        missing = next(((a, ours, theirs, True) for a, _ in theirs if a not in mine), None) or next(
            ((a, theirs, ours, False) for a, _ in ours if a not in other), None)
        if missing is None:
            break
        name, edges, full, in_face = missing
        known, point, best = set(full), place(name), None
        for a, b in edges:
            if (a, b) in known:
                continue
            start, edge = place(a), place(b) - place(a)
            t = float(_dot(point - start, edge) / _dot(edge, edge))
            gap = point - start - t * edge
            gap = float(_dot(gap, gap))
            if 0 < t < 1 and gap <= (ON_EDGE * size) ** 2 and (best is None or gap < best[0]):
                best = gap, a, b
        if best is None:
            break
        _, a, b = best
        if in_face:
            face.split(place(a), place(b), point)
            behind.split(place(b), place(a), point)
        else:
            ahead.split(place(a), place(b), point)
    raise Fault("the two broken faces do not meet all the way round. One of the solid's own faces may lie in the "
                "break", NUDGE)


def _bodies(corners) -> int:
    """How many separate solids a closed surface holds. A hollow's wall faces inwards and adds none."""
    from greenware.draw.orient import _coherent_shells, _edge_neighbours

    _, ids = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
    peer, same = _edge_neighbours(ids.reshape(-1, 3))
    _, shells = _coherent_shells(peer.reshape(-1, 3) // 3, same.reshape(-1, 3))
    return sum(_volume(corners[shell]) > 0 for shell in shells)


def _volume(corners) -> float:
    p = corners - corners[0, 0]
    return float(_dot(p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6)


def _piece(outside: _Side, broken: _Side, names: list[str], coloured: bool) -> BrokenPiece:
    from greenware.author.kinds import mesh

    def shape(rows, triangles, plain=False):
        values = None if plain else {name: rows[:, 8 + i] for i, name in enumerate(names)}
        colors = np.clip(rows[:, 8 + len(names):], 0, 1) if coloured and not plain else None
        return mesh(rows[:, :3], triangles, normals=rows[:, 3:6], uv0=rows[:, 6:8], values=values, colors=colors)

    rows = np.concatenate([outside.rows, broken.rows])
    triangles = np.concatenate([outside.triangles, broken.triangles + len(outside.rows)])
    return BrokenPiece(shape(rows, triangles), shape(outside.rows, outside.triangles),
                       shape(broken.rows, broken.triangles, plain=True),
                       float(f"{_volume(rows[triangles, :3]):.6g}"))
