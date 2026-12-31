"""Where each vertex goes as one level becomes the next: _NEXT_POSITION, _NEXT_NORMAL and _NEXT_TEXCOORD_0.

With `levels(..., blend=True)`, every level before the last (or before a crossed card) records each vertex's place,
normal and texture coordinate at the moment the next level takes over. All three are read from one spot on the next
level's surface. Every level uses the same texture layout, so the texture stays where it is while the corners slide.

- `simplify()`: the corner it closes into. Each level is then reduced from the one before, so the finished blend is
  the next level triangle for triangle (levels/collapse.py).
- `"keep"` on round and growing shapes (`sphere`, `ellipsoid`, `capsule`, `cylinder`, `revolve`, `stem`, `tube`,
  `ribbon`): the same place around and along the coarser drawing.
- The same triangles at both levels (`box`, `panel`, `loft`, an unreduced `mesh`): the same vertex.
- Other parts (`sweep`, a rounded `box`, `bevel`, Booleans, a `block` box): the closest point of the next level's
  surface. This one is not exact, and the sidecar says how far off it is.
- A part the next level leaves out closes into one point on the surface it sits on. One that `replaces()` swaps for
  a stand-in closes onto the stand-in.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from greenware.record.schema import PartsRecord, SimplifyRecord


@dataclass
class _Piece:
    """One part at one level. `uv` is the shape's own, which says where a vertex is around and along it. `tex` is
    where the texture lies, after any packing."""
    pos: np.ndarray
    nrm: np.ndarray
    uv: np.ndarray
    tex: np.ndarray
    faces: np.ndarray
    next_pos: np.ndarray | None = None
    next_nrm: np.ndarray | None = None
    next_tex: np.ndarray | None = None


@dataclass
class _Spots:
    """A spot on the next level's surface for each vertex: a weighted mean of some of its vertices."""
    rows: np.ndarray  # (n, k)
    share: np.ndarray  # (n, k)

    def of(self, values: np.ndarray) -> np.ndarray:
        return (values[self.rows] * self.share[..., None]).sum(axis=1)


def _corners(rows: np.ndarray) -> _Spots:
    return _Spots(np.repeat(rows[:, None], 3, axis=1), np.tile([1., 0., 0.], (len(rows), 1)))


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    size = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(size > 1e-12, v / np.maximum(size, 1e-12), fallback)


def _pieces(level, *, allocate: bool) -> dict[int, _Piece]:
    """Split each material batch back at original part boundaries, optionally with room for the next level's."""
    parts: dict[int, _Piece] = {}
    for prim in level.primitives:
        mesh = prim.mesh
        if allocate:
            mesh.next_positions, mesh.next_normals = mesh.positions.copy(), mesh.normals.copy()
            mesh.next_uv0 = mesh.uv0.copy()
        ids = mesh.values["part"].astype(np.int64)
        starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
        edges = np.searchsorted(ids[mesh.indices[:, 0]], ids[starts[:-1]])
        for lo, hi, f, g in zip(starts, starts[1:], edges, np.r_[edges[1:], len(mesh.indices)]):
            pid = int(ids[lo])
            tex = mesh.uv0[lo:hi]
            parts[pid] = _Piece(
                mesh.positions[lo:hi], mesh.normals[lo:hi], level.blend_uv.get(pid, level.ribbon_uv.get(pid, tex)), tex,
                mesh.indices[f:g] - lo,
                *((mesh.next_positions[lo:hi], mesh.next_normals[lo:hi], mesh.next_uv0[lo:hi]) if allocate else ()))
    return parts


def _closest(far: _Piece, points: np.ndarray) -> _Spots:
    from greenware.measure.inside import Near

    at, share = Near(far.pos[far.faces])(points)
    return _Spots(far.faces[at], share)


def _coincident(points: np.ndarray, spots: np.ndarray, reach: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Every (spot, point) pair within `reach` of each other, in order of spot."""
    size = 4 * reach  # a point within reach of a spot is in one of the eight cells round it
    steps = np.array([73856093, 19349663, 83492791], dtype=np.int64)
    keys = np.rint(points / size).astype(np.int64) @ steps
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    low = np.floor(spots / size).astype(np.int64)
    found = []
    for corner in np.ndindex(2, 2, 2):
        want = (low + corner) @ steps
        first, last = np.searchsorted(keys, want), np.searchsorted(keys, want, side="right")
        many = last - first
        spot = np.repeat(np.arange(len(spots)), many)
        point = order[np.repeat(first - np.r_[0, np.cumsum(many)[:-1]], many) + np.arange(len(spot))]
        near = np.linalg.norm(points[point] - spots[spot], axis=1) <= reach
        found.append(np.column_stack([spot[near], point[near]]))
    pairs = np.unique(np.concatenate(found), axis=0)
    return pairs[:, 0], pairs[:, 1]


def _at(near: _Piece, far: _Piece, points: np.ndarray, who: np.ndarray | None = None) -> _Spots:
    """The vertex of `far` at each point, for the vertices `who` of `near`. A crease has several there: take the one
    with the nearest normal, and across a texture seam the one with the nearest coordinate. A point that is at no
    vertex takes the closest spot of the surface."""
    who = np.arange(len(near.pos)) if who is None else who
    spot, point = _coincident(far.pos, points)
    alike = np.round(np.einsum("ij,ij->i", far.nrm[point], near.nrm[who[spot]]), 3)
    apart = np.round(np.linalg.norm(far.uv[point] - near.uv[who[spot]], axis=1), 6)
    order = np.lexsort((point, apart, -alike, spot))
    chosen, first = np.unique(spot[order], return_index=True)
    out = _closest(far, points) if len(chosen) < len(points) else _corners(np.zeros(len(points), np.int64))
    out.rows[chosen], out.share[chosen] = point[order[first], None], (1., 0., 0.)
    return out


def _ribbon(near: _Piece, far: _Piece) -> _Spots:
    """Along both edges of `far` by V, then across by U, as level_slide does."""
    u, v = far.uv.T
    order = np.lexsort((u, v))
    steps, first = np.unique(v[order], return_index=True)
    left, right = order[first], order[np.r_[first[1:] - 1, len(order) - 1]]
    here = np.clip(np.searchsorted(steps, near.uv[:, 1], side="right") - 1, 0, max(0, len(steps) - 2))
    after = np.minimum(here + 1, len(steps) - 1)
    along = np.clip((near.uv[:, 1] - steps[here]) / np.maximum(steps[after] - steps[here], 1e-12), 0., 1.)
    across = near.uv[:, 0]
    return _Spots(np.column_stack([left[here], left[after], right[here], right[after]]),
                  np.column_stack([(1 - across) * (1 - along), (1 - across) * along,
                                   across * (1 - along), across * along]))


def _nearest(grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The index of the nearest entry of a sorted grid. A value half way takes the lower one."""
    above = np.clip(np.searchsorted(grid, values), 0, len(grid) - 1)
    below = np.maximum(above - 1, 0)
    return np.where(np.abs(values - grid[below]) <= np.abs(grid[above] - values), below, above)


def _grid_rows(near: _Piece, far: _Piece, who: np.ndarray, theirs: np.ndarray) -> np.ndarray | None:
    """For vertices `who`, the vertex of `far` (among `theirs`) at the nearest step around and along, or -1."""
    ours, wanted = np.round(near.uv[who], 9), np.round(far.uv[theirs], 9)
    around, along = np.unique(wanted[:, 0]), np.unique(wanted[:, 1])
    if len(around) < 2 or len(along) < 2:
        return None
    table = np.full((len(around), len(along)), -1, dtype=np.int64)
    table[np.searchsorted(around, wanted[:, 0]), np.searchsorted(along, wanted[:, 1])] = theirs
    column = _nearest(around, ours[:, 0])
    # The two sides of the seam stay the two sides of the seam.
    column = np.where(ours[:, 0] <= 1e-7, 0, np.where(ours[:, 0] >= 1. - 1e-7, len(around) - 1, column))
    return table[column, _nearest(along, ours[:, 1])]


def _round(near: _Piece, far: _Piece) -> _Spots:
    """`sphere`, `ellipsoid` and `capsule`: the nearest step around and along, and the poles onto the poles."""
    v = far.uv[:, 1]
    body = np.flatnonzero((v > 1e-7) & (v < 1. - 1e-7))
    rows = _grid_rows(near, far, np.arange(len(near.pos)), body) if len(body) else None
    if rows is None:
        return _closest(far, near.pos)
    rings = np.unique(np.round(v, 9))
    ring = _nearest(rings, np.round(near.uv[:, 1], 9))
    points = np.where((rows >= 0)[:, None], far.pos[rows], near.pos)
    for end, at in ((0, v <= 1e-7), (len(rings) - 1, v >= 1. - 1e-7)):
        if at.any():
            points[ring == end] = far.pos[np.flatnonzero(at)[0]]
    return _at(near, far, points)


def _turned(near: _Piece, far: _Piece, world_near: np.ndarray, world_far: np.ndarray, axis: str,
            degrees: float) -> _Spots:
    """`cylinder` and `revolve`: the nearest step around the axis. The sides and the flat ends turn together, so the
    rim between them stays closed all the way."""
    from greenware.draw.kinds import axis_frame

    frame = axis_frame(axis)
    into_near, into_far = np.linalg.inv(world_near), np.linalg.inv(world_far)
    ours = (near.pos @ into_near[:3, :3].T + into_near[:3, 3]) @ frame
    theirs = (far.pos @ into_far[:3, :3].T + into_far[:3, 3]) @ frame

    def turn(points):
        angle = np.mod(np.arctan2(points[:, 1], points[:, 0]), 2. * math.pi)
        return np.where(np.isclose(angle, 2. * math.pi, atol=1e-7), 0., angle)

    away = np.hypot(theirs[:, 0], theirs[:, 1]) > 1e-9
    if not away.any():
        return _closest(far, near.pos)
    steps = np.unique(np.round(turn(theirs[away]), 7))
    whole = abs(degrees - 360.) <= 1e-6
    if whole:
        steps = np.r_[steps, 2. * math.pi]
    angle = turn(ours)
    to = steps[_nearest(steps, angle)]
    if not whole:  # the two flat walls of a partial turn stay where they are
        end = math.radians(degrees)
        to = np.where(np.isclose(angle, 0., atol=1e-6), 0., np.where(np.isclose(angle, end, atol=1e-6), end, to))
    radius = np.hypot(ours[:, 0], ours[:, 1])
    points = ours.copy()
    out = radius > 1e-9
    points[out, 0], points[out, 1] = radius[out] * np.cos(to[out]), radius[out] * np.sin(to[out])
    return _at(near, far, (points @ frame.T) @ world_far[:3, :3].T + world_far[:3, 3])


def _stalk(near: _Piece, far: _Piece, world_near: np.ndarray, world_far: np.ndarray, params: dict) -> _Spots:
    """`stem` and `tube`: the nearest step around and along the side. The rim of each cap goes with the side."""
    from greenware.draw.growing import curve

    length = float(params["length"])
    _, frames = curve(length, float(params.get("bend", 0.)), np.array([0., length]))

    def capped(piece, world):
        own = piece.nrm @ np.linalg.inv(world)[:3, :3].T
        return (np.abs(own @ frames[0][:, 2]) > .999) | (np.abs(own @ frames[1][:, 2]) > .999)

    ours, theirs = capped(near, world_near), capped(far, world_far)
    side, cap = np.flatnonzero(~ours), np.flatnonzero(ours)
    rows = _grid_rows(near, far, side, np.flatnonzero(~theirs)) if len(side) and not theirs.all() else None
    if rows is None:
        return _closest(far, near.pos)
    out = _closest(far, near.pos) if (rows < 0).any() or len(cap) else _corners(np.zeros(len(near.pos), np.int64))
    found = rows >= 0
    out.rows[side[found]], out.share[side[found]] = rows[found, None], (1., 0., 0.)
    if len(cap):
        spot, point = _coincident(near.pos[side], near.pos[cap])
        rim, first = np.unique(spot, return_index=True)
        points = near.pos[cap].copy()
        points[rim] = out.of(far.pos)[side[point[first]]]
        ends = np.flatnonzero(theirs)
        for i in np.delete(np.arange(len(cap)), rim):  # a cap's middle
            if len(ends):
                points[i] = far.pos[ends[np.argmin(np.linalg.norm(far.pos[ends] - near.pos[cap[i]], axis=1))]]
        picked = _at(near, far, points, cap)
        out.rows[cap], out.share[cap] = picked.rows, picked.share
    return out


def _by_triangle(near: _Piece, far: _Piece, out: _Spots) -> _Spots:
    """A pole or a tip has one vertex for each triangle round it, all at one place. Take the vertex of the triangle
    this one becomes, or the texture would turn a little about the pole."""
    place = np.unique(far.pos, axis=0, return_inverse=True)[1].ravel().astype(np.int64)
    size = int(place.max()) + 1

    def named(rows):
        first = place[rows].argmin(axis=1)
        rows = np.take_along_axis(rows, (first[:, None] + np.arange(3)) % 3, axis=1)
        a, b, c = place[rows].T
        return rows, (a * size + b) * size + c, (a != b) & (b != c) & (a != c)

    theirs, key, _ = named(far.faces)
    order = np.argsort(key, kind="stable")
    whole = (out.share[near.faces, 0] == 1.).all(axis=1)
    faces = near.faces[whole]
    first = place[out.rows[faces, 0]].argmin(axis=1)
    faces = np.take_along_axis(faces, (first[:, None] + np.arange(3)) % 3, axis=1)
    _, wanted, live = named(out.rows[faces, 0])
    at = order[np.minimum(np.searchsorted(key[order], wanted), len(key) - 1)]
    hit = live & (key[at] == wanted)
    who, becomes = faces[hit].ravel(), theirs[at[hit]].ravel()
    right = np.zeros(len(near.pos), dtype=bool)
    right[who[out.rows[who, 0] == becomes]] = True
    who, first = np.unique(who, return_index=True)
    who, becomes = who[~right[who]], becomes[first][~right[who]]
    out.rows[who] = becomes[:, None]
    return out


def _reduced(near: _Piece, far: _Piece) -> tuple[_Spots, bool]:
    """The corner each vertex closes into, and whether that gives the next level exactly."""
    from greenware.levels.collapse import collapse

    found = collapse(near.pos, near.faces, far.pos, far.faces)
    if found is None:
        return _closest(far, near.pos), False
    corners, rows, exact = found
    out = _corners(np.maximum(rows, 0))
    loose = np.flatnonzero(rows < 0)  # every triangle round it closes up, so only a finer choice is left
    if len(loose):
        picked = _at(near, far, corners[loose], loose)
        out.rows[loose], out.share[loose] = picked.rows, picked.share
    return out, exact


def _texture(near: _Piece, tex: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """The texture coordinates to slide to. A vertex whose spot lies across a seam keeps its own: on the way there it
    would drag the whole texture past."""
    tris, coords = near.pos[near.faces], near.tex[near.faces]
    rate, reach = np.zeros(len(near.pos)), np.zeros(len(near.pos))
    for a, b in ((0, 1), (1, 2), (2, 0)):
        size = np.linalg.norm(tris[:, a] - tris[:, b], axis=1)
        across = np.linalg.norm(coords[:, a] - coords[:, b], axis=1)
        for corner in range(3):
            np.maximum.at(rate, near.faces[:, corner], across / np.maximum(size, 1e-9))
            np.maximum.at(reach, near.faces[:, corner], across)
    # Round a pole the coordinate moves by up to a triangle while the corner stays put.
    jump = np.linalg.norm(tex - near.tex, axis=1) > 4. * rate * np.linalg.norm(pos - near.pos, axis=1) + 2. * reach
    return np.where(jump[:, None], near.tex, tex)


def _joined(pieces: list[_Piece]) -> _Piece | None:
    pieces = [p for p in pieces if len(p.faces)]
    if not pieces:
        return None
    starts = np.cumsum([0] + [len(p.pos) for p in pieces[:-1]])
    return _Piece(np.concatenate([p.pos for p in pieces]), np.concatenate([p.nrm for p in pieces]),
                  np.concatenate([p.uv for p in pieces]), np.concatenate([p.tex for p in pieces]),
                  np.concatenate([p.faces + n for p, n in zip(pieces, starts)]))


def _seat(near: _Piece, onto: _Piece) -> np.ndarray:
    """The point a part closes into: on the surface it sits on, where the two are closest."""
    spots = _closest(onto, near.pos).of(onto.pos)
    return spots[int(np.argmin(np.round(np.linalg.norm(spots - near.pos, axis=1), 6)))]


def _gap(near: _Piece, far: _Piece) -> float:
    """The most the finished blend lies off the next level's surface, or the next level's off the blend's. Measured
    at every corner and the middle of every triangle."""
    from greenware.measure.inside import Near

    done = near.next_pos[near.faces]
    size = np.linalg.norm(np.cross(done[:, 1] - done[:, 0], done[:, 2] - done[:, 0]), axis=1)
    done, wanted = done[size > 1e-12], far.pos[far.faces]
    if not len(done):
        return float(np.linalg.norm(np.ptp(far.pos, axis=0)))
    most = 0.
    for surface, other in ((done, wanted), (wanted, done)):
        spots = np.concatenate([other.reshape(-1, 3), other.mean(axis=1)])
        at, w = Near(surface)(spots)
        most = max(most, float(np.linalg.norm((surface[at] * w[..., None]).sum(axis=1) - spots, axis=1).max()))
    return most


def prepare(record: PartsRecord, levels: list) -> list[dict]:
    """Give every level that hands over to another drawn one its `next_positions`, `next_normals` and `next_uv0`, in
    the asset's rest frame. Returns a row for each: the level, and how far the finished blend is from the next level."""
    from greenware.draw.merge import world_transforms
    from greenware.levels.rules import block_leads, replacement_pairs, rule as group_rule

    if record.levels is None or not record.levels.blend or len(levels) < 2:
        return []

    rows: list[dict] = []
    worlds_cache: dict[int, list[np.ndarray]] = {}

    def world(k: int, pid: int) -> np.ndarray:
        if k not in worlds_cache:
            worlds_cache[k] = world_transforms(record, k)
        return worlds_cache[k][pid]

    for level, following in zip(levels, levels[1:]):
        if following.card is not None:
            break
        current = _pieces(level, allocate=True)
        target = _pieces(following, allocate=False)
        node_of = {pid: prim.node for prim in following.primitives
                   for pid in np.unique(prim.mesh.values["part"].astype(np.int64)).tolist()}
        own_node = {pid: prim.node for prim in level.primitives
                    for pid in np.unique(prim.mesh.values["part"].astype(np.int64)).tolist()}
        blocks = block_leads(record, following.index)
        stand_ins = dict(replacement_pairs(record, following.index))
        gap = 0.
        for pid, near in current.items():
            p = record.parts[pid]
            is_proxy = p.group in blocks
            far = target.get(blocks[p.group] if is_proxy else pid)
            if far is None or len(far.faces) == 0:
                stand_in = p.group in stand_ins and _joined(
                    [piece for i, piece in target.items() if record.parts[i].group == stand_ins[p.group]])
                if stand_in:
                    spots = _closest(stand_in, near.pos)  # the stand-in may have another texture: keep this one's
                    near.next_pos[:] = spots.of(stand_in.pos)
                    near.next_nrm[:] = _unit(spots.of(stand_in.nrm), near.nrm)
                    gap = max(gap, _gap(near, stand_in))
                    continue
                # On the part it grows on, else on whatever moves with it, else on anything.
                on = p.on
                while on is not None and on not in target:
                    on = record.parts[on].on
                onto = (_joined([target[on]] if on is not None else [])
                        or _joined([piece for i, piece in target.items() if node_of[i] == own_node[pid]])
                        or _joined(list(target.values())))
                if onto is not None:
                    near.next_pos[:] = _seat(near, onto)
                continue
            if not is_proxy and near.pos.shape == far.pos.shape and np.array_equal(near.faces, far.faces):
                near.next_pos[:] = far.pos
                near.next_nrm[:] = far.nrm
                near.next_tex[:] = far.tex
                continue
            kind = p.shape.kind
            exact = False
            if is_proxy:
                spots = _closest(far, near.pos)
            elif isinstance(group_rule(record, p.group), SimplifyRecord):
                spots, exact = _reduced(near, far)
            elif kind == "ribbon":
                spots = _ribbon(near, far)
            elif kind in ("sphere", "capsule"):
                spots = _round(near, far)
            elif kind in ("cylinder", "revolve"):
                spots = _turned(near, far, world(level.index, pid), world(following.index, pid),
                                p.shape.params.get("axis", "+z"),
                                float(p.shape.params.get("angle", 360.)) if kind == "revolve" else 360.)
            elif kind in ("stem", "tube"):
                spots = _stalk(near, far, world(level.index, pid), world(following.index, pid), p.shape.params)
            else:
                spots = _closest(far, near.pos)
            if kind in ("sphere", "capsule", "cylinder", "revolve", "stem", "tube") and not exact and not is_proxy:
                spots = _by_triangle(near, far, spots)
            near.next_pos[:] = spots.of(far.pos)
            near.next_nrm[:] = _unit(spots.of(far.nrm), near.nrm)
            if not is_proxy:
                near.next_tex[:] = _texture(near, spots.of(far.tex), near.next_pos)
            if not exact:
                gap = max(gap, _gap(near, far))
        rows.append({"level": level.index, "gap_m": round(gap, 6)})
    return rows
