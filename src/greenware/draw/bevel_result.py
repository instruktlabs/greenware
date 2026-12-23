"""A bevel over what a cut, join or intersect leaves (M2-04): the bevel of any other shape (draw/bevel.py), on triangles
made ready for it.

A Boolean leaves thin triangles across its flat faces, and slivers of its round ones along each new edge. A corner
that moves back from the edge turns them over, so the widest bevel that fitted was a fraction of a millimetre. Where
the bevel does not fit the result as it is, the triangles of each flat face are paired up afresh, which moves nothing.
Where it still does not, the corners of a round face that lie nearer the edge than the bevel is wide are taken away,
and short steps along the edge with them: the bevel cuts most of that strip off.

Proposals:
- "top" and "bottom" are what faces up and down, as on a mesh;
- at a far level too coarse for the bevel's width, the width is halved until it fits, instead of being refused, and no
  further level has a wider one."""
from __future__ import annotations

import math
import re
from functools import cached_property

import numpy as np

from greenware.draw.bevel import SHARP, TIP, _after, _Bevel, _ends, _too_wide, _turn3, segments_at
from greenware.draw.mesh import Mesh
from greenware.draw.solids import OPS, _signed_volume
from greenware.errors import Fault
from greenware.record.edges import EDGE_TURN_DEG
from greenware.record.limits import LIMITS
from greenware.record.schema import ShapeRecord

FLAT = 1.0 - 1e-6  # two triangles whose faces' normals agree this well lie in one face
STRAIGHT = math.cos(math.radians(45.0))  # an edge that turns less than this at a corner may lose that corner
BESIDE = math.radians(45.0)  # a round face's own edge nearer than this to one to be cut runs almost beside it
KEPT = 0.8  # a triangle that loses a corner turns no further than this cosine


class _Plan(_Bevel):
    """The bevel of a shape whose faces, unlike those of the kinds it is made of, meet at any angle."""

    def _choose(self, ends: np.ndarray, edges: str, angle: float) -> None:
        super()._choose(ends, edges, angle)
        drawn = np.asarray(self.mesh.indices, np.int64).ravel()
        self.smooth = ((drawn == drawn[_after(self.twin)])
                       & (drawn[_after(np.arange(len(drawn)))] == drawn[self.twin]))

    def _sector(self, v: int, edges: list[int], ways: list[np.ndarray], lone: bool) -> list[int]:
        """A round face's own edge is no place to move the corner along where it runs almost beside the edge to be
        cut. And where one edge ends, the bevel needs a sharp edge within reach of either side to stop at."""
        upto = np.cumsum([_turn3(a, b) for a, b in zip(ways, ways[1:])])
        for turn, h in zip(upto, edges[1:-1]):
            if self.smooth[h] and min(turn, upto[-1] - turn) < BESIDE:
                self.dot[h] = 1.0
        if lone:
            sharp = [turn for turn, h in zip(upto, edges[1:-1]) if self.dot[h] < SHARP]
            if not sharp or sharp[0] > TIP or upto[-1] - sharp[-1] > TIP or len(sharp) < 2:
                self.near[edges[:-1]] = self.far[edges[:-1]] = v
                return [v]
        return super()._sector(v, edges, ways, lone)


def draw_bevel_result(shape: dict, level: int, draw, levels=()) -> Mesh:
    """`draw(shape, k)` draws a shape at level k, and `levels` are the levels the asset draws this one at."""
    (inner,), params = shape["operands"], shape["params"]
    if not segments_at(params, level):
        return draw(inner, level)
    width = float(params["width"])
    if not level:
        here = _pattern(inner, draw(inner, 0), params, 0)
        made = _fitted(here, width)
        if made is None:
            fault = _too_wide([here], width, through=here.built(width) is not None)
            fits = re.search(r"width=([\d.e-]+)", fault.next)
            most = float(fits[1]) if fits else 0.0
            instead = _shapes_inside(shape, draw, levels, most) if most < width / 2 else ""
            raise Fault(str(fault), instead + fault.next or "leave this bevel out, then build again")
        return made
    for k in range(1, level + 1):
        mesh, made = draw(inner, k), None
        try:
            here = _pattern(inner, mesh, params, k)
        except Fault:  # it has no edge left to cut
            width = 0.0
        while made is None and width >= LIMITS["bevel_least_m"]:
            made = _fitted(here, width)
            width = width if made is not None else width / 2
    return mesh if made is None else made


def _pattern(inner: dict, mesh: Mesh, params: dict, level: int):
    def plan(m: Mesh, kind=_Plan, ends=None) -> _Bevel:
        return kind(m, inner["kind"], _ends(ends or {"kind": "mesh", "params": {}}, m), params["edges"], params["angle"],
                    segments_at(params, level))

    return _Ready(plan, mesh) if inner["kind"] in OPS else plan(mesh, _Bevel, inner)


def _fitted(here, width: float) -> Mesh | None:
    made = here.built(width)
    return None if made is None or here.breaks(made) else made


def _shapes_inside(shape: dict, draw, levels, fits: float) -> str:
    """The words that send a bevel wider than `fits`, the most its result takes, to the shapes inside that result which
    would show it: none, where none takes one, or the result they make does not draw."""
    (inner,), width = shape["operands"], float(shape["params"]["width"])
    op, shapes = inner["kind"], inner["operands"]
    levels = [k for k in levels if segments_at(shape["params"], k)] or [0]

    def bevelled(o: dict, params: dict) -> dict | None:
        out, plain = {"kind": "bevel", "params": params, "operands": [o]}, {**o, "at": None, "turn": None}
        try:
            ShapeRecord.model_validate(out)
            here = [_pattern(plain, draw(plain, k), params, k) for k in (levels if o["kind"] not in OPS else (0,))]
        except ValueError:
            return None
        return out if all(_fitted(h, params["width"]) is not None for h in here) else None

    def made(inside: dict[int, dict], level: int = 0) -> float:
        mesh = draw({**inner, "operands": [inside.get(i, o) for i, o in enumerate(shapes)]}, level)
        return _signed_volume(mesh.positions - mesh.positions[0], mesh.indices)

    least = whole = made({})
    best, at = {}, width
    for wide in (width, width / 2, width / 4):
        if wide <= fits:
            break
        took = {}
        try:
            for i, o in enumerate(shapes[:1] if op == "cut" else shapes):  # what cuts leaves its own edges turned inward
                out = bevelled(o, {**shape["params"], "width": wide})
                if out and made({i: out}) < (1 - 1e-6) * whole:
                    took[i] = out
            left = [made(took, k) for k in levels][0]
        except ValueError:
            continue
        if left < least:  # the most cut back
            best, at, least = took, wide, left
    if not best:
        return ""
    names = [str(i + 1) for i in best]
    which = ("each shape" if 1 < len(best) == len(shapes) else
             f"shape {names[0]}" if len(best) == 1 else f"shapes {', '.join(names[:-1])} and {names[-1]}")
    narrower = f", with width={at!r}" if at != width else ""
    stays = " (the cut's own edges then stay sharp)" if op == "cut" else ""
    return f"put this bevel round {which} of this {op}, inside it{narrower}{stays}, or "


class _Ready:
    """A bevel's pattern on a Boolean's result, whose triangles are made ready only where the bevel does not fit."""

    def __init__(self, plan, mesh: Mesh):
        self.plan, self.first = plan, plan(mesh)
        self.kind, self.breaks = self.first.kind, self.first.breaks

    @cached_property
    def even(self) -> _Bevel:
        return self.plan(_even(self.first))

    def built(self, width: float, *, check: bool = False):
        for ready in (lambda: self.first, lambda: self.even, lambda: self.plan(_even(self.plan(_eased(self.even, width))))):
            try:
                made = ready().built(width, check=check)
            except Fault:  # nothing is left of the edges once the corners beside them are gone
                continue
            if made is not None:
                return made
        return None


def _with(mesh: Mesh, triangles: list) -> Mesh:
    return Mesh(mesh.positions, mesh.normals, mesh.uv0, np.array(triangles, dtype=np.uint32), mesh.values,
                colors=mesh.colors)


def _even(plan: _Bevel) -> Mesh:
    """The same surface, each flat face's triangles as near square as its corners allow (Delaunay), by swapping the
    diagonals of pairs that carry one even run of texture, values and colours."""
    mesh = plan.mesh
    ids = np.asarray(mesh.indices, np.int64)
    corner = np.empty(len(mesh.positions), np.int64)
    corner[ids.ravel()] = plan.faces.ravel()
    corner, tris, at = corner.tolist(), ids.tolist(), np.asarray(mesh.positions, np.float64)
    normals = np.asarray(mesh.normals, np.float64)
    carried = np.column_stack([mesh.uv0, *(mesh.values[n] for n in sorted(mesh.values)),
                               *([mesh.colors] if mesh.colors is not None else [])])
    starts, ends = plan.faces.ravel().tolist(), np.roll(plan.faces, -1, axis=1).ravel().tolist()
    side = {edge: (h // 3, h % 3) for h, edge in enumerate(zip(starts, ends))}
    todo = [(starts[h], ends[h]) for h in np.flatnonzero(plan.dot > FLAT)]
    while todo:
        edge = todo.pop()
        if edge not in side:
            continue
        (t, i), (s, j) = side[edge], side[edge[::-1]]
        a, b, c = (tris[t][(i + k) % 3] for k in range(3))
        d = tris[s][(j + 2) % 3]
        across = corner[c], corner[d]
        if tris[s][j] != b or tris[s][(j + 1) % 3] != a or across in side or across[::-1] in side:
            continue  # a seam, or it would join two corners twice
        ab, ac, ad = at[b] - at[a], at[c] - at[a], at[d] - at[a]
        face, other = np.cross(ab, ac), np.cross(ad, ab)
        size, size2 = float(np.linalg.norm(face)), float(np.linalg.norm(other))
        if face @ other <= FLAT * size * size2:
            continue
        if (ac @ (ac - ab)) / size + (ad @ (ad - ab)) / size2 >= -1e-3:
            continue  # the two angles that face it sum to less than half a turn
        if min(np.cross(ad, ac) @ face, np.cross(at[b] - at[d], at[c] - at[d]) @ face) <= 1e-9 * size * (size + size2):
            continue
        v, w = float(np.cross(ad, ac) @ face) / size ** 2, float(np.cross(ab, ad) @ face) / size ** 2
        share = np.array([1.0 - v - w, v, w])
        lean = share @ normals[[a, b, c]]
        if (np.abs(share @ carried[[a, b, c]] - carried[d]).max() > 1e-4
                or lean @ normals[d] < 0.999 * np.linalg.norm(lean)):
            continue
        del side[edge], side[edge[::-1]]
        for k, tri in ((t, [a, d, c]), (s, [d, b, c])):
            tris[k] = tri
            for x in range(3):
                run = corner[tri[x]], corner[tri[(x + 1) % 3]]
                side[run] = k, x
                todo.append(run)
    return _with(mesh, tris)


def _eased(plan: _Bevel, reach: float) -> Mesh:
    """The surface with fewer corners near the edges to be cut: one nearer than `reach` is moved onto the edge."""
    mesh, at = plan.mesh, plan.base
    tris, ids = plan.faces.tolist(), np.asarray(mesh.indices, np.int64).tolist()
    starts, ends = plan.faces.ravel(), np.roll(plan.faces, -1, axis=1).ravel()
    edges: dict[int, set[int]] = {}  # each corner on an edge to be cut, and the corners next to it along one
    for h in np.flatnonzero(plan.chosen):
        edges.setdefault(int(starts[h]), set()).add(int(ends[h]))
    around: dict[int, set[int]] = {}  # each corner's triangles
    for t, tri in enumerate(tris):
        for v in tri:
            around.setdefault(v, set()).add(t)

    def beside(v: int) -> set[int]:
        return {x for t in around[v] for x in tris[t]} - {v}

    def drawn(v: int) -> set[int]:
        return {ids[t][tris[t].index(v)] for t in around[v]}

    def crossed(tri: list[int]) -> np.ndarray:
        return np.cross(at[tri[1]] - at[tri[0]], at[tri[2]] - at[tri[0]])

    def may_go(u: int, r: int) -> bool:
        if u not in edges:
            return len(drawn(u)) == 1  # inside one smooth face
        if r not in edges[u] or len(edges[u]) != 2 or len(drawn(u)) != 2:
            return False
        q, = edges[u] - {r}
        came, goes = at[u] - at[q], at[r] - at[u]
        return r not in edges[q] and came @ goes >= STRAIGHT * np.linalg.norm(came) * np.linalg.norm(goes)

    def gone(u: int, r: int) -> bool:
        both = around[u] & around[r]
        if len(both) != 2 or len(beside(u) & beside(r)) != 2:
            return False
        becomes: dict[int, int] = {}
        for t in both:
            mine, theirs = ids[t][tris[t].index(u)], ids[t][tris[t].index(r)]
            if becomes.setdefault(mine, theirs) != theirs:
                return False
        if set(becomes) != drawn(u):
            return False
        moved = {t: [r if v == u else v for v in tris[t]] for t in around[u] - both}
        for t, tri in moved.items():
            was, now = crossed(tris[t]), crossed(tri)
            size = float(np.linalg.norm(now))
            if was @ now < KEPT * np.linalg.norm(was) * size or size < 1e-4 * reach * reach:
                return False
        for t in both:
            for v in tris[t]:
                around[v].discard(t)
            tris[t] = []
        for t, tri in moved.items():
            tris[t], ids[t] = tri, [becomes.get(i, i) for i in ids[t]]
            around[r].add(t)
        del around[u]
        if u in edges:
            q, = edges.pop(u) - {r}
            for end, other in ((q, r), (r, q)):
                edges[end].discard(u)
                edges[end].add(other)
        return True

    again = True
    while again:
        again = False
        close = {(round(float(np.linalg.norm(at[u] - at[r])), 9), u, r) for r in edges for u in beside(r)}
        for size, u, r in sorted(row for row in close if row[0] < reach):
            if u in around and r in around and r in beside(u) and may_go(u, r) and gone(u, r):
                again = True
    return _with(mesh, [tri for tri, left in zip(ids, tris) if left])
