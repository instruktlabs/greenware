"""A bevel on the outward edges of a closed mesh (M2-03): each chosen edge is cut back by `width` along both its
faces, and one to three strips join the cuts.

One method for every kind: it works on the triangles a kind has drawn, so a box, a loft and a mesh() are cut the same
way. Around a corner, the chosen edges part the triangles into fans. Each fan's corner moves to one new place, or to
one on each sharp edge inside the fan that is not itself bevelled, and the old triangles follow. Then a strip fills
each edge and a patch fills each corner where three or more meet. Every new place is the old corner plus the width
times a fixed direction.

Proposals:
- only edges that stick out are bevelled; an inward corner stays sharp;
- a kind's smooth edges (a cylinder's sides) are not edges. A mesh()'s edges go by the angle between its faces alone;
- every face keeps the normals it was drawn with, right up to the cut, and the strips turn from one face's normal to
  the other's. So a flat face stays flat, and the bevel alone catches the light;
- a strip shows the piece of texture its first face lost; named values and colours blend across it."""
from __future__ import annotations

import math
from functools import cached_property

import numpy as np

from greenware.draw.kinds import _against_normals, _ear_clip, _outline
from greenware.draw.mesh import Mesh
from greenware.errors import Fault
from greenware.record.edges import EDGE_TURN_DEG
from greenware.record.limits import LIMITS

SHARP = math.cos(math.radians(20.0))  # an edge that is not bevelled, yet keeps its line, turns at least this far
TIP = 0.75 * math.pi  # a sharp edge further round a fan than this is not reached by the bevel
UV_ALIKE, NORMALS_ALIKE = 1 / 1024 + 1e-6, 2e-5  # corners nearer than this are one in Unreal: see _alike
DIGITS = 9  # new places, normals and texture coordinates are kept to the nanometre, so they are alike everywhere


def segments_at(params: dict, level: int) -> int:
    """How many strips a bevel has at a level: one fewer each level out, then none."""
    return max(0, params["segments"] - level)


def draw_bevel(shape: dict, level: int, plain, levels=()) -> Mesh:
    """A bevelled shape at `level`, in its own frame. `plain(k)` draws the shape inside at level k, and `levels` are the
    levels the asset draws it at: the width a refusal names fits all of them."""
    (inner,), params = shape["operands"], shape["params"]

    def plan(k: int) -> _Bevel:
        mesh = plain(k)
        return _Bevel(mesh, inner["kind"], _ends(inner, mesh), params["edges"], params["angle"], segments_at(params, k))

    if not segments_at(params, level):
        return plain(level)
    here, width = plan(level), float(params["width"])
    mesh = here.built(width)
    if mesh is not None and not here.breaks(mesh):
        return mesh
    plans = [here, *(plan(k) for k in levels if k != level and segments_at(params, k))]
    raise _too_wide(plans, width, through=mesh is not None)


def _too_wide(plans: list[_Bevel], width: float, *, through: bool) -> Fault:
    def fits(w: float, whole: bool) -> bool:
        for p in plans:
            mesh = p.built(w, check=not whole)
            if mesh is None or whole and p.breaks(mesh):
                return False
        return True

    least = LIMITS["bevel_least_m"]

    def largest(over: float, whole: bool) -> float:
        """To three figures, rounded down."""
        under = 0.0
        while over - under > 1e-3 * over and over > least:
            middle = (under + over) / 2
            under, over = (middle, over) if fits(middle, whole) else (under, middle)
        step = 10.0 ** (math.floor(math.log10(under)) - 2) if under else 1.0
        return round(math.floor(under / step + 1e-6) * step, DIGITS)

    found = largest(width, False)  # the quick check first: a bevel seldom reaches a far wall
    for _ in range(8):
        if found < least or fits(found, True):
            break
        found = largest(found, True)
    else:
        found = 0.0
    kind, every = plans[0].kind, " at every level that draws it" if len(plans) > 1 else ""
    what = (f"a bevel {width:g} m wide would push one face of this {kind} through another" if through else
            f"a bevel {width:g} m wide does not fit this {kind}'s edges")
    if found < least:
        return Fault(what + ", and neither does a narrower one" * (not through),
                     "leave bevel out, or choose other edges; then build again")
    return Fault(f"{what}; the largest that fits{every} is {found!r} m",
                 f"write width={found!r} in this bevel, then build again")


def _ends(inner: dict, mesh: Mesh) -> np.ndarray:
    """For each triangle: 1 in the shape's top, -1 in its bottom, 0 in its sides."""
    n = len(mesh.indices)
    out = np.zeros(n, dtype=np.int8)
    kind, params = inner["kind"], inner["params"]
    if kind == "mesh":
        up = _unit(_crosses(mesh.positions[mesh.indices]))[:, 2]
        out[up > math.sqrt(0.5) + 1e-9], out[up < -math.sqrt(0.5) - 1e-9] = 1, -1
    elif kind == "box":
        out[8:10], out[10:12] = 1, -1  # as _BOX_FACES lists them
    elif not params.get("closed"):  # a cylinder, loft or sweep ends with its foot's cap, then its tip's
        corners = (len(_outline(params["outline"])) if "outline" in params else
                   len(_outline(params["outlines"][0])) if "outlines" in params else
                   (n + 4) // 4)  # a cylinder's n sides take 2n triangles, and its caps n - 2 each
        cap, after = corners - 2, n
        for side, rounded in zip((1, -1), reversed(params.get("round_ends", (0, 0)))):
            if not rounded:  # a sweep's rounded end has no cap
                out[after - cap:after] = side
                after -= cap
    return out


def _crosses(tri: np.ndarray) -> np.ndarray:
    u = tri[:, 1] - tri[:, 0]
    v = tri[:, 2] - tri[:, 0]
    return np.column_stack((
        u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1],
        u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2],
        u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0],
    ))


def _turn3(a: np.ndarray, b: np.ndarray) -> float:
    ax, ay, az = float(a[0]), float(a[1]), float(a[2])
    bx, by, bz = float(b[0]), float(b[1]), float(b[2])
    cx = ay * bz - az * by
    cy = az * bx - ax * bz
    cz = ax * by - ay * bx
    return math.atan2(math.sqrt(cx * cx + cy * cy + cz * cz), ax * bx + ay * by + az * bz)


def _unit(v: np.ndarray) -> np.ndarray:
    if v.ndim == 1:
        x, y, z = float(v[0]), float(v[1]), float(v[2])
        s = math.sqrt(x * x + y * y + z * z)
        return v / s if s > 0.0 else v.copy()
    size = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(size > 0, size, 1.0)


class _Bevel:
    """The pattern of one bevel. `built` gives it a width."""

    def __init__(self, mesh: Mesh, kind: str, ends: np.ndarray, edges: str, angle: float, segments: int):
        self.mesh, self.kind, self.segments = mesh, kind, segments
        key = np.round(np.asarray(mesh.positions, np.float64) / 1e-9).astype(np.int64)
        _, first, weld = np.unique(key, axis=0, return_index=True, return_inverse=True)
        self.base = np.asarray(mesh.positions, np.float64)[first]  # the corners, welded
        self.faces = weld.ravel()[np.asarray(mesh.indices, np.int64)]
        self.cross = _crosses(self.base[self.faces])
        self.flat = _unit(self.cross)
        self.twin = self._twins()
        self._choose(ends, edges, angle)
        # A half-edge 3t + c runs from corner c of triangle t to the next. `near` is where triangle t's corner c goes
        # on the side of that half-edge, `far` on the side of the one before it. They differ where an edge that is not
        # bevelled starts or ends between them.
        self.near = self.faces.ravel().copy()
        self.far = self.near.copy()
        self.normal = np.asarray(mesh.normals, np.float64)[mesh.indices].reshape(-1, 3).copy()  # at each half-edge's foot
        self.renormed = np.zeros(self.faces.size, bool)
        # A point is a corner, or one that a corner moves to: numbered after the corners, with its corner and its way.
        self.made_at: list[int] = []
        self.made_by: list[np.ndarray] = []
        self.arc: dict[int, list[int]] = {}
        self.inset: dict[int, list[int]] = {}  # half-edge: points between its `far` and its `near`
        self.ends: list[tuple] = []  # flat pieces: points, the way they face, and a triangle for their texture
        self.patches: list[tuple] = []  # rounded ones: the corner's fan, points and their normals
        for fan in self._fans():
            self._corner(fan)
        if not self.made_by:
            raise Fault("bevel cannot cut this shape's chosen edges: each stands alone, and the bevel would run out at "
                        "both its ends", "leave this bevel out, then build again")

    # Which edges ------------------------------------------------------------------------------------------------

    def _twins(self) -> np.ndarray:
        start, end = self.faces.ravel(), np.roll(self.faces, -1, axis=1).ravel()
        n = len(self.base)
        key, back = start * n + end, end * n + start
        order = np.argsort(key, kind="stable")
        at = np.minimum(np.searchsorted(key[order], back), len(key) - 1)
        twin = order[at]
        if (start == end).any() or (np.diff(key[order]) == 0).any() or (key[twin] != back).any():
            raise Fault("the shape is not closed, and bevel takes closed shapes only",
                        "in the mesh, make every edge the border of exactly two triangles: fill the holes, give triangles "
                        "that meet the same positions, and wind every triangle counter-clockwise seen from outside, or "
                        "leave bevel out; then build again")
        return twin

    def _choose(self, ends: np.ndarray, edges: str, angle: float) -> None:
        h = np.arange(self.faces.size)
        t, other = h // 3, self.twin // 3
        dot = np.einsum("ij,ij->i", self.flat[t], self.flat[other])
        beyond = self.base[self.faces.ravel()[_before(self.twin)]] - self.base[self.faces.ravel()]
        out = np.einsum("ij,ij->i", beyond, self.flat[t]) < 0
        self.inward = np.einsum("ij,ij->i", _unit(beyond), self.flat[t]) > 1e-6  # not flat, to within rounding
        turned = out & (dot <= math.cos(math.radians(EDGE_TURN_DEG)) + 1e-6)
        found = out & (dot <= math.cos(math.radians(angle)) + 1e-6)
        if self.kind != "mesh":
            normals = np.asarray(self.mesh.normals, np.float64)[np.asarray(self.mesh.indices, np.int64).ravel()]
            after = _after(h)
            smooth = ((np.einsum("ij,ij->i", normals, normals[_after(self.twin)]) > 1 - 1e-6)
                      & (np.einsum("ij,ij->i", normals[after], normals[self.twin]) > 1 - 1e-6))
            found, turned = found & ~smooth, turned & ~smooth
        a, b = ends[t], ends[other]
        sets = {"top": (a == 1) != (b == 1), "bottom": (a == -1) != (b == -1), "sides": (a == 0) & (b == 0),
                "all": np.ones(len(h), bool)}
        self.chosen = found & sets[edges]
        self.dot = dot
        if not self.chosen.any():
            which = {"all": "", "sides": "side "}.get(edges, f"{edges} ")
            drawn = "" if self.kind == "mesh" else ", is drawn sharp"
            raise Fault(f"bevel found none of this {self.kind}'s {which}edges to cut: an edge counts when it sticks out"
                        f"{drawn} and turns {angle:g} degrees or more",
                        "write edges='all' in this bevel, then build again" if found.any() else
                        "write edges='all' and leave angle out of this bevel, then build again" if turned.any() else
                        "leave this bevel out, then build again")
        count = int(self.chosen.sum()) // 2
        if count > LIMITS["bevel_edges"]:
            raise Fault(f"this bevel would cut {count:,} edges, past the {LIMITS['bevel_edges']:,} one bevel may cut",
                        "leave bevel out, or bevel a shape with fewer edges; then build again")

    def _fans(self) -> list[list[int]]:
        """For each corner with a chosen edge: its outgoing half-edges counter-clockwise, from a chosen one."""
        corner = self.faces.ravel()
        degree = np.bincount(corner, minlength=len(self.base))
        out, seen = [], set()
        for h in np.flatnonzero(self.chosen):
            v = int(corner[h])
            if v in seen:
                continue
            seen.add(v)
            fan, at = [], int(h)
            while True:
                fan.append(at)
                at = int(self.twin[_before(at)])
                if at == h:
                    break
            if len(fan) != degree[v]:
                raise Fault("two pieces of the shape touch at one corner, and bevel cannot tell them apart there",
                            "move the two pieces a little apart or overlap them, or leave bevel out; then build again")
            out.append(fan)
        return out

    # One corner -------------------------------------------------------------------------------------------------

    def _point(self, v: int, move: np.ndarray) -> int:
        self.made_at.append(v)
        self.made_by.append(move)
        return len(self.base) + len(self.made_by) - 1

    def _way(self, point: int) -> np.ndarray:
        return self.made_by[point - len(self.base)] if point >= len(self.base) else np.zeros(3)

    def _corner(self, fan: list[int]) -> None:
        v = int(self.faces.ravel()[fan[0]])
        corner = self.faces.ravel()
        ways = [_unit(self.base[corner[_after(h)]] - self.base[v]) for h in fan]
        starts = [i for i, h in enumerate(fan) if self.chosen[h]]
        rings: list[list[int]] = []  # each sector's points, counter-clockwise
        for s, first in enumerate(starts):
            stop = starts[s + 1] if s + 1 < len(starts) else len(fan) + starts[0]
            rings.append(self._sector(v, [fan[i % len(fan)] for i in range(first, stop + 1)],
                                      [ways[i % len(fan)] for i in range(first, stop + 1)], len(starts) == 1))
        self._unsmooth(fan, starts)
        # The profile across each chosen edge, from the fan before it to the fan after it.
        mitre = len(starts) == 2 and len(rings[0]) == len(rings[1]) == 1
        for s, first in enumerate(starts):
            h, a, b = fan[first], rings[s - 1][-1], rings[s][0]
            if mitre and s == 1:
                self.arc[h] = self.arc[fan[starts[0]]][::-1]
                continue
            pa, pb = self._way(a), self._way(b)
            knee = np.zeros(3)
            if len(starts) > 2:
                knee = ways[first] * float((pa + pb) @ ways[first]) / 2
            self.arc[h] = ([a] + [self._point(v, m) for m in _profile(pa, knee, pb, self.segments)] + [b]
                           if a != b else [a] * (self.segments + 1))
        # What is left open at the corner itself.
        split = [h for h in fan if self.near[h] != self.far[h]]
        if any(v in ring for ring in rings) and any(ring != [v] for ring in rings):
            for first in starts:  # the bevel stops short of the corner, and is cut off square
                self.ends.append(([v, *self.arc[fan[first]]], ways[first], fan[first] // 3))
            for h in split:
                self.ends.append(([v, int(self.near[h]), int(self.far[h])], self.flat[h // 3], h // 3))
        elif len(starts) == 1 and len(split) == 1:
            self.inset[split[0]] = self.arc[fan[0]][1:-1]  # the profile is drawn in the face where the bevel ends
        elif not mitre and any(ring != [v] for ring in rings):
            polygon, normals = [], []
            for s, first in enumerate(starts):
                for p, n in zip(self.arc[fan[first]], self.arc_normals(fan[first])):
                    if not polygon or polygon[-1] != p:
                        polygon.append(p)
                        normals.append(n)
                for p in rings[s][1:]:
                    polygon.append(p)
                    normals.append(None)
            if polygon[0] == polygon[-1]:
                polygon.pop(), normals.pop()
            for i in range(len(normals)):  # between two profiles: the mean of the normals beside it
                if normals[i] is None:
                    normals[i] = _unit(normals[i - 1] + next(n for n in normals[i:] + normals[:1] if n is not None))
            self.patches.append((fan, polygon, normals))

    def _sector(self, v: int, edges: list[int], ways: list[np.ndarray], lone: bool) -> list[int]:
        """Place one fan, from one chosen edge to the next. Returns its points."""
        turns = [_turn3(a, b) for a, b in zip(ways, ways[1:])]  # the angle each triangle spans at the corner
        upto = [0.0]
        for turn in turns:
            upto.append(upto[-1] + turn)
        whole = upto[-1]
        sharp = [i for i in range(1, len(edges) - 1) if self.dot[edges[i]] < SHARP]
        near = [i for i in sharp if min(upto[i], whole - upto[i]) <= TIP + 1e-9]
        place: dict[int, int] = {}

        def beside(i: int) -> list[int]:
            """The triangles from the last sharp edge before i to the next one after it: nearly two planes."""
            return edges[max([0, *(k for k in sharp if k < i)]):min([len(edges) - 1, *(k for k in sharp if k > i)])]

        if lone and len(near) < 2:
            place[0] = v  # the bevel runs out to nothing here
        elif near:
            for i in sharp:
                reach = min(upto[i], whole - upto[i])
                place[i] = self._point(v, self._behind(ways[i] / math.sin(reach), beside(i))) if i in near else v
        else:
            half = whole / 2
            i = next(i for i in range(len(turns)) if half <= upto[i + 1] + 1e-9)
            side = ways[i + 1] - (ways[i + 1] @ ways[i]) * ways[i]
            way = ways[i] * math.cos(half - upto[i]) + _unit(side) * math.sin(half - upto[i])
            place[0] = self._point(v, self._behind(way / max(math.sin(half), 1e-6), edges[:-1]))
        order = sorted(place)

        def point(i: int) -> int:
            return place[min(order, key=lambda j: (round(abs(upto[j] - upto[i]), DIGITS), j))]  # rounded: a tie is a tie

        for i, h in enumerate(edges[:-1]):
            self.near[h] = point(i) if i else place[order[0]]
            self.far[h] = point(i + 1) if i + 2 < len(edges) else place[order[-1]]
        return [place[i] for i in order]

    def _behind(self, move: np.ndarray, fan: list[int]) -> np.ndarray:
        """A corner's way, brought in behind each face of its fan that it stands out from. The faces of a fan are nearly
        in one plane, not quite: a point in one of them, beyond a fold that turns inward, stands out from another."""
        for _ in range(8):
            out, t = max((float(move @ self.flat[h // 3]), h // 3) for h in fan)
            if out <= 1e-9:
                break
            move = move - out * self.flat[t]
        return move

    def _unsmooth(self, fan: list[int], starts: list[int]) -> None:
        """Where a mesh's normals run smoothly over a chosen edge, each side takes its own faces' instead, the larger
        counting for more."""
        corners = np.asarray(self.mesh.indices, np.int64).ravel()
        blocks, block = {}, 0
        for i, h in enumerate(fan):
            lone_split = len(starts) == 1 and i and self.near[h] != self.near[fan[i - 1]]
            block += i in starts or lone_split
            blocks.setdefault(int(corners[h]), {}).setdefault(block, []).append(h)
        for sides in blocks.values():
            if len(sides) > 1:
                for hs in sides.values():
                    self.normal[hs] = _unit(self.cross[[h // 3 for h in hs]].sum(axis=0))
                    self.renormed[hs] = True

    def arc_normals(self, h: int) -> np.ndarray:
        a, b = self.normal[_after(self.twin[h])], self.normal[h]
        f = np.arange(self.segments + 1)[:, None] / self.segments
        return _unit((1 - f) * a + f * b)

    # The whole, at one width --------------------------------------------------------------------------------------

    def breaks(self, mesh: Mesh) -> bool:
        """Whether a bevelled mesh passes through itself where the plain one does not: a cut deeper than a wall."""
        return _crosses_itself(mesh) and not self.crossed

    @cached_property
    def crossed(self) -> bool:
        return _crosses_itself(self.mesh)

    def built(self, width: float, *, check: bool = False):
        """The bevelled mesh, or None if it does not fit at this width."""
        corners = len(self.base)
        made = self.base[self.made_at] + width * np.asarray(self.made_by)
        places = np.vstack([self.base, np.round(made, DIGITS) + 0.0])

        # Every edge of the old triangles still runs the way it did.
        h = np.arange(self.faces.size)
        after = _after(h)
        touched = (self.near >= corners) | (self.far[after] >= corners)
        was = self.base[self.faces.ravel()[after]] - self.base[self.faces.ravel()]
        now = places[self.far[after]] - places[self.near]
        size = np.linalg.norm(was, axis=1)
        if np.any(touched & (np.einsum("ij,ij->i", now, was) < 0.01 * np.minimum(width, size) * size)):
            return None

        faces = _Faces(self, width, places)
        for t in np.flatnonzero(((self.near >= corners) | (self.far >= corners)).reshape(-1, 3).any(axis=1)):
            if not faces.old(int(t)):
                return None
        for h in np.flatnonzero(self.chosen & (np.arange(len(self.chosen)) < self.twin)):
            if not faces.strip(int(h)):
                return None
        if not all(faces.end(*end) for end in self.ends) or not all(faces.patch(*patch) for patch in self.patches):
            return None
        return faces if check else faces.mesh()


def _crosses_itself(mesh: Mesh) -> bool:
    from greenware.measure.surface import Surface, self_crossings

    found = self_crossings(Surface(np.asarray(mesh.positions, np.float64)[mesh.indices], mesh.uv0))
    return bool(found and found["checked"])


def _alike(positions: np.ndarray, normals: np.ndarray, carried: np.ndarray) -> np.ndarray:
    """For each vertex, the first with its place, normal, values and colours whose UV is so near that an engine takes
    the two for one: Unreal's mesh build does within 1/1024 (MeshBuild.h, UVsEqual) and gives both one UV."""
    near = [NORMALS_ALIKE] * 3 + [UV_ALIKE] * 2 + [1e-6] * (carried.shape[1] - 2)
    rows = np.hstack([normals, carried]).tolist()
    same, seen = np.arange(len(rows)), {}
    for i, place in enumerate(map(tuple, np.round(positions, 7).tolist())):
        for j in seen.setdefault(place, []):
            if all(abs(a - b) <= n for a, b, n in zip(rows[i], rows[j], near)):
                same[i] = j
                break
        else:
            seen[place].append(i)
    return same


def _after(h):
    return h - h % 3 + (h + 1) % 3


def _before(h):
    return h - h % 3 + (h + 2) % 3


def _profile(a: np.ndarray, knee: np.ndarray, b: np.ndarray, segments: int) -> list[np.ndarray]:
    """The points between `a` and `b` on the arc that leaves one face at `a` and joins the other at `b`, where `knee`
    is the old edge: part of a circle, or of an ellipse where `a` and `b` are not as far from it."""
    u, v = a - knee, b - knee
    size = float(np.linalg.norm(u) * np.linalg.norm(v))
    bend = math.sqrt(max(0.0, (1.0 - float(u @ v) / size) / 2)) if size > 0 else 1.0
    out = []
    for i in range(1, segments):
        t = i / segments
        wa, wk, wb = (1 - t) ** 2, 2 * t * (1 - t) * bend, t ** 2
        out.append((wa * a + wk * knee + wb * b) / (wa + wk + wb))
    return out


class _Faces:
    """The triangles of one bevel at one width, with what each corner carries."""

    def __init__(self, plan: _Bevel, width: float, places: np.ndarray):
        self.plan, self.least = plan, 1e-4 * width ** 2
        self.places = list(places)
        mesh = plan.mesh
        self.ids = np.asarray(mesh.indices, np.int64)
        carried = [mesh.uv0] + [mesh.values[n][:, None] for n in sorted(mesh.values)]
        carried += [mesh.colors] if mesh.colors is not None else []
        self.carried = np.column_stack(carried).astype(np.float64)  # UV, values, colours: one row a drawn vertex
        self.kept = np.ones(len(self.ids), bool)
        self.rows: list[np.ndarray] = []  # each new vertex: its place, normal, and what it carries
        self.index: dict[bytes, int] = {}
        self.triangles: list[tuple[int, int, int]] = []  # vertices: the mesh's own, then the new ones
        self._moved: dict[tuple[int, int], np.ndarray] = {}

    def vertex(self, point: int, normal: np.ndarray, carried: np.ndarray) -> int:
        row = np.concatenate([self.places[point], np.round(np.concatenate([normal, carried]), DIGITS) + 0.0])
        key = row.tobytes()
        if key not in self.index:
            self.index[key] = len(self.carried) + len(self.rows)
            self.rows.append(row)
        return self.index[key]

    def add(self, points, made, way: np.ndarray, least: float) -> bool:
        """One triangle, if it has an area and faces `way`."""
        a, b, c = (self.places[p] for p in points)
        u, v = (b - a).tolist(), (c - a).tolist()
        x, y, z = way
        lean = (x * (u[1] * v[2] - u[2] * v[1]) + y * (u[2] * v[0] - u[0] * v[2]) + z * (u[0] * v[1] - u[1] * v[0]))
        self.triangles.append(tuple(made))
        return lean > least

    def shares(self, t: int, place: np.ndarray) -> np.ndarray:
        """How much of each of triangle t's corners a place in its plane takes."""
        i0, i1, i2 = self.plan.faces[t]
        base = self.plan.base
        ax, ay, az = float(base[i0, 0]), float(base[i0, 1]), float(base[i0, 2])
        bx, by, bz = float(base[i1, 0]) - ax, float(base[i1, 1]) - ay, float(base[i1, 2]) - az
        cx, cy, cz = float(base[i2, 0]) - ax, float(base[i2, 1]) - ay, float(base[i2, 2]) - az
        px, py, pz = float(place[0]) - ax, float(place[1]) - ay, float(place[2]) - az
        n = self.plan.cross[t]
        nx, ny, nz = float(n[0]), float(n[1]), float(n[2])
        nn = nx * nx + ny * ny + nz * nz
        v = ((py * cz - pz * cy) * nx + (pz * cx - px * cz) * ny + (px * cy - py * cx) * nz) / nn
        w = ((by * pz - bz * py) * nx + (bz * px - bx * pz) * ny + (bx * py - by * px) * nz) / nn
        return np.array([1.0 - v - w, v, w])

    def at(self, t: int, place: np.ndarray, *, inside: bool = False) -> np.ndarray:
        """What triangle t carries at a place in its plane: past its edges the texture runs on, but the values stop."""
        share = self.shares(t, place)
        held = np.maximum(share, 0.0)
        out = (held / held.sum()) @ self.carried[self.ids[t]]
        if not inside:
            out[:2] = share @ self.carried[self.ids[t]][:, :2]
        return out

    def on(self, h: int, point: int) -> np.ndarray:
        """What the corner at the foot of half-edge h carries once it has moved to `point`."""
        vertex = int(self.ids.ravel()[h])
        if (vertex, point) not in self._moved:
            best, held, at = h, -math.inf, h
            around = []
            while not around or at != h:
                around.append(at)
                at = int(self.plan.twin[_before(at)])
            for other in sorted(around):
                if int(self.ids.ravel()[other]) == vertex:
                    least = float(self.shares(other // 3, self.places[point]).min())
                    if least > held + 1e-9:
                        best, held = other, least
            self._moved[vertex, point] = self.at(best // 3, self.places[point], inside=True)
        return self._moved[vertex, point]

    def old(self, t: int) -> bool:
        """One of the shape's own triangles, with its corners moved."""
        self.kept[t] = False
        plan, points, made = self.plan, [], []
        for h in range(3 * t, 3 * t + 3):
            for p in (int(plan.far[h]), *plan.inset.get(h, ()), int(plan.near[h])):
                if points and points[-1] == p:
                    continue
                points.append(p)
                made.append(int(self.ids.ravel()[h]) if p == plan.faces.ravel()[h] and not plan.renormed[h]
                            else self.vertex(p, plan.normal[h], self.on(h, p)))
        if points[0] == points[-1]:
            points.pop(), made.pop()
        n = plan.cross[t]
        nx, ny, nz = float(n[0]), float(n[1]), float(n[2])
        least = min(self.least, 1e-4 * math.sqrt(nx * nx + ny * ny + nz * nz))
        done = len(self.triangles)
        for apex in range(len(points)):
            p, m = points[apex:] + points[:apex], made[apex:] + made[:apex]
            if all([self.add((p[0], p[i], p[i + 1]), (m[0], m[i], m[i + 1]), plan.flat[t], least)
                    for i in range(1, len(p) - 1)]):
                return True
            del self.triangles[done:]
        return False if len(points) == 3 else self.clipped(points, made, plan.flat[t], least)

    def clipped(self, points: list[int], made: list[int], way: np.ndarray, least: float) -> bool:
        """A face with a corner that turns inward: no one corner sees all the others."""
        x = _unit(self.places[points[1]] - self.places[points[0]])
        y = np.array([way[1] * x[2] - way[2] * x[1], way[2] * x[0] - way[0] * x[2], way[0] * x[1] - way[1] * x[0]])
        flat = np.round([[self.places[p] @ x, self.places[p] @ y] for p in points], DIGITS)
        try:
            tris = _ear_clip(flat)
        except ValueError:
            return False
        return all([self.add([points[i] for i in tri], [made[i] for i in tri], way, least) for tri in tris])

    def profile(self, h: int) -> tuple[list[int], np.ndarray, np.ndarray]:
        """At the foot of chosen half-edge h: the points across the edge, from its first face to its second, with their
        normals and what each carries."""
        plan = self.plan
        back = int(plan.twin[h])
        points, normals, across = plan.arc[h], plan.arc_normals(h), int(_after(back))
        mine, theirs = (h, across) if h < back else (across, h)
        if h < back:
            points, normals = points[::-1], normals[::-1]
        f = np.arange(plan.segments + 1)[:, None] / plan.segments
        here = self.on(mine, points[0])
        carried = (1 - f) * here + f * self.on(theirs, points[-1])
        # The texture runs on along the first face, from the cut to where the edge was.
        corner = plan.base[plan.faces.ravel()[h]]
        way = _unit(plan.base[plan.faces.ravel()[_after(h)]] - corner)
        edge = corner + way * float((self.places[points[0]] - corner) @ way)
        carried[:, :2] = (1 - f) * here[:2] + f * self.at(min(h, back) // 3, edge, inside=True)[:2]
        return points, normals, carried

    def strip(self, h: int) -> bool:
        plan, back = self.plan, int(self.plan.twin[h])
        (p, *foot), (q, *tip) = self.profile(h), self.profile(back)
        x = [self.vertex(*row) for row in zip(p, *foot)]
        y = [self.vertex(*row) for row in zip(q, *tip)]
        way = _unit(plan.flat[h // 3] + plan.flat[back // 3])
        for i in range(plan.segments):
            for points, made in (((p[i], p[i + 1], q[i + 1]), (x[i], x[i + 1], y[i + 1])),
                                 ((p[i], q[i + 1], q[i]), (x[i], y[i + 1], y[i]))):
                if len(set(points)) == 3 and not self.add(points, made, way, self.least):
                    return False
        return True

    def end(self, points: list[int], facing: np.ndarray, t: int) -> bool:
        """The flat end of a bevel."""
        made = [self.vertex(p, facing, self.at(t, self.places[p])) for p in points]
        return all([self.add((points[0], points[i], points[i + 1]), (made[0], made[i], made[i + 1]), facing, self.least)
                    for i in range(1, len(points) - 1) if len({points[0], points[i], points[i + 1]}) == 3])

    def patch(self, fan: list[int], polygon: list[int], normals: list) -> bool:
        """What the strips leave open where three or more edges meet."""
        plan = self.plan
        n, t = len(polygon), fan[0] // 3
        around = np.array([self.places[p] for p in polygon])
        facing = _unit(np.sum(normals, axis=0))
        beside: dict[int, np.ndarray] = {}  # the values and colours of the strips and faces around it
        for h in fan:
            if plan.chosen[h]:
                points, _, carried = self.profile(h)
                beside.update(zip(points, carried[:, 2:]))
            beside.setdefault(int(plan.near[h]), self.on(h, int(plan.near[h]))[2:])

        def carry(place, values):
            return np.r_[self.at(t, place)[:2], values]

        made = [self.vertex(p, nn, carry(place, beside[p])) for p, nn, place in zip(polygon, normals, around)]
        if n == 3:
            return self.add(polygon, made, facing, self.least)
        done = len(self.triangles)
        # A middle pushed out stays inside the shape where every edge turns outward: there no point behind all the faces
        # is outside it. Elsewhere it is pushed only as far as stays behind every face, or else the ring is closed
        # from its deepest point that can see the rest.
        hollow = bool(plan.inward[fan].any())
        centre, rise = around.mean(axis=0), 0.0
        if plan.segments > 1:  # out to where a ball that meets the ring square on would reach
            up = (around - centre) @ facing
            flat = around - centre - up[:, None] * facing
            size = np.linalg.norm(flat, axis=1)
            lean = np.einsum("ij,ij->i", normals, flat)
            rise = float(np.mean(up + lean / (1.0 + np.asarray(normals) @ facing)))
        # Never out past a face of the corner: where one is narrow there, the ball's top would stand outside the shape.
        flats = plan.flat[[h // 3 for h in fan]]
        depth, slope = flats @ (plan.base[plan.faces.ravel()[fan[0]]] - centre), flats @ facing
        ahead = (slope > 1e-9) & (depth >= 0)
        top = float(min(depth[ahead] / slope[ahead], default=rise))
        rise = min(rise, top)
        values = np.mean([beside[p] for p in polygon], axis=0)
        corner = plan.base[plan.faces.ravel()[fan[0]]]
        heights = (rise, (rise + top) / 2, top, 0.0)
        if hollow:
            heights = [out for out in heights if (flats @ (centre + facing * out - corner)).max() <= 1e-9]
        for out in heights:  # the first that leaves no triangle folded under
            place = centre + facing * out
            self.places.append(np.round(place, DIGITS) + 0.0)
            hub = len(self.places) - 1
            mid = self.vertex(hub, facing, carry(place, values))
            if all([self.add((hub, polygon[i], polygon[(i + 1) % n]), (mid, made[i], made[(i + 1) % n]),
                             facing + normals[i] + normals[(i + 1) % n], self.least) for i in range(n)]):
                return True
            del self.triangles[done:]
        for low in np.argsort(np.round(around @ facing, DIGITS), kind="stable") if hollow else ():
            turned = [(low + i) % n for i in range(n)]
            if all([self.add((polygon[low], polygon[i], polygon[j]), (made[low], made[i], made[j]), facing, self.least)
                    for i, j in zip(turned[1:], turned[2:])]):
                return True
            del self.triangles[done:]
        return self.clipped(polygon, made, facing, self.least)

    def flatten(self) -> None:
        """A triangle that its corners' normals lean away from, as beside a blade's edge, is shaded flat instead."""
        rows, new = np.array(self.rows), len(self.carried)
        places = np.vstack([self.plan.mesh.positions, rows[:, :3]])
        normals = np.vstack([self.plan.mesh.normals, rows[:, 3:6]])
        carried = np.vstack([self.carried, rows[:, 6:]])
        tris = np.array(self.triangles, dtype=np.int64)
        for i in _against_normals(places, normals, tris):
            facing = np.round(_unit(_crosses(places[tris[i]][None])[0]), DIGITS) + 0.0
            self.triangles[i] = tuple(new + len(self.rows) + c for c in range(3))
            self.rows += [np.concatenate([places[v], facing, carried[v]]) for v in tris[i]]

    def mesh(self) -> Mesh:
        mesh = self.plan.mesh
        self.flatten()
        rows = np.array(self.rows)
        triangles = np.vstack([self.ids[self.kept], np.array(self.triangles, dtype=np.int64)])
        used, out = np.unique(triangles, return_inverse=True)
        positions = np.vstack([mesh.positions, rows[:, :3]])[used]
        normals = np.vstack([mesh.normals, rows[:, 3:6]])[used]
        carried = np.vstack([self.carried, rows[:, 6:]])[used]
        names = sorted(mesh.values)
        whole, again = np.unique(_alike(positions, normals, carried)[out.ravel()], return_inverse=True)
        positions, normals, carried, out = positions[whole], normals[whole], carried[whole], again
        colours = None
        if mesh.colors is not None:
            colours = np.clip(carried[:, 2 + len(names):], 0.0, 1.0).astype(np.float32)
        return Mesh(positions, normals, carried[:, :2].copy(), out.reshape(-1, 3).astype(np.uint32),
                    {name: carried[:, 2 + i].copy() for i, name in enumerate(names)}, colors=colours)
