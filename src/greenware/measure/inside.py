"""Where a part its author said sits inside another shows through it: asset.inside(inner, outer, fit=).

A fault is a place where the inner part's triangles pass through the outer part's. Each crossing splits the inner
part's surface into patches. How far a patch stands out is the farthest any of it gets from the outer part, of what
lies straight over the hole it makes: a point counts when the outer part's nearest point to it is buried in the inner
part. So an arm through a jacket's side is measured by the arm, and not by the hand that hangs by the hip below it.

What leaves by an opening crosses nothing: a leg below a hem, a hand past a cuff. A patch that also reaches the inside
by another way, such as an arm that left by its cuff and brushes the hip, is no fault. The flat ends of an outer tube,
stem, loft, sweep, cylinder or revolve are openings unless ends="closed". Which way is out is judged from the shape,
not the winding. Where outer parts overlap, what of one lies within another is no surface.

Nothing is measured from a face whose wall is many times as deep as the thinnest wall a patch crossed beside it: the
end of a wall, such as a garment's thick hem, a crate's rim or a cabinet side's front edge, is not its far side. Of a
part held, such a face is an end only where the patch came in by a face of the hollow, first on the way along the
edge, and the face is not opposite that one. What stands out of a cup's thick base came in by none: the base's
underside is its far side, however thick.

The author says how the inner part fits. Worn, as clothes over a body: out is in front of
the outer part's outside, and the face of a closed garment toward the body is no outside, nor what one closed piece
goes round of another, as trouser legs tucked into a seat. Set into the outer part's material, as a core: out is
wherever it leaves that material. Held in a hollow of it, as bottles in a crate: sinking into a wall is no fault, and
out is past a wall's far side, an outer wall or one between two hollows.

At rest, two things more are looked for: a part nearer the outer one's surface than the margin, and an inner part
that is wholly outside. Three rules on a figure in 36 moments took 7 seconds at 34,000 triangles and 12 at 70,000, or
9 and 19 with faults all over it (the Windows PC, 11 December 2026).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import manifold3d
import numpy as np

from greenware.bundle.frame import from_gltf
from greenware.errors import GreenwareError
from greenware.measure.surface import _crossing_tolerance, crossing_pairs

FACING = 0.5  # the two surfaces face the same way: the cosine of 60 degrees
TOLERANCE_M = 1e-5  # no nearer than this counts as out: the GLB's 32-bit places are no finer far from the origin
BLOCK = 16  # triangles, or points, in one box of the nearest-triangle search
PAIRS = 400_000  # pairs compared at once, which bounds the memory the search holds
MOST = 5_000_000  # triangles times moments a check may take over all the rules; past it, the rest pose alone is checked
MOST_AT_REST = 500_000  # and past this many triangles, nothing is
LOOKS, LOOKS_POSED = 2_000, 300  # points of the inner parts looked at for the farthest, at rest and in each pose
COARSE, GRID = 24, 28  # triangles larger than the hole in them that are looked at closer, and rows of points on each
HEM = 4  # a wall's end, as a hem or a rim, is a face this many times as deep as the thinnest wall crossed beside it
ODD = 0.1  # a part said to be set in with less of itself than this in the material, or held with more than all but
# this, gets a note that the fit said may be wrong
FEW = 8  # of the farthest points of a patch, how many are tried, until one is in the open
MUCH_WORSE_M = 5e-4  # a pose is named where a place stands out this much farther in it than at rest


def _unit(v):
    size = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, size, out=np.zeros_like(v), where=size > 0)


def _dot(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _curve_order(points) -> np.ndarray:
    """The points' order along a curve that keeps neighbours together (Morton's), ten bits an axis."""
    lo = points.min(axis=0)
    span = float((points.max(axis=0) - lo).max()) or 1.0
    cell = np.minimum((points - lo) / span * 1024, 1023).astype(np.int64)
    key = np.zeros(len(points), dtype=np.int64)
    for bit in range(10):
        for axis in range(3):
            key |= ((cell[:, axis] >> bit) & 1) << (3 * bit + axis)
    return np.argsort(key, kind="stable")


def _box_gap(lo_a, hi_a, lo_b, hi_b):
    """The squared gap between boxes; 0 where they meet."""
    gap = np.maximum(0.0, np.maximum(lo_b - hi_a, lo_a - hi_b))
    return _dot(gap, gap)


def _expand(starts, stops):
    """Every whole number from each start to its stop, and which row each came from."""
    count = stops - starts
    which = np.repeat(np.arange(len(starts)), count)
    first = np.cumsum(count) - count
    return which, starts[which] + np.arange(len(which)) - first[which]


def closest(p, a, b, c):
    """The weights of each triangle's corners at its point nearest to p, with zeros exact on an edge or a corner
    (Ericson, Real-Time Collision Detection, 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    bp, cp = p - b, p - c
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        v_ab = d1 / (d1 - d3)
        w_ac = d2 / (d2 - d6)
        w_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        area = va + vb + vc
        v_in, w_in = vb / area, vc / area
    zero, one = np.zeros_like(d1), np.ones_like(d1)
    when = [(d1 <= 0) & (d2 <= 0), (d3 >= 0) & (d4 <= d3), (d6 >= 0) & (d5 <= d6),
            (vc <= 0) & (d1 >= 0) & (d3 <= 0), (vb <= 0) & (d2 >= 0) & (d6 <= 0),
            (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)]
    v = np.select(when, [zero, one, zero, v_ab, zero, 1 - w_bc], v_in)
    w = np.select(when, [zero, zero, one, zero, w_ac, w_bc], w_in)
    v, w = np.nan_to_num(v), np.nan_to_num(w)
    return np.stack([np.where(v + w >= 1, 0.0, 1 - v - w), v, w], axis=-1)


class Near:
    """Finds each point's nearest triangle of `faces`, and the weights of its corners at the nearest place.

    Triangles, and points, go in boxes of BLOCK neighbours. A triangle's middle is never nearer than the triangle, so
    the nearest middle gives each point a distance to beat. Only the triangles that could beat it are compared. With
    `within`, a point farther than that from them all gets some corner of one."""

    def __init__(self, faces):
        self.middle = faces.mean(axis=1)
        self.by = _curve_order(self.middle)
        self.faces, self.middle = faces[self.by], self.middle[self.by]
        self.reach = np.sqrt(((self.faces - self.middle[:, None]) ** 2).sum(axis=2).max(axis=1))
        self.starts = np.arange(0, len(faces), BLOCK)
        self.ends = np.append(self.starts[1:], len(faces))
        self.box_lo = np.minimum.reduceat(self.faces.min(axis=1), self.starts, axis=0)
        self.box_hi = np.maximum.reduceat(self.faces.max(axis=1), self.starts, axis=0)
        self.s_starts = np.arange(0, len(self.starts), BLOCK)
        self.s_ends = np.append(self.s_starts[1:], len(self.starts))
        self.s_lo = np.minimum.reduceat(self.box_lo, self.s_starts, axis=0)
        self.s_hi = np.maximum.reduceat(self.box_hi, self.s_starts, axis=0)

    def __call__(self, spots, within=np.inf):
        n = len(spots)
        if not n:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 3))
        order = _curve_order(spots)
        spots, faces, middle, reach = spots[order], self.faces, self.middle, self.reach
        starts, ends, box_lo, box_hi = self.starts, self.ends, self.box_lo, self.box_hi
        best, tri, weights = np.full(n, np.inf), np.zeros(n, dtype=np.int64), np.tile([1.0, 0, 0], (n, 1))
        beat = np.full(n, within)

        def middles(s, t):
            off = spots[s] - middle[t]
            d = np.sqrt(_dot(off, off))
            np.minimum.at(beat, s, d)
            return d

        mine = np.arange(0, n, BLOCK)
        use_super = len(starts) > 64
        rows = max(1, 1_000_000 // (len(self.s_starts) if use_super else len(starts)))
        for at in range(0, len(mine), rows):
            chunk = mine[at:at + rows]
            stop = np.minimum(chunk + BLOCK, n)
            here = slice(int(chunk[0]), int(stop[-1]))
            lo = np.minimum.reduceat(spots[here], chunk - chunk[0], axis=0)
            hi = np.maximum.reduceat(spots[here], chunk - chunk[0], axis=0)
            if use_super:
                s_gap = _box_gap(lo[:, None], hi[:, None], self.s_lo[None], self.s_hi[None])
                if within == np.inf:
                    sh = s_gap.argmin(axis=1)
                    sp, leaf = _expand(self.s_starts[sh], self.s_ends[sh])
                    lg = _box_gap(lo[sp], hi[sp], box_lo[leaf], box_hi[leaf])
                    # Pick the closest leaf box within each spot-chunk's nearest super-box
                    order_h = np.lexsort((lg, sp))
                    first_h = order_h[np.append(True, sp[order_h][1:] != sp[order_h][:-1])]
                    home = leaf[first_h]
                    which, s = _expand(chunk, stop)
                    pair, t = _expand(starts[home[which]], ends[home[which]])
                    middles(s[pair], t)
                goal_sq = np.maximum.reduceat(beat[here], chunk - chunk[0]) ** 2
                sb, sbox = np.nonzero(s_gap <= goal_sq[:, None])
                if not len(sb):
                    continue
                sp, box = _expand(self.s_starts[sbox], self.s_ends[sbox])
                b = sb[sp]
                l_gap = _box_gap(lo[b], hi[b], box_lo[box], box_hi[box])
                keep_b = l_gap <= goal_sq[b]
                if not keep_b.any():
                    continue
                b, box, l_gap = b[keep_b], box[keep_b], l_gap[keep_b]
                by_gap = np.argsort(l_gap, kind="stable")
                b, box = b[by_gap], box[by_gap]
            else:
                gap = _box_gap(lo[:, None], hi[:, None], box_lo[None], box_hi[None])
                if within == np.inf:
                    home = gap.argmin(axis=1)
                    which, s = _expand(chunk, stop)
                    pair, t = _expand(starts[home[which]], ends[home[which]])
                    middles(s[pair], t)
                goal = np.maximum.reduceat(beat[here], chunk - chunk[0])
                b, box = np.nonzero(gap <= (goal ** 2)[:, None])
                if not len(b):
                    continue
                by_gap = np.argsort(gap[b, box], kind="stable")
                b, box = b[by_gap], box[by_gap]
            most = max(1, PAIRS // BLOCK ** 2)  # pairs of boxes at once
            for k in range(0, len(b), most):
                pair, s = _expand(chunk[b[k:k + most]], stop[b[k:k + most]])
                boxes = box[k:k + most][pair]
                keep = _box_gap(spots[s], spots[s], box_lo[boxes], box_hi[boxes]) <= beat[s] ** 2
                if not keep.any():
                    continue
                s, boxes = s[keep], boxes[keep]
                pair, t = _expand(starts[boxes], ends[boxes])
                s = s[pair]
                d = middles(s, t)
                keep = d - reach[t] <= beat[s]
                if not keep.any():
                    continue
                s, t = s[keep], t[keep]
                f = faces[t]
                part = closest(spots[s], f[:, 0], f[:, 1], f[:, 2])
                off = spots[s] - (part[:, 0:1] * f[:, 0] + part[:, 1:2] * f[:, 1] + part[:, 2:3] * f[:, 2])
                d = _dot(off, off)
                better = d < best[s]
                if not better.any():
                    continue
                s, t, d, part = s[better], t[better], d[better], part[better]
                first = np.lexsort((t, d, s))
                first = first[np.append(True, s[first][1:] != s[first][:-1])]
                best[s[first]], tri[s[first]], weights[s[first]] = d[first], t[first], part[first]
                beat[s[first]] = np.minimum(beat[s[first]], np.sqrt(d[first]))
        out_tri, out_weights = np.empty_like(tri), np.empty_like(weights)
        out_tri[order], out_weights[order] = self.by[tri], weights
        return out_tri, out_weights


def _components(count: int, pairs) -> np.ndarray:
    """A number for each of `count` things, the same for those joined by pairs."""
    label = np.arange(count)
    while True:
        a, b = label[pairs[:, 0]], label[pairs[:, 1]]
        differ = a != b
        if not differ.any():
            return label
        pairs, a, b = pairs[differ], a[differ], b[differ]
        np.minimum.at(label, np.maximum(a, b), np.minimum(a, b))
        while (label != label[label]).any():
            label = label[label]


def _along(start, way, a, ab, ac) -> np.ndarray:
    """How far along each line, from its start its way, it meets each triangle (a, a + ab, a + ac): nan if not."""
    start, way = start[:, None], way[:, None]
    h = np.cross(way, ac[None])
    under = _dot(ab[None], h)
    under = np.where(np.abs(under) < 1e-15, np.nan, under)
    v, q = _dot(start - a, h) / under, np.cross(start - a, ab[None])
    w = _dot(way, q) / under
    return np.where((v >= 0) & (w >= 0) & (v + w <= 1), _dot(ac[None], q) / under, np.nan)


def _least(group, value, few=FEW) -> np.ndarray:
    """The few rows of each group with the least value, the least first."""
    by = np.lexsort((value, group))
    first = np.flatnonzero(np.append(True, group[by][1:] != group[by][:-1])) if len(by) else by
    return by[np.arange(len(by)) - np.repeat(first, np.diff(np.append(first, len(by)))) < few]


@dataclass
class Body:
    """Several parts' surfaces at full detail as one mesh, each part's corners welded by place."""

    verts: np.ndarray  # (v, 3) at rest, the asset's frame
    tris: np.ndarray  # (t, 3)
    owner: np.ndarray  # (t,) the part each triangle is of
    gltf: np.ndarray  # (v, 3) as the GLB holds them
    joints: np.ndarray | None  # (v, 4)
    weights: np.ndarray | None
    opening: np.ndarray  # (t,) the triangles of a flat end that counts as an opening

    def __post_init__(self):
        sides = np.sort(self.tris[:, [[1, 2], [2, 0], [0, 1]]], axis=2).reshape(-1, 2)
        packed = (sides[:, 0].astype(np.int64) << 32) | sides[:, 1].astype(np.int64)
        uniq, ids, counts = np.unique(packed, return_inverse=True, return_counts=True)
        self.edges = np.column_stack((uniq >> 32, uniq & 0xFFFFFFFF))
        self.sides = ids.reshape(-1, 3)  # each triangle's edge opposite each corner
        self.rim_edge = counts == 1
        open_ = self.owner[self.rim_edge[self.sides].any(axis=1)]
        self.closed = ~np.isin(self.owner, open_)  # (t,) its part has no open edge
        self.solid = self.closed & ~np.isin(self.owner, self.owner[self.opening])  # nor a flat end that is an opening
        self.rim_edge[self.sides[self.opening].ravel()] = True
        self.rim_vert = np.zeros(len(self.verts), dtype=bool)
        self.rim_vert[self.edges[self.rim_edge].ravel()] = True
        self.of_vert = np.empty(len(self.verts), dtype=np.int64)  # one triangle at each corner
        self.of_vert[self.tris.ravel()] = np.repeat(np.arange(len(self.tris)), 3)
        self.parts = np.unique(self.owner).tolist()
        self.buried = np.zeros(len(self.tris), dtype=bool)  # within another closed part, as where two staves overlap

    def posed(self, mats) -> np.ndarray:
        if self.joints is None or mats is None:
            return self.verts
        at = mats[self.joints]
        moved = np.einsum("vkij,vj->vki", at[:, :, :3, :3], self.gltf) + at[:, :, :3, 3]
        return from_gltf(np.einsum("vk,vki->vi", self.weights, moved))

    def rigid(self, mats) -> np.ndarray:
        """Which of the bones' motions each triangle follows whole; -1 for one that bends."""
        _, kinds = np.unique(np.round(mats.reshape(len(mats), -1), 5) + 0.0, axis=0, return_inverse=True)
        if self.joints is None:
            return np.full(len(self.tris), -1)
        k = np.where(self.weights > 0, kinds.ravel()[self.joints], -2)
        top = k.max(axis=1)
        tri = np.where(((k == top[:, None]) | (k == -2)).all(axis=1), top, -1)[self.tris]
        return np.where((tri == tri[:, :1]).all(axis=1), tri[:, 0], -1)


def body(bundle, record, ids, open_ends=False) -> Body | None:
    """The named parts' surfaces, of those drawn at full detail."""
    from greenware.draw.merge import world_transforms

    layout = bundle.sidecar["values"]["part"]
    wanted = np.array(sorted(ids))
    pieces: dict[int, list] = {}
    for prim, rest, _ in bundle.at_rest(0):
        owner = prim.uv_sets[layout["set"]][:, "xy".index(layout["channel"])][prim.indices[:, 0]].astype(np.int64)
        for ident in np.intersect1d(wanted, owner):
            used, tris = np.unique(prim.indices[owner == ident], return_inverse=True)
            extra = (prim.joints[used], prim.weights[used]) if prim.joints is not None else (None, None)
            pieces.setdefault(int(ident), []).append((rest[used], tris.reshape(-1, 3), *extra))
    worlds = world_transforms(record, 0) if open_ends else {}
    made, count = [], 0
    for ident, chunks in sorted(pieces.items()):
        base = np.cumsum([0] + [len(c[0]) for c in chunks])
        tris = np.concatenate([c[1] + b for c, b in zip(chunks, base)])
        places, first, weld = np.unique(np.concatenate([c[0] for c in chunks]), axis=0, return_index=True,
                                        return_inverse=True)
        tris = weld.ravel()[tris]
        tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])]
        if not len(tris):
            continue
        verts = from_gltf(places)
        ends = (_open_ends(verts, tris, record.parts[ident].shape, worlds[ident]) if open_ends
                else np.zeros(len(tris), dtype=bool))
        joints, weights = (None if chunks[0][k] is None else np.concatenate([c[k] for c in chunks])[first]
                           for k in (2, 3))
        made.append((verts, _outward(verts, tris) + count, np.full(len(tris), ident), places, joints, weights, ends))
        count += len(verts)
    if not made:
        return None
    return Body(*(None if c[0] is None else np.concatenate(c) for c in zip(*made)))


def _outward(verts, tris):
    """The triangles, turned about where they face the middle of what they go round. A nearly flat sheet goes round
    nothing, and stays as it was wound."""
    f = verts[tris] - verts.mean(axis=0)
    cross = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
    held, area = _dot(f[:, 0], cross).sum() / 6, np.linalg.norm(cross, axis=1).sum() / 2
    return tris[:, ::-1] if held < -0.01 * area ** 1.5 else tris


class Stand:
    """A body as it stands at one moment."""

    def __init__(self, body: Body, mats=None):
        self.body, self.verts, self._near = body, body.posed(mats), {}
        self.faces = self.verts[body.tris]

    @cached_property
    def normals(self):
        """Which way each triangle, edge and corner faces: an edge by its two triangles, a corner by its triangles'
        angles there."""
        f, b = self.faces, self.body
        face = _unit(np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]))
        edge = np.stack([np.bincount(b.sides.ravel(), np.repeat(face[:, k], 3), len(b.edges)) for k in range(3)], axis=1)
        one, two = _unit(np.roll(f, -1, axis=1) - f), _unit(np.roll(f, 1, axis=1) - f)
        angle = np.arccos(np.clip(_dot(one, two), -1, 1))
        vert = np.stack([np.bincount(b.tris.ravel(), (angle * face[:, k:k + 1]).ravel(), len(self.verts))
                         for k in range(3)], axis=1)
        return face, _unit(edge), _unit(vert)

    def side(self, points, part=None, within=np.inf):
        """Each point against the nearest point of the body, or of one part of it: how far in front of it the point
        is (below zero behind), the triangle there, the weights of its corners, the place, and whether the place is
        on an opening or its edge."""
        if part not in self._near:
            rows = np.flatnonzero(~self.body.buried if part is None else self.body.owner == part)
            self._near[part] = rows, Near(self.faces[rows])
        rows, near = self._near[part]
        tri, w = near(points, within)
        tri = rows[tri]
        at = self.places(tri, w)
        (face, edge, vert), b = self.normals, self.body
        n, rim, zeros = face[tri], b.opening[tri].copy(), (w == 0).sum(axis=1)
        on = zeros == 1
        e = b.sides[tri[on], w[on].argmin(axis=1)]
        n[on], rim[on] = edge[e], b.rim_edge[e]
        on = zeros == 2
        v = b.tris[tri[on], w[on].argmax(axis=1)]
        n[on], rim[on] = vert[v], b.rim_vert[v]
        off = points - at
        far = np.linalg.norm(off, axis=1)
        return np.where(_dot(off, n) > 0, far, -far), tri, w, at, rim

    def places(self, tri, at) -> np.ndarray:
        """The places at these weights of the triangles' corners."""
        return np.einsum("ki,kij->kj", at, self.faces[tri])

    def holds(self, points, part) -> np.ndarray:
        """Which points are within one part, or on it: behind its nearest point, where it has a surface."""
        far, tri, _, _, rim = self.side(points, part)
        return (far < TOLERANCE_M / 100) & (~rim | self.body.closed[tri])

    def hides(self, points, own, count_own=False) -> np.ndarray:
        """Which points another part than their own hides: they are within the parts taken together, or at the mouth
        of one, so that those go round nearly half of what is seen from there, or more."""
        out, ask = np.zeros(len(points)), np.zeros(len(points), dtype=bool)
        for part, (lo, hi) in self.boxes.items():
            ask |= (own != part) & ((points >= lo) & (points <= hi)).all(axis=1)
        ask = np.flatnonzero(ask)
        step = max(1, PAIRS // len(self.faces))
        for at in range(0, len(ask), step):
            k = ask[at:at + step]
            a, b, c = (self.faces[None, :, i] - points[k, None] for i in range(3))
            la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
            angle = np.arctan2(_dot(a, np.cross(b, c)), la * lb * lc + _dot(a, b) * lc + _dot(b, c) * la + _dot(c, a) * lb)
            counted = count_own | (self.body.owner != own[k, None])
            out[k] = (angle * counted).sum(axis=1) / (2 * np.pi)
        return out > 0.4

    @cached_property
    def boxes(self) -> dict[int, tuple]:
        """A box about each part, with room for its mouth."""
        f = {part: self.faces[self.body.owner == part].reshape(-1, 3) for part in self.body.parts}
        return {k: (x.min(axis=0) - np.ptp(x, axis=0) / 4, x.max(axis=0) + np.ptp(x, axis=0) / 4) for k, x in f.items()}


def _flat_ends(shape) -> list[tuple]:
    """Where a shape drawn from one end to the other has its ends, in its own frame: a point of each end, and the
    way it faces. Empty for any other shape."""
    from greenware.draw.growing import curve
    from greenware.draw.kinds import axis_frame

    p = shape.params
    if shape.kind in ("tube", "stem"):
        at, frames = curve(float(p["length"]), float(p.get("bend", 0.0)), np.array([0.0, float(p["length"])]))
        return [(at[0], -frames[0][:, 2]), (at[1], frames[1][:, 2])]
    if p.get("path") is not None and shape.kind in ("loft", "sweep") and not p.get("closed"):
        path = np.asarray(p["path"], dtype=np.float64)
        return [(path[0], _unit(path[0] - path[1])), (path[-1], _unit(path[-1] - path[-2]))]
    if shape.kind == "revolve":  # an end off the axis is closed flat, unless the turn is a part turn or a ring
        (r0, z0), (r1, z1) = p["profile"][0], p["profile"][-1]
        axis = np.asarray(axis_frame(p.get("axis", "+z")))[:, 2]
        up = np.sign(z1 - z0)
        return [(z * axis, face * axis) for r, z, face in ((r0, z0, -up), (r1, z1, up))
                if r > 0 and up and "angle" not in p]
    if shape.kind in ("cylinder", "loft"):
        way = np.asarray(axis_frame(p.get("axis", "+z")))[:, 2]
        return [(np.zeros(3), -way), (float(p["length"]) * way, way)]
    return []


def _open_ends(verts, tris, shape, world) -> np.ndarray:
    """The triangles of the part's flat ends."""
    from greenware.draw.mesh import place

    m = world @ place(shape.at, shape.turn)
    f = verts[tris]
    face = _unit(np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]))
    near = 1e-5 * float(np.linalg.norm(np.ptp(verts, axis=0))) + 1e-6
    out = np.zeros(len(tris), dtype=bool)
    for at, way in _flat_ends(shape):
        at, way = m[:3, :3] @ at + m[:3, 3], m[:3, :3] @ way
        on = (np.abs((verts - at) @ way) <= near)[tris].all(axis=1)
        out |= on & (face @ way > 0.999)
    return out


def poses(bundle) -> list[tuple[str, float]]:
    """The moments of the test clip the engines are checked at, each with a name."""
    table = bundle.sidecar.get("skeleton")
    if not table or bundle.skin is None:
        return []
    clip, names, out = table["clip"], [b["name"] for b in table["bones"]], []
    for t in clip["samples_s"]:
        i, key = divmod(int(t), 4)
        if i < len(names):
            low, high = clip["ranges"][names[i]]
            out.append((f"{names[i]} turned {high if key == 1 else low:g} degrees", t))
        else:
            out.append((f"every bone turned {clip['combined']['deg']:g} degrees", t))
    return out


# A triangle of an inner part that passes through one of an outer part's: the two triangles; the inner one's two edges
# that the outer one's plane cuts, whether the triangle itself cuts each, and each one's end in front of it; and the
# two ends of the stretch the triangles share.
CROSSING = np.dtype([("inner", np.int64), ("outer", np.int64), ("cut", np.int64, 2), ("within", bool, 2),
                     ("front", np.int64, 2), ("ends", float, (2, 3))])


def _crossings(inner: Stand, outer: Stand, some, others) -> np.ndarray | None:
    """Where these triangles of the inner parts pass through those of the outer parts; None when there are too many
    close together to compare."""
    out = [np.empty(0, CROSSING)]
    if len(some) and len(others):  # only those that reach the space both are in
        f, g = inner.faces[some], outer.faces[others]
        low, high = np.maximum(f.min((0, 1)), g.min((0, 1))), np.minimum(f.max((0, 1)), g.max((0, 1)))
        some = some[((f.max(axis=1) >= low) & (f.min(axis=1) <= high)).all(axis=1)]
        others = others[((g.max(axis=1) >= low) & (g.min(axis=1) <= high)).all(axis=1)]
    if not len(some) or not len(others):
        return out[0]
    faces = np.concatenate([inner.faces[some], outer.faces[others]])
    slices = crossing_pairs(faces, len(some))
    if slices is None:
        return None
    tol, _ = _crossing_tolerance(faces)
    for a, b, d, start, along, a1, b0, b1 in slices:
        x, rows = np.empty(len(a), CROSSING), np.arange(len(a))
        x["inner"], x["outer"] = a, b = some[a], others[b - len(some)]
        low, mid, high = np.argsort(d, axis=1).T
        above = d[rows, mid] > 0
        b0, b1 = np.minimum(b0, b1), np.maximum(b0, b1)
        x["cut"] = inner.body.sides[a[:, None], np.stack([mid, np.where(above, high, low)], axis=1)]
        x["within"] = np.stack([(b0 <= tol) & (b1 >= -tol), (b0 <= a1 + tol) & (b1 >= a1 - tol)], axis=1)
        x["front"] = inner.body.tris[a[:, None], np.stack([high, np.where(above, mid, high)], axis=1)]
        ends = np.maximum(np.minimum(0, a1), b0), np.minimum(np.maximum(0, a1), b1)
        x["ends"] = start[:, None] + np.stack(ends, axis=1)[..., None] * along[:, None]
        out.append(x)
    return np.concatenate(out)


@dataclass
class Peak:
    """One patch of an inner part that stands out of an outer one, where it stands out most."""

    out: float | None  # None where it passes through, and how far was not measured
    tri: int  # the inner part's triangle there
    at: np.ndarray  # and the weights of its corners
    outer: int  # the outer part
    verts: np.ndarray  # the patch's corners by the hole


class Rule:
    """One asset.inside(): its inner and outer parts."""

    def __init__(self, margin: float, inner: Body, outer: Body, fit: str):
        self.margin, self.inner, self.outer, self.fit = margin, Stand(inner), Stand(outer), fit
        self.deep = np.full(len(outer.tris), np.nan)  # how thick the wall is behind each outer triangle
        self.recess = np.full(len(outer.tris), -1, dtype=np.int8)  # of the outer triangles asked about, 1 where it is one
        self.through = np.zeros(0, dtype=bool)  # the patches in the faults looked at that went through a wall
        f = outer.verts[outer.tris]  # each triangle's corners, the middles of its edges, and its middle
        f = np.concatenate([f, (f + np.roll(f, 1, axis=1)) / 2, f.mean(axis=1, keepdims=True)], axis=1)
        for part in [p for p in outer.parts if outer.solid[outer.owner == p].all()]:  # a closed part's triangles within
            lo, hi = (g(f[outer.owner == part].reshape(-1, 3), axis=0) for g in (np.min, np.max))  # another are none
            ask = np.flatnonzero(outer.solid & (outer.owner != part) & ((f >= lo) & (f <= hi)).all(axis=(1, 2)))
            outer.buried[ask[self.outer.holds(f[ask].reshape(-1, 3), part).reshape(-1, 7).all(axis=1)]] = True

    def faults(self, inner: Stand, outer: Stand, crossings, new, most: int, whole=()) -> list[Peak]:
        """The patches beyond these crossings. Only those by the crossings from row `new` on are looked at, and all
        of the parts `whole`, which cross nothing: such a part may go round the outer one."""
        body, n = inner.body, len(inner.verts)
        uncut = np.ones(len(body.edges), dtype=bool)
        uncut[crossings["cut"][crossings["within"]]] = False
        joined, cut = body.edges[uncut], body.edges[~uncut]
        patch = _components(n, joined)
        new = crossings[new:]
        front = np.unique(np.append(new["front"][new["within"]], patch[body.tris[np.isin(body.owner, whole)]]))

        def grown(verts, steps):
            mask = np.zeros(n, dtype=bool)
            mask[verts] = True
            for _ in range(steps):
                mask[joined[mask[joined].any(axis=1)].ravel()] = True
            return mask

        def corners(verts):
            tri = body.of_vert[verts]
            return tri, (body.tris[tri] == verts[:, None]).astype(float), patch[verts]

        # What each crossing is of: the patches in front of the edges it cuts, and the hole.
        hole = self._holes(inner, outer, new)
        label = np.where(new["within"], patch[new["front"]], n + hole[:, None])
        few = _least(label[:, 0], np.arange(len(new)) * 7919 % max(1, len(new)))
        thin = np.full(n + len(inner.faces) + len(inner.verts), np.inf)  # the thinnest wall each of them crosses
        # Beside it: no other wall crossed on the way along the edge from the crossing to the patch.
        first = self._first(inner, outer, new)
        np.fmin.at(thin, label[few], np.where(first[few], self._deep(new["outer"][few])[:, None], np.inf))
        k = np.flatnonzero(first.ravel())  # held, the faces of a hollow each patch, or hole, came in by beside it
        k = k[self._recessed(new["outer"][k // 2])] if self.fit == "held" else k[:0]
        by = np.argsort(label.ravel()[k], kind="stable")
        came = label.ravel()[k][by], outer.normals[0][new["outer"][k // 2]][by]

        def end(of, wall):
            """Which of these points, of these patches and before these outer faces, are before a wall's end: a face
            many times as deep as the thinnest wall crossed beside it, as a thick garment's hem, a crate's rim or a
            cabinet side's front edge. Held, only if the patch came in by a face of the hollow and this face is not
            opposite one it came in by: what stands out of a cup's thick base came in by none."""
            hem = self._deep(wall) > HEM * thin[of]
            start, stop = np.searchsorted(came[0], of, "left"), np.searchsorted(came[0], of, "right")
            which, j = _expand(start, stop)
            opposite = np.zeros(len(of), dtype=bool)
            np.logical_or.at(opposite, which, _dot(came[1][j], outer.normals[0][wall][which]) < -FACING)
            return hem if self.fit != "held" else hem & (stop > start) & ~opposite

        self.through = np.zeros(len(thin), dtype=bool)
        if self.fit == "held":  # through a wall from one hollow into another: the side that reaches less far went through
            edge, k = body.edges[new["cut"]][new["within"]], np.flatnonzero(new["within"].ravel()) // 2
            ahead = label[new["within"]]
            back = patch[np.where(edge[:, 0] == new["front"][new["within"]], edge[:, 1], edge[:, 0])]
            keep = self._recessed(new["outer"][k]) & (back != ahead)
            ahead, back, face = ahead[keep], back[keep], new["outer"][k[keep]]
            way, group = outer.normals[0][face], _components(len(thin), np.column_stack([back, ahead]))[ahead]
            for g in np.unique(group).tolist():
                mine = np.flatnonzero(group == g)
                sides = [mine[way[mine] @ way[mine[0]] > 0.5], mine[way[mine] @ way[mine[0]] < -0.5]]  # facing apart
                if not len(sides[1]) or np.intersect1d(ahead[sides[0]], ahead[sides[1]]).size:
                    continue
                a, b = face[sides[0][0]], face[sides[1][0]]  # the two faces of one wall, its thickness apart
                if not abs((outer.faces[a, 0] - outer.faces[b, 0]) @ way[mine[0]] - self.deep[a]) <= 0.05 * self.deep[a] + 1e-4:
                    continue
                reach = [max(float(((inner.verts[patch == p] - outer.faces[face[m[0]], 0]) @ way[m[0]]).max())
                             for p in np.unique(ahead[m])) for m in sides]
                self.through[np.unique(ahead[sides[int(reach[1] < reach[0])]])] = True
        # Points of each patch: those by its holes, and others from all over it.
        near = grown(front, 2)
        verts = np.flatnonzero(near)
        rest = np.flatnonzero(np.isin(patch, patch[front]) & ~near)
        rest = rest[np.argsort(patch[rest], kind="stable")]
        verts = np.concatenate([verts[::max(1, len(verts) // most)], rest[::max(1, len(rest) // most)]])
        points = zip(corners(verts), self._closer(inner, outer, new, hole, patch, GRID if most == LOOKS else GRID // 2))
        tri, at, of = (np.concatenate(x) for x in points)
        far, wall, _, under, rim = outer.side(spots := inner.places(tri, at))
        # A patch that also reaches the inside some other way got out by an opening, unless the hole is by its edge.
        within = np.flatnonzero((far < -TOLERANCE_M) & (~rim | outer.body.closed[wall]))
        hollow = np.flatnonzero(far > TOLERANCE_M)[:LOOKS]
        within = np.append(within, hollow[self._kept(spots[hollow], wall[hollow], of[hollow])])
        within = within[(of[within] < n) & ~near[body.tris[tri[within]]].any(axis=1)]
        left = np.setdiff1d(of[within], patch[cut[patch[cut[:, 0]] == patch[cut[:, 1]]].ravel()])
        left = left if self.fit != "set" else left[:0]  # what is set in has no opening to leave by
        # Nor one in front of both faces of a thick wall: a bulge by its hem is the same patch inside and out.
        mine = np.isin(label, left).any(axis=1)
        within = self._kept(inner.verts[new["front"][mine, 0]], new["outer"][mine], label[mine, 0])
        left = np.setdiff1d(left, np.intersect1d(label[mine][within], label[mine][~within]))
        best: dict[int, Peak] = {}

        def look(tri, at, of, far, wall, under, rim):
            ok = np.flatnonzero((far > TOLERANCE_M) & ~rim & ~np.isin(of, left))
            for part in np.unique(body.owner[tri[ok]]):  # over the hole
                mine = ok[body.owner[tri[ok]] == part]
                ok = np.setdiff1d(ok, mine[~inner.holds(under[mine], int(part))])
            # Beside the wall: not before its end, such as a thick garment's hem or a crate's rim.
            ok = ok[~self._kept(inner.places(tri[ok], at[ok]), wall[ok], of[ok]) & ~end(of[ok], wall[ok])]
            # And neither it nor the hole is within another of the parts. The farthest few of each patch.
            ok = ok[_least(of[ok], -far[ok])]
            ok = ok[np.argsort(-far[ok], kind="stable")][:max(FEW, most // 8)]
            place, own = inner.places(tri[ok], at[ok]), outer.body.owner[wall[ok]]
            ok = ok[~(outer.hides(place, own, True) | outer.hides(under[ok], own) | inner.hides(place, body.owner[tri[ok]]))]
            better = []
            for k in ok.tolist():
                p, known = int(of[k]), best.get(int(of[k]))
                mine = np.append(known.verts if known else front[patch[front] == p], body.tris[tri[k]])
                if known is None or far[k] > known.out + TOLERANCE_M:
                    known = best[p] = Peak(float(far[k]), int(tri[k]), at[k], int(outer.body.owner[wall[k]]), mine)
                    better.append(known.tri)
                known.verts = mine
            return better

        seen = np.zeros(n, dtype=bool)
        seen[verts] = True
        better = look(tri, at, of, far, wall, under, rim)
        while better:  # climb from the farthest point of each patch to those about it
            verts = np.flatnonzero(grown(body.tris[better].ravel(), 4) & ~seen)
            seen[verts] = True
            better = look(*corners(verts), *[x for k, x in enumerate(outer.side(inner.verts[verts])) if k != 2])
        # A hole with none of those over it, such as a bottle's that leans out, gives its place alone: where a patch in
        # front of it is out and did not leave by an opening, or it is all within one large triangle.
        told = np.isin(hole, hole[np.isin(label, list(best)).any(axis=1)])
        out = np.flatnonzero((far > TOLERANCE_M) & ~rim & ~np.isin(of, left) & np.isin(of, label[~told]))
        out = out[~self._kept(spots[out], wall[out], of[out])]
        out = out[_least(of[out], -far[out], 2)]
        place = inner.places(tri[out], at[out])
        shows = of[out[~outer.hides(place, outer.body.owner[wall[out]], True) & ~inner.hides(place, body.owner[tri[out]])]]
        shows = np.isin(hole, hole[np.isin(label, shows).any(axis=1)]) | ~np.isin(hole, hole[new["within"].any(axis=1)])
        some = np.flatnonzero(shows & ~told)
        t = new["outer"][some]
        some = some[~self._kept(inner.verts[new["front"][some, 0]], t, label[some, 0]) & ~(
            end(label[some, 0], t) | end(label[some, 1], t))]
        some = some[_least(hole[some], some * 7919 % max(1, len(new)), 4)]
        place, t, own = new["ends"][some].mean(axis=1), new["inner"][some], outer.body.owner[new["outer"][some]]
        seen = ~(outer.hides(place, own) | inner.hides(place, body.owner[t]))
        some, place, t, own = some[seen], place[seen], t[seen], own[seen]
        at = closest(place, *inner.faces[t].transpose(1, 0, 2))
        lone = []
        for h in np.unique(hole[some]):
            mine = np.flatnonzero(hole[some] == h)
            k = mine[np.linalg.norm(place[mine] - place[mine].mean(axis=0), axis=1).argmin()]
            lone.append(Peak(None, int(t[k]), at[k], int(own[k]), np.unique(body.tris[t[mine]])))
        return list(best.values()) + lone

    @staticmethod
    def _first(inner: Stand, outer: Stand, crossings) -> np.ndarray:
        """Of each crossing's two cut edges, whether it is the crossing on that edge nearest the end in front of it."""
        body, out = inner.body, np.ones(crossings["cut"].shape, dtype=bool)
        k = np.flatnonzero(crossings["within"].ravel())
        if not len(k):
            return out
        row, edge, front = k // 2, crossings["cut"].ravel()[k], crossings["front"].ravel()[k]
        a, b = inner.verts[body.edges[edge, 0]], inner.verts[body.edges[edge, 1]]
        way, at = outer.normals[0][crossings["outer"][row]], outer.faces[crossings["outer"][row], 0]
        along = _dot(at - a, way) / np.where(np.abs(_dot(b - a, way)) > 1e-15, _dot(b - a, way), 1e-15)
        low, high = np.full(len(body.edges), np.inf), np.full(len(body.edges), -np.inf)
        np.minimum.at(low, edge, along)
        np.maximum.at(high, edge, along)
        first = np.where(body.edges[edge, 0] == front, along <= low[edge] + 1e-9, along >= high[edge] - 1e-9)
        out.ravel()[k] = first
        return out

    def _holes(self, inner: Stand, outer: Stand, crossings, by: Stand | None = None):
        """A number for the hole each crossing is of: all the crossings of one stretch of the inner part, or `by` of
        the outer one."""
        t, crossed, by = len(inner.faces), crossings["inner"], by or inner
        tris = by.body.tris[crossings["outer" if by is outer else "inner"]]
        return _components(t + len(by.verts), np.concatenate(
            [np.column_stack([crossed, t + tris[:, k]]) for k in range(3)]))[crossed]

    def _closer(self, inner: Stand, outer: Stand, crossings, hole, patch, rows: int):
        """Points on the inner triangles much larger than the hole in them, about the hole, where no corner may be
        out: (the triangles, the weights of their corners, the patch each is of)."""
        out = [(np.zeros(0, dtype=np.int64), np.zeros((0, 3)), np.zeros(0, dtype=np.int64))]
        crossed, size = crossings["inner"], len(inner.faces) + len(outer.verts)
        span = self._holes(inner, outer, crossings, outer)  # the crossings of one stretch of the outer part
        lo, hi = np.full((size, 3), np.inf), np.full((size, 3), -np.inf)
        np.minimum.at(lo, span, crossings["ends"].min(axis=1))
        np.maximum.at(hi, span, crossings["ends"].max(axis=1))
        of_tri, span_of = np.zeros(len(inner.faces), dtype=np.int64), np.zeros(len(inner.faces), dtype=np.int64)
        of_tri[crossed], span_of[crossed] = hole, span
        tris = np.unique(crossed)
        f = inner.faces[tris]
        long = np.linalg.norm(np.roll(f, -1, axis=1) - f, axis=2).max(axis=1)
        large = long / np.maximum(np.linalg.norm((hi - lo)[span_of[tris]], axis=1), 1e-12)
        for k in np.argsort(-large, kind="stable")[:COARSE]:
            if large[k] < 0.5:
                break
            mine, a = crossings[crossed == tris[k]], f[k, 0]
            flat = np.linalg.pinv((f[k, 1:] - a).T)  # from a place on the triangle to two of its weights
            uv = (mine["ends"].reshape(-1, 3) - a) @ flat.T
            low, high = 1.5 * uv.min(axis=0) - 0.5 * uv.max(axis=0), 1.5 * uv.max(axis=0) - 0.5 * uv.min(axis=0)
            dots = np.stack(np.meshgrid(*np.linspace(low, high, rows).T), axis=2).reshape(-1, 2)
            over = (outer.verts - a) @ flat.T  # and those over a corner of the outer part, such as the pit of a dent
            x, y = np.concatenate([dots, over[((over >= low) & (over <= high)).all(axis=1)][:rows ** 2]]).T
            on = (x >= 0) & (y >= 0) & (x + y <= 1)
            at = np.stack([1 - x - y, x, y], axis=1)[on]
            far, wall, _, _, rim = outer.side(f[k])
            kept = self._kept(f[k], wall, None)
            stand = (far > TOLERANCE_M) & ~rim & ~kept & ~outer.hides(f[k], outer.body.owner[wall], True)
            if stand.any() and mine["within"].any():  # of the patch of the triangle's nearest corner that is out
                away = np.where(stand, np.linalg.norm((at @ f[k])[:, None] - f[k], axis=2), np.inf)
                of = patch[inner.body.tris[tris[k], away.argmin(axis=1)]]
            else:
                of = np.full(len(at), len(patch) + of_tri[tris[k]])
            out.append((np.full(len(at), tris[k]), at, of))
        return tuple(np.concatenate(x) for x in zip(*out))

    def _deep(self, tris):
        """How thick its own part is behind each of these outer triangles: for a wall's end, of a part worn or held."""
        self._recessed(tris)
        return self.deep[tris] if self.fit != "set" else np.full(len(tris), np.nan)

    def _recessed(self, tris) -> np.ndarray:
        """Which of the outer triangles face into a hollow of the outer part, such as the inside of a sleeve or a
        case: a line straight out of one meets the outer parts again, at more than the thickness of the wall behind
        it, and, of clothes worn, one out of the wall's other face meets nothing so far off. Of a part held, too,
        those walled in: lines along it, just in front of it, meet the outer parts every way, as from a tray's floor."""
        body, outer = self.outer.body, self.outer
        wall, whose = outer.faces[body.solid & ~body.buried], body.owner[body.solid & ~body.buried]
        if not len(wall):
            return np.zeros(len(tris), dtype=bool)
        ask = np.unique(tris)
        ask = ask[(self.recess[ask] < 0) & body.solid[ask]]
        size = float(np.linalg.norm(np.ptp(outer.verts, axis=0)))
        tri = wall[:, 0], wall[:, 1] - wall[:, 0], wall[:, 2] - wall[:, 0]
        for k in range(0, len(ask), max(1, PAIRS // (5 * len(wall)))):
            some = ask[k:k + max(1, PAIRS // (5 * len(wall)))]
            way, start = outer.normals[0][some], outer.faces[some].mean(axis=1)
            along = _along(start, way, *tri)
            ahead = np.where(along > 1e-6 * size, along, np.inf).min(axis=1)
            behind = np.where(along < -1e-6 * size, -along, np.inf)
            back = behind.min(axis=1)
            past = np.where(behind > back[:, None] + 1e-6 * size, behind, np.inf).min(axis=1) - back  # inf: the open
            self.deep[some] = np.where(whose == body.owner[some][:, None], behind, np.inf).min(axis=1)  # its own part
            self.recess[some] = (back < ahead) & (ahead < np.inf) & ((past == np.inf) | (ahead >= past) | (
                self.fit == "held"))
            if self.fit == "held":
                u = _unit(np.cross(way, np.eye(3)[np.abs(way).argmin(axis=1)]))
                sides = np.concatenate([u, -u, np.cross(way, u), -np.cross(way, u)])
                walled = (_along(np.tile(start + way * 1e-3 * size, (4, 1)), sides, *tri) > 1e-6 * size).any(axis=1)
                self.recess[some] |= walled.reshape(4, -1).all(axis=0)
        return self.recess[tris] == 1

    @cached_property
    def _hulls(self) -> dict:
        """Each closed outer part's convex hull: the way out of each of its faces, and how far along that way it is."""
        body, out = self.outer.body, {}
        for part in [p for p in body.parts if body.solid[body.owner == p].all()]:
            made = manifold3d.Manifold.hull_points(self.outer.verts[np.unique(body.tris[body.owner == part])]).to_mesh64()
            h = np.asarray(made.vert_properties)[:, :3][np.asarray(made.tri_verts).astype(np.int64)]
            way = _unit(np.cross(h[:, 1] - h[:, 0], h[:, 2] - h[:, 0]))
            out[part] = way, _dot(way, h[:, 0])
        return out

    def _kept(self, points, wall, of) -> np.ndarray:
        """Which of these points, in front of these outer triangles and of these patches, are not out. Of a part set
        in, those within another of the outer parts. Of one held or worn, those before a triangle that faces into a
        hollow, unless the patch went through a wall into another hollow. Of one worn, too, those whose nearest place
        on the outer parts another closed one goes round: within its hull, and the line straight out of the face there
        meets it both ways, as a trouser leg's top tucked into the seat."""
        if self.fit == "set":
            body = self.outer.body
            return np.any([np.zeros(len(points), dtype=bool)] + [self.outer.holds(points, p) for p in body.parts
                                                                  if body.solid[body.owner == p].all()], axis=0)
        kept = self._recessed(wall) & (True if of is None else ~self.through[of])
        if self.fit == "worn" and self._hulls and len(points):
            outer = self.outer
            at, owner, way = outer.side(points)[3], outer.body.owner[wall], outer.normals[0][wall]
            for part, (out, d) in self._hulls.items():
                ask = np.flatnonzero(~kept & (owner != part) & ((at @ out.T - d).max(axis=1) < TOLERANCE_M))
                if len(ask):  # and the line straight out of the face there meets that piece both ways
                    f = outer.faces[outer.body.owner == part]
                    middle = f.reshape(-1, 3).mean(axis=0)
                    start = at[ask] + _unit(middle - at[ask]) * 1e-3 * float(np.ptp(f.reshape(-1, 3), axis=0).max())
                    along = _along(start, way[ask], f[:, 0], f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
                    kept[ask] = (along > TOLERANCE_M).any(axis=1) & (along < -TOLERANCE_M).any(axis=1)
        return kept

    def odd(self) -> list[int]:
        """The inner parts whose fit, as said, plainly does not match: set in, with almost none of what is within them
        in the outer parts' material; or held, with almost all of it there. Of clothes worn, none: a glove may be
        solid over the hand."""
        inner, outer, odd, rng = self.inner, self.outer, [], np.random.default_rng(0)
        for part in inner.body.parts if self.fit != "worn" else []:
            mine = inner.body.owner == part
            v = inner.verts[np.unique(inner.body.tris[mine])]
            some = v.min(axis=0) + rng.random((LOOKS, 3)) * np.ptp(v, axis=0)  # what is within it, where it is closed
            some = some[inner.side(some, part)[0] < 0][:LOOKS_POSED] if inner.body.closed[mine].all() else some[:0]
            far, wall, _, _, _ = outer.side(some if len(some) > 50 else v[::max(1, len(v) // LOOKS_POSED)])
            share = ((far < 0) & outer.body.solid[wall]).mean()
            odd += [part] if (share < ODD if self.fit == "set" else share > 1 - ODD) else []
        return odd

    def too_close(self, faults: list[Peak], crossings) -> list[Peak]:
        """The places at rest where the inner part is inside, and nearer than the margin: none by a fault."""
        inner, outer, body, limit = self.inner, self.outer, self.inner.body, self.margin - TOLERANCE_M
        faces, n = inner.normals[0], len(inner.verts)
        # The inner part's corners against the outer part.
        d, t, _, _, rim = outer.side(inner.verts, within=self.margin)
        away = d
        way, owner, alike = outer.normals[0][t], outer.body.owner[t], np.full(n, -1.0)
        np.maximum.at(alike, body.tris.ravel(), _dot(np.repeat(faces, 3, axis=0), way[body.tris.ravel()]))
        far = np.where((d < TOLERANCE_M) & (-d < limit) & ~rim & (alike >= FACING), -d, np.inf)
        tri, at = body.of_vert.copy(), (body.tris[body.of_vert] == np.arange(n)[:, None]).astype(float)
        # The outer part's corners against the inner part: a dent may come near the middle of a large triangle.
        d, t, w, place, rim = inner.side(outer.verts, within=self.margin)
        faced = outer.normals[2]
        ok = (d > -TOLERANCE_M) & (d < limit) & ~rim & ~outer.body.rim_vert & (_dot(faces[t], faced) >= FACING)
        for k in np.flatnonzero(ok & (_dot(outer.verts - place, faced) > -TOLERANCE_M)):
            v = body.tris[t[k]]
            v = v[d[k] < far[v]]
            far[v], tri[v], at[v], owner[v], way[v] = d[k], t[k], w[k], outer.body.owner[outer.body.of_vert[k]], faced[k]
        # One place: corners side by side that are near one side of the outer part.
        fault = np.zeros(n, dtype=bool)
        through = crossings["within"] & (np.abs(away[crossings["front"]]) > TOLERANCE_M)  # past the wall, not on it
        fault[body.edges[crossings["cut"][through]].ravel()] = True
        for f in faults:
            fault[f.verts] = True
        e = body.edges[((far < np.inf) | fault)[body.edges].all(axis=1)]
        group = _components(n, e[fault[e].any(axis=1) | (_dot(way[e[:, 0]], way[e[:, 1]]) >= FACING)])
        close = np.flatnonzero((far < np.inf) & ~np.isin(group, group[fault]))
        close = close[_least(group[close], far[close])]
        close = close[~outer.hides(inner.places(tri[close], at[close]), owner[close])]
        return [Peak(-float(far[v]), int(tri[v]), at[v], int(owner[v]), np.array([v]))
                for v in close[np.unique(group[close], return_index=True)[1]].tolist()]

    def outside(self, crossings) -> tuple[list[int], bool]:
        """The inner parts with nothing inside, at rest: they cross nothing, none of their corners, edges and middles is
        behind the outer parts' surface, and they are clear of the outer parts' convex hull or of any hollow. And
        whether that is all of them, all clear of the hull. A flat plate has no inside, so its hull is not asked."""
        inner, outer, owner = self.inner, self.outer, self.inner.body.owner
        size, hull = np.sort(np.ptp(outer.verts, axis=0)), None
        if size[0] >= 0.1 * size[1]:
            made = manifold3d.Manifold.hull_points(outer.verts).to_mesh64()
            hull = np.asarray(made.vert_properties)[:, :3][np.asarray(made.tri_verts).astype(np.int64)]
            way = _unit(np.cross(hull[:, 1] - hull[:, 0], hull[:, 2] - hull[:, 0]))
        clear, beyond = [], 0
        for part in np.setdiff1d(owner, owner[crossings["inner"]]).tolist():
            faces = inner.faces[owner == part]
            f = faces[np.linspace(0, len(faces) - 1, min(len(faces), LOOKS_POSED // 3)).astype(int)]
            points = np.concatenate([f, (f + np.roll(f, 1, axis=1)) / 2, f.mean(axis=1, keepdims=True)], axis=1)
            far, tri, _, _, rim = outer.side(points.reshape(-1, 3))
            if ((far < 0) & (~rim | outer.body.closed[tri])).any():
                continue
            if hull is not None and ((points.reshape(-1, 3) @ way.T - _dot(way, hull[:, 0])).max(axis=1) > 0).all():
                through = crossing_pairs(np.concatenate([faces, hull]), len(faces))
                if through is not None and not any(len(x[0]) for x in through):
                    clear.append(part)
                    beyond += 1
                    continue
            if not self._kept(points.reshape(-1, 3), tri, None).any():
                clear.append(part)
        return clear, beyond == len(inner.body.parts)

    def rows(self, bundle, moments, parts):
        """Its rows; its inner parts that were not judged, as nothing of them is inside; and whether it was checked
        whole."""
        from greenware.bundle.pose import skinning

        inner, outer, body = self.inner, self.outer, self.inner.body
        walls = np.flatnonzero(~outer.body.opening & ~outer.body.buried)
        still = _crossings(inner, outer, np.arange(len(inner.faces)), walls)
        if still is None:
            return [], [], False, []

        def row(f: Peak, **more):
            i = int(body.owner[f.tri])
            return {"inner": parts[i].group, "part": i, "outer": parts[f.outer].group, "outer_part": f.outer,
                    "out_m": None if f.out is None else round(f.out, 5) + 0.0, "margin_m": self.margin,
                    "near_m": _place(f.at @ inner.faces[f.tri]), **more}

        clear, wholly = self.outside(still)
        odd = [p for p in self.odd() if p not in clear]  # of the parts with something inside
        faults = self.faults(inner, outer, still, 0, LOOKS, clear)
        if wholly and not faults:
            far, tri, _, _, _ = outer.side(inner.verts)
            v = int(np.abs(far).argmin())
            t = int(body.of_vert[v])
            f = Peak(abs(float(far[v])), t, (body.tris[t] == v).astype(float), int(outer.body.owner[tri[v]]), v)
            return [row(f, wholly_outside=True)], [], True, odd
        # Worth saying only of a whole group, or of what is near no part that is inside, itself or through others: not of
        # the forearm past a short sleeve.
        ids = np.array(body.parts)
        low, high = (np.array([inner.boxes[i][k] for i in body.parts]) for k in (0, 1))
        meet = (low[:, None] <= high).all(axis=2)
        kin, held = _components(len(ids), np.argwhere(meet & meet.T)), ~np.isin(ids, clear)
        held |= np.isin(ids, [body.owner[f.tri] for f in faults])
        groups = {parts[i].group for i in ids[held]}
        outside = [int(i) for i, k in zip(ids, kin) if k not in kin[held] or parts[i].group not in groups]
        rows = [row(f) for f in faults]
        mark = np.full(len(inner.verts), -1)  # the row each corner of an inner part is of
        for k, f in enumerate(faults):
            mark[f.verts] = k
        if self.margin > 0:
            rows += [row(f) for f in self.too_close(faults, still)]
        posed = []
        judged = ~np.isin(body.owner, clear)
        for name, t in moments:
            mats = skinning(bundle.skin, t)
            at, around = Stand(body, mats), Stand(outer.body, mats)
            kind, kinds = body.rigid(mats), outer.body.rigid(mats)
            # What moves as one with what it is in is as it was at rest.
            crossed = [still[(kind[still["inner"]] >= 0) & (kind[still["inner"]] == kinds[still["outer"]])]]
            for k in np.unique(kind):
                some = np.flatnonzero((kind == k) & judged)
                crossed.append(_crossings(at, around, some, walls[(kinds[walls] != k) | (k < 0)]))
            if any(x is None for x in crossed):
                return rows, outside, False, odd
            if sum(map(len, crossed[1:])):
                found = self.faults(at, around, np.concatenate(crossed), len(crossed[0]), LOOKS_POSED)
                pairs: dict[tuple, Peak] = {}  # the worst place of each two parts in this pose
                for f in sorted(found, key=lambda f: -(f.out or 0)):
                    pairs.setdefault((int(body.owner[f.tri]), f.outer), f)
                posed += [(f, name, t, at) for f in pairs.values() if f.out is None or f.out > MUCH_WORSE_M]
        for f, name, t, at in sorted(posed, key=lambda p: -(p[0].out or 0)):
            known = np.unique(mark[f.verts])
            known = known[known >= 0]
            if not len(known):
                known = np.array([len(rows)])
                rows.append(row(f, pose=name, pose_s=t, near_posed_m=_place(f.at @ at.faces[f.tri])))
            mark[f.verts] = np.where(mark[f.verts] < 0, known[0], mark[f.verts])
            for k in known:
                if "pose" not in rows[k] and f.out and f.out > farthest(rows[k]) + MUCH_WORSE_M:
                    rows[k]["worst"] = {"pose": name, "pose_s": t, "out_m": round(f.out, 5) + 0.0}
        return rows, outside, True, odd


def checked(bundle, record) -> tuple[list[dict], list[str]]:
    """The places, and in words what was not checked."""
    if not record.inside:
        return [], []
    parts, rules, rows, notes = record.parts, [], [], []
    for said in record.inside:
        inner, outer = ([p.id for p in parts if p.group in names or p.id in names] for names in (said.inner, said.outer))
        a, b = body(bundle, record, inner), body(bundle, record, outer, said.ends == "open")
        if a is None or b is None:
            continue
        size = float(np.ptp(b.verts, axis=0).max())
        if said.margin > size:
            raise GreenwareError(
                "BAD_GEOMETRY", f"inside(): the margin of {said.margin:g} m round {parts[inner[0]].group} is more than "
                f"the length of {parts[outer[0]].group}, {size:.3g} m", "give margin= in metres: 2 mm is margin=0.002")
        rules.append(Rule(said.margin, a, b, said.fit))
    count = sum(len(r.inner.faces) + len(r.outer.faces) for r in rules)
    many = f"inside() names parts of {count:,} triangles in all"
    moments = poses(bundle)
    if count > MOST_AT_REST:
        return [], [f"{many}, too many to check: it takes {MOST_AT_REST:,} at most. Name fewer parts, or build them with "
                    "fewer triangles"]
    if moments and count * (len(moments) + 1) > MOST:
        notes.append(f"{many}, too many to check in the {len(moments)} poses of the test clip, so it checked them at "
                     "rest only. To check the poses, name fewer parts, or build them with fewer triangles")
        moments = []
    heaped, outside, named, odd = [], [], set(), {}
    for rule in rules:
        found, out, whole, odd_ = rule.rows(bundle, moments, parts)
        rows += found
        outside += out
        odd.setdefault(rule.fit, []).extend(odd_) if odd_ else None
        named |= {*rule.inner.body.parts, *rule.outer.body.parts}
        if not whole:
            heaped += rule.inner.body.parts
    if heaped:
        notes.append(f"inside() did not check {_named(parts, heaped)}: too many triangles lie close together there. "
                     "Build the parts with fewer")
    moving = record.moving_groups()
    moving = [i for i in sorted(named) if parts[i].group in moving]
    if moving:
        notes.append(f"inside() checked {_named(parts, moving)} only where the hinges and slides rest. To check another "
                     "place, build the asset once with it as the rest")
    for fit, ids in odd.items():
        notes.append(f"inside() was told {_named(parts, ids)} {SAID[fit]}. Check fit=: 'set' for a part set into "
                     "the other's material, 'held' for one held in a hollow of it, 'worn' for clothes over a body")
    if outside:
        notes.append(f"inside() did not judge {_named(parts, outside)}: nothing of it is inside. Leave out what is "
                     "meant to be there")
    return sorted(rows, key=lambda r: (-(farthest(r) + r["margin_m"]), r["part"], r["outer_part"], r["near_m"])), notes


SAID = {"set": "is set into the parts round it, but almost none of it is in their material",
        "held": "is held in a hollow of the parts round it, but almost all of it is in their material"}


def _named(parts, ids) -> str:
    ids = sorted(set(ids))
    shown = ", ".join(f"{parts[i].group} (part {i})" for i in ids[:3])
    return shown + (f" and {len(ids) - 3} more" if len(ids) > 3 else "")


def farthest(row: dict) -> float:
    """How far out a row's place stands, in the pose it is worst in: 0 where that was not measured."""
    return max(r["out_m"] or 0 for r in (row, row.get("worst", row)))


def _place(xyz) -> list[float]:
    return [round(float(x), 4) + 0.0 for x in xyz]
