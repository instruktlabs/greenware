"""Surface distances in the emitted mesh's rest frame, in metres."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import math

import manifold3d as manifold
import numpy as np

from greenware import _native
from greenware._native_loops import MAX_FLUSH_BATCH, iter_flush_candidate_pairs
from greenware.bundle.frame import from_gltf
from greenware.bundle.storage import bad_bundle


def dot(a, b):
    return np.sum(a * b, axis=-1)


def divide(a, b):
    return np.divide(a, b, out=np.zeros(np.broadcast_shapes(np.shape(a), np.shape(b))), where=b != 0)


def point_faces(point, faces):
    """Squared distance to each triangle. The nearest point may lie on an edge."""
    edges = np.roll(faces, -1, axis=1) - faces
    offsets = point - faces
    t = np.clip(divide(dot(offsets, edges), dot(edges, edges)), 0, 1)
    nearest = offsets - t[:, :, None] * edges
    boundary = dot(nearest, nearest).min(axis=1)
    normal = np.cross(edges[:, 0], -edges[:, 2])
    square = dot(normal, normal)
    inside = (dot(np.cross(edges, offsets), normal[:, None]) >= 0).all(axis=1)
    plane = divide(dot(offsets[:, 0], normal) ** 2, square)
    return np.where(inside & (square > 0), plane, boundary)


def segment_faces(start, end, faces):
    """Squared distance from a segment to triangle edges, or zero where it pierces a face.

    Endpoint and vertex cases are handled separately by point_faces in surface_gap.
    """
    direction = end - start
    edges = np.roll(faces, -1, axis=1) - faces
    offsets = faces - start[..., None, :]
    axis = direction[..., None, :]
    cross = np.cross(axis, edges)
    denom = dot(cross, cross)
    s = divide(dot(np.cross(offsets, edges), cross), denom)
    t = divide(dot(np.cross(offsets, axis), cross), denom)
    inside = (denom > 0) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    distance = np.where(inside, divide(dot(offsets, cross) ** 2, denom), np.inf).min(axis=1)
    normal = np.cross(edges[:, 0], -edges[:, 2])
    projection = dot(normal, direction)
    along = divide(dot(normal, offsets[:, 0]), projection)
    hit = start + along[:, None] * direction
    within = (dot(np.cross(edges, hit[:, None] - faces), normal[:, None]) >= 0).all(axis=1)
    return np.where((projection != 0) & (along >= 0) & (along <= 1) & within, 0.0, distance)


@dataclass
class Surface:
    faces: np.ndarray
    uv: np.ndarray
    # A mesh() part's own triangles (a bevelled one's, before its bevel) as its author gave them (the 32-bit points of <asset>.parts.bin, one row of
    # `indices` each), and the 4x4 that takes them into the part's frame (the mesh's own at= and turn=). The
    # crossing check reads these: their rounding is the author's, not the rounding of a place far from the origin.
    own: tuple | None = None
    basal: list[int] | None = None
    normals: np.ndarray | None = None  # the emitted normal of each corner, in the frame of `faces`

    @cached_property
    def topology(self):
        # Weld exact emitted positions across UV and hard-normal seams.
        verts, indices = np.unique(self.faces.reshape(-1, 3), axis=0, return_inverse=True)
        triangles = indices.reshape(-1, 3)
        start = triangles.ravel()
        end = np.roll(triangles, -1, axis=1).ravel()
        lo_e = np.minimum(start, end).astype(np.int64)
        hi_e = np.maximum(start, end).astype(np.int64)
        _, edge, counts = np.unique((lo_e << 32) | hi_e, return_inverse=True, return_counts=True)
        balance = np.bincount(edge.ravel(), weights=np.sign(end - start))
        normals = np.cross(self.faces[:, 1] - self.faces[:, 0], self.faces[:, 2] - self.faces[:, 0])
        degenerate = int(np.count_nonzero(~normals.any(axis=1)))
        open_edges = int(np.count_nonzero(counts == 1))
        bad_edges = int(np.count_nonzero((counts > 2) | ((counts == 2) & (balance != 0))))
        return (
            verts,
            triangles,
            dict(
                closed=not (open_edges or bad_edges or degenerate),
                boundary_edges=open_edges,
                invalid_edges=bad_edges,
                degenerate_faces=degenerate,
            ),
        )

    @cached_property
    def solid(self):
        vertices, triangles, closure = self.topology
        if closure["closed"]:
            shape = manifold.Manifold(manifold.Mesh64(vertices, triangles.astype(np.uint64)))
            if shape.status() == manifold.Error.NoError and not shape.is_empty():
                return shape
        return None

    def foot(self):
        from greenware.draw.mesh import foot_corners

        if self.basal is not None and (not isinstance(self.basal, list) or any(
                type(i) is not int or not 0 <= i < 3 * len(self.faces) for i in self.basal)):
            raise bad_bundle("a growing part has an invalid basal corner")
        corners = self.basal if self.basal is not None else foot_corners(self.uv)
        points = np.unique(self.faces.reshape(-1, 3)[corners], axis=0)
        if not len(points):
            raise bad_bundle("a growing part has no basal vertex")
        return points.mean(axis=0)


def surface_gap(a: Surface, b: Surface) -> float:
    upper = float(np.linalg.norm(a.faces[0, 0] - b.faces[0, 0]))
    if upper == 0:
        return 0.0
    if a.solid is not None and b.solid is not None:
        return float(a.solid.min_gap(b.solid, upper))
    if len(a.faces) > len(b.faces):
        a, b = b, a
    low, high = b.faces.min(axis=1), b.faces.max(axis=1)
    best = upper**2
    for face in a.faces:
        delta = np.maximum(0.0, np.maximum(low - face.max(axis=0), face.min(axis=0) - high))
        candidates = b.faces[dot(delta, delta) < best]
        if not len(candidates):
            continue
        for i in range(3):
            best = min(
                best,
                float(point_faces(face[i], candidates).min()),
                float(point_faces(candidates[:, i, None], face[None]).min()),
                float(segment_faces(face[i], face[(i + 1) % 3], candidates).min()),
                float(segment_faces(candidates[:, i], candidates[:, (i + 1) % 3], face[None]).min()),
            )
            if best == 0:
                return 0.0
    return float(np.sqrt(best))


def part_gap_points(parts, surfaces, first, second) -> tuple[float, list[float], list[float]]:
    """Closest surface gap in metres and a witness pair (point_a on `first`, point_b on `second`) in asset metres."""
    from greenware.measure.inside import Near

    dist = part_gap(parts, surfaces, first, second)
    fa, fb = surfaces[first].faces, surfaces[second].faces
    va = np.vstack([np.unique(fa.reshape(-1, 3), axis=0), fa.mean(axis=1)])
    vb = np.vstack([np.unique(fb.reshape(-1, 3), axis=0), fb.mean(axis=1)])
    t_ab, w_ab = Near(fb)(va)
    hit_b = w_ab[:, 0:1] * fb[t_ab, 0] + w_ab[:, 1:2] * fb[t_ab, 1] + w_ab[:, 2:3] * fb[t_ab, 2]
    d2_ab = np.sum((va - hit_b) ** 2, axis=1)
    ia = int(np.argmin(d2_ab))

    t_ba, w_ba = Near(fa)(vb)
    hit_a = w_ba[:, 0:1] * fa[t_ba, 0] + w_ba[:, 1:2] * fa[t_ba, 1] + w_ba[:, 2:3] * fa[t_ba, 2]
    d2_ba = np.sum((vb - hit_a) ** 2, axis=1)
    ib = int(np.argmin(d2_ba))

    if d2_ab[ia] <= d2_ba[ib]:
        pa, pb = va[ia], hit_b[ia]
    else:
        pa, pb = hit_a[ib], vb[ib]
    return dist, [round(float(c), 6) + 0.0 for c in pa], [round(float(c), 6) + 0.0 for c in pb]


def part_gap(parts, surfaces, first, second):
    for child, parent in ((first, second), (second, first)):
        if parts[child].on == parent and parts[child].shape.kind in ("ribbon", "stem", "tube"):
            foot = surfaces[child].foot()
            return float(np.sqrt(point_faces(foot, surfaces[parent].faces).min()))
    return surface_gap(surfaces[first], surfaces[second])


def read_surfaces(bundle, level, parts=None):
    """Read emitted corners. Only measurement callers with full PartRecords
    need the original mesh triangles for crossing checks. A runtime view can
    find the wind roots from the emitted data and the sidecar alone."""
    part_count = len(bundle.sidecar["parts"] if parts is None else parts)
    pieces, ranges = {}, {}
    for prim, position, normal in bundle.at_rest(level):
        position, normal = from_gltf(position), from_gltf(normal)
        owners = None
        for name, layout in bundle.sidecar["values"].items():
            values = prim.uv_sets[layout["set"]][:, "xy".index(layout["channel"])]
            lo, hi = ranges.get(name, (np.inf, -np.inf))
            ranges[name] = [min(lo, float(values.min())), max(hi, float(values.max()))]
            if name == "part":
                owners = values[prim.indices]
        if owners is None or not np.all(owners == owners[:, :1]) or not np.all(owners == np.floor(owners)):
            raise bad_bundle("a triangle lacks a single part number")
        ids = owners[:, 0]
        order = np.argsort(ids, kind="stable")
        for group in np.split(order, 1 + np.flatnonzero(np.diff(ids[order]))):
            ident = int(ids[group[0]])
            if not 0 <= ident < part_count:
                raise bad_bundle("a drawn part number is absent from the parts record")
            ix = prim.indices[group]
            pieces.setdefault(ident, []).append((position[ix], prim.uv0[ix], normal[ix]))
    surfaces = {}
    feet = ((bundle.sidecar.get("uvs") or {}).get("feet") or {}).get(str(level), {})
    for ident, chunks in pieces.items():
        faces, uv, normals = zip(*chunks)
        original = None if parts is None else own_triangles(bundle, level, parts[ident])
        surfaces[ident] = Surface(np.concatenate(faces), np.concatenate(uv), original, feet.get(str(ident)),
                                  np.concatenate(normals))
    return surfaces, ranges


def own_triangles(bundle, level, part):
    """A mesh() part's triangles in its own frame, and the 4x4 into the part's frame; None for other parts, for far
    levels, and for a bundle without its parts.bin. A bevelled mesh's are the mesh's before its bevel: bevel refuses
    to make one cross itself, so any crossing is there."""
    binary = getattr(bundle, "binary", None)
    if level != 0 or binary is None:
        return None
    mesh = meshed(part.shape)
    if mesh is None:
        return None
    from greenware.draw.mesh import place

    into = np.asarray(place(mesh.at, mesh.turn), dtype=np.float64)
    if mesh is not part.shape:
        into = np.asarray(place(part.shape.at, part.shape.turn), dtype=np.float64) @ into
    params = mesh.params
    points = binary.read_array(params["positions"], expected_dtype="f4", expected_cols=3).astype(np.float64)
    rows = binary.read_array(params["indices"], expected_dtype="u4", expected_cols=3).astype(np.int64)
    if len(rows) == 0 or int(rows.max()) >= len(points):
        raise bad_bundle("a mesh's indices reach past its points")
    return points[rows], into


def meshed(shape):
    """The mesh() a part is, or is the bevel of; None for any other shape."""
    if shape.kind == "bevel":
        shape = shape.operands[0]
    return shape if shape.kind == "mesh" else None


# A part that passes through itself.
#
# The points come back from the GLB as 32-bit floats, written after the part was moved and turned. A point that
# sat exactly on a plane in the program then lies a hair to one side of it: about 6e-8 of how far the point is
# from the origin. So "clearly on one side" and "a stretch of real length" both need a tolerance well above that,
# or a table top resting on its legs reads as passing through them.
CROSSING_SIDE = 1e-5  # of the part's largest extent: under this a corner is on the plane, and a stretch has no length
CROSSING_FLOOR_M = 1e-6  # and never less than a micrometre
# How far a stored point may sit from where the program put it, as a share of the part's farthest coordinate:
# about four half-steps of a 32-bit float. A narrow triangle's plane tilts by this over the triangle's width, so
# a corner far along that plane is off by this times (its distance over the width). The check allows for that,
# or a thin panel touching a wide sheet's rim reads as passing through it.
CROSSING_ROUNDING = 2.5e-7
CROSSING_SLICE = 200_000  # pairs of triangles compared at once, which bounds the memory the check holds
# The cap, counted in pairs of triangles that share a grid cell, before their boxes are compared, each pair from
# both sides. A clean mesh has about 50 to 90 for each triangle (measured on spheres and bumpy ground of 100,000
# and 1,000,000 triangles), and a thick clump of 5,000 leaf cards about 3,000. A part may have CROSSING_EACH for
# each triangle, about fifty times a clean mesh's, and never more than CROSSING_PAIRS. So a clean mesh at mesh()'s
# limit of 1,000,000 triangles is checked, and so is a thick clump. A heap of thousands of triangles that all
# lie through each other is not, and neither is a part of thousands of long thin triangles side by side (a column
# of 2,048 segments around, or a fan of 4,096 blades): each of those triangles shares a cell with nearly every
# other. Both are read when the check runs. Measured on the Windows PC with other work running (3 December 2026,
# three runs each): a column of 3,800 long thin triangles (14 million) 3.0 to 3.2 s; a column of 59,520 just under
# the cap 5.5 to 5.7 s; clean ground of 1,000,000 triangles (52 million) 10 to 16 s, the slowest measured. Unturned at the origin,
# a clean sphere and clean ground of 1,000,000 triangles have 66 and 45 million: under the cap.
CROSSING_PAIRS = 100_000_000
CROSSING_EACH = 4_000
_CELL_BITS = 20  # cells along one axis of the finest grid: three of them pack into one 64-bit key
_CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.int64)  # row = 4i + 2j + k


def _crossing_tolerance(faces: np.ndarray) -> tuple[float, float]:
    """The distance under which a corner is on a plane and a stretch has no length, and the rounding of one
    stored point."""
    lo, hi = faces.min(axis=(0, 1)), faces.max(axis=(0, 1))
    rounding = CROSSING_ROUNDING * float(np.abs(faces).max())
    return max(CROSSING_SIDE * float((hi - lo).max()), 8 * rounding, CROSSING_FLOOR_M), rounding


class _Grid:
    """Triangles sorted into grids by size, to find the pairs whose boxes meet without comparing every pair.

    A triangle goes in the grid whose cells are just wide enough to hold its box, so it covers at most two cells
    along each axis. Each grid's cells are twice as wide as the one before. A pair is found in the grid of its
    larger triangle: the smaller one is looked up in the cells its box covers there. One huge triangle among
    many small ones costs each of them one look-up, not a place in every cell the huge one spans."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray):
        self.lo = [np.ascontiguousarray(lo[:, i]) for i in range(3)]
        self.hi = [np.ascontiguousarray(hi[:, i]) for i in range(3)]
        origin = lo.min(axis=0)
        size = (hi - lo).max(axis=1)
        whole = float((hi.max(axis=0) - origin).max())
        cell = max(float(size.min()), whole / 2 ** _CELL_BITS) or 1.0  # never zero: a part shrunk to a point
        level = np.ceil(np.log2(np.maximum(size, cell) * (1 + 1e-9) / cell)).astype(np.int64)
        self.tables = []
        self.candidates = 0  # pairs that share a cell, counted without listing them
        for own in np.unique(level):
            asking = np.flatnonzero(level <= own)
            width = cell * 2.0 ** int(own)
            low = np.floor((lo[asking] - origin) / width).astype(np.int64)
            span = np.minimum(np.floor((hi[asking] - origin) / width).astype(np.int64) - low, 1)
            tri, key, code = [], [], []
            for number, corner in enumerate(_CORNERS):  # each cell a triangle's box covers, once
                covers = (span >= corner).all(axis=1)
                cells = low[covers] + corner
                tri.append(asking[covers])
                key.append((cells[:, 0] << (2 * (_CELL_BITS + 1))) | (cells[:, 1] << (_CELL_BITS + 1)) | cells[:, 2])
                code.append(np.full(len(cells), number, dtype=np.int8))
            tri, key, code = np.concatenate(tri), np.concatenate(key), np.concatenate(code)
            lower = level[tri] < own
            order = np.flatnonzero(~lower)
            order = order[np.argsort(key[order], kind="stable")]
            held = key[order]  # this grid's own triangles, sorted by cell
            start = np.searchsorted(held, key, side="left")
            end = np.searchsorted(held, key, side="right")
            self.candidates += int((end - start).sum())  # the work measure the cap reads: each pair from both sides
            # Two of this grid's own triangles in one cell would find each other twice. Each looks only at those
            # after it in the cell's sorted run, so a pair is listed once, and half the work is skipped.
            after = np.empty(len(key), dtype=np.int64)
            after[order] = np.arange(1, len(order) + 1)
            start = np.where(lower, start, after)
            count = end - start
            found = count > 0
            self.tables.append((tri[order].astype(np.int32), code[order], tri[found].astype(np.int32), code[found],
                                start[found].astype(np.int32), count[found].astype(np.int32)))

    def pairs(self, first: int = 0):
        """Each pair of triangles whose boxes meet, once, in slices of bounded size."""
        lo0, lo1, lo2 = self.lo
        hi0, hi1, hi2 = self.hi
        for held, held_code, ask, ask_code, start, count in self.tables:
            ends = np.cumsum(count, dtype=np.int64)
            cut = 0
            while cut < len(ask):
                done = int(ends[cut - 1]) if cut else 0
                stop = max(int(np.searchsorted(ends, done + CROSSING_SLICE, side="right")), cut + 1)
                reps = count[cut:stop]
                which = np.repeat(np.arange(cut, stop), reps)
                slot = start[which] + np.arange(int(reps.sum())) - np.repeat(ends[cut:stop] - reps - done, reps)
                # A pair shares several cells. Take it in the one that holds the low corner of the boxes' overlap:
                # the one cell where, along no axis, both triangles reach it from the cell before.
                keep = (ask_code[which] & held_code[slot]) == 0
                a, b = ask[which[keep]], held[slot[keep]]
                if first:
                    cross = (a < first) != (b < first)
                    a, b = a[cross], b[cross]
                if not len(a):
                    cut = stop
                    continue
                # The boxes meet when, along every axis, each one's low end is at or below the other's high end.
                keep = (lo0[a] <= hi0[b]) & (lo0[b] <= hi0[a])
                a, b = a[keep], b[keep]
                if len(a):
                    keep = (lo1[a] <= hi1[b]) & (lo1[b] <= hi1[a])
                    a, b = a[keep], b[keep]
                if len(a):
                    keep = (lo2[a] <= hi2[b]) & (lo2[b] <= hi2[a])
                    a, b = a[keep], b[keep]
                yield a, b
                cut = stop


def _sides(tri: np.ndarray, other: np.ndarray, normal: np.ndarray, width: np.ndarray, tol: float,
           rounding: float):
    """Each triangle's corners against the plane of its partner: the signed distances, and whether the triangle
    has corners clearly on both sides. A corner is on the plane within `tol`, or within the rounding of the stored
    points as the partner's width carries it out to the corner. The distances are returned as they are, so that
    where the triangle cuts the plane is not moved by what was allowed for (M2-05)."""
    exact = np.einsum("kij,kj->ki", tri - other[:, None], normal)
    d = exact.copy()
    d[np.abs(d) <= tol] = 0.0
    both = (d.min(axis=1) < 0) & (d.max(axis=1) > 0)
    if both.any():  # the few that are left: allow for a narrow partner's tilt
        far = np.linalg.norm(tri[both] - other[both, None], axis=2)
        part = d[both]
        part[np.abs(part) <= rounding * (1 + far / width[both, None])] = 0.0
        d[both] = part
        both[both] = (part.min(axis=1) < 0) & (part.max(axis=1) > 0)
    return exact, both


def _stretch(tri: np.ndarray, d: np.ndarray, along: np.ndarray):
    """Where each triangle cuts a plane it has corners clearly on both sides of: the two ends of the cut, as
    distances along the line `along`, and the first end's place. `d` holds the corners' signed distances to the
    plane."""
    rows = np.arange(len(d))
    order = np.argsort(d, axis=1)
    low, mid, high = (order[:, i] for i in range(3))
    d_low, d_mid, d_high = d[rows, low], d[rows, mid], d[rows, high]
    p_low, p_mid, p_high = tri[rows, low], tri[rows, mid], tri[rows, high]
    first = p_low + (d_low / (d_low - d_high))[:, None] * (p_high - p_low)
    # The middle corner lies on the plane, or its edge to the far corner on the other side crosses it.
    above = d_mid >= 0
    d_far = np.where(above, d_low, d_high)
    p_far = np.where(above[:, None], p_low, p_high)
    second = p_mid + (d_mid / (d_mid - d_far))[:, None] * (p_far - p_mid)
    return dot(first, along), dot(second, along), first


def _ahead(d: np.ndarray, tol: float):
    """The same distances and answer as _sides, with a corner on the plane taken as in front of it."""
    d[d == 0] = tol
    return d, (d.min(axis=1) < 0) & (d.max(axis=1) > 0)


def crossing_pairs(faces: np.ndarray, first: int = 0):
    """The pairs of triangles that truly pass through each other, in slices, or None when there are too many pairs
    to compare. See self_crossings for what counts. With `first`, only pairs of one of the first triangles and one
    of the rest, in that order, and a corner on the other's plane counts as in front of it, where its normal points:
    so a ball half through a wall, its widest edge on the wall, crosses it, and a box against a wall does not.

    Each slice gives: the two triangles; the first's corners' distances to the second's plane; a point of the line
    the two planes meet in, and its direction; and along it from there, the two ends of each triangle's cut."""
    tol, rounding = _crossing_tolerance(faces)
    grid = _Grid(faces.min(axis=1), faces.max(axis=1))  # two that cross share a stretch, so their boxes meet
    if grid.candidates > min(CROSSING_PAIRS, CROSSING_EACH * len(faces)):
        return None
    normal = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    length = np.linalg.norm(normal, axis=1)
    flat = length > 0  # a triangle with no area has no plane: its normal stays zero, and nothing is on a side of it
    normal = normal / np.where(flat, length, 1.0)[:, None]
    edges = np.linalg.norm(np.roll(faces, -1, axis=1) - faces, axis=2).max(axis=1)
    width = np.where(flat, length / np.where(flat, edges, 1.0), 1.0)  # a triangle's least height
    corner = np.ascontiguousarray(faces[:, 0])

    def slices():
        for a, b in (grid.pairs(first) if first else grid.pairs()):
            if first:
                a, b = np.minimum(a, b), np.maximum(a, b)
                keep = (a < first) & (b >= first)
                a, b = a[keep], b[keep]
            # Corners of a against b's plane. Most pairs stop here.
            d_a, keep = _sides(faces[a], corner[b], normal[b], width[b], tol, rounding)
            if first:
                d_a, keep = _ahead(d_a, tol)
            a, b, d_a = a[keep], b[keep], d_a[keep]
            d_b, keep = _sides(faces[b], corner[a], normal[a], width[a], tol, rounding)
            if first:
                d_b, keep = _ahead(d_b, tol)
            a, b, d_a, d_b = a[keep], b[keep], d_a[keep], d_b[keep]
            if not len(a):
                continue
            along = np.cross(normal[a], normal[b])
            size = np.linalg.norm(along, axis=1)
            along = along / np.where(size > 0, size, 1.0)[:, None]
            a0, a1, start = _stretch(faces[a], d_a, along)
            b0, b1, _ = _stretch(faces[b], d_b, along)
            low = np.maximum(np.minimum(a0, a1), np.minimum(b0, b1))
            high = np.minimum(np.maximum(a0, a1), np.maximum(b0, b1))
            hit = (size > 0) & (high - low > tol)
            if hit.any():
                base = a0[hit]
                yield (a[hit], b[hit], d_a[hit], start[hit], along[hit], a1[hit] - base, b0[hit] - base,
                       b1[hit] - base)

    return slices()


def self_crossings(surface: Surface) -> dict | None:
    """Where a part's surface passes through itself: how many pairs of its triangles cross, the first pair (the
    lowest rows of the part's triangles) and `near`, the middle of the stretch those two share. None when none do.

    Two triangles cross only when they truly pass through each other: each has corners clearly on both sides of
    the other's plane, and the line where the two planes meet has a stretch of real length inside both. Touching
    does not count: an edge or a corner lying on the other's plane, an edge meeting a rim, a box resting on a box,
    triangles in one plane, a face given twice. Two triangles that share one corner are checked like any others:
    a fan's neighbours share no stretch, and a triangle that passes through another from the shared corner does.
    Two that share an edge cannot cross: both of the edge's corners lie on the other's plane. A part with too
    many pairs to compare is not checked, and the answer says so with `checked: False`.

    A mesh() part read with its own triangles (`surface.own`) is checked in its own frame, and `near` is in that
    frame. Otherwise the drawn triangles are checked, and `near` is where they are.

    `places` has one row for each separate place, the one with the lowest rows first: the crossing triangles there
    are joined to each other by a crossing or a shared corner, and to those of no other place. Each has its own
    `pairs`, `triangles` and `near`. At most CROSSING_PLACES are listed, and `place_count` counts them all."""
    faces = surface.faces if surface.own is None else surface.own[0]
    count = len(faces)
    if count < 2:
        return None
    slices = crossing_pairs(faces)
    if slices is None:
        return {"checked": False, "triangle_count": count}
    pairs, middles = [], []
    for a, b, _, start, along, a1, b0, b1 in slices:
        low = np.maximum(np.minimum(0.0, a1), np.minimum(b0, b1))
        high = np.minimum(np.maximum(0.0, a1), np.maximum(b0, b1))
        pairs.append(np.column_stack((np.minimum(a, b), np.maximum(a, b))))
        middles.append(start + ((low + high) / 2)[:, None] * along)
    if not pairs:
        return None
    pairs, middles = np.concatenate(pairs), np.concatenate(middles)
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    pairs, middles = pairs[order], middles[order]
    first, sizes = _places_apart(faces, pairs)
    places = [{"pairs": int(n), "triangles": pairs[i].tolist(), "near": middles[i]}
              for i, n in zip(first[:CROSSING_PLACES], sizes[:CROSSING_PLACES])]
    return {"checked": True, "pairs": len(pairs), "triangles": places[0]["triangles"], "near": places[0]["near"],
            "places": places, "place_count": len(first)}


CROSSING_PLACES = 8  # separate places a part crosses itself that one row lists


def _places_apart(faces: np.ndarray, pairs: np.ndarray):
    """The first pair of each separate place, in order, and how many pairs each has. `pairs` is sorted."""
    from greenware.measure.inside import _components

    used, at = np.unique(pairs, return_inverse=True)
    at = at.reshape(-1, 2)
    corners = np.unique(faces[used].reshape(-1, 3), axis=0, return_inverse=True)[1].reshape(-1, 3) + len(used)
    rows = np.repeat(np.arange(len(used)), 3)
    joined = _components(len(used) + 3 * len(used), np.concatenate([at, np.column_stack((rows, corners.ravel()))]))
    _, first, sizes = np.unique(joined[at[:, 0]], return_index=True, return_counts=True)
    order = np.argsort(first)
    return first[order], sizes[order]


FLUSH_PLANE_M = 5e-4  # co-oriented faces within 0.5 mm on the same plane risk z-fighting
FLUSH_MIN_AREA_M2 = 1e-6  # report overlaps of at least 1 mm²


FLAT_COS = math.cos(math.radians(.5))  # a corner's normal this close to its face's is lit as a flat face is


def _face_planes(faces: np.ndarray, normals: np.ndarray | None = None):
    """Each face with any area: its corners, normal and box, and whether its emitted normals light it as flat."""
    cross = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    lens = np.linalg.norm(cross, axis=1)
    keep = lens > 1e-12
    if not np.any(keep):
        return None
    f = faces[keep]
    n = cross[keep] / lens[keep, None]
    lo = f.min(axis=1)
    hi = f.max(axis=1)
    if normals is None:
        flat = np.zeros(len(f), dtype=bool)
    else:
        given = normals[keep]
        along = np.einsum("ijk,ik->ij", given, n)
        flat = np.all(along >= FLAT_COS * np.linalg.norm(given, axis=2), axis=1)
    return f, n, lo, hi, flat


FLUSH_SNAP_M = 1e-7  # the grid of the second try at an overlap: a corner moves at most 0.05 um


def _overlap_area(pa, pb, scale, window=None) -> np.ndarray | None:
    """The areas where each triangle of `pa` overlaps its partner in `pb`, each times its `scale`, or
    None if GEOS cannot say.

    The first try is exact. Edges that nearly lie on one another can make it fail; the second try rounds
    every corner to the FLUSH_SNAP_M grid, far below the 1 mm² a finding needs.
    """
    import shapely

    def area(**options):
        overlap = shapely.intersection(pa, pb, **options)
        if window is not None:
            overlap = shapely.intersection(overlap, window, **options)
        return shapely.area(overlap) * scale

    try:
        return area()
    except shapely.errors.GEOSException:
        pass
    try:
        return area(grid_size=FLUSH_SNAP_M)
    except shapely.errors.GEOSException:
        return None


def _flush_pairs(loa, hia, lob, hib):
    """Only triangle pairs from opposite parts whose expanded boxes meet.

    Use the crossing grid for a large spread of triangles. For small inputs,
    or a fan with many triangles in one cell, compare boxes in bounded blocks.
    A part with many thin faces can otherwise create a dense all-pairs array.
    """
    lo, hi = loa - FLUSH_PLANE_M, hia + FLUSH_PLANE_M
    count = len(lo) * len(lob)
    if count > CROSSING_SLICE:
        grid = _Grid(np.vstack((lo, lob)), np.vstack((hi, hib)))
        if grid.candidates <= 2 * count:
            for a, b in grid.pairs():
                ia, ib = np.minimum(a, b), np.maximum(a, b)
                take = (ia < len(lo)) & (ib >= len(lo))
                if take.any():
                    yield ia[take], ib[take] - len(lo)
            return
    # Keep the work bounded even if both meshes have every box in common.
    width = min(len(lob), CROSSING_SLICE)
    height = max(1, CROSSING_SLICE // width)
    for i in range(0, len(lo), height):
        for j in range(0, len(lob), width):
            aa, bb = slice(i, i + height), slice(j, j + width)
            ok = lo[aa, 0, None] <= hib[bb, 0]
            ok &= hi[aa, 0, None] >= lob[bb, 0]
            for axis in (1, 2):
                ok &= lo[aa, axis, None] <= hib[bb, axis]
                ok &= hi[aa, axis, None] >= lob[bb, axis]
            ia, ib = np.nonzero(ok)
            if len(ia):
                yield ia + i, ib + j


def _flush_areas(a, b, na, nb, axis):
    """Measure the portion of the projected overlap within the plane tolerance.

    At a point in the projection, each face has a height along the dropped
    axis. The difference, projected onto the common normal, is linear. Its
    minimum and maximum over a rectangle occur at corners. Only a pair that
    straddles the tolerance needs clipping to a strip between two lines.
    Work about a local origin so moving a pair together cannot change its gap.
    """
    import shapely

    axes = [i for i in range(3) if i != axis]
    lo = np.maximum(a.min(axis=1), b.min(axis=1))
    hi = np.minimum(a.max(axis=1), b.max(axis=1))
    center = (lo + hi) * .5
    radius = np.maximum(0., (hi - lo)[:, axes] * .5)
    common = na + nb
    factor = common[:, axis] / np.linalg.norm(common, axis=1)
    an = na / na[:, axis, None]
    bn = nb / nb[:, axis, None]
    gap = factor * (dot(an, a[:, 0] - center) - dot(bn, b[:, 0] - center))
    slope = factor[:, None] * (bn - an)[:, axes]
    change = dot(np.abs(slope), radius)
    # Ignore only float64 arithmetic noise at an exactly parallel threshold.
    whole = np.abs(gap) + change <= FLUSH_PLANE_M + 1e-14
    keep = whole | (np.abs(gap) - change <= FLUSH_PLANE_M)
    for partial, mask in ((False, whole), (True, keep & ~whole)):
        if not np.any(mask):
            continue
        window = None
        if partial:
            rate = np.linalg.norm(slope[mask], axis=1)
            along = slope[mask] / rate[:, None]
            across = np.column_stack((-along[:, 1], along[:, 0]))
            reach = np.linalg.norm(radius[mask], axis=1) + FLUSH_PLANE_M
            lower = np.maximum(-reach, (-FLUSH_PLANE_M - gap[mask]) / rate)
            upper = np.minimum(reach, (FLUSH_PLANE_M - gap[mask]) / rate)
            side = across * reach[:, None]
            left, right = along * lower[:, None], along * upper[:, None]
            window = shapely.polygons(np.stack((left - side, right - side, right + side, left + side), axis=1))
        origin = center[mask, None, :]
        pa = shapely.polygons((a[mask] - origin)[:, :, axes])
        pb = shapely.polygons((b[mask] - origin)[:, :, axes])
        yield mask, _overlap_area(pa, pb, 1. / np.abs(na[mask, axis]), window)


def flush_faces(surfaces: dict[int, Surface], parts, *, alternatives=None) -> list[dict]:
    """Detect coplanar, co-oriented overlapping faces between distinct parts (z-fighting risk).

    Uses sort-and-sweep AABB pruning so clean assets add negligible overhead. Opposing touching faces
    (dot(n1, n2) < 0, such as closed solids stacked flush against each other) are valid contacts and ignored.
    """
    ids = sorted(surfaces)
    if len(ids) < 2:
        return []
    boxes = []
    for pid in ids:
        f = surfaces[pid].faces
        boxes.append((pid, f.min(axis=(0, 1)), f.max(axis=(0, 1))))
    boxes.sort(key=lambda item: float(item[1][0]))

    plane_cache: dict[int, tuple | None] = {}

    def planes(pid: int):
        if pid not in plane_cache:
            plane_cache[pid] = _face_planes(surfaces[pid].faces, getattr(surfaces[pid], "normals", None))
        return plane_cache[pid]

    findings: list[dict] = []
    if len(boxes) <= MAX_FLUSH_BATCH:
        candidates = _native.call("flush_candidate_pairs", boxes, FLUSH_PLANE_M)
    else:
        candidates = iter_flush_candidate_pairs(boxes, FLUSH_PLANE_M)
    for idx_a, idx_b in candidates:
        pid_a, lo_a, hi_a = boxes[idx_a]
        pid_b, lo_b, hi_b = boxes[idx_b]
        if alternatives:
            a, b = alternatives.get(parts[pid_a].group), alternatives.get(parts[pid_b].group)
            if a and b and a != b:
                continue
        pa, pb = planes(pid_a), planes(pid_b)
        if pa is None or pb is None:
            continue
        fa, na, loa, hia, flata = pa
        fb, nb, lob, hib, flatb = pb
        # Filter faces to the shared part-overlap box before pairing.
        ov_lo = np.maximum(lo_a, lo_b) - FLUSH_PLANE_M
        ov_hi = np.minimum(hi_a, hi_b) + FLUSH_PLANE_M
        ma = np.all((hia >= ov_lo) & (loa <= ov_hi), axis=1)
        mb = np.all((hib >= ov_lo) & (lob <= ov_hi), axis=1)
        if not (np.any(ma) and np.any(mb)):
            continue
        fa, na, loa, hia, flata = fa[ma], na[ma], loa[ma], hia[ma], flata[ma]
        fb, nb, lob, hib, flatb = fb[mb], nb[mb], lob[mb], hib[mb], flatb[mb]
        total_area = 0.0
        flat = True
        unknown_face = None
        representative = None
        for ia, ib in _flush_pairs(loa, hia, lob, hib):
            co = dot(na[ia], nb[ib]) > .9999
            ia, ib = ia[co], ib[co]
            if not len(ia):
                continue
            dominant = np.argmax(np.abs(na[ia]), axis=1)
            for axis in range(3):
                sel = dominant == axis
                if not np.any(sel):
                    continue
                sa, sb = ia[sel], ib[sel]
                for mask, area in _flush_areas(fa[sa], fb[sb], na[sa], nb[sb], axis):
                    if area is None:
                        first = int(sa[mask].min())
                        if unknown_face is None or first < unknown_face:
                            unknown_face = first
                        continue
                    total_area += float(area.sum())
                    # The first pair of boxes may meet only in empty space.
                    # Recommend the first contributing normal in source order.
                    positive = sa[mask][area > 0.]
                    flat = flat and bool(np.all(flata[positive]) and np.all(flatb[sb[mask][area > 0.]]))
                    if len(positive):
                        first = int(positive.min())
                        if representative is None or first < representative:
                            representative = first
        unmeasured = unknown_face is not None
        if total_area >= FLUSH_MIN_AREA_M2 or unmeasured:
            rep_normal = na[representative if representative is not None else unknown_face]
            pair = sorted((pid_a, pid_b))
            finding = {
                "parts": pair,
                "groups": [parts[pair[0]].group, parts[pair[1]].group],
                "area_m2": round(total_area, 6),
                "normal": [round(float(c), 4) for c in rep_normal],
                "flat": flat and not unmeasured,  # both sides are lit as flat faces wherever they overlap
                "advice": "offset one part by at least 2 mm along the normal to prevent z-fighting",
            }
            if unmeasured:
                finding["area_m2"] = None
                finding["note"] = ("not measured: these parts have faces in one plane, but GEOS could not work "
                                   "out where they overlap, so the overlap area is unknown")
            findings.append(finding)
    findings.sort(key=lambda row: (-(row["area_m2"] if row["area_m2"] is not None else math.inf), row["parts"]))
    return findings
