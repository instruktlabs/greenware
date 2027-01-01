"""Lay an open piece of surface flat, carry values between two of them, and find or soften bad folds.

Experimental: names and results may change between releases.

A patch here is one disk: a connected surface with one outer edge and no holes. Two meshes of the same shape, cut
along the same outline, get charts that match, so a value can go from one to the other whatever their triangles are.
Greenware calls none of this in a build. Vertices at a UV seam count as separate, so weld them first.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenware._arrays import flags, real, reals, triples, whole
from greenware._optional import needed_by

__all__ = ["FoldResult", "NormalAgreement", "PatchSamples", "RegionBend", "disk_chart", "extract_patch",
           "normal_agreement", "region_bends", "sample_chart", "soften_folds"]


def _sides(faces):
    """The three directed edges of each triangle, in order: edge k belongs to triangle k // 3."""
    return faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)


def _joined(faces, count):
    """The two sides that meet at each shared edge, as rows of `_sides`. Refuses an edge with a third triangle, or two
    triangles that face opposite ways."""
    sides = _sides(faces)
    code = np.sort(sides, axis=1) @ [count, 1]
    order = np.argsort(code, kind="stable")
    same = np.flatnonzero(np.diff(code[order]) == 0)
    crowded = same[1:][np.diff(same) == 1]
    if len(crowded):
        raise ValueError(f"more than two triangles meet at the edge {_edge(sides, order[crowded[0]])}. "
                         "Leave out the ones that are not part of this surface")
    a, b = order[same], order[same + 1]
    turned = np.flatnonzero(sides[a, 0] == sides[b, 0])
    if len(turned):
        k = turned[0]
        raise ValueError(f"triangles {a[k] // 3} and {b[k] // 3} face opposite ways at the edge {_edge(sides, a[k])}. "
                         "Swap two corners of the one that is turned over")
    return a, b


def _hinges(faces, count):
    """The two triangles at each shared edge, under the same refusals."""
    a, b = _joined(faces, count)
    return np.column_stack((a // 3, b // 3))


def _edge(sides, k):
    return " to ".join(map(str, sorted(sides[k].tolist())))


def _pieces(rows, count):
    """For each of `count` vertices, the lowest vertex it is joined to through the rows that share vertices."""
    root = np.arange(count)
    while True:
        low = root[rows].min(axis=1, keepdims=True)
        if (root[rows] == low).all():
            return root
        np.minimum.at(root, root[rows], low)
        while (root[root] != root).any():
            root = root[root]


def _boundary(faces, count):
    """The outer edge of a disk as one loop of vertices. Anything that is not one disk is refused."""
    unused = np.setdiff1d(np.arange(count), faces)
    if len(unused):
        raise ValueError(f"vertex {unused[0]} is in no triangle. Use the points and triangles from extract_patch")
    hinges = _hinges(faces, count)
    if _pieces(faces, count).any():
        raise ValueError("the patch is in separate pieces. Take one of them, for example with extract_patch")
    sides = _sides(faces)
    _, where, uses = np.unique(np.sort(sides, axis=1), axis=0, return_index=True, return_counts=True)
    ends = sides[where[uses == 1]]
    if not len(ends):
        raise ValueError("the patch is closed and has no outer edge. Leave out some triangles so it can lie flat")
    pinched = np.flatnonzero(np.bincount(ends[:, 0]) > 1)
    if len(pinched):
        raise ValueError(f"the outer edge meets itself at vertex {pinched[0]}. Select a patch joined by whole edges")
    loops = len(np.unique(_pieces(ends, count)[ends]))
    if loops > 1:
        raise ValueError(f"the patch has {loops} open edges and needs one. Fill its holes, or select around them")
    if count - len(hinges) - len(ends) + len(faces) != 1:
        raise ValueError("the patch has a handle or touches itself, so it cannot lie flat. Select a simpler area")
    # The lowest edge comes first in `ends`. Walk from its lower end, whichever way the triangles wind.
    loop = sorted(ends[0].tolist())
    tail, head = ends.T if ends[0, 0] == loop[0] else ends[:, ::-1].T
    following = np.empty(count, dtype=int)
    following[tail] = head
    while len(loop) < len(ends):
        loop.append(int(following[loop[-1]]))
    return np.array(loop)


def _spans(uv, faces):
    """The corners, two edges and doubled signed area of each chart triangle. All must run the same way round."""
    corners = uv[faces]
    a, b = (corners[:, 1:] - corners[:, :1]).transpose(1, 0, 2)
    area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    if not ((area > 0).all() or (area < 0).all()):
        way = 1 if np.count_nonzero(area > 0) >= np.count_nonzero(area < 0) else -1
        raise ValueError(f"triangle {np.flatnonzero(area * way <= 0)[0]} of the chart is flat or turned over")
    return corners, a, b, area


@dataclass(frozen=True)
class NormalAgreement:
    """`angle_deg` is the angle at each vertex between its normal and its triangles, NaN where that has no answer.

    `opposed` lists the vertices more than 90 degrees out, `unresolved` those with no answer, `opposed_corners` the
    (triangle, corner) pairs whose normal points through that one triangle, and `degenerate_faces` the triangles
    with no area.
    """

    angle_deg: np.ndarray
    opposed: np.ndarray
    unresolved: np.ndarray
    opposed_corners: np.ndarray
    degenerate_faces: np.ndarray


def _unit(a):
    """Unit vectors, and zeros for zeros. Scaled first, so a very small or large mesh loses nothing to squaring."""
    scale = np.max(np.abs(a), axis=-1, keepdims=True)
    q = a / np.where(scale > 0, scale, 1)
    length = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.where(length > 0, length, 1)


def normal_agreement(positions, triangles, normals):
    """Compare each vertex's normal with the triangles around it, to find shading that a warp turned over.

    The triangles' own direction at a vertex is their mean normal weighted by corner angle. Vertices that share a
    place but not an index stay separate, so a hard edge is not a fault. A normal can fit its vertex and still point
    through one narrow triangle, which `opposed_corners` lists. A vertex has no answer when it is in no triangle with
    area, its normal is zero or its triangles cancel out. Nothing is changed.
    """
    p = reals(positions, "positions", (None, 3))
    n = reals(normals, "normals", (None, 3))
    if n.shape != p.shape:
        raise ValueError(f"normals needs one normal for each of the {len(p)} positions, got {len(n)}")
    faces = triples(triangles, "triangles", len(p))
    corners = p[faces]
    u = _unit(np.roll(corners, -1, axis=1) - corners)
    v = _unit(np.roll(corners, 1, axis=1) - corners)
    cross = np.cross(u, v)
    sine = np.linalg.norm(cross, axis=2)
    good = sine.max(axis=1) > 1e-12
    weight = np.arctan2(sine, (u * v).sum(axis=2))
    weight[~good] = 0
    facing = _unit(cross[np.arange(len(faces)), sine.argmax(axis=1)])
    fan = np.zeros_like(p)
    total = np.zeros(len(p))
    for i in range(3):
        np.add.at(fan, faces[:, i], facing * weight[:, i, None])
        np.add.at(total, faces[:, i], weight[:, i])
    valid = (np.linalg.norm(fan, axis=1) > total * 1e-10) & n.any(axis=1)
    direction = _unit(n)
    cosine = (direction * _unit(fan)).sum(axis=1)
    angle = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
    angle[~valid] = np.nan
    through = (direction[faces] * facing[:, None]).sum(axis=2) < -1e-10
    return NormalAgreement(angle, np.flatnonzero(valid & (cosine < -1e-10)), np.flatnonzero(~valid),
                           np.argwhere(good[:, None] & through), np.flatnonzero(~good))


@dataclass(frozen=True)
class RegionBend:
    """How sharply the edges of one region bend, in degrees: 0 on a flat surface. `bend_deg` is what most of them stay
    under, and `sharpest_deg` is the one at the place `at`."""

    bend_deg: float
    sharpest_deg: float
    at: np.ndarray
    edges: int


def region_bends(positions, triangles, regions, *, height, share=0.99):
    """Measure the finished form of named regions, to hold a new variant against one that is known to look right.

    `regions` gives each name a flag per vertex. An edge counts when both its ends are in the region. Triangles that
    stand less than `height` tall are left out, since rounding alone can turn their normals. `share` of the edges bend
    no more than `bend_deg`, so one stray edge does not decide it. Nothing is changed.
    """
    p = reals(positions, "positions", (None, 3))
    faces = triples(triangles, "triangles", len(p))
    height = real(height, "height", least=0)
    share = real(share, "share", above=0, most=1)
    if not isinstance(regions, dict) or not regions:
        raise TypeError("regions must be a dict such as {'nose': flags}, with one flag for each vertex")
    corners = p[faces]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    size = np.linalg.norm(cross, axis=1)
    longest = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2).max(axis=1)
    tall = (size > 0) & (size >= height * longest)
    faces, normal = faces[tall], cross[tall] / size[tall, None]
    a, b = _joined(faces, len(p))
    ends = _sides(faces)[a]
    bend = np.rad2deg(np.arccos((normal[a // 3] * normal[b // 3]).sum(axis=1).clip(-1, 1)))
    found = {}
    for name, chosen in regions.items():
        rows = np.flatnonzero(flags(chosen, f"regions[{name!r}]", (len(p),))[ends].all(axis=1))
        if not len(rows):
            raise ValueError(f"region {name!r} holds no edge between two triangles at least {height:g} tall. Select "
                             "more vertices, or lower height")
        k = rows[bend[rows].argmax()]
        found[name] = RegionBend(float(np.quantile(bend[rows], share)), float(bend[k]), p[ends[k]].mean(axis=0),
                                 len(rows))
    return found


def extract_patch(positions, triangles, selected):
    """The largest piece of the triangles whose three vertices are all `selected`, as a mesh of its own.

    Returns its positions, its triangles and the vertex each position came from, in rising order. Triangles that
    share a vertex are one piece. The piece with most vertices wins, and of two equal ones the one with the lowest
    vertex, so rivets under a panel are left behind.
    """
    p = reals(positions, "positions", (None, 3))
    faces = triples(triangles, "triangles", len(p))
    mask = flags(selected, "selected", (len(p),))
    faces = faces[mask[faces].all(axis=1)]
    if not len(faces):
        raise ValueError("selected holds no whole triangle. Mark all three vertices of each triangle you want")
    piece = _pieces(faces, len(p))
    faces = faces[piece[faces[:, 0]] == np.bincount(piece).argmax()]
    ids = np.unique(faces)
    return p[ids], np.searchsorted(ids, faces), ids


def disk_chart(positions, triangles, projection):
    """Lay a disk flat inside the unit circle, with no triangle turned over. Returns one uv per position.

    `projection` gives each vertex a place in a plane whose origin is inside the patch's outer edge. Only the
    direction of the edge's vertices from that origin is used: each lands on the circle in its own direction. Give
    two patches the same plane and their charts line up. The inside may fold over in that plane. The edge has to go
    round the origin once. Where it steps back a little, as a cut along whole triangles does, all its directions
    are evened out until it no longer does, which moves them by a few degrees at most on such a cut.

    The inside follows mean value coordinates, so an edge that is already a circle keeps a flat patch as it is.
    Needs SciPy (the runner extra) when a vertex lies inside.
    """
    p = reals(positions, "positions", (None, 3))
    faces = triples(triangles, "triangles", len(p))
    plane = reals(projection, "projection", (None, 2))
    if len(plane) != len(p):
        raise ValueError(f"projection needs one place for each of the {len(p)} positions, got {len(plane)}")
    boundary = _boundary(faces, len(p))
    z = plane[boundary]
    if (np.linalg.norm(z, axis=1) == 0).any():
        raise ValueError("projection puts its origin on the patch's outer edge. Move the origin inside")
    angles = np.unwrap(np.arctan2(z[:, 1], z[:, 0]))
    turn = np.unwrap(np.r_[angles, angles[0]])[-1] - angles[0]
    if abs(abs(turn) - 2 * np.pi) > 1e-6:
        raise ValueError("the patch's outer edge does not go round the projection's origin once. Move the origin "
                         "inside the edge, or project along another direction")
    sign = np.sign(turn)
    a = angles * sign
    least = min(0.008, np.pi / len(a))
    for _ in range(8):
        before = np.r_[a[-1] - 2 * np.pi, a[:-1]]
        after = np.r_[a[1:], a[0] + 2 * np.pi]
        if (after - a > 1e-6).all():
            break
        a = np.where(((a - before) < least) | ((after - a) < least), 0.5 * (after + before),
                     0.68 * a + 0.16 * (before + after))
    if (np.diff(np.r_[a, a[0] + 2 * np.pi]) <= 0).any():
        raise ValueError("the patch's outer edge doubles back in the projection. Select a patch with a simpler outline")
    uv = np.zeros((len(p), 2))
    uv[boundary] = np.stack([np.cos(sign * a), np.sin(sign * a)], axis=-1)
    i, j, k = faces[:, [[0, 1, 2], [1, 2, 0], [2, 0, 1]]].reshape(-1, 3).T
    d0, d1 = p[j] - p[i], p[k] - p[i]
    m0, m1 = np.linalg.norm(d0, axis=1), np.linalg.norm(d1, axis=1)
    flat = np.linalg.norm(np.cross(d0, d1), axis=1) <= 1e-12 * m0 * m1
    if flat.any():
        raise ValueError(f"triangle {np.flatnonzero(flat)[0] // 3} has no area. Remove it or move its vertices apart")
    free = np.setdiff1d(np.arange(len(p)), boundary)
    if len(free):
        with needed_by("disk_chart"):
            from scipy import sparse
            from scipy.sparse import linalg
        # A mean value weight is the tangent of half the angle at the vertex, over the edge's length. All are above
        # zero and the circle is convex, which is what keeps every triangle the right way round.
        cos = (d0 * d1).sum(1) / (m0 * m1)
        tan = np.sqrt(np.maximum(1 - cos, 1e-6) / np.maximum(1 + cos, 1e-6))
        weights = sparse.coo_matrix((np.r_[tan / m0, tan / m1], (np.r_[i, i], np.r_[j, k])),
                                    shape=(len(p), len(p))).tocsr()
        lap = sparse.diags(np.asarray(weights.sum(1)).ravel()) - weights
        uv[free] = linalg.spsolve(lap[free][:, free].tocsc(), -(lap[free] @ uv))
    _spans(uv, faces)
    return uv


@dataclass(frozen=True)
class PatchSamples:
    """Places on a mesh: the three vertices of a triangle, their weights (sum 1), and whether there is a hit."""

    vertices: np.ndarray
    weights: np.ndarray
    covered: np.ndarray

    def interpolate(self, values, *, outside=np.nan):
        """`values`, one number or one row per vertex of the mesh, at each place. A miss gets `outside`."""
        data = reals(values, "values")
        if data.ndim not in (1, 2) or len(data) <= self.vertices.max():
            raise ValueError(f"values needs one number or one row for each vertex of the mesh, got shape {data.shape}")
        result = np.einsum("ijk,ij->ik", data.reshape(len(data), -1)[self.vertices], self.weights)
        result[~self.covered] = outside
        return result[:, 0] if data.ndim == 1 else result


def sample_chart(uv, triangles, query):
    """Find the triangle under each `query` point of a chart. A point outside every triangle is not covered.

    `uv` is a chart in which no two triangles overlap, as disk_chart makes. A circle's chart is a polygon, so a point
    on the circle of another chart can fall just outside it. Needs SciPy (the runner extra).
    """
    uv = reals(uv, "uv", (None, 2))
    faces = triples(triangles, "triangles", len(uv))
    q = reals(query, "query", (None, 2))
    corners, a, b, area = _spans(uv, faces)
    with needed_by("sample_chart"):
        from scipy.spatial import cKDTree
    tree = cKDTree(corners.mean(1))
    found = np.zeros(len(q), dtype=int)
    best = np.full(len(q), -np.inf)
    weights = np.zeros((len(q), 3))

    def locate(rows, choices):
        """Keep each row's best choice: the triangle in which its lowest weight is highest."""
        p = q[rows, None] - corners[choices, 0]
        u = (p[..., 0] * b[choices, 1] - p[..., 1] * b[choices, 0]) / area[choices]
        w = (a[choices, 0] * p[..., 1] - a[choices, 1] * p[..., 0]) / area[choices]
        parts = np.stack((1 - u - w, u, w), axis=-1)
        lowest = parts.min(axis=2)
        j = np.arange(len(rows)), lowest.argmax(axis=1)
        better = lowest[j] > best[rows]
        ii = rows[better]
        found[ii], best[ii], weights[ii] = choices[j][better], lowest[j][better], parts[j][better]

    inside = np.flatnonzero(((q >= uv.min(0) - 1e-9) & (q <= uv.max(0) + 1e-9)).all(1))
    near = min(len(faces), 24)
    for start in range(0, len(inside), 4096):
        rows = inside[start:start + 4096]
        locate(rows, tree.query(q[rows], k=near)[1].reshape(-1, near))
    if len(faces) > near:
        # The centre of a long triangle can be far from a point inside it: try the rest against every triangle.
        missing = inside[best[inside] < -1e-8]
        for start in range(0, len(missing), 64):
            rows = missing[start:start + 64]
            for j in range(0, len(faces), 1024):
                ids = np.arange(j, min(j + 1024, len(faces)))
                locate(rows, np.broadcast_to(ids, (len(rows), len(ids))))
    covered = best >= -1e-8
    weights = np.maximum(0.0, weights)
    weights[~covered] = [1.0, 0.0, 0.0]
    weights /= weights.sum(1)[:, None]
    return PatchSamples(faces[found], weights, covered)


@dataclass(frozen=True)
class FoldResult:
    """The new positions, the steps taken, the sharpest fold in degrees before and after, and the largest move."""

    positions: np.ndarray
    steps: int
    peak_before: float
    peak_after: float
    max_move: float


def soften_folds(positions, triangles, movable, *, angle_deg, distance, iterations=24):
    """Open the folds of a disk that are sharper than `angle_deg`, moving no vertex further than `distance`.

    A fold is the angle between the normals of two triangles that share an edge, 0 on a flat surface. Only `movable`
    vertices move, and never those on the outer edge. A step is kept only when it lowers the total excess, sharpens
    no fold past the sharpest one, turns no triangle over and leaves each at least 18% of its area. So a fold can
    stay sharper than asked: read `peak_after`. Nothing checks the surface against itself or its neighbours.
    """
    v = reals(positions, "positions", (None, 3))
    faces = triples(triangles, "triangles", len(v))
    free = flags(movable, "movable", (len(v),)).copy()
    angle = real(angle_deg, "angle_deg", above=0, below=180)
    distance = real(distance, "distance", above=0)
    iterations = whole(iterations, "iterations", 1, 1000)
    free[_boundary(faces, len(v))] = False
    left, right = _hinges(faces, len(v)).T
    threshold = np.cos(np.deg2rad(angle))

    def evaluate(points):
        """What the search needs to know of a shape, or None when a triangle of it has no area."""
        a, b, c = points[faces].transpose(1, 0, 2)
        u, w = b - a, c - a
        cross = np.cross(u, w)
        area = np.linalg.norm(cross, axis=1)
        if (not np.isfinite(area).all()
                or (area <= 1e-12 * np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1)).any()):
            return None
        n = cross / area[:, None]
        dot = (n[left] * n[right]).sum(1).clip(-1, 1)
        loss = np.maximum(0, threshold - dot)
        return float(loss @ loss), float(dot.min(initial=1.0)), n, area, loss, u, w

    first = evaluate(v)
    if first is None:
        raise ValueError("a triangle of the patch has no area. Remove it or move its vertices apart")
    points, state = v.copy(), first
    steps = 0
    for _ in range(iterations):
        energy, lowest, n, area, loss, u, w = state
        active = loss > 1e-9
        if not active.any():
            break
        # The way down, first for each triangle's normal, then for its two edges, then for its corners.
        dn = np.zeros_like(n)
        l, r = left[active], right[active]
        gain = loss[active, None]
        np.add.at(dn, l, n[r] * gain)
        np.add.at(dn, r, n[l] * gain)
        dc = (dn - n * (n * dn).sum(1, keepdims=True)) / area[:, None]
        du, dw = np.cross(w, dc), np.cross(dc, u)
        move = np.zeros_like(v)
        for corner, delta in zip(faces.T, (-du - dw, du, dw), strict=True):
            np.add.at(move, corner, delta)
        move[~free] = 0
        longest = np.linalg.norm(move, axis=1).max()
        if longest <= 1e-16:
            break
        for k in range(15):
            shift = points - v + move * (distance * 2.0 ** (-k - 1) / longest)
            shift /= np.maximum(1.0, np.linalg.norm(shift, axis=1, keepdims=True) / distance)
            trial = v + shift
            now = evaluate(trial)
            if (now is not None and now[0] < energy and now[1] >= lowest - 1e-10
                    and (now[3] >= 0.18 * first[3]).all() and ((now[2] * first[2]).sum(1) > 0).all()):
                steps += 1
                points, state = trial, now
                break
        else:
            break
    return FoldResult(points, steps, float(np.rad2deg(np.arccos(first[1]))), float(np.rad2deg(np.arccos(state[1]))),
                      float(np.linalg.norm(points - v, axis=1).max()))
