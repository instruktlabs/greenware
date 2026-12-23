"""A drawer per part kind: a shape record and a level of detail in, a Mesh out."""
from __future__ import annotations

import math

import numpy as np

from greenware import _native
from greenware.draw.freeform import crease_ring_strips
from greenware.draw.mesh import Mesh

# Each face: outward normal, then its four corners counter-clockwise seen from outside, as signs of
# the half-sizes. U runs across the face, V from its foot (low Z) to its top; top and bottom faces run
# V along +Y.
_BOX_FACES = (
    ((1, 0, 0), ((1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1))),
    ((-1, 0, 0), ((-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1))),
    ((0, 1, 0), ((1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1))),
    ((0, -1, 0), ((-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1))),
    ((0, 0, 1), ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))),
    ((0, 0, -1), ((-1, 1, -1), (1, 1, -1), (1, -1, -1), (-1, -1, -1))),
)
_QUAD_UV = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


def draw_box(params: dict, level: int = 0) -> Mesh:
    half = np.asarray(params["size"], dtype=np.float64) / 2.0
    if radius := params.get("radius"):
        if steps := params.get("steps"):
            return _stepped_box(half, radius, steps_at(int(steps), level))
        return _rounded_box(half, radius, level)
    pos, nrm, uv, idx = [], [], [], []
    for f, (normal, corners) in enumerate(_BOX_FACES):
        for c, t in zip(corners, _QUAD_UV):
            pos.append(np.asarray(c) * half)
            nrm.append(normal)
            uv.append(t)
        b = 4 * f
        idx += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    return Mesh(np.array(pos), np.array(nrm, dtype=np.float64), np.array(uv), np.array(idx, dtype=np.uint32))


def _rounded_box(half: np.ndarray, radius: float, level: int) -> Mesh:
    """Project each outer-face sample onto the radius offset from the inset box."""
    core = half - radius
    quarter = max(4, math.ceil(sides_at(sides_for(radius), level) / 8))
    grid = []
    for inner, outer in zip(core, half):
        positive = np.linspace(inner, outer, quarter + 1)
        # A flat strip narrower than one bend sample gets a single centre station.
        # This avoids a near-duplicate pair at the two tangencies without moving the outer surface.
        if 2 * inner <= radius / quarter:
            positive[0] = 0.0
        grid.append(np.unique(np.r_[-positive[::-1], positive]))
    positions, normals, uvs, indices = [], [], [], []
    base = 0
    for face_normal, corners in _BOX_FACES:
        a, b, _, d = np.asarray(corners)
        u_axis, v_axis = int(np.argmax(abs(b - a))), int(np.argmax(abs(d - a)))
        axial = int(np.argmax(abs(np.asarray(face_normal))))
        u_grid, v_grid = grid[u_axis], grid[v_axis]
        uu, vv = np.meshgrid(u_grid, v_grid)
        samples = np.zeros((uu.size, 3))
        samples[:, u_axis] = uu.ravel() * b[u_axis]
        samples[:, v_axis] = vv.ravel() * d[v_axis]
        samples[:, axial] = half[axial] * face_normal[axial]
        closest = np.clip(samples, -core, core)
        outward = samples - closest
        outward /= np.linalg.norm(outward, axis=1, keepdims=True)
        positions.append(closest + radius * outward)
        normals.append(outward)
        uvs.append(np.column_stack([uu.ravel() / half[u_axis], vv.ravel() / half[v_axis]]) / 2 + 0.5)
        first = np.arange(uu.size).reshape(uu.shape)[:-1, :-1].ravel() + base
        row = len(u_grid)
        indices += [np.column_stack([first, first + 1, first + row + 1]),
                    np.column_stack([first, first + row + 1, first + row])]
        base += uu.size
    return Mesh(np.concatenate(positions), np.concatenate(normals), np.concatenate(uvs),
                np.concatenate(indices).astype(np.uint32))


def steps_at(steps: int, level: int) -> int:
    """Strips across a rounded edge at a far level: about 0.66 as many a level, never under one."""
    from greenware.draw.growing import FEWER

    return steps if level == 0 else max(1, round(steps * FEWER ** level))


def _stepped_box(half: np.ndarray, radius: float, steps: int) -> Mesh:
    """Six flats, twelve edges of `steps` strips and eight corners of steps squared triangles: 44 triangles for a
    chamfer. Normals follow the rounding, so even one strip shades softly. Each triangle takes the UV of the face it
    looks along most."""
    core = half - radius
    core[2 * core <= 1e-6] = 0.0
    turn = np.arange(steps + 1) * (np.pi / 2 / steps)
    corners: list[np.ndarray] = []  # each triangle's three (corner sign, outward direction) pairs, as (3, 6)

    def add(signs, directions) -> None:
        signs, directions = np.asarray(signs, dtype=float), np.asarray(directions)
        centre = directions.sum(axis=0)
        place = signs * core + radius * directions
        if np.dot(np.cross(place[1] - place[0], place[2] - place[0]), centre) < 0:
            signs, directions = signs[[0, 2, 1]], directions[[0, 2, 1]]
        corners.append(np.hstack([signs, directions]))

    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for side in (1.0, -1.0):
            ring = []
            for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                s = np.zeros(3)
                s[[axis, u, v]] = side, su, sv
                ring.append(s)
            out = np.zeros((3, 3))
            out[:, axis] = side
            add([ring[0], ring[1], ring[2]], out)
            add([ring[0], ring[2], ring[3]], out)
        for su in (1.0, -1.0):  # the four edges that run along this axis
            for sv in (1.0, -1.0):
                arc = np.zeros((steps + 1, 3))
                arc[:, u], arc[:, v] = su * np.cos(turn), sv * np.sin(turn)
                arc = arc.round(12) + 0.0
                low, high = np.zeros(3), np.zeros(3)
                low[[axis, u, v]], high[[axis, u, v]] = (-1, su, sv), (1, su, sv)
                for a, b in zip(arc, arc[1:]):
                    add([low, high, high], [a, a, b])
                    add([low, high, low], [a, b, b])
    rows = [np.column_stack([np.sin(t) * np.cos(np.linspace(0, np.pi / 2, i + 1)),
                             np.sin(t) * np.sin(np.linspace(0, np.pi / 2, i + 1)),
                             np.full(i + 1, np.cos(t))]).round(12) + 0.0 for i, t in enumerate(turn)]
    for s in ((x, y, z) for x in (1.0, -1.0) for y in (1.0, -1.0) for z in (1.0, -1.0)):
        for above, below in zip(rows, rows[1:]):
            for j in range(len(above)):
                add([s] * 3, np.array([above[j], below[j], below[j + 1]]) * s)
                if j:
                    add([s] * 3, np.array([above[j - 1], above[j], below[j]]) * s)
    each = np.asarray(corners)
    normals = each[:, :, 3:] + 0.0
    positions = each[:, :, :3] * core + radius * normals + 0.0
    a, b, c = positions.swapaxes(0, 1)
    solid = (a != b).any(1) & (b != c).any(1) & (c != a).any(1)  # a side all radius has no flat
    positions, normals = positions[solid], normals[solid]
    a, b, c = positions.swapaxes(0, 1)
    crossed = np.cross(b - a, c - a)
    looks = (crossed / np.linalg.norm(crossed, axis=1, keepdims=True)).round(6)
    along = np.argmax([looks @ np.asarray(normal, dtype=float) for normal, _ in _BOX_FACES], axis=0)
    uvs = np.zeros((len(positions), 3, 2))
    for f, (_, quad) in enumerate(_BOX_FACES):
        p, q, _, r = np.asarray(quad, dtype=float)
        mine = along == f
        for k, way in enumerate(((q - p) / 2, (r - p) / 2)):
            uvs[mine, :, k] = (positions[mine] / half) @ way / 2 + 0.5
    vertices = np.concatenate([positions, normals, uvs.clip(0, 1)], axis=2).reshape(-1, 8)
    kept, index = np.unique(vertices, axis=0, return_inverse=True)
    return Mesh(kept[:, :3], kept[:, 3:6], kept[:, 6:], index.reshape(-1, 3).astype(np.uint32))


# For each axis, the part's own frame as columns (outline x, outline y, axis): proper rotations, so
# winding is kept. Along X or Y, an outline's y is up (+Z); along Z, it is +Y.
AXES = {
    "+z": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "-z": ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
    "+y": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "-y": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "+x": ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    "-x": ((0, -1, 0), (0, 0, 1), (-1, 0, 0)),
}
CHORD_M = 0.0005  # level 0: a round outline strays at most 0.5 mm from the true circle


def axis_frame(axis: str) -> np.ndarray:
    return np.array(AXES[axis], dtype=np.float64).T


def sides_at(sides: int, level: int) -> int:
    """Round sides at a far level: about 0.66 as many a level, a multiple of four, never under 8."""
    from greenware.draw.growing import FEWER

    return sides if level == 0 else max(8, 4 * round(sides * FEWER ** level / 4))


MAX_SIDES = 256
PROMISE_RADIUS_M = CHORD_M / (1.0 - math.cos(math.pi / MAX_SIDES))


def sides_for(radius: float, chord: float = CHORD_M) -> int:
    """Sides for a circle of this radius, so no chord strays more than `chord` from it: a multiple of
    four, from 8 to MAX_SIDES. Past PROMISE_RADIUS_M, MAX_SIDES strays further (see round_stray)."""
    if radius <= chord:
        return 8
    if radius * (1.0 - math.cos(math.pi / MAX_SIDES)) >= chord:
        return MAX_SIDES
    n = math.ceil(math.pi / math.acos(1.0 - chord / radius))
    return int(min(MAX_SIDES, max(8, 4 * math.ceil(n / 4))))


def round_stray(radius: float) -> float | None:
    """How far, in metres, a level-0 round outline of this radius strays from its circle when MAX_SIDES cannot
    keep it to CHORD_M; None when it is kept."""
    if radius <= PROMISE_RADIUS_M:
        return None
    return radius * (1.0 - math.cos(math.pi / MAX_SIDES))


def _cap_uv(points: np.ndarray) -> np.ndarray:
    """A polygon's normalized planar coordinates, with tied extrema at exactly zero.

    Opposing samples of a circle can miss the same bound by a few ulps,
    depending on the host's trigonometric functions.
    """
    lo, hi = points.min(axis=0), points.max(axis=0)
    uv = (points - lo) / np.where(hi - lo > 0, hi - lo, 1.0)
    uv[uv < 8 * np.finfo(np.float64).eps] = 0.0
    return uv


def _cap(points2d: np.ndarray, z: float, up: bool, base: int):
    """A flat cap over a counter-clockwise outline: its triangles (ear clipping) and planar UVs."""
    tris = _ear_clip(points2d)
    if not up:
        tris = tris[:, ::-1]
    uv = _cap_uv(points2d)
    pos = np.column_stack([points2d, np.full(len(points2d), z)])
    nrm = np.tile([0.0, 0.0, 1.0 if up else -1.0], (len(points2d), 1))
    return pos, nrm, uv, tris + base


def _ear_clip(poly: np.ndarray) -> np.ndarray:
    return _native.call("triangulate_cap", poly)


def draw_cylinder(params: dict, level: int = 0) -> Mesh:
    r, length = float(params["radius"]), float(params["length"])
    n = int(params.get("sides") or sides_at(sides_for(r), level))
    a = np.linspace(0.0, 2 * math.pi, n + 1)
    ring = np.column_stack([np.cos(a), np.sin(a)])
    ring[-1] = ring[0]  # the seam's two columns meet exactly: sin(2 pi) is not quite 0
    pos, nrm, uv, idx = [], [], [], []
    # side: a column per angle (the seam twice, for U), foot row then tip row
    for z, v in ((0.0, 0.0), (length, 1.0)):
        pos.append(np.column_stack([r * ring, np.full(n + 1, z)]))
        nrm.append(np.column_stack([ring, np.zeros(n + 1)]))
        uv.append(np.column_stack([a / (2 * math.pi), np.full(n + 1, v)]))
    for i in range(n):
        f0, f1, t0, t1 = i, i + 1, n + 1 + i, n + 2 + i
        idx += [(f0, f1, t1), (f0, t1, t0)]
    side = (np.concatenate(pos), np.concatenate(nrm), np.concatenate(uv), np.array(idx))
    circle = r * ring[:-1]
    foot = _cap(circle, 0.0, False, len(side[0]))
    tip = _cap(circle, length, True, len(side[0]) + n)
    mesh = Mesh(
        np.concatenate([side[0], foot[0], tip[0]]),
        np.concatenate([side[1], foot[1], tip[1]]),
        np.concatenate([side[2], foot[2], tip[2]]),
        np.concatenate([side[3], foot[3], tip[3]]).astype(np.uint32),
    )
    return _to_axis(mesh, params.get("axis", "+z"))


def _outline(o) -> np.ndarray:
    o = np.asarray(o, dtype=np.float64)
    if o.shape == (2,):  # width and height: a rectangle on the axis
        w, h = o / 2
        return np.array([(-w, -h), (w, -h), (w, h), (-w, h)])
    return o


def _least_twist(outlines: list[np.ndarray]) -> list[np.ndarray]:
    """Each outline started at the corner that best follows the one before: of its cyclic orders, the one whose
    corners lie nearest, in total, to the previous outline's (the first on a tie). Two outlines of the same shape
    that start at different corners then join straight, instead of twisting through the axis."""
    out = [outlines[0]]
    for o in outlines[1:]:
        prev = out[-1]
        costs = [float(np.sum((np.roll(o, -r, axis=0) - prev) ** 2)) for r in range(len(o))]
        out.append(np.roll(o, -int(np.argmin(costs)), axis=0))
    return out


def draw_loft(params: dict, level: int = 0) -> Mesh:
    outlines = _least_twist([_outline(o) for o in params["outlines"]])
    s = len(outlines)
    k = len(outlines[0])
    path = params.get("path")
    if path is None:
        length = float(params["length"])
        zs = np.linspace(0.0, length, s)
        rings = [np.column_stack([o, np.full(k, z)]) for o, z in zip(outlines, zs)]
        share = zs / length
        frames = None
    else:
        from greenware.draw.curved import _frames

        centers = np.asarray(path, dtype=np.float64)
        steps = np.diff(centers, axis=0)
        lengths = np.linalg.norm(steps, axis=1)
        if lengths.min() <= 1e-9:
            raise ValueError("neighbouring loft path points are in the same place; move one of them")
        tangent, normal, binormal, share = _frames(centers, False, kind="loft")
        frames = np.stack([normal, binormal, tangent], axis=1)
        rings = np.array([center + outline @ frame[:2] for center, outline, frame in zip(centers, outlines, frames)])
        advance = np.einsum("jki,ji->jk", np.diff(rings, axis=0), steps / lengths[:, None])
        folds = np.argwhere(advance <= 1e-6 * lengths[:, None])
        if len(folds):
            station = int(folds[0, 0])
            raise ValueError(f"the loft folds between path points {station} and {station + 1}; "
                             "ease the bend or make the outlines smaller")
    pos, nrm, uv, idx = [], [], [], []
    per = [np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(np.vstack([ol, ol[:1]]), axis=0), axis=1))] for ol in outlines]
    base = 0
    for e in range(k):
        e1 = (e + 1) % k
        strip = np.array([[ring[e], ring[e1]] for ring in rings])
        u0 = np.array([per[j][e] / per[j][-1] for j in range(s)])
        u1 = np.array([per[j][e + 1] / per[j][-1] for j in range(s)])
        p = strip.reshape(-1, 3)
        faces = []
        for j in range(s - 1):
            a, b, c, d = base + 2 * j, base + 2 * j + 1, base + 2 * j + 3, base + 2 * j + 2
            faces += [(a, b, c), (a, c, d)]
        faces = np.array(faces)
        n = np.zeros_like(p)
        fp = p[faces - base]
        fn = np.cross(fp[:, 1] - fp[:, 0], fp[:, 2] - fp[:, 0])
        for t in range(3):
            np.add.at(n, faces[:, t] - base, fn)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        pos.append(p)
        nrm.append(n)
        uv.append(np.column_stack([np.ravel(np.column_stack([u0, u1])), np.repeat(share, 2)]))
        idx.append(faces)
        base += len(p)
    foot = _cap(outlines[0], 0.0, False, base)
    tip = _cap(outlines[-1], length if frames is None else 0.0, True, base + k)
    if frames is not None:
        foot = (rings[0], foot[1] @ frames[0], *foot[2:])
        tip = (rings[-1], tip[1] @ frames[-1], *tip[2:])
    mesh = Mesh(
        np.concatenate(pos + [foot[0], tip[0]]),
        np.concatenate(nrm + [foot[1], tip[1]]),
        np.concatenate(uv + [foot[2], tip[2]]),
        np.concatenate(idx + [foot[3], tip[3]]).astype(np.uint32),
    )
    crease = params.get("crease_deg")
    if crease is not None:
        mesh = crease_ring_strips(mesh, [len(strip) for strip in pos], np.arange(s * k).reshape(s, k), [0, -1], crease)
    return _to_axis(mesh, params.get("axis", "+z")) if frames is None else mesh


def _to_axis(mesh: Mesh, axis: str) -> Mesh:
    m = np.eye(4)
    m[:3, :3] = axis_frame(axis)
    return mesh.transformed(m)


def _growing(name: str):
    def draw(params: dict, level: int = 0) -> Mesh:
        from greenware.draw import growing

        return getattr(growing, f"draw_{name}")(params, level)

    return draw


def draw_mesh(params: dict, level: int = 0, *, binary=None) -> Mesh:
    from greenware.draw.freeform import box_project_uv, compute_normals_with_map

    if binary is None:
        raise ValueError("mesh() part requires binary parts data (<asset>.parts.bin)")
    pos = binary.read_array(params["positions"], expected_dtype="f4", expected_cols=3).astype(np.float64)
    n_verts = len(pos)
    idx = binary.read_array(params["indices"], expected_dtype="u4", expected_cols=3).astype(np.uint32)
    if not np.all(np.isfinite(pos)):
        raise ValueError("mesh positions contain non-finite values")
    if len(idx) == 0 or int(idx.max()) >= n_verts:
        raise ValueError("mesh indices reference a vertex out of range")
    if params.get("orient") == "outward":
        from greenware.draw.orient import orient_outward

        no_flat_triangles(pos[idx], given_normals="normals" in params)
        idx = orient_outward(pos, idx)
    else:
        _no_repeated_triangles(idx)

    uv0 = (binary.read_array(params["uv0"], expected_dtype="f4", expected_cols=2, expected_rows=n_verts).astype(np.float64)
           if "uv0" in params else None)
    colors = (binary.read_array(params["colors"], expected_dtype="f4", expected_cols=4, expected_rows=n_verts).astype(np.float32)
              if "colors" in params else None)
    values = {
        vname: binary.read_array(vdesc, expected_dtype="f4", expected_rows=n_verts).astype(np.float64)
        for vname, vdesc in params.get("values", {}).items()
    }

    joints = weights = None
    if "weights" in params:
        from greenware.record.weights import unpack

        joints, weights = unpack(binary, params, n_verts)
    if "normals" in params:
        # Supplied shading normals do not give a collapsed face any area.
        no_flat_triangles(pos[idx], given_normals=True)
        nrm = binary.read_array(params["normals"], expected_dtype="f4", expected_cols=3, expected_rows=n_verts).astype(np.float64)
        if not np.all(np.isfinite(nrm)):
            raise ValueError("mesh normals contain non-finite values")
        lens = np.linalg.norm(nrm, axis=1, keepdims=True)
        if np.any(lens <= 1e-12):
            raise ValueError("mesh normals contain a zero-length vector")
        nrm = nrm / lens
        vmap = None
    else:
        pos, nrm, idx, vmap = compute_normals_with_map(pos, idx, crease_deg=params.get("crease_deg"))
        if uv0 is not None:
            uv0 = uv0[vmap]
        if colors is not None:
            colors = colors[vmap]
        if joints is not None:
            joints, weights = joints[vmap], weights[vmap]
        if values:
            values = {k: v[vmap] for k, v in values.items()}

    used = np.unique(idx)
    if len(used) < len(pos):
        new = np.full(len(pos), -1, dtype=np.int64)
        new[used] = np.arange(len(used))
        idx = new[idx].astype(np.uint32)
        pos, nrm = pos[used], nrm[used]
        uv0 = uv0[used] if uv0 is not None else None
        colors = colors[used] if colors is not None else None
        values = {k: v[used] for k, v in values.items()}
        if joints is not None:
            joints, weights = joints[used], weights[used]

    if uv0 is None:
        uv0 = box_project_uv(pos, nrm)
    if colors is not None:
        if not np.all(np.isfinite(colors)) or float(colors.min()) < 0.0 or float(colors.max()) > 1.0:
            raise ValueError("mesh colors must be finite numbers in [0, 1]")

    return Mesh(pos, nrm, uv0, idx, values=values, colors=colors, joints=joints, weights=weights)


def _shown(rows: np.ndarray) -> str:
    return ", ".join(str(int(i)) for i in rows[:8]) + (", ..." if len(rows) > 8 else "")


def _no_repeated_triangles(idx: np.ndarray) -> None:
    """Refuse two triangles on the same three vertices, in either winding: Blender's import keeps one face for them
    and then no longer matches the GLB."""
    rows = np.sort(idx.astype(np.int64), axis=1)
    _, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    repeats = np.flatnonzero(first[inverse.ravel()] != np.arange(len(rows)))
    if len(repeats):
        from greenware.errors import Fault

        pairs = ", ".join(f"{int(first[inverse.ravel()[r]])} and {int(r)}" for r in repeats[:4])
        later = _shown(repeats)
        raise Fault(f"mesh triangles {pairs} (rows of indices, from 0) use the same three vertices; remove the "
                    "repeat. For a sheet seen from both sides use two_sided=True; for two faces back to back, "
                    "give each its own vertices",
                    f"in the mesh's indices, delete {'row' if len(repeats) == 1 else 'rows'} {later}. If the two were "
                    "the two sides of a sheet, pass mesh() two_sided=True as well; if they were two faces back to "
                    "back, give the second its own vertices at the same positions instead. Then build again")


def no_flat_triangles(tri: np.ndarray, *, given_normals: bool = False) -> None:
    """Refuse triangles of no area, named by their rows: no engine can draw or light them."""
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flat = np.flatnonzero(np.linalg.norm(cross, axis=1) <= 1e-18)
    if not len(flat):
        return
    from greenware.errors import Fault

    one = len(flat) == 1
    rows = f"mesh {'triangle' if one else 'triangles'} {_shown(flat)} (rows of indices, from 0; {len(flat)} of {len(tri)})"
    said = " (the normals given with the mesh do not change that)" if given_normals else ""
    from greenware.draw.mesh_faults import point
    corners = ", ".join(point(v) for v in tri[flat[0]])
    raise Fault(f"{rows} {'is a zero-area triangle' if one else 'are zero-area triangles'}: "
                f"{'its' if one else 'their'} three corners lie on one "
                f"line or at one point{said}. Triangle {flat[0]} corners in mesh space: {corners}",
                f"in the mesh's indices, delete {'that row' if one else 'those rows'}, or move "
                f"{'its' if one else 'their'} corners apart in the positions, then build again")


def has_mesh(shape: dict) -> bool:
    return shape["kind"] == "mesh" or any(has_mesh(o) for o in shape.get("operands") or [])


FACING_MARGIN = 1e-6


def _against_normals(pos: np.ndarray, nrm: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Indices whose corner normals fail the normal-facing margin."""
    corners = idx.astype(np.int64)
    tri = pos[corners]
    geo = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    total = nrm[corners].sum(axis=1)
    lean = np.einsum("ij,ij->i", geo, total)
    return np.flatnonzero(lean <= FACING_MARGIN * np.linalg.norm(geo, axis=1) * np.linalg.norm(total, axis=1))


def faces_with_their_normals(pos: np.ndarray, nrm: np.ndarray, idx: np.ndarray, shape: dict) -> None:
    """Refuse a drawn part's triangles whose normals point against their winding, by the matrix's own facing rule
    (the sum of a triangle's corner normals against its winding, `facing` in matrix/corners.py): every engine would
    draw them as back faces, and the matrix would fail them. Reject these triangles during the build. For a part whose shape is a mesh or holds one: a Boolean carries its operands' normals into its
    result."""
    against = _against_normals(pos, nrm, idx)
    if not len(against):
        return
    tri = pos[idx]
    from greenware.errors import Fault

    params = shape.get("params") or {}
    again = "then build again"
    one = len(against) == 1  # the words for one triangle are singular
    face, their, those, them, rows, whose = (
        ("faces", "its", "that triangle", "it", "its row", "that triangle's") if one else
        ("face", "their", "those triangles", "them", "each of those rows", "those triangles'"))
    if shape["kind"] != "mesh":
        made = "triangle" if len(idx) == 1 else "triangles"
        if shape["kind"] == "join":
            from greenware.draw.join_repair import micro_edge_slivers

            cylinder = next((s for s in shape.get("operands", ()) if s["kind"] == "cylinder"
                             and s["params"].get("sides")), None)
            if cylinder is not None and micro_edge_slivers(tri[against]):
                angle = 180 / cylinder["params"]["sides"]
                axis = cylinder["params"]["axis"][-1].upper()
                raise Fault(f"{len(against)} of the {len(idx)} {made} in the join {face} against {their} "
                            "normals along a near-coplanar seam",
                            f"check that the source meshes face out. For a grazing tube joint, turn the cylinder "
                            f"around its own {axis} axis by half a facet ({angle:g} degrees), then build again")
        raise Fault(f"{len(against)} of the {len(idx)} {made} that {shape['kind']} makes {face} against {their} "
                    "normals, which it takes from a mesh among its shapes: fix that mesh's winding "
                    "(counter-clockwise seen from outside) or its normals",
                    f"find the mesh() among the shapes given to {shape['kind']}. Build it as a part of its own first: "
                    "that build names the triangles that face the wrong way. Swap two of the three corners in each "
                    f"of their rows of indices, or point their normals the other way, {again}")
    wrong = tri[against].reshape(-1, 3)
    lo, hi, mid = wrong.min(axis=0), wrong.max(axis=0), wrong.mean(axis=0)
    place = (f"{'it lies' if one else 'they lie'} between ({lo[0]:.3f}, {lo[1]:.3f}, {lo[2]:.3f}) and "
             f"({hi[0]:.3f}, {hi[1]:.3f}, {hi[2]:.3f}) m in the part's own frame, centred near "
             f"({mid[0]:.3f}, {mid[1]:.3f}, {mid[2]:.3f})")
    where = (f"mesh {'triangle' if one else 'triangles'} {_shown(against)} (rows of indices, from 0; "
             f"{len(against)} of {len(idx)}; {place})")
    if "normals" in params and params.get("orient") == "outward":
        fix = "the repaired winding is outward, so the supplied normals need to change"
        step = ("omit normals to calculate them from the outward faces, or supply normals pointing outward "
                f"at {whose} vertices, {again}")
    elif "normals" in params:
        fix = f"reverse {whose} winding (counter-clockwise seen from outside), or {their} normals"
        step = (f"in the mesh's indices, swap two of the three corners in {rows}, so that the corners run "
                "counter-clockwise seen from outside. If the winding is right and the normals are wrong, multiply the "
                f"normals of {whose} vertices by -1 instead, {again}")
    elif "crease_deg" in params:
        fix = (f"a fold sharper than crease_deg ({params['crease_deg']:g}) smooths through {them}: lower crease_deg, "
               "or give each side of the fold its own vertices")
        step = (f"pass mesh() a crease_deg lower than {params['crease_deg']:g}, or give the two sides of the fold at "
                f"{those} separate vertices at the same positions, {again}")
    else:
        fix = f"a sharp fold smooths through {them}: set crease_deg, or give each side of the fold its own vertices"
        step = ("pass mesh() crease_deg (for example crease_deg=45), or give the two sides of the fold at "
                f"{those} separate vertices at the same positions, {again}")
    raise Fault(f"{where} {face} against {their} normals; {fix}", step)


def _curved(name: str):
    def draw(params: dict, level: int = 0) -> Mesh:
        from greenware.draw import curved

        return getattr(curved, f"draw_{name}")(params, level)

    return draw


DRAWERS = {"box": draw_box, "cylinder": draw_cylinder, "loft": draw_loft,
           "ribbon": _growing("ribbon"), "stem": _growing("stem"), "tube": _growing("tube"),
           "sphere": _curved("sphere"), "capsule": _curved("capsule"), "sweep": _curved("sweep"),
           "revolve": _curved("revolve")}


def draw_shape(shape: dict, level: int = 0, *, binary=None, levels=()) -> Mesh:
    from greenware.draw.mesh import place

    if shape.get("operands") and _uses_exact(shape):
        from greenware.draw.exact import draw_exact

        return draw_exact(shape, level)
    if shape["kind"] in ("cut", "join", "intersect"):
        from greenware.draw.solids import boolean
        from greenware.errors import inside

        names, meshes = [], []
        for i, o in enumerate(shape["operands"], 1):
            names.append(f"shape {i} of the {shape['kind']}, {'an' if o['kind'][0] in 'aeiou' else 'a'} {o['kind']}")
            with inside(names[-1]):
                meshes.append(draw_shape(o, level, binary=binary, levels=levels))
        mesh = boolean(shape["kind"], meshes[0], meshes[1:], names)
    elif shape["kind"] == "bevel":
        from greenware.draw.bevel import draw_bevel

        inner = shape["operands"][0]

        def plain(k):
            return draw_shape({**inner, "at": None, "turn": None}, k, binary=binary, levels=levels)

        if inner["kind"] in ("cut", "join", "intersect"):
            from greenware.draw.bevel_result import draw_bevel_result

            alone = {**shape, "operands": [{**inner, "at": None, "turn": None}]}
            mesh = draw_bevel_result(alone, level, lambda s, k: draw_shape(s, k, binary=binary, levels=levels), levels)
        else:
            mesh = draw_bevel(shape, level, plain, levels)
        if inner.get("at") is not None or inner.get("turn") is not None:
            mesh = mesh.transformed(place(inner.get("at"), inner.get("turn")))
    elif shape["kind"] == "mesh":
        mesh = draw_mesh(shape["params"], level, binary=binary)
    else:
        mesh = DRAWERS[shape["kind"]](shape["params"], level)
    if shape.get("at") is not None or shape.get("turn") is not None:
        mesh = mesh.transformed(place(shape.get("at"), shape.get("turn")))
    return mesh


def _uses_exact(shape):
    return "exact" in shape["params"] or any(_uses_exact(child) for child in shape.get("operands") or ())
