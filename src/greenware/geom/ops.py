"""Mesh operations, normals, mirroring, merging, UV projection, and sRGB hex conversion."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from greenware import _native


def _matrix_to_turn_deg(r: np.ndarray) -> tuple[float, float, float]:
    """Extract (rx, ry, rz) degrees such that greenware.draw.mesh.rotation(turn) == r."""
    sy = float(np.clip(-r[2, 0], -1.0, 1.0))
    ay = math.asin(sy)
    cy = math.cos(ay)
    if abs(cy) > 1e-9:
        ax = math.atan2(float(r[2, 1]), float(r[2, 2]))
        az = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        ax = math.atan2(float(-r[1, 2]), float(r[1, 1]))
        az = 0.0
    return (
        round(math.degrees(ax), 6) + 0.0,
        round(math.degrees(ay), 6) + 0.0,
        round(math.degrees(az), 6) + 0.0,
    )


def fill(outline: Any, *, axis: str = "+z") -> tuple[np.ndarray, np.ndarray]:
    """Triangulate a 2D outline (a (width, height) pair or CCW polygon) as a single one-sided 3D face.

    Returns `(positions, indices)` with positions shape `(n, 3)` float64 facing `axis` and indices `(n-2, 3)` uint32.
    """
    from greenware.author.kinds import _axis, _outline as _validate_outline
    from greenware.draw.kinds import _cap, _outline, axis_frame

    pts2d = _outline(_validate_outline(outline, "fill"))
    pos, _, _, idx = _cap(pts2d, 0.0, True, 0)
    rot = axis_frame(_axis(axis))
    return (pos @ rot.T).astype(np.float64), idx.astype(np.uint32)


def surface(shape: Any, origin: Any, direction: Any, *, level: int = 0) -> dict[str, Any] | None:
    """Cast a ray from `origin` along `direction` against a drawn Shape (or `(positions, indices)` tuple).

    Returns `{'point': (x, y, z), 'normal': (nx, ny, nz), 'turn': (rx, ry, rz), 'distance': d}` for the
    nearest hit along the ray, or `None` if the ray misses. `turn` is XYZ Euler degrees whose `+Z` aligns with
    `normal` (suitable for placing an `axis='+z'` part on the surface).
    """
    orig = np.asarray(origin, dtype=np.float64).reshape(-1)
    dir_v = np.asarray(direction, dtype=np.float64).reshape(-1)
    if len(orig) != 3 or not np.all(np.isfinite(orig)):
        raise ValueError("surface origin must be three finite numbers")
    if len(dir_v) != 3 or not np.all(np.isfinite(dir_v)):
        raise ValueError("surface direction must be three finite numbers")
    dlen = float(np.linalg.norm(dir_v))
    if dlen <= 1e-12:
        raise ValueError("surface direction must be a non-zero 3D vector")
    d = dir_v / dlen

    if isinstance(shape, tuple) and len(shape) == 2:
        pos = np.asarray(shape[0], dtype=np.float64)
        idx = np.asarray(shape[1], dtype=np.int64).reshape(-1, 3)
    else:
        from greenware.readback import draw as _draw

        drawn = _draw(shape, level=level)
        pos = np.asarray(drawn.positions, dtype=np.float64)
        idx = np.asarray(drawn.indices, dtype=np.int64).reshape(-1, 3)

    if len(idx) == 0:
        return None
    tri = pos[idx]
    a = tri[:, 0]
    ab = tri[:, 1] - a
    ac = tri[:, 2] - a
    dx, dy, dz = float(d[0]), float(d[1]), float(d[2])
    px = dy * ac[:, 2] - dz * ac[:, 1]
    py = dz * ac[:, 0] - dx * ac[:, 2]
    pz = dx * ac[:, 1] - dy * ac[:, 0]
    det = ab[:, 0] * px + ab[:, 1] * py + ab[:, 2] * pz
    usable = np.abs(det) > 1e-15
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=usable)
    sx = float(orig[0]) - a[:, 0]
    sy = float(orig[1]) - a[:, 1]
    sz = float(orig[2]) - a[:, 2]
    u = (sx * px + sy * py + sz * pz) * inv
    qx = sy * ab[:, 2] - sz * ab[:, 1]
    qy = sz * ab[:, 0] - sx * ab[:, 2]
    qz = sx * ab[:, 1] - sy * ab[:, 0]
    v = (qx * dx + qy * dy + qz * dz) * inv
    dist = (ac[:, 0] * qx + ac[:, 1] * qy + ac[:, 2] * qz) * inv
    eps = 1e-9
    hit = usable & (u >= -eps) & (v >= -eps) & (u + v <= 1.0 + eps) & (dist >= -1e-9)
    if not hit.any():
        return None
    cand = np.flatnonzero(hit)
    best = int(cand[int(np.argmin(dist[cand]))])
    t_hit = max(0.0, float(dist[best]))
    pt = orig + t_hit * d
    fn = np.cross(ab[best], ac[best])
    fn_len = float(np.linalg.norm(fn))
    n = fn / fn_len if fn_len > 1e-18 else -d
    ref = np.array([0.0, 0.0, 1.0]) if abs(float(n[2])) < 0.999 else np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(ref, n)
    x_axis /= float(np.linalg.norm(x_axis))
    y_axis = np.cross(n, x_axis)
    rot = np.column_stack([x_axis, y_axis, n])
    return {
        "point": tuple(round(float(c), 6) + 0.0 for c in pt),
        "normal": tuple(round(float(c), 6) + 0.0 for c in n),
        "turn": _matrix_to_turn_deg(rot),
        "distance": round(t_hit, 6) + 0.0,
    }


def srgb_hex(hex_str: str) -> tuple[float, float, float, float]:
    """Convert an sRGB hex color ('#RRGGBB' or '#RRGGBBAA') into linear RGBA floats in [0, 1]."""
    if not isinstance(hex_str, str):
        raise ValueError("srgb_hex expects a hex string such as '#8B5A2B'")
    s = hex_str.strip().lstrip("#")
    if len(s) not in (6, 8) or any(c not in "0123456789abcdefABCDEF" for c in s):
        raise ValueError(f"invalid hex color {hex_str!r}; use '#RRGGBB' or '#RRGGBBAA'")

    def to_linear(u: float) -> float:
        return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4

    r = to_linear(int(s[0:2], 16) / 255.0)
    g = to_linear(int(s[2:4], 16) / 255.0)
    b = to_linear(int(s[4:6], 16) / 255.0)
    a = int(s[6:8], 16) / 255.0 if len(s) == 8 else 1.0
    return (float(r), float(g), float(b), float(a))


def compute_normals_with_map(
    positions: Any,
    indices: Any,
    *,
    crease_deg: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute area-weighted vertex normals, optionally splitting vertices across sharp creases.

    Returns `(positions, normals, indices, vertex_map)` where `vertex_map[new_v]` is the source vertex index.
    When `crease_deg is None`, vertices are never duplicated and `vertex_map == np.arange(len(positions))`.
    """
    pos = np.asarray(positions, dtype=np.float64)
    idx = np.asarray(indices, dtype=np.int64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError("positions must have shape (n, 3)")
    if idx.ndim != 2 or idx.shape[1] != 3 or len(idx) == 0:
        raise ValueError("indices must have shape (m, 3) with at least one triangle")

    tri = pos[idx]
    face_cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    face_len = np.linalg.norm(face_cross, axis=1)
    if np.any(face_len <= 1e-18):
        from greenware.draw.kinds import no_flat_triangles

        no_flat_triangles(tri)  # names the rows, with mesh()'s own next step
    face_unit = face_cross / face_len[:, None]

    if crease_deg is None:
        nrm = np.zeros_like(pos)
        for k in range(3):
            np.add.at(nrm, idx[:, k], face_cross)
        lens = np.linalg.norm(nrm, axis=1)
        zero = lens <= 1e-18
        if np.any(zero):
            for f_i in range(len(idx)):
                for v in idx[f_i]:
                    if zero[v]:
                        nrm[v] = face_unit[f_i]
                        zero[v] = False
            lens = np.linalg.norm(nrm, axis=1)
        # A vertex no triangle uses (a row deleted, as the zero-area refusal says to) gets +Z, not 0/0.
        unused = lens <= 1e-18
        nrm[unused], lens[unused] = (0.0, 0.0, 1.0), 1.0
        nrm /= lens[:, None]
        return pos.copy(), nrm, idx.astype(np.uint32), np.arange(len(pos), dtype=np.int64)

    c_deg = float(crease_deg)
    if not (0.0 <= c_deg <= 180.0):
        raise ValueError("crease_deg must be in [0, 180]")
    cos_thresh = math.cos(math.radians(c_deg))

    incident: list[list[int]] = [[] for _ in range(len(pos))]
    for f_i, (a, b, c) in enumerate(idx):
        incident[int(a)].append(f_i)
        incident[int(b)].append(f_i)
        incident[int(c)].append(f_i)

    new_pos: list[np.ndarray] = []
    new_nrm: list[np.ndarray] = []
    vmap: list[int] = []
    new_idx = np.empty_like(idx, dtype=np.uint32)

    face_vert_out: dict[tuple[int, int], int] = {}
    for v_orig, faces in enumerate(incident):
        if not faces:
            continue
        unvisited = set(faces)
        while unvisited:
            seed = min(unvisited)
            unvisited.remove(seed)
            group = [seed]
            queue = [seed]
            while queue:
                cur = queue.pop()
                n_cur = face_unit[cur]
                for cand in sorted(unvisited):
                    if float(np.dot(n_cur, face_unit[cand])) >= cos_thresh - 1e-12:
                        unvisited.remove(cand)
                        group.append(cand)
                        queue.append(cand)
            acc = face_cross[group].sum(axis=0)
            alen = float(np.linalg.norm(acc))
            normal = acc / alen if alen > 1e-18 else face_unit[group[0]]
            new_v = len(new_pos)
            new_pos.append(pos[v_orig])
            new_nrm.append(normal)
            vmap.append(v_orig)
            for f_i in group:
                face_vert_out[(f_i, v_orig)] = new_v

    for f_i, (a, b, c) in enumerate(idx):
        new_idx[f_i, 0] = face_vert_out[(f_i, int(a))]
        new_idx[f_i, 1] = face_vert_out[(f_i, int(b))]
        new_idx[f_i, 2] = face_vert_out[(f_i, int(c))]

    return (
        np.asarray(new_pos, dtype=np.float64),
        np.asarray(new_nrm, dtype=np.float64),
        new_idx,
        np.asarray(vmap, dtype=np.int64),
    )


def compute_normals(
    positions: Any,
    indices: Any,
    *,
    crease_deg: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute outward area-weighted vertex normals, optionally splitting hard creases above `crease_deg`."""
    p, n, idx, _ = compute_normals_with_map(positions, indices, crease_deg=crease_deg)
    return p, n, idx


def box_project_uv(positions: Any, normals: Any) -> np.ndarray:
    """Triplanar box-projected UV0 coordinates in metres, scaled so the largest span fits [0, 1]."""
    pos = np.asarray(positions, dtype=np.float64)
    nrm = np.abs(np.asarray(normals, dtype=np.float64))
    lo = pos.min(axis=0)
    span = float(np.max(pos.max(axis=0) - lo))
    scale = 1.0 / span if span > 1e-12 else 1.0
    p = (pos - lo) * scale
    dom = np.argmax(nrm, axis=1)
    uv = np.empty((len(pos), 2), dtype=np.float64)
    mx = dom == 0
    my = dom == 1
    mz = dom == 2
    uv[mx] = np.column_stack([p[mx, 1], p[mx, 2]])
    uv[my] = np.column_stack([p[my, 0], p[my, 2]])
    uv[mz] = np.column_stack([p[mz, 0], p[mz, 1]])
    return uv


def mirror_mesh(
    positions: Any,
    indices: Any,
    *,
    axis: str = "x",
    normals: Any = None,
    uv0: Any = None,
    colors: Any = None,
    bones: Any = None,
    joints: Any = None,
    weights: Any = None,
) -> tuple:
    """Mirror a mesh across the X, Y, or Z plane and flip triangle winding to keep outward normals.

    Returns `(positions, indices)` when only those are passed, or includes the mirrored optional arrays
    (`normals`, `uv0`, `colors`) in the same order when provided.
    With `bones` (names), `joints` (n, k places in `bones`) and `weights` (n, k), it also returns `joints` and
    `weights`, last: each influence moved to its paired bone (`_L` and `_R` endings), with its own weight; a
    centre bone stays itself. A bone without a counterpart in `bones`, or one that could pair two ways, is refused.
    """
    ax_map = {"x": 0, "y": 1, "z": 2}
    if axis not in ax_map:
        raise ValueError("mirror_mesh axis must be 'x', 'y' or 'z'")
    k = ax_map[axis]
    pos = np.asarray(positions, dtype=np.float64).copy()
    pos[:, k] *= -1.0
    idx = _native.call("reverse_winding", np.asarray(indices, dtype=np.uint32))
    out: list[Any] = [pos, idx]
    if normals is not None:
        nrm = np.asarray(normals, dtype=np.float64).copy()
        nrm[:, k] *= -1.0
        out.append(nrm)
    if uv0 is not None:
        out.append(np.asarray(uv0, dtype=np.float64).copy())
    if colors is not None:
        out.append(np.asarray(colors, dtype=np.float32).copy())
    if bones is not None or joints is not None or weights is not None:
        if bones is None or joints is None or weights is None:
            raise ValueError("mirror_mesh moves influences given bones, joints and weights together")
        if axis != "x":
            from greenware.errors import Fault

            raise Fault(f"mirror_mesh pairs _L and _R influences across X only, not {axis!r}: across Y or Z a bone "
                        "keeps its side", "mirror across axis='x', or leave out bones, joints and weights")
        from greenware.geom.mirror import _mirror_influences

        out.extend(_mirror_influences(bones, joints, weights, len(pos)))
    return tuple(out)


def _mesh_arrays(name: str, positions: Any, indices: Any, normals: Any, uv0: Any, colors: Any) -> tuple:
    """Read and check a mesh's arrays the way mesh() will take them. Refuses with a plain reason."""
    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3 or len(pos) == 0:
        raise ValueError(f"{name} positions must have shape (n, 3), got {pos.shape}")
    if not np.all(np.isfinite(pos)):
        raise ValueError(f"{name} positions must be finite numbers")
    idx_raw = np.asarray(indices)
    if idx_raw.ndim != 2 or idx_raw.shape[1] != 3 or len(idx_raw) == 0 or not np.issubdtype(idx_raw.dtype, np.integer):
        raise ValueError(f"{name} indices must be whole numbers with shape (m, 3), one row per triangle")
    if int(idx_raw.min()) < 0 or int(idx_raw.max()) >= len(pos):
        raise ValueError(f"{name} indices must lie in 0..{len(pos) - 1}")
    idx = idx_raw.astype(np.uint32)
    nrm = uv = col = None
    if normals is not None:
        nrm = np.asarray(normals, dtype=np.float64)
        if nrm.shape != pos.shape or not np.all(np.isfinite(nrm)):
            raise ValueError(f"{name} normals must be finite with shape ({len(pos)}, 3), one per position")
        if np.any(np.linalg.norm(nrm, axis=1) <= 1e-12):
            raise ValueError(f"{name} normals must not be zero; geom.compute_normals makes them")
    if uv0 is not None:
        uv = np.asarray(uv0, dtype=np.float64)
        if uv.shape != (len(pos), 2):
            raise ValueError(f"{name} uv0 must have shape ({len(pos)}, 2), one per position")
    if colors is not None:
        col = np.asarray(colors, dtype=np.float32)
        if col.ndim != 2 or col.shape[0] != len(pos) or col.shape[1] not in (3, 4):
            raise ValueError(f"{name} colors must have shape ({len(pos)}, 3) or ({len(pos)}, 4)")
    return pos, idx, nrm, uv, col


def _scale3(name: str, scale_by: Any) -> np.ndarray:
    s = np.asarray(1.0 if scale_by is None else scale_by, dtype=np.float64)
    if s.ndim == 0:
        s = np.repeat(s, 3)
    if s.shape != (3,) or not np.all(np.isfinite(s)) or np.any(s == 0.0):
        raise ValueError(f"{name} scale_by must be one number or three (x, y, z), none of them 0; "
                         "a minus sign mirrors that axis")
    return s


def _vec3(name: str, what: str, value: Any) -> np.ndarray:
    v = np.asarray((0.0, 0.0, 0.0) if value is None else value, dtype=np.float64)
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise ValueError(f"{name} {what} must be three finite numbers (x, y, z)")
    return v


def _apply(pos: np.ndarray, idx: np.ndarray, nrm: Any, uv: Any, col: Any,
           linear: np.ndarray, scale: np.ndarray, move: np.ndarray) -> list[Any]:
    """Scale each axis, then apply the turn `linear`, then move. Normals take the inverse scale before the turn."""
    out_pos = (pos * scale) @ linear.T + move
    out_idx = (_native.call("reverse_winding", idx)
               if np.prod(np.sign(scale)) * np.linalg.det(linear) < 0 else idx.copy())
    out: list[Any] = [out_pos, out_idx]
    if nrm is not None:
        n = (nrm / scale) @ linear.T
        out.append(n / np.linalg.norm(n, axis=1, keepdims=True))
    if uv is not None:
        out.append(uv.copy())
    if col is not None:
        out.append(col.copy())
    return out


def transform_mesh(
    positions: Any,
    indices: Any,
    *,
    at: Any = None,
    turn: Any = None,
    scale_by: Any = None,
    normals: Any = None,
    uv0: Any = None,
    colors: Any = None,
) -> tuple:
    """Scale, turn, then move a mesh, the way a part's `at` and `turn` place a shape.

    - `scale_by`: one number, or three (x, y, z) about the mesh's own origin. A minus sign mirrors that axis; the
      triangle winding then flips so faces still point outwards.
    - `turn`: degrees about X, then Y, then Z, as part(turn=...) takes it.
    - `at`: where the mesh's origin goes, in metres.

    Returns `(positions, indices)`, or with the moved `normals`, `uv0` and `colors` in that order when given, as
    mirror_mesh does. Normals are carried with the inverse scale and made unit length again; UVs and colours are
    copied unchanged.
    """
    from greenware.draw.mesh import rotation

    pos, idx, nrm, uv, col = _mesh_arrays("transform_mesh", positions, indices, normals, uv0, colors)
    s = _scale3("transform_mesh", scale_by)
    move = _vec3("transform_mesh", "at", at)
    ang = _vec3("transform_mesh", "turn", turn)
    return tuple(_apply(pos, idx, nrm, uv, col, rotation(ang), s, move))


def _per_copy(name: str, what: str, value: Any, count: int) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (3,):
        arr = np.tile(arr, (count, 1))
    if arr.shape != (count, 3) or not np.all(np.isfinite(arr)):
        raise ValueError(f"place_copies {what} must be one (x, y, z) for every copy, or one per place ({count} x 3)")
    return arr


def place_copies(
    positions: Any,
    indices: Any,
    *,
    at: Any,
    frames: Any = None,
    turn: Any = None,
    scale_by: Any = None,
    normals: Any = None,
    uv0: Any = None,
    colors: Any = None,
) -> tuple:
    """One mesh holding a copy of the given mesh at each place in `at`, in that order.

    - `at`: the places, an (n, 3) array of points, such as a path from geom.catmull_rom.
    - `frames`: optional `(T, N, B)` for the same points, as geom.parallel_frames or geom.circle_frames returns.
      Each copy's +X runs along T, its +Y along N and its +Z along B. On a level path B is up, so a post stays
      upright; on a sloped path the copies lean with it.
    - `turn`: degrees about X, then Y, then Z, one for every copy or one per place. It turns each copy in its own
      frame first, before the frame carries it.
    - `scale_by`: one number or three, applied to each copy first, as in transform_mesh.

    Returns the merged `(positions, indices)`, with `normals`, `uv0` and `colors` in that order when given, as
    mirror_mesh does. Copy k uses vertices k*V to (k+1)*V-1, where V is the mesh's vertex count.
    """
    from greenware.draw.mesh import rotation

    pos, idx, nrm, uv, col = _mesh_arrays("place_copies", positions, indices, normals, uv0, colors)
    places = np.asarray(at, dtype=np.float64)
    if places.size == 0:
        raise ValueError("place_copies needs at least one place in at; pass an (n, 3) array of points")
    if places.ndim != 2 or places.shape[1] != 3 or not np.all(np.isfinite(places)):
        raise ValueError("place_copies at must be an (n, 3) array of finite points, one per copy; "
                         "for one copy use transform_mesh")
    count = len(places)
    s = _scale3("place_copies", scale_by)
    turns = _per_copy("place_copies", "turn", (0.0, 0.0, 0.0) if turn is None else turn, count)
    bases = np.tile(np.eye(3), (count, 1, 1))
    if frames is not None:
        if not (isinstance(frames, (tuple, list)) and len(frames) == 3):
            raise ValueError("place_copies frames must be (T, N, B), as geom.parallel_frames(path) returns")
        cols = [np.asarray(f, dtype=np.float64) for f in frames]
        if any(c.shape != (count, 3) for c in cols):
            raise ValueError(f"place_copies frames must hold one T, N and B per place ({count} x 3 each); "
                             "make them from the same points as at, with geom.parallel_frames(at)")
        bases = np.stack(cols, axis=2)  # columns T, N, B
        gram = np.einsum("kij,kil->kjl", bases, bases)
        if not np.all(np.isfinite(bases)) or not np.allclose(gram, np.eye(3), atol=1e-6) or \
                np.any(np.linalg.det(bases) < 0.0):
            raise ValueError("place_copies frames must be unit, square to each other and right-handed; "
                             "use geom.parallel_frames or geom.circle_frames to make them")
    copies = [tuple(_apply(pos, idx, nrm, uv, col, bases[k] @ rotation(turns[k]), s, places[k]))
              for k in range(count)]
    return merge_meshes(*copies)


def merge_meshes(*meshes: tuple) -> tuple:
    """Merge two or more `(positions, indices, ...)` tuples with matching tuple arity into one mesh."""
    if not meshes:
        raise ValueError("merge_meshes needs at least one mesh tuple")
    arity = len(meshes[0])
    if arity < 2 or any(len(m) != arity for m in meshes):
        raise ValueError("every mesh passed to merge_meshes must be a tuple of the same length (>= 2)")
    positions = [np.asarray(m[0], dtype=np.float64) for m in meshes]
    offsets = np.cumsum([0] + [len(p) for p in positions[:-1]])
    indices = [np.asarray(m[1], dtype=np.uint32) + int(o) for m, o in zip(meshes, offsets)]
    result: list[np.ndarray] = [np.concatenate(positions), np.concatenate(indices)]
    for col in range(2, arity):
        result.append(np.concatenate([np.asarray(m[col]) for m in meshes]))
    return tuple(result)
