"""Per-vertex geomorphing targets (_NEXT_POSITION and _NEXT_NORMAL) between consecutive levels.

When an asset sets `levels(..., blend=True)`, every level before the last (stopping before a
crossed card) records where each vertex lands once the next level takes over:

- `simplify()`: flip-free progressive edge collapse onto surviving vertices of the next level,
  falling back to the closest point on the next level's surface for any vertex that cannot
  collapse cleanly.
- `"keep"` on parametric round/growing kinds (`sphere`/`ellipsoid`, `capsule`, `cylinder`,
  `revolve`, `stem`, `tube`, `ribbon`): exact correspondence around and along the coarser shape.
- Identical topology (`box`, `panel`, `loft`, unchanged `mesh`): 1-to-1 next vertex and normal.
- Other surviving parts (`sweep`, rounded `box`, `bevel`, Booleans, `block` proxies): closest
  point on the next level's surface with interpolated normal.
- Parts absent at the next level (`drop()`, `show_from()` leaving at `until`, `replaces()`,
  thinned-out parts): unchanged position and normal so engines can shrink or fade them.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from greenware.record.schema import PartsRecord, SimplifyRecord


@dataclass
class _Piece:
    pos: np.ndarray
    nrm: np.ndarray
    uv: np.ndarray
    faces: np.ndarray
    next_pos: np.ndarray | None = None
    next_nrm: np.ndarray | None = None


def _unit(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    lens = np.linalg.norm(v, axis=-1, keepdims=True)
    good = lens > 1e-12
    out = np.divide(v, lens, out=np.zeros_like(v, dtype=np.float64), where=good)
    if fallback is not None:
        bad = ~good.ravel()
        if bad.any():
            out[bad] = fallback[bad]
    return out


def _pieces(level, *, allocate: bool) -> dict[int, _Piece]:
    """Split each material batch back at original part boundaries, optionally allocating next arrays."""
    parts: dict[int, _Piece] = {}
    for prim in level.primitives:
        mesh = prim.mesh
        if allocate:
            next_pos = mesh.positions.copy()
            next_nrm = mesh.normals.copy()
            mesh.next_positions = next_pos
            mesh.next_normals = next_nrm
        else:
            next_pos = None
            next_nrm = None
        ids = mesh.values["part"].astype(np.int64)
        starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
        edges = np.searchsorted(ids[mesh.indices[:, 0]], ids[starts[:-1]])
        for lo, hi, f, g in zip(starts, starts[1:], edges, np.r_[edges[1:], len(mesh.indices)]):
            pid = int(ids[lo])
            uv = level.blend_uv.get(pid, level.ribbon_uv.get(pid, mesh.uv0[lo:hi]))
            parts[pid] = _Piece(
                mesh.positions[lo:hi],
                mesh.normals[lo:hi],
                uv,
                mesh.indices[f:g] - lo,
                None if next_pos is None else next_pos[lo:hi],
                None if next_nrm is None else next_nrm[lo:hi],
            )
    return parts


def _surface_target(near: _Piece, far: _Piece) -> tuple[np.ndarray, np.ndarray]:
    """Closest point on `far`'s triangles with barycentrically interpolated unit normal."""
    from greenware.measure.inside import Near

    tris = far.pos[far.faces]
    at, w = Near(tris)(near.pos)
    pos = (tris[at] * w[..., None]).sum(axis=1)
    nrm = (far.nrm[far.faces[at]] * w[..., None]).sum(axis=1)
    return pos, _unit(nrm, near.nrm)


def _best_normal_match(far_pos: np.ndarray, far_nrm: np.ndarray, dst_pts: np.ndarray,
                       near_nrm: np.ndarray, tree=None) -> tuple[np.ndarray, np.ndarray]:
    """For each target point known to coincide with one or more vertices of `far`, pick the vertex
    with the closest matching normal (preserving crease/cap normal splits)."""
    from scipy.spatial import cKDTree

    if tree is None:
        tree = cKDTree(far_pos)
    cands_list = tree.query_ball_point(dst_pts, 1e-6)
    out_pos = np.empty_like(dst_pts, dtype=np.float64)
    out_nrm = np.empty_like(near_nrm, dtype=np.float64)
    for i, cands in enumerate(cands_list):
        if not cands:
            _, idx = tree.query(dst_pts[i])
            out_pos[i] = far_pos[idx]
            out_nrm[i] = far_nrm[idx]
        elif len(cands) == 1:
            idx = cands[0]
            out_pos[i] = far_pos[idx]
            out_nrm[i] = far_nrm[idx]
        else:
            best = cands[int(np.argmax(far_nrm[cands] @ near_nrm[i]))]
            out_pos[i] = far_pos[best]
            out_nrm[i] = far_nrm[best]
    return out_pos, out_nrm


def _simplify_target(near: _Piece, far: _Piece) -> tuple[np.ndarray, np.ndarray]:
    """Flip-free progressive edge collapse from `near` onto surviving vertices of `far`,
    preferring collapses that reproduce `far`'s exact triangles and edges."""
    from scipy.spatial import cKDTree

    pos0, nrm0, idx0 = near.pos, near.nrm, near.faces
    pos1, nrm1, idx1 = far.pos, far.nrm, far.faces
    w0_pts, _, w0_inv = np.unique(np.round(pos0, 6), axis=0, return_index=True, return_inverse=True)
    w1_pts, _, w1_inv = np.unique(np.round(pos1, 6), axis=0, return_index=True, return_inverse=True)
    n0 = len(w0_pts)
    tree1 = cKDTree(pos1)
    w1_tree = cKDTree(w1_pts)
    d01, nn_w1 = w1_tree.query(w0_pts)
    pinned = d01 < 1e-6

    m1_tris = {tuple(sorted((int(a), int(b), int(c)))) for a, b, c in w1_inv[idx1]}
    m1_edges: set[tuple[int, int]] = set()
    for a, b, c in m1_tris:
        m1_edges.add((a, b))
        m1_edges.add((b, c))
        m1_edges.add((a, c))

    w_faces = w0_inv[idx0].copy()
    ft0 = w0_pts[w_faces]
    fn0 = np.cross(ft0[:, 1] - ft0[:, 0], ft0[:, 2] - ft0[:, 0])
    fn0_len = np.linalg.norm(fn0, axis=1, keepdims=True)
    fn0 = np.divide(fn0, fn0_len, out=np.zeros_like(fn0), where=fn0_len > 1e-18)

    parent = np.arange(n0, dtype=np.int64)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    v_faces: list[set[int]] = [set() for _ in range(n0)]
    for fi, (a0, b0, c0) in enumerate(w_faces):
        if a0 != b0 and b0 != c0 and a0 != c0:
            v_faces[a0].add(fi)
            v_faces[b0].add(fi)
            v_faces[c0].add(fi)

    unpinned = set(int(i) for i in np.flatnonzero(~pinned))
    for allow_unpinned in (False, True, False, True):
        progressed = True
        while progressed and unpinned:
            progressed = False
            for u in sorted(unpinned, key=lambda x: (float(d01[x]), x)):
                if not v_faces[u]:
                    continue
                nbrs = sorted({int(v) for fi in v_faces[u] for v in w_faces[fi] if v != u})
                cands = [w for w in nbrs if pinned[w]] if not allow_unpinned else nbrs
                if not cands:
                    continue
                faces = sorted(v_faces[u])
                f_arr = w_faces[faces]
                best_score = None
                best_w = None
                for w in cands:
                    test = np.where(f_arr == u, w, f_arr)
                    keep = (test[:, 0] != test[:, 1]) & (test[:, 1] != test[:, 2]) & (test[:, 0] != test[:, 2])
                    if keep.any():
                        kt = test[keep]
                        tp = w0_pts[kt]
                        cross = np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0])
                        areas = np.linalg.norm(cross, axis=1)
                        if (areas <= 1e-12).any():
                            continue
                        if not np.all(np.einsum("ij,ij->i", cross / areas[:, None], fn0[faces][keep]) > 0.0):
                            continue
                        tri_misses = 0
                        edge_misses = 0
                        for row in kt:
                            r0, r1, r2 = int(row[0]), int(row[1]), int(row[2])
                            p0_, p1_, p2_ = pinned[r0], pinned[r1], pinned[r2]
                            if p0_ and p1_ and p2_:
                                key = tuple(sorted((int(nn_w1[r0]), int(nn_w1[r1]), int(nn_w1[r2]))))
                                if key not in m1_tris:
                                    tri_misses += 1
                            for xa, xb, pa, pb in ((r0, r1, p0_, p1_), (r1, r2, p1_, p2_), (r2, r0, p2_, p0_)):
                                if pa and pb:
                                    ka, kb = int(nn_w1[xa]), int(nn_w1[xb])
                                    edge = (ka, kb) if ka < kb else (kb, ka)
                                    if edge not in m1_edges:
                                        edge_misses += 1
                    else:
                        tri_misses = edge_misses = 0
                    dist_uw = float(np.linalg.norm(w0_pts[w] - w0_pts[u]))
                    score = (tri_misses, edge_misses, round(dist_uw, 9), w)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_w = w
                if best_w is not None:
                    parent[u] = best_w
                    unpinned.discard(u)
                    for fi in list(v_faces[u]):
                        row = w_faces[fi]
                        row[row == u] = best_w
                        if row[0] == row[1] or row[1] == row[2] or row[0] == row[2]:
                            for v in set(row):
                                v_faces[v].discard(fi)
                        else:
                            v_faces[best_w].add(fi)
                    v_faces[u].clear()
                    progressed = True

    roots = np.array([find(int(x)) for x in w0_inv], dtype=np.int64)
    resolved = pinned[roots]
    target_pos = np.empty_like(pos0, dtype=np.float64)
    target_nrm = np.empty_like(nrm0, dtype=np.float64)
    if resolved.any():
        dst_pts = w1_pts[nn_w1[roots[resolved]]]
        rp, rn = _best_normal_match(pos1, nrm1, dst_pts, nrm0[resolved], tree=tree1)
        target_pos[resolved] = rp
        target_nrm[resolved] = rn
    if not resolved.all():
        from greenware.measure.inside import Near

        rem = np.flatnonzero(~resolved)
        tris1 = pos1[idx1]
        at, wb = Near(tris1)(pos0[rem])
        target_pos[rem] = (tris1[at] * wb[..., None]).sum(axis=1)
        pn = (nrm1[idx1[at]] * wb[..., None]).sum(axis=1)
        target_nrm[rem] = _unit(pn, nrm0[rem])
    return target_pos, _unit(target_nrm, nrm0)


def _ribbon_target(near: _Piece, far: _Piece) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate both blade edges of `far` along V, then blend across U (matching level_slide)."""
    u, v = far.uv.T
    order = np.lexsort((u, v))
    steps, first = np.unique(v[order], return_index=True)
    last = np.r_[first[1:] - 1, len(order) - 1]
    side_pos, side_nrm = [], []
    for picks in (first, last):
        pts = far.pos[order[picks]]
        nrms = far.nrm[order[picks]]
        side_pos.append(np.column_stack([np.interp(near.uv[:, 1], steps, col) for col in pts.T]))
        side_nrm.append(np.column_stack([np.interp(near.uv[:, 1], steps, col) for col in nrms.T]))
    t = near.uv[:, :1]
    pos = side_pos[0] * (1.0 - t) + side_pos[1] * t
    nrm = side_nrm[0] * (1.0 - t) + side_nrm[1] * t
    return pos, _unit(nrm, near.nrm)


def _nearest_index(grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Monotone non-decreasing nearest index in sorted 1D `grid` for each entry of `values`."""
    idx = np.searchsorted(grid, values)
    idx = np.clip(idx, 0, len(grid) - 1)
    left = np.maximum(idx - 1, 0)
    use_left = (idx > 0) & (np.abs(values - grid[left]) <= np.abs(grid[idx] - values))
    return np.where(use_left, left, idx)


def _uv_grid_target(near: _Piece, far: _Piece) -> tuple[np.ndarray, np.ndarray]:
    """Exact monotone `(u, v)` grid snap for `sphere` / `ellipsoid` / `capsule`."""
    fu = np.round(far.uv[:, 0], 9)
    fv = np.round(far.uv[:, 1], 9)
    v_grid = np.unique(fv)
    body = (fv > 1e-7) & (fv < 1.0 - 1e-7)
    if not body.any() or len(v_grid) < 2:
        return _surface_target(near, far)
    u_grid = np.unique(fu[body])
    if len(u_grid) < 2:
        return _surface_target(near, far)

    south_idx = int(np.flatnonzero(fv <= 1e-7)[0]) if (fv <= 1e-7).any() else None
    north_idx = int(np.flatnonzero(fv >= 1.0 - 1e-7)[0]) if (fv >= 1.0 - 1e-7).any() else None
    lookup: dict[tuple[int, int], list[int]] = {}
    for fi in np.flatnonzero(body):
        ui = int(_nearest_index(u_grid, np.array([fu[fi]]))[0])
        vi = int(_nearest_index(v_grid, np.array([fv[fi]]))[0])
        lookup.setdefault((ui, vi), []).append(int(fi))

    nu = np.round(near.uv[:, 0], 9)
    nv = np.round(near.uv[:, 1], 9)
    v_pick = _nearest_index(v_grid, nv)
    u_pick = _nearest_index(u_grid, nu)
    # Keep seam endpoints pinned to seam endpoints
    u_pick = np.where(nu <= 1e-7, 0, np.where(nu >= 1.0 - 1e-7, len(u_grid) - 1, u_pick))

    out_pos = np.empty_like(near.pos, dtype=np.float64)
    out_nrm = np.empty_like(near.nrm, dtype=np.float64)
    missing = []
    for i in range(len(near.pos)):
        vi = int(v_pick[i])
        if vi == 0 and south_idx is not None:
            out_pos[i] = far.pos[south_idx]
            out_nrm[i] = far.nrm[south_idx]
        elif vi == len(v_grid) - 1 and north_idx is not None:
            out_pos[i] = far.pos[north_idx]
            out_nrm[i] = far.nrm[north_idx]
        else:
            cands = lookup.get((int(u_pick[i]), vi))
            if not cands:
                missing.append(i)
            elif len(cands) == 1:
                out_pos[i] = far.pos[cands[0]]
                out_nrm[i] = far.nrm[cands[0]]
            else:
                best = cands[int(np.argmax(far.nrm[cands] @ near.nrm[i]))]
                out_pos[i] = far.pos[best]
                out_nrm[i] = far.nrm[best]
    if missing:
        sp, sn = _surface_target(near, far)
        out_pos[missing] = sp[missing]
        out_nrm[missing] = sn[missing]
    return out_pos, _unit(out_nrm, near.nrm)


def _axis_revolved_target(near: _Piece, far: _Piece, world_near: np.ndarray, world_far: np.ndarray,
                          axis: str, angle_deg: float = 360.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact angular-grid snap in local axis space for `cylinder` and `revolve`.

    Both revolved sides and flat end caps share the exact same angular snap so rims stay
    watertight across the entire blend, while caps and sharp creases keep their own normals.
    """
    from greenware.draw.kinds import axis_frame

    af = axis_frame(axis)
    to_local_n = np.linalg.inv(world_near)
    to_local_f = np.linalg.inv(world_far)
    # Local canonical frame where the shape's axis is +Z
    ln_pos = (near.pos @ to_local_n[:3, :3].T + to_local_n[:3, 3]) @ af
    ln_nrm = (near.nrm @ to_local_n[:3, :3].T) @ af
    lf_pos = (far.pos @ to_local_f[:3, :3].T + to_local_f[:3, 3]) @ af
    lf_nrm = (far.nrm @ to_local_f[:3, :3].T) @ af

    full = abs(angle_deg - 360.0) <= 1e-6
    angle_rad = math.radians(angle_deg)
    rf = np.hypot(lf_pos[:, 0], lf_pos[:, 1])
    off_axis_f = rf > 1e-9
    if not off_axis_f.any():
        return _surface_target(near, far)
    tf = np.mod(np.arctan2(lf_pos[off_axis_f, 1], lf_pos[off_axis_f, 0]), 2.0 * math.pi)
    tf = np.where(np.isclose(tf, 2.0 * math.pi, atol=1e-7), 0.0, tf)
    angles_f = np.unique(np.round(tf, 7))
    if full:
        angles_grid = np.r_[angles_f, 2.0 * math.pi]
    else:
        angles_grid = angles_f

    rn = np.hypot(ln_pos[:, 0], ln_pos[:, 1])
    tn = np.mod(np.arctan2(ln_pos[:, 1], ln_pos[:, 0]), 2.0 * math.pi)
    tn = np.where(np.isclose(tn, 2.0 * math.pi, atol=1e-7), 0.0, tn)

    # For partial turns, vertices on the two flat end walls stay fixed.
    pick_idx = _nearest_index(angles_grid, tn)
    snapped_theta = angles_grid[pick_idx]
    if full:
        snapped_theta = np.where(np.isclose(snapped_theta, 2.0 * math.pi, atol=1e-7), 0.0, snapped_theta)
    else:
        on_start = np.isclose(tn, 0.0, atol=1e-6)
        on_end = np.isclose(tn, angle_rad, atol=1e-6)
        snapped_theta = np.where(on_start, 0.0, np.where(on_end, angle_rad, snapped_theta))

    # Build target positions in local canonical frame, then map to far world frame and match normals.
    dst_local = ln_pos.copy()
    off_axis_n = rn > 1e-9
    dst_local[off_axis_n, 0] = rn[off_axis_n] * np.cos(snapped_theta[off_axis_n])
    dst_local[off_axis_n, 1] = rn[off_axis_n] * np.sin(snapped_theta[off_axis_n])

    # Convert back to far's world space
    dst_world = (dst_local @ af.T) @ world_far[:3, :3].T + world_far[:3, 3]
    out_pos, out_nrm = _best_normal_match(far.pos, far.nrm, dst_world, near.nrm)
    # Keep axial cap normals exact when a vertex sits on a flat cap (|nz| > 0.999)
    cap_mask = np.abs(ln_nrm[:, 2]) > 0.999
    if cap_mask.any():
        cap_world_nrm = (ln_nrm[cap_mask] @ af.T) @ world_far[:3, :3].T
        out_nrm[cap_mask] = _unit(cap_world_nrm, near.nrm[cap_mask])
    return out_pos, _unit(out_nrm, near.nrm)


def _stalk_target(near: _Piece, far: _Piece, world_near: np.ndarray, world_far: np.ndarray,
                  params: dict, level_near: int, level_far: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact `(u, v)` grid snap for `stem` and `tube` (sides + watertight caps)."""
    from scipy.spatial import cKDTree

    from greenware.draw.growing import curve, stations

    v_far = stations("stem", params, level_far)
    # Identify side vs cap vertices in far via natural UVs: cap centers have uv == (0.5, 0.5)
    # and cap normals equal ±t at foot/tip, while side vertices lie on the regular (u, v_far) grid.
    to_local_f = np.linalg.inv(world_far)
    to_local_n = np.linalg.inv(world_near)
    _, frames_f = curve(float(params["length"]), float(params.get("bend", 0.0)),
                        np.array([0.0, float(params["length"])]))
    t_foot, t_tip = frames_f[0][:, 2], frames_f[1][:, 2]

    lf_nrm = far.nrm @ to_local_f[:3, :3].T
    ln_nrm = near.nrm @ to_local_n[:3, :3].T
    is_cap_f = (np.abs(lf_nrm @ t_foot) > 0.999) | (np.abs(lf_nrm @ t_tip) > 0.999)
    is_cap_n = (np.abs(ln_nrm @ t_foot) > 0.999) | (np.abs(ln_nrm @ t_tip) > 0.999)
    side_f = np.flatnonzero(~is_cap_f)
    side_n = np.flatnonzero(~is_cap_n)
    if not len(side_f) or not len(side_n):
        return _surface_target(near, far)

    fu = np.round(far.uv[side_f, 0], 9)
    fv = np.round(far.uv[side_f, 1], 9)
    u_grid = np.unique(fu)
    v_grid = np.unique(np.round(v_far, 9))
    if len(u_grid) < 2 or len(v_grid) < 2:
        return _surface_target(near, far)

    lookup: dict[tuple[int, int], int] = {}
    for idx_local, fi in enumerate(side_f):
        ui = int(_nearest_index(u_grid, np.array([fu[idx_local]]))[0])
        vi = int(_nearest_index(v_grid, np.array([fv[idx_local]]))[0])
        lookup[(ui, vi)] = int(fi)

    out_pos = np.empty_like(near.pos, dtype=np.float64)
    out_nrm = np.empty_like(near.nrm, dtype=np.float64)

    nu = np.round(near.uv[side_n, 0], 9)
    nv = np.round(near.uv[side_n, 1], 9)
    u_pick = _nearest_index(u_grid, nu)
    u_pick = np.where(nu <= 1e-7, 0, np.where(nu >= 1.0 - 1e-7, len(u_grid) - 1, u_pick))
    v_pick = _nearest_index(v_grid, nv)

    missing = []
    for k_i, ni in enumerate(side_n):
        fi = lookup.get((int(u_pick[k_i]), int(v_pick[k_i])))
        if fi is None:
            missing.append(int(ni))
        else:
            out_pos[ni] = far.pos[fi]
            out_nrm[ni] = far.nrm[fi]

    # Map cap vertices: rim vertices share 3D position with side_n (watertight!), center stays at center.
    cap_n = np.flatnonzero(is_cap_n)
    if len(cap_n):
        side_tree = cKDTree(near.pos[side_n])
        dists, nn = side_tree.query(near.pos[cap_n])
        far_cap = np.flatnonzero(is_cap_f)
        far_cap_tree = cKDTree(far.pos[far_cap]) if len(far_cap) else None
        for k_i, ci in enumerate(cap_n):
            if dists[k_i] < 1e-6:
                out_pos[ci] = out_pos[side_n[nn[k_i]]]
                out_nrm[ci] = near.nrm[ci]
            elif far_cap_tree is not None:
                _, fi_loc = far_cap_tree.query(near.pos[ci])
                out_pos[ci] = far.pos[far_cap[fi_loc]]
                out_nrm[ci] = far.nrm[far_cap[fi_loc]]
            else:
                missing.append(int(ci))

    if missing:
        sp, sn = _surface_target(near, far)
        out_pos[missing] = sp[missing]
        out_nrm[missing] = sn[missing]
    return out_pos, _unit(out_nrm, near.nrm)


def prepare(record: PartsRecord, levels: list) -> list[int]:
    """Populate `next_positions` and `next_normals` (in asset rest frame) on every level that
    transitions to a coarser geometry level when `record.levels.blend` is True.

    Returns the list of level indices that carry `_NEXT_POSITION` and `_NEXT_NORMAL`.
    """
    from greenware.draw.merge import world_transforms
    from greenware.levels.rules import block_leads, rule as group_rule

    if record.levels is None or not record.levels.blend or len(levels) < 2:
        return []

    blended: list[int] = []
    worlds_cache: dict[int, list[np.ndarray]] = {}

    def worlds_at(k: int) -> list[np.ndarray]:
        if k not in worlds_cache:
            worlds_cache[k] = world_transforms(record, k)
        return worlds_cache[k]

    for level, following in zip(levels, levels[1:]):
        if following.card is not None:
            break
        current = _pieces(level, allocate=True)
        target = _pieces(following, allocate=False)
        blocks = block_leads(record, following.index)
        for pid, near in current.items():
            p = record.parts[pid]
            is_proxy = p.group in blocks
            far = target.get(blocks[p.group] if is_proxy else pid)
            if far is None or len(far.faces) == 0:
                # drop(), show_from() leaving at until, replaces(), or thinned-out part: stay put.
                continue
            if not is_proxy and near.pos.shape == far.pos.shape and np.array_equal(near.faces, far.faces):
                near.next_pos[:] = far.pos
                near.next_nrm[:] = far.nrm
                continue
            rule = group_rule(record, p.group)
            kind = p.shape.kind
            if isinstance(rule, SimplifyRecord):
                np_pos, np_nrm = _simplify_target(near, far)
            elif not is_proxy and kind == "ribbon":
                np_pos, np_nrm = _ribbon_target(near, far)
            elif not is_proxy and kind in ("sphere", "capsule"):
                np_pos, np_nrm = _uv_grid_target(near, far)
            elif not is_proxy and kind in ("cylinder", "revolve"):
                axis = p.shape.params.get("axis", "+z")
                angle = float(p.shape.params.get("angle", 360.0)) if kind == "revolve" else 360.0
                np_pos, np_nrm = _axis_revolved_target(
                    near, far, worlds_at(level.index)[pid], worlds_at(following.index)[pid], axis, angle
                )
            elif not is_proxy and kind in ("stem", "tube"):
                np_pos, np_nrm = _stalk_target(
                    near, far, worlds_at(level.index)[pid], worlds_at(following.index)[pid],
                    p.shape.params, level.index, following.index,
                )
            else:
                np_pos, np_nrm = _surface_target(near, far)
            near.next_pos[:] = np_pos
            near.next_nrm[:] = _unit(np_nrm, near.nrm)
        blended.append(level.index)
    return blended
