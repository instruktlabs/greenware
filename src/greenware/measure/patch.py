"""Carry a local surface or attributes between two independently meshed disks.

Authoring utility with optional SciPy (the runner extra). Build a chart for each
patch, align corresponding landmarks in 2D if necessary, then sample the donor.
The receiver keeps its connectivity, joint data, vertex order and UV islands.
"""

from dataclasses import dataclass

import numpy as np


def _real(value, dimensions):
    data = np.asarray(value)
    if (
        data.dtype.kind not in "iuf"
        or data.ndim != 2
        or data.shape[1] != dimensions
        or not len(data)
        or not np.isfinite(data).all()
    ):
        raise ValueError(f"Expected finite points with {dimensions} coordinates")
    return data.astype(float, copy=False)


def _triangles(value, count):
    f = np.asarray(value)
    if (
        f.ndim != 2
        or f.shape[1] != 3
        or f.dtype.kind not in "iu"
        or not len(f)
        or f.min() < 0
        or f.max() >= count
    ):
        raise ValueError("Expected valid triangular indices into the points")
    f = f.astype(np.intp, copy=False)
    if (f == np.roll(f, 1, axis=1)).any():
        raise ValueError("Triangle with repeated vertex")
    return f


def _solver():
    try:
        from scipy import sparse
    except ImportError as exc:
        raise ImportError(
            "Local surface charts need scipy from the runner extra"
        ) from exc
    return sparse


def _sides(f):
    return f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)


@dataclass(frozen=True)
class NormalAgreement:
    """Per-vertex angular residuals, plus separate corner and face diagnostics."""

    angle_deg: np.ndarray
    opposed: np.ndarray
    unresolved: np.ndarray
    opposed_corners: np.ndarray
    degenerate_faces: np.ndarray


def normal_agreement(positions, triangles, normals):
    """Locate inconsistent shading after a warp, in the original vertex order.

    Compare normalized author normals to the angle-weighted fan on each index.
    Use the same coordinate frame and winding for all inputs. Separate indices
    across a hard edge stay separate. An obtuse face corner on a narrow triangle
    can disagree with its vertex fan, so report corner tests independently.
    Unused indices, zero normals and cancelling fans have NaN residuals. No
    automatic rewinding or smoothing is performed.
    """
    p = _real(positions, 3)
    n = _real(normals, 3)
    if n.shape != p.shape:
        raise ValueError("Expected one normal per vertex")
    f = _triangles(triangles, len(p))

    # Normalize by the largest component first. Avoid scale-dependent area
    # thresholds on small mechanical details and large world coordinates.
    def unit(a):
        scale = np.max(np.abs(a), axis=-1, keepdims=True)
        q = a / np.where(scale > 0, scale, 1)
        length = np.linalg.norm(q, axis=-1, keepdims=True)
        return q / np.where(length > 0, length, 1)

    verts = p[f]
    u = unit(np.roll(verts, -1, axis=1) - verts)
    v = unit(np.roll(verts, 1, axis=1) - verts)
    cross = np.cross(u, v)
    sine = np.linalg.norm(cross, axis=2)
    good = sine.max(axis=1) > 1e-12
    weight = np.arctan2(sine, (u * v).sum(axis=2))
    weight[~good] = 0
    geom = unit(cross[np.arange(len(f)), sine.argmax(axis=1)])
    fan = np.zeros_like(p)
    total = np.zeros(len(p))
    for i in range(3):
        np.add.at(fan, f[:, i], geom * weight[:, i, None])
        np.add.at(total, f[:, i], weight[:, i])
    valid = (np.linalg.norm(fan, axis=1) > total * 1e-10) & n.any(axis=1)
    direction = unit(n)
    cosine = (direction * unit(fan)).sum(axis=1)
    angle = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
    angle[~valid] = np.nan
    opposes = (direction[f] * geom[:, None]).sum(axis=2) < -1e-10
    return NormalAgreement(
        angle,
        np.flatnonzero(valid & (cosine < -1e-10)),
        np.flatnonzero(~valid),
        np.argwhere(good[:, None] & opposes),
        np.flatnonzero(~good),
    )


def extract_patch(positions, triangles, selected):
    """Extract the largest connected component of fully selected triangles.

    Returns local positions, local faces and the original vertex IDs in order.
    Small isolated islands (e.g. rivets underneath a curved panel) are discarded.
    """
    v = _real(positions, 3)
    f = _triangles(triangles, len(v))
    mask = np.asarray(selected)
    if mask.dtype.kind != "b" or mask.shape != (len(v),):
        raise ValueError("Expected one boolean selection flag per vertex")
    faces = f[mask[f].all(1)]
    if not len(faces):
        raise ValueError("The selection contains no whole triangle")
    sparse = _solver()
    edges = _sides(faces)
    adjacency = sparse.coo_matrix((np.ones(len(edges)), edges.T), shape=(len(v),) * 2)
    _, groups = sparse.csgraph.connected_components(adjacency, directed=False)
    main = np.bincount(groups).argmax()
    faces = faces[groups[faces[:, 0]] == main]
    ids = np.unique(faces)
    return v[ids], np.searchsorted(ids, faces), ids


def _boundary(f, n):
    e = _sides(f)
    keys, counts = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    boundary = keys[counts == 1]
    if (
        n - len(keys) + len(f) != 1
        or counts.max() != 2
        and len(f) > 1
        or len(np.unique(e, axis=0)) != len(e)
        or len(boundary) < 3
        or len(np.unique(f)) != n
    ):
        raise ValueError(
            "Use one consistently wound disk without holes or unused vertices"
        )
    adj = {}
    for i, j in boundary:
        adj.setdefault(i, []).append(j)
        adj.setdefault(j, []).append(i)
    if any(len(row) != 2 for row in adj.values()):
        raise ValueError("Patch has a branching boundary")
    seq = list(boundary[0])
    for _ in range(2, len(boundary)):
        i, j = adj[seq[-1]]
        seq.append(j if i == seq[-2] else i)
    if len(set(seq)) != len(seq) or seq[0] not in adj[seq[-1]]:
        raise ValueError("Patch must have one closed edge loop")
    return np.asarray(seq)


def _area(uv, faces):
    t = uv[faces]
    a, b = (t[:, 1:] - t[:, :1]).transpose(1, 0, 2)
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    if not ((det > 0).all() or (det < 0).all()):
        raise ValueError("The chart has a collapsed or reversed face")
    return t, a, b, det


def disk_chart(positions, triangles, projection):
    """Positive mean-value chart with a circular boundary.

    projection is an NÃ—2 array centered inside the cut. The angles along its
    boundary set alignment. A few tiny stair steps in a mesh selection are OK.
    The outer loop must wind around the chosen origin exactly once. The interior
    may fold back (holes must be capped). Each face must retain its orientation.
    """
    v = _real(positions, 3)
    f = _triangles(triangles, len(v))
    plane = _real(projection, 2)
    if len(plane) != len(v):
        raise ValueError("Each vertex needs a projection")
    boundary = _boundary(f, len(v))
    z = plane[boundary]
    if (np.linalg.norm(z, axis=1) == 0).any():
        raise ValueError("The origin lies on a boundary vertex")
    angles = np.unwrap(np.arctan2(z[:, 1], z[:, 0]))
    turn = np.unwrap(np.r_[angles, angles[0]])[-1] - angles[0]
    if abs(abs(turn) - 2 * np.pi) > 1.0e-6:
        raise ValueError("Choose a projection centered inside the boundary")
    sign = np.sign(turn)
    a = angles * sign
    # A discrete cut through rings can run briefly backwards. Move nearby
    # angles within the loop instead of sorting and changing boundary order.
    step = min(0.008, np.pi / len(a))
    for _ in range(8):
        lo = np.r_[a[-1] - 2 * np.pi, a[:-1]]
        hi = np.r_[a[1:], a[0] + 2 * np.pi]
        a = np.where(
            ((a - lo) < step) | ((hi - a) < step),
            0.5 * (hi + lo),
            0.68 * a + 0.16 * (lo + hi),
        )
    if (np.diff(np.r_[a, a[0] + 2 * np.pi]) <= 0).any():
        raise ValueError("Boundary folds in projection. Select a simpler perimeter")
    uv = np.zeros((len(v), 2))
    uv[boundary] = np.stack([np.cos(sign * a), np.sin(sign * a)], axis=-1)
    free = np.setdiff1d(np.arange(len(v)), boundary)
    i, j, k = f[:, [[0, 1, 2], [1, 2, 0], [2, 0, 1]]].reshape(-1, 3).T
    d0, d1 = v[j] - v[i], v[k] - v[i]
    m0, m1 = np.linalg.norm(d0, axis=1), np.linalg.norm(d1, axis=1)
    if (np.linalg.norm(np.cross(d0, d1), axis=1) <= 1.0e-12 * m0 * m1).any():
        raise ValueError("Zero area or ill-conditioned triangle")
    if len(free):
        sparse = _solver()
        cos = (d0 * d1).sum(1) / (m0 * m1)
        tan = np.sqrt(np.maximum(1 - cos, 1.0e-6) / np.maximum(1 + cos, 1.0e-6))
        weights = sparse.coo_matrix(
            (np.r_[tan / m0, tan / m1], (np.r_[i, i], np.r_[j, k])), shape=(len(v),) * 2
        ).tocsr()
        if (
            sparse.csgraph.connected_components(
                weights, directed=False, return_labels=False
            )
            != 1
        ):
            raise ValueError("Use one connected surface")
        lap = sparse.diags(np.asarray(weights.sum(1)).ravel()) - weights
        uv[free] = sparse.linalg.spsolve(lap[free][:, free].tocsc(), -(lap[free] @ uv))
    _area(uv, f)
    return uv


@dataclass(frozen=True)
class PatchSamples:
    """Indices of donor triangles, barycentric weights and coverage per query."""

    vertices: np.ndarray
    weights: np.ndarray
    covered: np.ndarray

    def interpolate(self, values, *, outside=np.nan):
        data = np.asarray(values)
        if (
            data.ndim not in (1, 2)
            or data.dtype.kind not in "iuf"
            or len(data) <= self.vertices.max()
            or not np.isfinite(data).all()
        ):
            raise ValueError("Expected finite scalar or vector data per donor vertex")
        flat = data.reshape(len(data), -1)[self.vertices]
        result = np.einsum("ijk,ij->ik", flat, self.weights)
        result[~self.covered] = outside
        return result[:, 0] if data.ndim == 1 else result


def sample_chart(uv, triangles, query):
    """Find each point on the supplied faces. Outside points remain uncovered.

    Uses the original connectivity, including highly compressed sections.
    Candidate faces are binned by centroid. Fall back to a bounded exact scan
    when a very long triangle is missed by the nearest-centroid search.
    """
    uv = _real(uv, 2)
    f = _triangles(triangles, len(uv))
    q = _real(query, 2)
    t, a, b, det = _area(uv, f)
    _solver()
    from scipy.spatial import cKDTree

    tree = cKDTree(t.mean(1))
    idx = np.zeros(len(q), dtype=int)
    best = np.full(len(q), -np.inf)
    bc = np.zeros((len(q), 3))

    def locate(rows, choices):
        p = q[rows, None] - t[choices, 0]
        u = (p[..., 0] * b[choices, 1] - p[..., 1] * b[choices, 0]) / det[choices]
        w = (a[choices, 0] * p[..., 1] - a[choices, 1] * p[..., 0]) / det[choices]
        weights = np.stack((1 - u - w, u, w), axis=-1)
        score = weights.min(axis=2)
        j = np.arange(len(rows)), score.argmax(axis=1)
        keep = score[j] > best[rows]
        ii = rows[keep]
        idx[ii], best[ii], bc[ii] = choices[j][keep], score[j][keep], weights[j][keep]

    candidates = np.flatnonzero(
        ((q >= uv.min(0) - 1.0e-9) & (q <= uv.max(0) + 1.0e-9)).all(1)
    )
    k = min(len(f), 24)
    for start in range(0, len(candidates), 4096):
        rows = candidates[start : start + 4096]
        locate(rows, tree.query(q[rows], k=k)[1].reshape(-1, k))
    if len(f) > k:
        missing = candidates[best[candidates] < -1.0e-8]
        for start in range(0, len(missing), 64):
            rows = missing[start : start + 64]
            for j in range(0, len(f), 1024):
                ids = np.arange(j, min(j + 1024, len(f)))
                locate(rows, np.broadcast_to(ids, (len(rows), len(ids))))
    covered = best >= -1.0e-8
    bc = np.maximum(0.0, bc)
    bc[~covered] = [1.0, 0.0, 0.0]
    bc /= bc.sum(1)[:, None]
    return PatchSamples(f[idx], bc, covered)


@dataclass(frozen=True)
class FoldResult:
    """Local fairing diagnostics. The bound is in the input coordinate units."""

    positions: np.ndarray
    steps: int
    peak_before: float
    peak_after: float
    max_move: float


def soften_folds(positions, triangles, movable, *, angle_deg, distance, iterations=24):
    """Reduce excess dihedral angle within a displacement budget on a disk.

    Pin the cut boundary and every unselected vertex. Minimize the squared
    excess of the normal-dot-product threshold across adjacent faces. An
    already smooth island contributes no force. The solver backtracks steps
    that collapse or flip a face against its original normal, or raise the
    peak angle. It may converge above the requested threshold. Test any
    surrounding meshes for collisions separately before accepting a result.
    """
    v = _real(positions, 3)
    f = _triangles(triangles, len(v))
    free = np.asarray(movable)
    if free.dtype.kind != "b" or free.shape != (len(v),):
        raise ValueError("Expected one boolean movable flag per vertex")
    for val in (angle_deg, distance):
        if (
            np.asarray(val).ndim
            or np.asarray(val).dtype.kind not in "iuf"
            or not np.isfinite(val)
        ):
            raise ValueError("Provide a finite angle and distance")
    if not (0 < angle_deg < 180 and distance > 0):
        raise ValueError("Angle must be in (0,180) and distance positive")
    if type(iterations) is not int or not 1 <= iterations <= 1000:
        raise ValueError("Provide 1 to 1000 iterations")
    free = free.copy()
    free[_boundary(f, len(v))] = False
    edge = np.sort(_sides(f), axis=1)
    key = edge[:, 0] * len(v) + edge[:, 1]
    order = np.argsort(key, kind="stable")
    matches = np.flatnonzero(np.diff(key[order]) == 0)
    left, right = order[matches] // 3, order[matches + 1] // 3
    threshold = np.cos(np.deg2rad(float(angle_deg)))

    def evaluate(points):
        a, b, c = points[f].transpose(1, 0, 2)
        u, w = b - a, c - a
        cross = np.cross(u, w)
        area = np.linalg.norm(cross, axis=1)
        if (
            not np.isfinite(area).all()
            or (
                area <= 1.0e-12 * np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1)
            ).any()
        ):
            return None
        n = cross / area[:, None]
        dot = (n[left] * n[right]).sum(1).clip(-1, 1)
        loss = np.maximum(0, threshold - dot)
        return float(loss @ loss), float(dot.min(initial=1.0)), n, area, loss, u, w

    initial = evaluate(v)
    if initial is None:
        raise ValueError("Zero area or ill-conditioned triangle")
    points, state = v.copy(), initial
    steps = 0
    for _ in range(iterations):
        energy, lowest, n, area, loss, u, w = state
        active = loss > 1.0e-9
        if not active.any():
            break
        # Negative gradient with respect to each incident unit normal.
        dn = np.zeros_like(n)
        l, r = left[active], right[active]
        gain = loss[active, None]
        np.add.at(dn, l, n[r] * gain)
        np.add.at(dn, r, n[l] * gain)
        # Differentiate normalization, then the oriented double area.
        dc = (dn - n * (n * dn).sum(1, keepdims=True)) / area[:, None]
        du, dw = np.cross(w, dc), np.cross(dc, u)
        dp = np.zeros_like(v)
        for idx, delta in zip(f.T, (-du - dw, du, dw), strict=True):
            np.add.at(dp, idx, delta)
        dp[~free] = 0
        peak = np.linalg.norm(dp, axis=1).max()
        if peak <= 1.0e-16:
            break
        for k in range(15):
            shift = points - v + dp * (distance * 2.0 ** (-k - 1) / peak)
            shift /= np.maximum(
                1.0, np.linalg.norm(shift, axis=1, keepdims=True) / distance
            )
            proposal = v + shift
            updated = evaluate(proposal)
            if updated is None or updated[0] >= energy or updated[1] < lowest - 1.0e-10:
                continue
            if (updated[3] < 0.18 * initial[3]).any() or (
                (updated[2] * initial[2]).sum(1) <= 0
            ).any():
                continue
            steps += 1
            points, state = proposal, updated
            break
        else:
            break
    return FoldResult(
        points,
        steps,
        float(np.rad2deg(np.arccos(initial[1]))),
        float(np.rad2deg(np.arccos(state[1]))),
        float(np.linalg.norm(points - v, axis=1).max()),
    )
