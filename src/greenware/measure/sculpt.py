"""Local surface editing at arbitrary barycentric samples. Offline only."""

from dataclasses import dataclass

import numpy as np

from .patch import PatchSamples, _real, _triangles


@dataclass(frozen=True)
class SurfaceEdit:
    """Edited points, per-vertex motion and per-handle errors in input units."""

    positions: np.ndarray
    displacement: np.ndarray
    residuals: np.ndarray


def _positive(value, key):
    q = np.asarray(value)
    if q.shape or q.dtype.kind not in "iuf" or not np.isfinite(q) or q <= 0:
        raise ValueError(f"Expected a finite positive {key}")
    return float(q)


def _handles(samples, triangles, size):
    if not isinstance(samples, PatchSamples):
        raise TypeError("Use covered triangle samples from an indexed surface")
    ids = _triangles(samples.vertices, size)
    w = _real(samples.weights, 3)
    mask = np.asarray(samples.covered)
    if mask.shape != (len(ids),) or mask.dtype.kind != "b" or not mask.all():
        raise ValueError("Resolve or drop missing hits before editing")
    if (
        w.shape != ids.shape
        or np.any(w < -1e-8)
        or np.any(abs(w.sum(axis=1) - 1) > 1e-7)
    ):
        raise ValueError("Expected barycentric weights inside each triangle")
    # Corner permutations are valid if the weights follow the corners.
    available = set(map(tuple, np.sort(triangles, axis=1)))
    if any(tuple(v) not in available for v in np.sort(ids, axis=1)):
        raise ValueError("A handle is not on a triangle in this surface")
    return ids, w


def nearest_samples(vertices, faces, points, *, max_distance):
    """Bind 3D handles to an indexed surface via libigl's closest points.

    Supply points in the same coordinates as vertices. A distance limit
    prevents silently snapping to a remote surface. Limit faces to the
    intended part if other sheets lie nearby. A seam or equidistant hit
    may select either triangle. Return PatchSamples for edit_surface or
    attribute interpolation.
    """
    p = _real(vertices, 3)
    f = _triangles(faces, len(p))
    locations = _real(points, 3)
    limit = _positive(max_distance, "binding distance")
    try:
        import igl
    except ImportError as exc:
        raise ImportError("Closest surface binding requires greenware[skin]") from exc
    tri = p[f]
    with np.errstate(over="ignore", invalid="ignore"):
        area = np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        )
    if not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("Remove degenerate triangles or rescale the surface")
    square, index, closest = igl.point_mesh_squared_distance(
        locations, p, f.astype(np.int64)
    )
    if (
        not np.isfinite(square).all()
        or (square < 0).any()
        or np.any(np.sqrt(square) > limit)
    ):
        raise ValueError("A handle exceeds the maximum binding distance")
    corners = f[index]
    w = igl.barycentric_coordinates(closest, *p[corners].transpose(1, 0, 2))
    if (
        not np.isfinite(w).all()
        or (w < -1e-8).any()
        or (abs(w.sum(axis=1) - 1) > 1e-7).any()
    ):
        raise ValueError("Unstable barycentric weights, inspect narrow triangles")
    w = np.maximum(w, 0.0)
    return PatchSamples(
        corners, w / w.sum(axis=1, keepdims=True), np.ones(len(w), bool)
    )


def edit_surface(
    vertices,
    faces,
    samples,
    offsets,
    *,
    radius,
    strength=256.0,
    pinned=None,
    confidence=None,
    directions=None,
):
    """Fit translations at surface samples. Keep topology and pinned points fixed.

    Pass covered samples from pick_surface on a matched pose of the same
    indexed mesh. Supply one 3-vector offset per sample in vertex coordinates.
    With directions of shape (K,D,3) use K offsets of length D (1 to 3)
    instead. Each matrix maps one displacement into the measured quantities,
    e.g. a surface normal (1 row) or two local camera Jacobian rows.

    Radius controls falloff along the surface in vertex units. The response
    decays smoothly without a hard cutoff. The regularizer penalizes
    displacement, its gradient and its Laplacian at that scale. Strength
    multiplies squared errors, optionally weighted by a positive confidence
    vector. Normalize directions and offsets to consistent length units.
    Pins are a boolean vertex mask. Disconnected pieces without handles stay
    put. Shared indices across creases are connected. Check split UV seams.

    Uses libigl cotangents and lumped mass (skin extra) and a SciPy sparse
    solve. Translations work best for small changes. Check orientation,
    intersections and pose limits on the edited asset. Update normals,
    materials and other attributes separately.
    """
    p = _real(vertices, 3)
    f = _triangles(faces, len(p))
    ids, w = _handles(samples, f, len(p))
    k = len(ids)
    radius = _positive(radius, "radius")
    strength = _positive(strength, "strength")
    fixed = np.zeros(len(p), bool) if pinned is None else np.asarray(pinned)
    if fixed.shape != (len(p),) or fixed.dtype.kind != "b":
        raise ValueError("Expected one boolean pin per vertex")
    if np.any(np.all(fixed[ids] | (w <= 0), axis=1)):
        raise ValueError("A handle lies entirely on pinned vertices")
    c = np.ones(k) if confidence is None else np.asarray(confidence)
    if (
        c.shape != (k,)
        or c.dtype.kind not in "iuf"
        or not np.isfinite(c).all()
        or np.any(c <= 0)
    ):
        raise ValueError("Expected one positive confidence per sample")
    dimension = 3
    if directions is not None:
        a = np.asarray(directions)
        if (
            a.ndim != 3
            or a.shape[0] != k
            or a.shape[2] != 3
            or not 1 <= a.shape[1] <= 3
            or a.dtype.kind not in "iuf"
            or not np.isfinite(a).all()
            or not np.all(a.any(axis=2))
        ):
            raise ValueError("Expected finite nonzero direction rows (K,D,3)")
        dimension = a.shape[1]
    target = _real(offsets, dimension)
    if len(target) != k:
        raise ValueError("Expected one target per surface sample")

    try:
        import igl
        from scipy import sparse
        from scipy.sparse.linalg import splu
    except ImportError as exc:
        raise ImportError("Surface handles require greenware[skin] and SciPy") from exc

    # Work in units of the requested radius for scale equivariance. Handle
    # residuals and vertex displacements stay in the caller's length units.
    used, inv = np.unique(f, return_inverse=True)
    local = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        x = (p[used] - p[used[0]]) / radius
        tri = x[local]
        area = np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        )
    if not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("Remove degenerate triangles or rescale the edit")
    m = igl.massmatrix(x, local, igl.MASSMATRIX_TYPE_BARYCENTRIC).diagonal()
    lap = -igl.cotmatrix(x, local)
    if not np.isfinite(lap.data).all() or not np.isfinite(m).all() or np.any(m <= 0):
        raise ValueError("Invalid surface operators, inspect narrow triangles")
    kernel = sparse.diags(m) + lap
    free = ~fixed[used]
    # Restrict columns only. Curvature at the fixed-side boundary matters.
    kernel = kernel[:, free].tocsr()
    q = kernel.T @ sparse.diags(1.0 / m) @ kernel
    b = sparse.csr_matrix(
        (w.ravel(), (np.arange(k).repeat(3), np.searchsorted(used, ids.ravel()))),
        shape=(k, len(used)),
    )[:, free]
    if directions is not None:
        # The rows of one observation couple different displacement axes.
        axes = sparse.bsr_matrix(
            (a.astype(float), np.arange(k), np.arange(k + 1)),
            shape=(k * dimension, k * 3),
        )
        b = axes.tocsr() @ sparse.kron(b, sparse.eye(3), format="csr")
        q = sparse.kron(q, sparse.eye(3), format="csc")
        target = target.reshape(-1)
        c = np.repeat(c, dimension)
    weighted = b.T @ sparse.diags(c * strength)
    system = (q + weighted @ b).tocsc()
    if not np.isfinite(system.data).all():
        raise ValueError("Rescale the handle weights or surface")
    fit = splu(system).solve(weighted @ target)
    delta = np.zeros_like(p)
    delta[used[free]] = fit.reshape(-1, 3)
    residuals = (b @ fit - target).reshape(k, dimension)
    result = p + delta
    if not np.isfinite(result).all() or not np.isfinite(residuals).all():
        raise ValueError("Non-finite edit, inspect input scale")
    return SurfaceEdit(result, delta, residuals)
