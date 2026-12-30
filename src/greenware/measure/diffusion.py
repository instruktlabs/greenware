"""Topology-aware heat diffusion on scalar fields and vector components."""

import numpy as np


def diffuse_field(vertices, faces, values, *, sigma, steps=4):
    """Smooth a vertex field without projecting through space or UVs.

    Positions have shape (N,3), faces (F,3). Supply an (N,) scalar field or
    an (N,K) table. Sigma is a distance in the units of the positions. On
    a well-sampled plane, time sigma**2/2 gives a Gaussian of that standard
    deviation in each direction. Curvature, boundaries and sampling change
    the response. Boundary edges have no flux through them. Split the mesh
    at material barriers where smoothing must stop. Isolated vertices pass
    through. Shared indices define connectivity even at a point contact.

    Lumped triangle areas and a symmetric cotangent Laplacian preserve the
    area-weighted integral of each component. Clamp negative *assembled*
    edge conductances on non-Delaunay triangles to keep the solve monotone.
    Backward Euler steps share one sparse factorization. More steps approach
    the heat equation. Re-normalize vector directions explicitly if needed.
    This offline filter does not simulate ray transport or surface visibility.
    """
    p, f, source = map(np.asarray, (vertices, faces, values))
    if (
        p.dtype.kind not in "iuf"
        or p.ndim != 2
        or p.shape[1] != 3
        or not len(p)
        or not np.isfinite(p).all()
    ):
        raise ValueError("Expected finite positions of shape (N,3)")
    if (
        f.ndim != 2
        or f.shape[1] != 3
        or f.dtype.kind not in "iu"
        or np.any(f < 0)
        or np.any(f >= len(p))
    ):
        raise ValueError("Expected integer triangle indices in range")
    if (
        source.dtype.kind not in "iuf"
        or source.ndim not in (1, 2)
        or len(source) != len(p)
        or not source.size
        or not np.isfinite(source).all()
    ):
        raise ValueError("Expected finite values per vertex")
    if (
        not isinstance(sigma, (int, float, np.integer, np.floating))
        or isinstance(sigma, bool)
        or not np.isfinite(sigma)
        or sigma < 0
    ):
        raise ValueError("Expected a nonnegative sigma")
    if not isinstance(steps, (int, np.integer)) or isinstance(steps, bool) or steps < 1:
        raise ValueError("Expected a positive integer number of steps")
    out = source.astype(float)
    if not len(f) or sigma == 0:
        return out
    try:
        from scipy.sparse import coo_matrix, diags
        from scipy.sparse.linalg import splu
    except ImportError as exc:
        raise ImportError(
            "Install Greenware's runner extra for surface diffusion"
        ) from exc

    # Work only on referenced vertices, with local integer indices.
    ids, local = np.unique(f, return_inverse=True)
    local = local.reshape(-1, 3)
    pos = p[ids].astype(float)
    a, b, c = pos[local].transpose(1, 0, 2)
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if not np.isfinite(area2).all() or (area2 <= 0).any():
        raise ValueError("Remove zero-area faces or rescale the mesh")
    mass = np.bincount(local.ravel(), np.repeat(area2 / 6, 3), minlength=len(pos))
    i, j, k = (np.roll(local, -r, axis=1).T.ravel() for r in range(3))
    conductance = ((pos[i] - pos[k]) * (pos[j] - pos[k])).sum(1) / (
        2 * np.tile(area2, 3)
    )
    weights = coo_matrix((conductance, (i, j)), shape=(len(pos), len(pos))).tocsr()
    weights += weights.T
    np.maximum(weights.data, 0, out=weights.data)
    weights.eliminate_zeros()
    dt = 0.5 * float(sigma) * float(sigma) / int(steps)
    diagonal = mass + dt * np.asarray(weights.sum(axis=1)).ravel()
    if not np.isfinite(diagonal).all() or (mass <= 0).any():
        raise ValueError("Rescale the mesh and smoothing radius")
    solver = splu((diags(diagonal) - dt * weights).tocsc())
    field = out[ids].reshape(len(ids), -1)
    for _ in range(steps):
        field = solver.solve(field * mass[:, None])
    if not np.isfinite(field).all():
        raise ValueError("Non-finite diffusion result")
    out[ids] = field.reshape(out[ids].shape)
    return out
