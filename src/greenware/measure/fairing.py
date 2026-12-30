"""Offline protection mask for local fairing of a posed triangle mesh."""
import numpy as np

from greenware.measure.surface import crossing_pairs


def fairing_mask(positions, triangles, *, rings=2):
    """Return float weights, zero near open edges and current self-crossings.

    Supply positions in metres. Protect entire incident triangles and expand
    across shared vertices. This is a prefilter, not a collision solver.
    Validate new crossings after applying a modifier. For animation, use the
    minimum across poses in the same vertex order to avoid mask flicker.
    """
    v, f = np.asarray(positions), np.asarray(triangles)
    if (v.ndim != 2 or v.shape[1] != 3 or v.dtype.kind not in "iuf"
            or not np.isfinite(v).all() or f.ndim != 2 or f.shape[1] != 3
            or f.dtype.kind not in "iu" or not len(f) or f.min() < 0
            or f.max() >= len(v) or type(rings) is not int or not 0 <= rings <= 32):
        raise ValueError("Expected finite vertices, indexed faces and 0–32 rings")
    tri = v.astype(float)[f]
    if np.any(np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1) == 0):
        raise ValueError("Remove degenerate faces before fairing")
    edges = f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    fixed = np.zeros(len(v), dtype=bool)
    fixed[unique[counts != 2]] = True
    pairs = crossing_pairs(tri)
    if pairs is None:
        raise ValueError("Too many candidate pairs for a reliable mask")
    for first, second, *_ in pairs:
        fixed[f[first]] = True
        fixed[f[second]] = True
    for _ in range(rings):
        fixed[f[fixed[f].any(axis=1)]] = True
    mask = (~fixed).astype(np.float32)
    mask[f[fixed[f].any(axis=1)]] *= .5
    return mask
