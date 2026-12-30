"""Fit bounded 3D edits to directional silhouettes in calibrated views.

A support measurement is the farthest projection along a 2D unit vector.
It describes a convex boundary. Use separate views or masks for a concavity.
The surface, camera, target samples and deformation basis are supplied by
the author. No particular source of photos, meshes or controls is required.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .patch import _real


@dataclass(frozen=True)
class SilhouetteView:
    """Projection matrix (3,4), target points (N,2), directions (D,2).

    The first two homogeneous components divided by the positive third give
    image coordinates. For an orthographic camera use [0,0,0,1] as row 3.
    Supply a vector of mesh vertex IDs to limit a view to a patch. Outline
    samples must be restricted to the same patch. Confidence values are
    per direction, not per vertex. A zero excludes the measurement.
    """

    camera: np.ndarray
    outline: np.ndarray
    directions: np.ndarray
    vertices: np.ndarray | None = None
    confidence: np.ndarray | None = None


@dataclass(frozen=True)
class SilhouetteFit:
    """Control values, deformed vertices and per-view diagnostics.

    Residuals use image units. A positive value extends beyond the guide.
    Support IDs refer to the original input vertex indices. The measurements
    are ordered like the requested directions, including zero-weight entries.
    """

    weights: np.ndarray
    points: np.ndarray
    before: tuple[np.ndarray, ...]
    after: tuple[np.ndarray, ...]
    indices: tuple[np.ndarray, ...]
    evaluations: int
    converged: bool


def _array(value, shape):
    data = np.asarray(value)
    if (
        data.shape != shape
        or data.dtype.kind not in "iuf"
        or not np.isfinite(data).all()
    ):
        raise ValueError(f"Expected a finite array with shape {shape}")
    return data.astype(float, copy=False)


def _support(xy, directions):
    # Bound memory independently of the number of angular samples.
    ids = np.empty(len(directions), np.intp)
    block = max(1, 1_048_576 // len(xy))
    for i in range(0, len(ids), block):
        ids[i : i + block] = np.argmax(xy @ directions[i : i + block].T, axis=0)
    return np.einsum("ij,ij->i", xy[ids], directions), ids


def _projection(points, basis, view, lower, upper):
    camera = _array(view.camera, (3, 4))
    target = _real(view.outline, 2)
    d = _real(view.directions, 2)
    norms = np.hypot(d[:, 0], d[:, 1])
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("Directions must have finite nonzero lengths")
    d = d / norms[:, None]
    conf = (
        np.ones(len(d))
        if view.confidence is None
        else _array(view.confidence, (len(d),))
    )
    if np.any(conf < 0) or not np.any(conf > 0):
        raise ValueError(
            "Confidence must be nonnegative with at least one positive value"
        )
    ids = np.arange(len(points)) if view.vertices is None else np.asarray(view.vertices)
    if (
        ids.ndim != 1
        or not len(ids)
        or ids.dtype.kind not in "iu"
        or np.min(ids) < 0
        or np.max(ids) >= len(points)
    ):
        raise ValueError("Expected valid patch vertex indices")
    origin = points[ids] @ camera[:, :3].T + camera[:, 3]
    changes = basis[:, ids, :] @ camera[:, :3].T
    depth = changes[:, :, 2]
    near = origin[:, 2] + np.minimum(
        depth * lower[:, None], depth * upper[:, None]
    ).sum(0)
    if np.any(near <= 0) or not np.isfinite(near).all():
        raise ValueError(
            "All permitted deformations must have positive projection depth"
        )
    goal, _ = _support(target, d)
    gain = np.sqrt(conf)

    def measure(x):
        pos = origin + np.einsum("k,kij->ij", x, changes)
        score, choice = _support(pos[:, :2] / pos[:, 2, None], d)
        # Differentiate the active projected vertex, including perspective.
        # At a tie the first maximizer supplies a one-sided derivative.
        step = changes[:, choice, :]
        jac = np.einsum("kij,ij->ik", step[:, :, :2], d)
        jac -= score[:, None] * step[:, :, 2].T
        jac /= pos[choice, 2, None]
        return score - goal, ids[choice], jac, gain

    return measure


def fit_silhouette(
    points,
    basis,
    views: Sequence[SilhouetteView],
    *,
    lower=-1.0,
    upper=1.0,
    regularization=0.0,
    max_evaluations=80,
):
    """Find a bounded combination of displacement fields that fits silhouettes.

    Inputs are N-by-3 points and K-by-N-by-3 displacements. Bounds are finite
    scalars or length K, allow the zero edit, and must be strictly ordered.
    The least-squares objective is the sum of confidence-weighted squared
    support errors plus regularization * sum(weights**2). The optional runner
    extra provides SciPy. A local minimum, an invisible mode or a poorly
    registered camera can all give a bad fit. Inspect held-out views,
    self-intersections and orientation before accepting a change.
    """
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise ImportError(
            "Silhouette fitting needs scipy from the runner extra"
        ) from exc
    p = _real(points, 3)
    edits = np.asarray(basis)
    if edits.ndim != 3 or edits.shape[0] < 1:
        raise ValueError("Expected one or more K by N by 3 deformation fields")
    count = len(edits)
    edits = _array(edits, (count, *p.shape))

    def vec(x):
        values = np.asarray(x)
        if values.ndim == 0:
            values = np.broadcast_to(values, (count,))
        return _array(values, (count,))

    lo, hi = vec(lower), vec(upper)
    if (lo > 0).any() or (hi < 0).any() or (lo >= hi).any():
        raise ValueError(
            "Each lower/upper pair must be strictly ordered and include zero"
        )
    damping = float(_array(regularization, ()))
    if damping < 0:
        raise ValueError("Regularization must be nonnegative")
    if (
        isinstance(max_evaluations, bool)
        or not isinstance(max_evaluations, (int, np.integer))
        or max_evaluations < 1
    ):
        raise ValueError("Expected a positive integer evaluation budget")
    terms = [_projection(p, edits, item, lo, hi) for item in views]
    if not terms:
        raise ValueError("At least one silhouette view is required")
    penalty = np.sqrt(damping)
    zero = np.zeros(count)
    before = tuple(f(zero)[0] for f in terms)
    cache = None

    def evaluate(x):
        nonlocal cache
        if cache is None or not np.array_equal(cache[0], x):
            rows = [f(x) for f in terms]
            residual = [r * w for r, _, _, w in rows]
            jac = [a * w[:, None] for _, _, a, w in rows]
            if penalty:
                residual.append(penalty * x)
                jac.append(penalty * np.eye(count))
            cache = x.copy(), np.concatenate(residual), np.vstack(jac)
        return cache

    result = least_squares(
        lambda x: evaluate(x)[1],
        zero,
        jac=lambda x: evaluate(x)[2],
        bounds=(lo, hi),
        method="dogbox",
        max_nfev=int(max_evaluations),
    )
    final = [f(result.x) for f in terms]
    return SilhouetteFit(
        result.x.copy(),
        p + np.einsum("k,kij->ij", result.x, edits),
        before,
        tuple(r[0] for r in final),
        tuple(r[1] for r in final),
        int(result.nfev),
        bool(result.success),
    )
