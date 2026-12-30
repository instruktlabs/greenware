"""Fit small corrective shapes across sampled motion with shared topology."""

from dataclasses import dataclass

import numpy as np

from ..measure.patch import _sides, _triangles


@dataclass(frozen=True)
class FoldFit:
    """Per-key offsets and diagnostics across all adjacent faces in the input.

    before and after are angles in degrees, shaped (poses, len(pairs)).
    Each row of pairs contains the original indices of two adjacent faces.
    minimum_area_ratio is signed double area projected onto each original
    triangle normal, divided by its original double area. A fold well beyond
    the requested target may remain, even with a successful optimization.
    """

    offsets: np.ndarray
    pairs: np.ndarray
    before: np.ndarray
    after: np.ndarray
    iterations: int
    minimum_area_ratio: float
    max_edit: float


def _finite_positive(x, name):
    v = np.asarray(x)
    if v.shape or v.dtype.kind not in "iuf" or not np.isfinite(v) or v <= 0:
        raise ValueError(f"Expected a positive finite {name}")
    return float(v)


def _neighbors(f, count):
    directed = _sides(f)
    edges = np.sort(directed, axis=1)
    code = edges[:, 0] * count + edges[:, 1]
    order = np.argsort(code, kind="stable")
    j = np.flatnonzero(np.diff(code[order]) == 0)
    if np.any(np.diff(j) == 1):
        raise ValueError("An edge belongs to more than two faces")
    a, b = order[j], order[j + 1]
    if (directed[a, 0] == directed[b, 0]).any():
        raise ValueError("Inconsistent triangle winding")
    return np.column_stack([a // 3, b // 3])


def _geometry(points, faces):
    first, second, third = points[:, faces].transpose(2, 0, 1, 3)
    u = second - first
    v = third - first
    cross = np.cross(u, v)
    area = np.linalg.norm(cross, axis=2)
    return u, v, cross, area


def _angles(n, pairs):
    l, r = pairs.T
    return np.rad2deg(np.arccos((n[:, l] * n[:, r]).sum(2).clip(-1.0, 1.0)))


def fit_fold_limits(
    poses,
    triangles,
    weights,
    movable,
    *,
    angle_deg,
    distance,
    regularization=0.001,
    iterations=160,
):
    """Fit additive offset fields that soften folds in a sequence.

    Provide sampled (pose, vertex, 3) positions in one co-moving frame.
    weights[p,k] maps each output key k into pose p by multiplication.
    A boolean vertex mask frees all keys and axes for selected vertices.
    A boolean (key, vertex, 3) mask gives per-axis control instead. Pin
    boundaries, hard creases and contacts explicitly. Open edges are
    allowed. Shared edges require consistent winding and manifold incidence.

    The optional runner extra supplies SciPy. Fit locally to control memory.
    Distance bounds each key and the combined movement at supplied samples
    in input units. The regularizer penalizes the parameters relative to
    that distance. Acceptance requires smaller aggregate excess above the
    target in cosine space, no larger peak angle and retention of a quarter
    of each original projected area. No change is a valid outcome.
    Inspect intersections, unsampled times, other surfaces and held-out
    motions separately. The solver cannot guarantee continuous contact.
    """
    distance = _finite_positive(distance, "distance")
    angle = _finite_positive(angle_deg, "angle")
    penalty = _finite_positive(regularization, "regularization")
    if angle >= 180:
        raise ValueError("Expected angle_deg below 180")
    if type(iterations) is not int or not 1 <= iterations <= 2000:
        raise ValueError("Expected 1 to 2000 iterations")
    samples = np.asarray(poses)
    if (
        samples.ndim != 3
        or samples.shape[2] != 3
        or min(samples.shape) < 1
        or samples.dtype.kind not in "iuf"
        or not np.isfinite(samples).all()
    ):
        raise ValueError("Expected finite poses with shape (poses, vertices, 3)")
    count, size, _ = samples.shape
    mix = np.asarray(weights)
    if (
        mix.ndim != 2
        or mix.shape[0] != count
        or mix.shape[1] < 1
        or mix.dtype.kind not in "iuf"
        or not np.isfinite(mix).all()
    ):
        raise ValueError("Expected one finite row of key weights per pose")
    mix = mix.astype(float, copy=False)
    keys = mix.shape[1]
    f = _triangles(triangles, size)
    pairs = _neighbors(f, size)
    allowed = np.asarray(movable)
    shape = (keys, size, 3)
    if allowed.dtype.kind != "b" or allowed.shape not in ((size,), shape):
        raise ValueError("Use a boolean vertex mask or a mask per key, vertex and axis")
    if allowed.ndim == 1:
        allowed = np.broadcast_to(allowed[None, :, None], shape)
    # Translate before scaling so thin edges far from the origin remain stable.
    samples = samples.astype(float, copy=False)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        ref = (samples - samples[:, :1]) / distance
        u, v, cross, area = _geometry(ref, f)
        ill = area <= 1e-12 * np.linalg.norm(u, axis=2) * np.linalg.norm(v, axis=2)
    if ill.any() or not np.isfinite(area).all() or not np.isfinite(ref).all():
        raise ValueError("Degenerate triangle or poorly scaled edit")
    normal = cross / area[..., None]
    before = _angles(normal, pairs)
    empty = np.zeros(shape)
    no_change = FoldFit(empty, pairs, before, before.copy(), 0, 1.0, 0.0)
    touched = allowed.any((0, 2))[f].any(1)
    included = touched[pairs].any(1)
    if not np.any(before[:, included] > angle) or not mix.any():
        return no_change
    try:
        from scipy.optimize import minimize
    except ImportError as exc:
        raise ImportError(
            "Fitting corrective shapes requires greenware[runner]"
        ) from exc
    # Keep fixed neighbours in the gradient. A fixed edge can still have
    # a movable opposite vertex on either side of it.
    use, lr = np.unique(pairs[included], return_inverse=True)
    left, right = lr.reshape(-1, 2).T
    selected, remap = np.unique(f[use], return_inverse=True)
    faces = remap.reshape(-1, 3)
    free = allowed[:, selected, :]
    n = normal[:, use]
    ar = area[:, use]
    base = ref[:, selected]
    threshold = np.cos(np.deg2rad(angle))

    def vectors(x):
        raw = np.zeros(free.shape)
        raw[free] = x
        length = np.sqrt(1.0 + (raw * raw).sum(axis=2, keepdims=True))
        fields = raw / length
        return fields, length, (mix @ fields.reshape(keys, -1)).reshape(base.shape)

    def objective(x):
        coeff, length, shift = vectors(x)
        u, v, cross, size = _geometry(base + shift, faces)
        size = np.maximum(size, 1e-14 * ar)
        moved = cross / size[..., None]
        d = (moved[:, left] * moved[:, right]).sum(2)
        # Penalize tangent-plane collapse even where the two normals
        # still agree. Signed projected area also catches reversed faces.
        j = (cross * n).sum(2) / ar
        loss = np.maximum(0.0, threshold - d)
        guard = np.minimum(j - 0.63, 0.0)
        energy = 0.5 * np.sum(loss**2) + 1.1 * np.sum(guard**2)
        dn = np.zeros_like(moved)
        row, col = np.nonzero(loss)
        gains = -loss[row, col, None]
        np.add.at(dn, (row, left[col]), moved[row, right[col]] * gains)
        np.add.at(dn, (row, right[col]), moved[row, left[col]] * gains)
        # Differentiate normalization, oriented area, then the key blend.
        dc = (dn - moved * (dn * moved).sum(2, keepdims=True)) / size[..., None]
        dc += n * ((2.2 * guard) / ar)[..., None]
        du, dv = np.cross(v, dc), np.cross(dc, u)
        grad = np.zeros_like(coeff)
        for k, dk in zip(faces.T, (-du - dv, du, dv), strict=True):
            g = (mix.T @ dk.reshape(count, -1)).reshape(keys, len(use), 3)
            for a, b in zip(grad, g, strict=True):
                np.add.at(a, k, b)
        grad = (grad - coeff * (grad * coeff).sum(2, keepdims=True)) / length
        return float(energy / count + 0.5 * penalty * (x @ x)), grad[
            free
        ] / count + penalty * x

    sol = minimize(
        objective,
        np.zeros(int(free.sum())),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": iterations, "gtol": 1e-7, "ftol": 1e-12},
    )
    if not np.isfinite(sol.x).all():
        raise ValueError("Nonfinite corrective, check weights and scale")
    coeff, _, movement = vectors(sol.x)
    peak = np.linalg.norm(movement, axis=2).max()
    if not np.isfinite(peak):
        raise ValueError("Nonfinite movement, rescale the key weights")

    def cost(values):
        return float(
            np.sum(np.maximum(0.0, threshold - np.cos(np.deg2rad(values))) ** 2)
        )

    score = cost(before[:, included])
    max_angle = before[:, included].max()
    # Re-evaluate after converting to input units. Keep the original if
    # the numerical proposal violates a safety bound or has no effect.
    for step in range(14):
        factor = (0.5**step) / max(1.0, peak)
        offsets = empty.copy()
        offsets[:, selected] = coeff * (factor * distance)
        change = (mix @ offsets.reshape(keys, -1)).reshape(samples.shape)
        proposal = samples + change
        if not np.isfinite(proposal).all():
            continue
        _, _, cross, mag = _geometry((proposal - proposal[:, :1]) / distance, f)
        j = ((cross * normal).sum(2) / area).min()
        if not np.isfinite(j) or j < 0.25:
            continue
        after = _angles(cross / mag[..., None], pairs)
        if (
            after[:, included].max() > max_angle + 1e-9
            or cost(after[:, included]) >= score
        ):
            continue
        return FoldFit(
            offsets,
            pairs,
            before,
            after,
            int(sol.nit),
            float(j),
            float(np.linalg.norm(change, axis=2).max()),
        )
    return no_change
