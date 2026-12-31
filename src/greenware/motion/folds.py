"""Fit small corrective shapes that keep folds open through a whole motion.

Experimental: names and results may change between releases.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenware._arrays import flags, real, reals, triples, whole
from greenware._optional import needed_by
from greenware.measure.patch import _hinges

__all__ = ["FoldFit", "fit_fold_limits"]


@dataclass(frozen=True)
class FoldFit:
    """Offsets for each key, and how far every fold of the mesh bends before and after them.

    `offsets` is (keys, vertices, 3). Each row of `pairs` names two triangles that share an edge, and `before` and
    `after` hold the angle between them in degrees, one row per pose. `minimum_area_ratio` is the least of its own
    area any triangle keeps, seen along its old normal, and `max_edit` the furthest a vertex moves in any pose.
    A fold can stay above the angle asked for, so read `after`.
    """

    offsets: np.ndarray
    pairs: np.ndarray
    before: np.ndarray
    after: np.ndarray
    iterations: int
    minimum_area_ratio: float
    max_edit: float


def _geometry(points, faces):
    first, second, third = points[:, faces].transpose(2, 0, 1, 3)
    u = second - first
    v = third - first
    cross = np.cross(u, v)
    return u, v, cross, np.linalg.norm(cross, axis=2)


def _angles(n, pairs):
    left, right = pairs.T
    return np.rad2deg(np.arccos((n[:, left] * n[:, right]).sum(2).clip(-1.0, 1.0)))


def fit_fold_limits(poses, triangles, weights, movable, *, angle_deg, distance, regularization=0.001,
                    iterations=160):
    """Fit offsets, one set for each key, that keep folds under `angle_deg` in all of `poses` at once.

    `poses` is (poses, vertices, 3) in one frame that moves with the part. Row p of `weights` says how much of each
    key is added in pose p, as the game will add them. `movable` marks the vertices that may move, or with the shape
    (keys, vertices, 3) each axis of each key. Keep contacts, seams and creases that belong there out of it.

    No key moves a vertex further than `distance`, and neither do all of them together in the poses given. A larger
    `regularization` moves less. The answer opens folds that are too sharp, makes no fold sharper than the sharpest
    was, and leaves each triangle a quarter of its area. When nothing meets that, the offsets are zero.

    Pass a small region: time and memory grow with the triangles. Look at poses in between the ones given, and for
    surfaces that now touch, since neither is checked here. Needs SciPy (the runner extra).
    """
    distance = real(distance, "distance", above=0)
    angle = real(angle_deg, "angle_deg", above=0, below=180)
    penalty = real(regularization, "regularization", above=0)
    iterations = whole(iterations, "iterations", 1, 2000)
    samples = reals(poses, "poses", (None, None, 3))
    count, size, _ = samples.shape
    mix = reals(weights, "weights", (count, None))
    keys = mix.shape[1]
    f = triples(triangles, "triangles", size)
    pairs = _hinges(f, size)
    shape = (keys, size, 3)
    allowed = flags(movable, "movable", shape if np.ndim(movable) == 3 else (size,))
    if allowed.ndim == 1:
        allowed = np.broadcast_to(allowed[None, :, None], shape)
    # Measured from the first vertex and in units of `distance`, so a thin triangle far from the origin keeps its
    # digits.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        ref = (samples - samples[:, :1]) / distance
        u, v, cross, area = _geometry(ref, f)
        ill = ~(area > 1e-12 * np.linalg.norm(u, axis=2) * np.linalg.norm(v, axis=2)) | ~np.isfinite(area)
    if ill.any():
        pose, row = np.argwhere(ill)[0]
        raise ValueError(f"triangle {row} has no area in pose {pose}, or is too large beside distance={distance:g} to "
                         "measure. Leave it out or mend it first")
    normal = cross / area[..., None]
    before = _angles(normal, pairs)
    empty = np.zeros(shape)
    no_change = FoldFit(empty, pairs, before, before.copy(), 0, 1.0, 0.0)
    touched = allowed.any((0, 2))[f].any(1)
    included = touched[pairs].any(1)
    if not np.any(before[:, included] > angle) or not mix.any():
        return no_change
    with needed_by("fit_fold_limits"):
        from scipy.optimize import minimize
    # A fixed triangle stays in when it shares an edge with one that can move: the fold between them counts.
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
        """Free numbers to offsets. Dividing by the length keeps every offset shorter than 1, which is `distance`."""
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
        # Two normals can agree while a triangle shrinks to nothing or turns over, so its area along its old normal
        # counts too.
        j = (cross * n).sum(2) / ar
        loss = np.maximum(0.0, threshold - d)
        guard = np.minimum(j - 0.63, 0.0)
        energy = 0.5 * np.sum(loss**2) + 1.1 * np.sum(guard**2)
        dn = np.zeros_like(moved)
        row, col = np.nonzero(loss)
        gains = -loss[row, col, None]
        np.add.at(dn, (row, left[col]), moved[row, right[col]] * gains)
        np.add.at(dn, (row, right[col]), moved[row, left[col]] * gains)
        # Back through the unit normals, the areas, and the mix of keys.
        dc = (dn - moved * (dn * moved).sum(2, keepdims=True)) / size[..., None]
        dc += n * ((2.2 * guard) / ar)[..., None]
        du, dv = np.cross(v, dc), np.cross(dc, u)
        grad = np.zeros_like(coeff)
        for k, dk in zip(faces.T, (-du - dv, du, dv), strict=True):
            g = (mix.T @ dk.reshape(count, -1)).reshape(keys, len(use), 3)
            for a, b in zip(grad, g, strict=True):
                np.add.at(a, k, b)
        grad = (grad - coeff * (grad * coeff).sum(2, keepdims=True)) / length
        return float(energy / count + 0.5 * penalty * (x @ x)), grad[free] / count + penalty * x

    sol = minimize(objective, np.zeros(int(free.sum())), method="L-BFGS-B", jac=True,
                   options={"maxiter": iterations, "gtol": 1e-7, "ftol": 1e-12})
    coeff, _, movement = vectors(sol.x)
    peak = np.linalg.norm(movement, axis=2).max()
    if not np.isfinite(peak):
        raise ValueError("the fit left the range of numbers. Scale the weights toward 1")

    def cost(values):
        return float(np.sum(np.maximum(0.0, threshold - np.cos(np.deg2rad(values))) ** 2))

    score = cost(before[:, included])
    max_angle = before[:, included].max()
    # Measured again on the real positions. A smaller share is tried until the promises above hold.
    for step in range(14):
        factor = (0.5**step) / max(1.0, peak)
        offsets = empty.copy()
        offsets[:, selected] = coeff * (factor * distance)
        change = (mix @ offsets.reshape(keys, -1)).reshape(samples.shape)
        proposal = samples + change
        _, _, cross, mag = _geometry((proposal - proposal[:, :1]) / distance, f)
        j = ((cross * normal).sum(2) / area).min()
        if not j >= 0.25:
            continue
        after = _angles(cross / mag[..., None], pairs)
        if after[:, included].max() > max_angle + 1e-9 or cost(after[:, included]) >= score:
            continue
        return FoldFit(offsets, pairs, before, after, int(sol.nit), float(j),
                       float(np.linalg.norm(change, axis=2).max()))
    return no_change
