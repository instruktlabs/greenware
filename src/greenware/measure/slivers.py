"""Improve local triangle quality without remeshing or changing vertex IDs."""

from dataclasses import dataclass

import numpy as np

from .patch import _real, _triangles
from .sculpt import _positive


@dataclass(frozen=True)
class SliverFit:
    """Signed clearances in input units, per face in the original order."""

    positions: np.ndarray
    before: np.ndarray
    after: np.ndarray
    requested: np.ndarray
    selected: np.ndarray


def _geometry(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    return np.cross(b - a, c - a), np.stack([b - c, c - a, a - b], 1)


def condition_slivers(
    positions, triangles, movable, *, ratio, height, distance, iterations=24
):
    """Broaden thin triangles on an oriented, smooth patch, within a budget.

    Supply consistently wound triangles including at least one ring outside
    the editable vertices. Pin intentional creases, seams and hard edges via
    the Boolean movable mask. Using each initial longest side L, target a
    signed double area of L * min(height, L * ratio). The sign is relative
    to area-weighted corner fans, so a nearly collinear triangle can turn
    back toward the surrounding surface. Check the clearances of selected
    triangles after fitting. The distance cap, pins or conflicting local
    orientations can make the targets infeasible. Recheck self-intersection
    and animation after quantization. No topology or attributes are changed.
    """
    v = _real(positions, 3)
    f = _triangles(triangles, len(v))
    free = np.asarray(movable)
    if free.shape != (len(v),) or free.dtype.kind != "b":
        raise ValueError("Supply a Boolean selection for all vertices")
    ratio = _positive(ratio, "altitude ratio")
    if ratio > 0.5:
        raise ValueError("Expected an altitude ratio at most 0.5")
    h = _positive(height, "height")
    budget = _positive(distance, "distance budget")
    if (
        isinstance(iterations, bool)
        or not isinstance(iterations, (int, np.integer))
        or iterations < 1
    ):
        raise ValueError("Expected a positive iteration count")
    with np.errstate(invalid="ignore", over="ignore"):
        n, e = _geometry(v, f)
        span = np.linalg.norm(e, axis=2).max(1)
        area = np.linalg.norm(n, axis=1)
    if not np.isfinite(span).all() or not np.isfinite(area).all() or (span <= 0).any():
        raise ValueError("Invalid triangle scale")
    # A geometric fan rather than author normals keeps an existing shading
    # defect from feeding back into the mesh. A collinear face adds no bias.
    fans = np.zeros_like(v)
    np.add.at(fans, f, n[:, None])

    def unit(q):
        length = np.linalg.norm(q, axis=1, keepdims=True)
        return np.divide(q, length, out=np.zeros_like(q), where=length > 0)

    normal = unit(unit(fans)[f].sum(1))
    dot = lambda a, b: (a * b).sum(1)
    target = np.minimum(h, ratio * span)
    before = dot(n, normal) / span
    eligible = (area < 2 * target * span) & free[f].any(1)
    selected = eligible & (before < target)
    if (selected & (dot(normal, normal) < 0.5)).any():
        raise ValueError("Include an oriented ring around the selected triangles")
    p = v.copy()
    # Only selected points may move. Also include nearby constraints so a
    # fixed-quality neighbour is not traded against the original defect.
    scope = np.zeros(len(p), dtype=bool)
    scope[f[selected]] = True
    scope &= free
    touched = scope[f].any(1)
    if not touched.any():
        return SliverFit(p, before, before.copy(), target, selected)
    # Faces that are comfortably thick can limit a step, but should not
    # draw an intentional sharp feature toward the smoothed guide.
    active = eligible & touched
    ids = f[active]
    guide = normal[active]
    need = target[active] * span[active]
    move = scope[ids]
    counts = np.bincount(ids[move], minlength=len(p))
    fixed = touched & ~selected
    watch = f[fixed]
    keep = n[fixed]
    floor = (area[fixed] ** 2) * 0.25

    def cost(a):
        loss = np.maximum(0.0, need - dot(a, guide))
        return np.sum((loss / span[active]) ** 2)

    for _ in range(iterations):
        a, edges = _geometry(p, ids)
        if cost(a) <= 1e-16 * np.sum(target[active] ** 2):
            break
        grad = np.cross(edges, guide[:, None]) * move[..., None]
        den = (grad**2).sum((1, 2))
        error = np.maximum(0.0, need - dot(a, guide))
        step = np.divide(error, den, out=np.zeros_like(error), where=den > 0)
        update = np.zeros_like(p)
        np.add.at(update, ids, grad * step[:, None, None])
        update /= np.maximum(counts[:, None], 1)
        # A step that raises the aggregate error or would reverse a healthy
        # neighbour is retried with a shorter displacement.
        base = cost(a)
        for _attempt in range(12):
            d = p[scope] - v[scope] + update[scope]
            trial = p.copy()
            trial[scope] = v[scope] + d / np.maximum(
                np.linalg.norm(d, axis=1, keepdims=True) / budget, 1
            )
            good = dot(_geometry(trial, watch)[0], keep) >= floor
            if good.all() and cost(_geometry(trial, ids)[0]) < base:
                p = trial
                break
            update *= 0.5
        else:
            break
    after = before.copy()
    after[touched] = dot(_geometry(p, f[touched])[0], normal[touched]) / span[touched]
    return SliverFit(p, before, after, target, selected)
