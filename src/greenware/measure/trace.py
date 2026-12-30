"""Trace a continuous highlight, seam or edge near an ordered image guide."""

from dataclasses import dataclass

import numpy as np

from .vision import _opencv


@dataclass(frozen=True)
class FeatureTrace:
    """Pixel positions, signed offsets, local contrast and search-limit flags."""

    xy: np.ndarray
    offset: np.ndarray
    contrast: np.ndarray
    clipped: np.ndarray


def _frame(guide, direction, shape):
    g = np.asarray(guide, dtype=float)
    if (
        g.ndim != 2
        or g.shape[1] != 2
        or not 2 <= len(g) <= 32766
        or not np.isfinite(g).all()
    ):
        raise ValueError("Expected 2 to 32766 finite guide points in (x,y)")
    if (g < 0).any() or (g > np.array(shape[::-1]) - 1).any():
        raise ValueError("Guide lies outside the image")
    if direction is None:
        dx, dy = np.gradient(g, axis=0).T
        d = np.column_stack((-dy, dx))
    else:
        d = np.asarray(direction, dtype=float)
        if d.shape == (2,):
            d = np.broadcast_to(d, g.shape)
    if d.shape != g.shape or not np.isfinite(d).all():
        raise ValueError(
            "Expected finite direction of shape (2,) or matching the guide"
        )
    length = np.hypot(*d.T)
    if (length < 1e-10).any() or not np.isfinite(length).all():
        raise ValueError(
            "Undefined direction. Remove duplicate sites or pass a direction"
        )
    d = d / length[:, None]
    return g, d


@dataclass(frozen=True)
class FeatureStrip:
    """Sampled profiles with shape (guide sites, offsets[, channels])."""

    values: np.ndarray
    valid: np.ndarray
    xy: np.ndarray


def sample_strip(image, guide, offsets, *, direction=None, mask=None):
    """Unroll a curved band into aligned cross sections with OpenCV.

    Use pixel-centre (x,y) coordinates and signed offsets in pixels. By
    default the direction is the guide normal (-dy,dx). Supply a single
    vector or one per point to sample parallel sections, for example to
    compare two silhouettes at fixed heights. Output is float32. Bytes
    become [0,1]. Floating data retains its units, including for depth.
    Invalid and off-frame samples are NaN. If a boolean mask is provided,
    all pixels contributing to the bilinear sample must belong to it.
    """
    cv = _opencv()
    a = np.asarray(image)
    if (
        a.ndim not in (2, 3)
        or not 1 <= min(a.shape[:2])
        or max(a.shape[:2]) >= 32767
        or (a.ndim == 3 and a.shape[2] not in (2, 3, 4))
    ):
        raise ValueError(
            "Expected a scalar image or two to four channels, dimensions 1..32766"
        )
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255
    elif a.dtype.kind == "f":
        if not np.isfinite(a).all() or np.max(np.abs(a)) > np.finfo(np.float32).max:
            raise ValueError("Expected finite samples in the float32 range")
        a = a.astype(np.float32, copy=False)
    else:
        raise ValueError("Use uint8 or floating samples")
    g, d = _frame(guide, direction, a.shape[:2])
    q = np.asarray(offsets)
    if (
        q.ndim != 1
        or q.dtype.kind not in "iuf"
        or not 1 <= len(q) <= 32766
        or not np.isfinite(q).all()
        or (np.abs(q.astype(float)) > 65536).any()
        or len(g) * len(q) > 4194304
    ):
        raise ValueError(
            "Expected finite signed pixel offsets and at most 4194304 probes"
        )
    xy = g[:, None] + q[None, :, None] * d[:, None]
    inside = ((xy >= 0) & (xy <= np.array(a.shape[1::-1]) - 1)).all(axis=2)
    coords = xy.astype(np.float32)
    if mask is not None:
        keep = np.asarray(mask)
        if keep.dtype != np.bool_ or keep.shape != a.shape[:2]:
            raise ValueError("Expected a boolean mask matching the image")
        inside &= cv.remap(keep.astype(np.float32), coords, None, cv.INTER_LINEAR) == 1
    values = cv.remap(a, coords, None, cv.INTER_LINEAR)
    values[~inside] = np.nan
    return FeatureStrip(values, inside, xy)


def trace_feature(
    image,
    guide,
    *,
    feature="valley",
    direction=None,
    radius=8,
    width=2.0,
    smoothness=0.018,
    anchor=0.025,
):
    """Locate an ordered line in a scalar image, with a soft continuity prior.

    Pass display or linear luminance as a 2D array (bytes or floats in [0,1]).
    The Nx2 guide uses (x,y) at pixel centres starting at (0,0). Sample across
    the guide along its left normal (-dy,dx), or pass a common/per-point
    direction. A 'rise' increases in that direction, a 'fall' decreases.
    'ridge' and 'valley' compare the centre to the mean of two flanking samples.
    width is the distance to each flank in pixels. radius is a whole-pixel
    search bound. Guide points should be evenly spaced along the path.

    A dynamic program minimizes negative contrast plus smoothness times
    squared offset change and anchor times squared fraction of the search
    radius. Positive smoothness carries a path across interrupted features.
    Refine with local quadratics and a joint relaxation across gaps. No wrapping
    around a closed path. Inspect clipped and low or negative contrast sites
    before using a trace as a solve constraint. A shadow is also an edge.
    """
    cv = _opencv()
    a = np.asarray(image)
    if a.ndim != 2 or min(a.shape) < 3 or max(a.shape) >= 32767:
        raise ValueError("Expected a scalar image with dimensions from 3 through 32766")
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255
    elif a.dtype.kind == "f" and np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1:
        a = a.astype(np.float32, copy=False)
    else:
        raise ValueError("Use uint8 or finite normalized floating samples")
    if feature not in ("valley", "ridge", "rise", "fall"):
        raise ValueError("Expected valley, ridge, rise or fall")
    if (
        isinstance(radius, (bool, np.bool_))
        or not isinstance(radius, (int, np.integer))
        or not 1 <= radius <= 128
    ):
        raise ValueError("Expected radius in 1..128 pixels")
    radius = int(radius)
    for v in (width, smoothness, anchor):
        if (
            np.asarray(v).ndim != 0
            or np.asarray(v).dtype.kind not in "iuf"
            or not np.isfinite(v)
        ):
            raise ValueError("Trace settings must be finite scalar numbers")
    width, smoothness, anchor = map(float, (width, smoothness, anchor))
    if (
        not 0.25 <= width <= max(a.shape)
        or not 0 <= smoothness <= 1e6
        or not 0 <= anchor <= 1e6
    ):
        raise ValueError(
            "Use positive sample width >= 0.25, finite nonnegative penalties <= 1e6"
        )
    g, d = _frame(guide, direction, a.shape)
    offsets = np.arange(-radius, radius + 1, dtype=float)

    def sample(steps):
        xy = g[:, None, :] + steps[None, :, None] * d[:, None, :]
        inside = ((xy >= 0) & (xy <= np.array(a.shape[::-1]) - 1)).all(axis=2)
        return cv.remap(a, xy.astype(np.float32), None, cv.INTER_LINEAR), inside

    lo, ok1 = sample(offsets - width)
    hi, ok2 = sample(offsets + width)
    ok = ok1 & ok2
    if not np.all(ok.any(1)):
        raise ValueError("A guide site has no full-width probe inside the image")
    if feature in ("rise", "fall"):
        response = (hi - lo) * (1 if feature == "rise" else -1)
    else:
        centre, _ = sample(offsets)
        response = (centre - (hi + lo) * 0.5) * (1 if feature == "ridge" else -1)
    cost = anchor * (offsets / radius) ** 2 - response
    cost[~ok] = np.inf
    # Prefer the guide in ties, including weak or entirely flat images.
    preferred = np.argsort(abs(offsets), kind="stable")
    jump = smoothness * (offsets[preferred, None] - offsets) ** 2
    parent = np.empty(cost.shape, dtype=np.int16)
    total = cost[0].copy()
    cols = np.arange(len(offsets))
    for i in range(1, len(g)):
        transitions = total[preferred, None] + jump
        best = transitions.argmin(axis=0)
        parent[i] = preferred[best]
        total = cost[i] + transitions[best, cols]
    path = np.empty(len(g), dtype=np.int32)
    path[-1] = preferred[total[preferred].argmin()]
    for i in reversed(range(1, len(g))):
        path[i - 1] = parent[i, path[i]]
    signed = offsets[path]
    rows = np.arange(len(g))
    prev = (path - 1).clip(0)
    nxt = (path + 1).clip(max=len(offsets) - 1)
    clipped = (
        (path == 0) | (path == len(offsets) - 1) | ~ok[rows, prev] | ~ok[rows, nxt]
    )
    local = cost[rows[:, None], np.column_stack((prev, path, nxt))]
    delta = signed[:, None] + np.arange(-1, 2)
    local[1:] += smoothness * (delta[1:] - signed[:-1, None]) ** 2
    local[:-1] += smoothness * (delta[:-1] - signed[1:, None]) ** 2
    left, centre, right = local.T
    curve = left - 2 * centre + right
    usable = ~clipped & (curve > 1e-10)
    adjust = np.zeros_like(signed)
    # The integer optimum may postpone a whole-pixel change until the
    # end of a flat gap. Share the fractional step across its neighbours.
    # Restrict each convex fit to its one-pixel bracket and keep the
    # discrete result at nonconvex sites and the search boundary.
    convex = curve.copy()
    convex[1:] -= 2 * smoothness
    convex[:-1] -= 2 * smoothness
    usable &= convex >= -1e-10
    slope = 0.5 * (left[usable] - right[usable])
    for _ in range(24):
        neighbours = np.zeros_like(adjust)
        neighbours[1:] += adjust[:-1]
        neighbours[:-1] += adjust[1:]
        adjust[usable] = (
            (slope + 2 * smoothness * neighbours[usable]) / curve[usable]
        ).clip(-1.0, 1.0)
    signed += adjust
    nearest = np.where(adjust < 0, prev, nxt)
    value = response[rows, path] + abs(adjust) * (
        response[rows, nearest] - response[rows, path]
    )
    return FeatureTrace(g + d * signed[:, None], signed, value, clipped)
