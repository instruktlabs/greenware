"""Confidence for combining multiple calibrated views of one editable surface."""

import numpy as np


def _points(value, columns):
    x = np.asarray(value)
    if (
        x.dtype.kind not in "iuf"
        or x.ndim != 2
        or x.shape[1] != columns
        or not len(x)
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Expected N nonempty finite {columns}-component samples")
    return x.astype(float, copy=False)


def _positive(value):
    return (
        np.asarray(value).ndim == 0
        and np.asarray(value).dtype.kind in "iuf"
        and 0 < value < np.inf
    )


def _ramp(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def camera_support(
    uv,
    screen,
    facing,
    size,
    *,
    radius_px,
    depth_slack,
    uv_radius,
    min_cosine=0.18,
    full_cosine=0.89,
):
    """Estimate per-texel visibility from an irregular projected point cloud.

    Supply paired N by 2 bind UVs, N by 3 pixel XY and positive camera depth,
    N normal-to-camera cosines and (width, height). V grows down. UVs may
    extend beyond the unit square. Depth and depth_slack share linear units.
    A closer surface sample within radius_px lowers confidence. Independently
    reject backfaces, grazing views and texels too far from measured support.

    This conservative point test does not infer coverage in a missing mesh
    layer. For exact occlusion use a rasterized ID/depth mask as well.
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise ImportError(
            "Projection support needs scipy from the runner extra"
        ) from exc

    material = _points(uv, 2)
    pixels = _points(screen, 3)
    cosine = np.asarray(facing)
    if (
        cosine.dtype.kind not in "iuf"
        or cosine.shape != (len(material),)
        or not np.isfinite(cosine).all()
        or np.max(np.abs(cosine)) > 1.00001
    ):
        raise ValueError("Expected one normal cosine in [-1,1] per point")
    if len(pixels) != len(material) or (pixels[:, 2] <= 0).any():
        raise ValueError("Expected paired observations with positive linear depth")
    if not all(_positive(x) for x in (radius_px, depth_slack, uv_radius, full_cosine)):
        raise ValueError("Use positive finite radii, depth slack and full cosine")
    if (
        not (
            _positive(min_cosine)
            or (
                np.asarray(min_cosine).ndim == 0
                and np.asarray(min_cosine).dtype.kind in "iuf"
                and min_cosine == 0
            )
        )
        or not 0 <= min_cosine < full_cosine <= 1
    ):
        raise ValueError("Cosines must satisfy 0 <= min_cosine < full_cosine <= 1")
    if np.asarray(size).shape != (2,) or not all(
        type(k) is int and k > 0 for k in size
    ):
        raise ValueError("Use (width, height) in positive whole pixels")
    width, height = size
    z = pixels[:, 2]
    visible = _ramp((cosine.astype(float) - min_cosine) / (full_cosine - min_cosine))
    # Batch neighbourhoods. An unordered cloud may contain many samples at
    # exactly the same projected XY. A fixed k-nearest search can miss the
    # front layer when vertices are duplicated at UV and normal seams.
    unique, inverse = np.unique(pixels[:, :2], return_inverse=True, axis=0)
    nearest = np.full(len(unique), np.inf)
    np.minimum.at(nearest, inverse.ravel(), z)
    tree = cKDTree(unique)
    for i in range(0, len(pixels), 256):
        num = min(len(z) - i, 256)
        close = tree.query_ball_point(pixels[i : i + num, :2], radius_px)
        front = np.fromiter(
            (nearest[ids].min() for ids in close), dtype=float, count=num
        )
        visible[i : i + num] *= _ramp(2.0 - (z[i : i + num] - front) / depth_slack)

    # Interpolate confidence, including explicitly occluded samples, rather
    # than filling an occluded region from a nearby front-facing texel.
    tree = cKDTree(material)
    result = np.empty(width * height, np.float32)
    for start in range(0, len(result), 32768):
        idx = np.arange(start, min(len(result), start + 32768))
        q = (np.column_stack((idx % width, idx // width)) + 0.5) / [width, height]
        dist, ids = tree.query(q, k=list(range(1, min(8, len(material)) + 1)))
        w = np.maximum(0.0, 1.0 - (dist / uv_radius) ** 2) ** 2
        w /= dist**2 + (0.12 * uv_radius) ** 2
        quality = (visible[ids] * w).sum(axis=1) / np.maximum(1.0e-15, w.sum(axis=1))
        result[idx] = quality * _ramp(1.5 * (1.0 - dist[:, 0] / uv_radius))
    return result.reshape(height, width)


def pin_projection(field, uv, pixels, *, radius_px):
    """Match identifiable small details in an existing UV-to-image grid.

    Supply an H x W x 2 field of pixel coordinates sampled at texel centres.
    N x 2 UV pins use a top-left origin. Return a new field, the *original*
    pixel positions of the pins and a conservative displacement slope bound.
    Work on a single surface chart. Validate coverage before and after moving
    coordinates, especially around silhouettes or projection boundaries.
    """
    xy = np.asarray(field)
    if (
        xy.ndim != 3
        or xy.shape[-1] != 2
        or min(xy.shape[:2]) < 2
        or xy.dtype.kind not in "iuf"
        or not np.isfinite(xy).all()
    ):
        raise ValueError("Expected a finite H x W x 2 pixel grid at least 2 by 2")
    xy = xy.astype(float, copy=False)
    a = _points(uv, 2)
    b = _points(pixels, 2)
    if len(a) != len(b) or not _positive(radius_px):
        raise ValueError("Pair each pin with an image point and use a positive radius")
    h, w = xy.shape[:2]
    grid = a * [w, h] - 0.5
    if np.any(grid < -1e-10) or np.any(grid > [w - 1 + 1e-10, h - 1 + 1e-10]):
        raise ValueError("Pins must lie within the texel centres of the chart")
    grid = np.clip(grid, 0, [w - 1, h - 1])
    i, j = np.minimum(grid.astype(np.intp), [w - 2, h - 2]).T
    tx, ty = grid.T - [i, j]
    weights = np.stack([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty], 1)
    corners = xy[j[:, None] + [0, 0, 1, 1], i[:, None] + [0, 1, 0, 1]]
    original = np.einsum("ij,ijk->ik", weights, corners)

    def kernel(q):
        r = np.minimum(
            1.0, np.linalg.norm(q[..., None, :] - original, axis=-1) / radius_px
        )
        return (1 - r) ** 4 * (1 + 4 * r)

    # Solve the *sampled* constraints. Evaluating just at the continuous
    # kernel centres otherwise leaves a bias when the grid is coarse.
    response = np.einsum("ij,ijk->ik", weights, kernel(corners))
    if np.linalg.cond(response) > 1e8 or not response.any():
        raise ValueError("Unresolved pins. Separate anchors or increase radius")
    delta = np.linalg.solve(response, b - original)
    # Maximum absolute derivative of (1-r)^4(4r+1) is 135/64. This bound
    # applies to the continuous offset in image space. Recheck the resampled
    # chart independently at silhouettes, seams and narrow triangles.
    bound = float(135 / 64 * np.linalg.norm(delta, axis=1).sum() / radius_px)
    if not np.isfinite(bound) or bound >= 1:
        raise ValueError(
            "Pin offsets risk a fold. Increase radius or refit the projection"
        )
    result = xy.copy().reshape(-1, 2)
    step = max(1, 65536 // len(a))
    for start in range(0, len(result), step):
        block = result[start : start + step]
        block += kernel(block) @ delta
    return result.reshape(xy.shape), original, bound


def projection_weights(confidence, *, sharpness=1.0, prior=None):
    """Normalize per-view coverage without manufacturing signal in a hole.

    Expects (views, height, width). Low frequency colour can share a blend,
    while a higher sharpness picks one reliable source for tiny details. An
    optional vector of nonnegative prior weights can favour a key view.
    """
    c = np.asarray(confidence)
    if (
        c.ndim != 3
        or not c.size
        or c.dtype.kind not in "iuf"
        or not np.isfinite(c).all()
        or c.min() < 0
        or c.max() > 1
        or not _positive(sharpness)
    ):
        raise ValueError(
            "Expected [0,1] confidence fields and positive finite sharpness"
        )
    p = np.ones(len(c)) if prior is None else np.asarray(prior)
    if (
        p.shape != (len(c),)
        or p.dtype.kind not in "iuf"
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.max() <= 0
    ):
        raise ValueError(
            "Provide a nonnegative prior per view with positive total weight"
        )
    trust = c.astype(float) * (p / p.max())[:, None, None]
    peak = trust.max(axis=0)
    weights = (
        np.divide(trust, peak, out=np.zeros_like(trust), where=peak > 0) ** sharpness
    )
    total = weights.sum(axis=0)
    return np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)
