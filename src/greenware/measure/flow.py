"""Optional dense, round-trip checked flow for a single continuous shot."""
import numpy as np

from .vision import _opencv


def motion_residual(before, after):
    """Measure unexplained colour change after motion compensation.

    Return summary and a grayscale error map in previous-frame coordinates.
    Unsupported pixels use NaN. Occlusion, shading and flow errors still
    contribute to the result. Do not classify residuals as flicker automatically.
    """
    cv = _opencv()
    first, second = np.asarray(before), np.asarray(after)
    if (first.ndim != 3 or first.shape[2] != 3 or second.shape != first.shape or
            first.dtype != np.uint8 or second.dtype != np.uint8 or min(first.shape[:2]) < 32 or
            max(first.shape[:2]) >= 32767):
        raise ValueError("Expected two equally sized RGB byte frames, at least 32 pixels on each axis")
    a, b = [cv.cvtColor(image, cv.COLOR_RGB2GRAY) for image in (first, second)]
    solver = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward = solver.calc(a, b, None)
    backward = solver.calc(b, a, None)
    h, w = a.shape
    y, x = np.indices(a.shape, dtype=np.float32)
    u, v = x+forward[:, :, 0], y+forward[:, :, 1]
    reverse = cv.remap(backward, u, v, cv.INTER_LINEAR)
    outside = (u < 0) | (v < 0) | (u > w-1) | (v > h-1)
    # Flat fields cannot establish a 2D match, even with a small round-trip error.
    corners = cv.cornerMinEigenVal(a, blockSize=5)
    valid = ((~outside) & (np.linalg.norm(reverse+forward, axis=2) <= 1.)
             & (corners > max(float(corners.max())*.001, 1.e-6)))
    aligned = cv.remap(second, u, v, cv.INTER_LINEAR)
    residual = cv.absdiff(first, aligned).max(axis=2).astype(np.float32)
    residual[~valid] = np.nan
    stats = dict(supported_px=int(valid.sum()), fraction=float(valid.mean()),
                 median_motion_px=None, raw_mean=None, aligned_mean=None, aligned_p95=None)
    if valid.any():
        stats.update(median_motion_px=float(np.median(np.linalg.norm(forward[valid], axis=1))),
                     raw_mean=float(cv.absdiff(first, second).max(axis=2)[valid].mean()),
                     aligned_mean=float(residual[valid].mean()),
                     aligned_p95=float(np.percentile(residual[valid], 95)))
    return stats, residual
