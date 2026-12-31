"""How much of the change between two frames is left once the movement in them is taken out."""
from __future__ import annotations

import numpy as np

from greenware.measure._pictures import opencv, strongest

LEAST_SIDE = 32
ROUND_TRIP_PX = 1.0  # followed forward and back again, a pixel must come home to within this


def motion_residual(before: np.ndarray, after: np.ndarray) -> tuple[dict, np.ndarray]:
    """Follow every pixel of one RGB frame into the next, and measure the colour that changed on the way.

    Returns the summary and the difference at each pixel of the first frame, NaN where a pixel could not be followed: on
    plain areas, at what is newly hidden, and past the edge. What is left can be light, a wrong match or a fault.
    """
    cv = opencv()
    first, second = (cv.cvtColor(image, cv.COLOR_RGB2GRAY) for image in (before, after))
    solver = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ahead, back = solver.calc(first, second, None), solver.calc(second, first, None)
    height, width = first.shape
    y, x = np.indices(first.shape, dtype=np.float32)
    u, v = x + ahead[:, :, 0], y + ahead[:, :, 1]
    home = cv.remap(back, u, v, cv.INTER_LINEAR) + ahead
    # A plain area comes home wherever it is sent, so a pixel also needs detail around it.
    detail = cv.cornerMinEigenVal(first, blockSize=5)
    followed = ((np.linalg.norm(home, axis=2) <= ROUND_TRIP_PX) & (detail > max(float(detail.max()) * 1e-3, 1e-6))
                & (u >= 0) & (v >= 0) & (u <= width - 1) & (v <= height - 1))
    left = strongest(cv, before, cv.remap(after, u, v, cv.INTER_LINEAR)).astype(np.float32)
    left[~followed] = np.nan
    summary = {"followed": round(float(followed.mean()), 4), "moved_px": None, "raw_mean": None, "left_mean": None,
               "left_p95": None}
    if followed.any():
        moved = np.linalg.norm(ahead[followed], axis=1)
        raw = strongest(cv, before, after)[followed]
        summary.update(moved_px=round(float(np.median(moved)), 3), raw_mean=round(float(raw.mean()), 3),
                       left_mean=round(float(left[followed].mean()), 3),
                       left_p95=round(float(np.percentile(left[followed], 95)), 3))
    return summary, left
