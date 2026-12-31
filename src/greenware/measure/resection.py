"""Experimental: the camera that took a picture, from points whose places are known in 3D and in the picture."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenware.errors import Fault
from greenware.measure._pictures import opencv, positive, real, weights_for

LEAST_POINTS = 6
_STEPS = 60


@dataclass(frozen=True)
class Pinhole:
    """A fitted camera, in OpenCV's axes: x right, y down, z forward. A point p is seen at rotation @ p + translation.

    `residuals` are fitted less measured pixels, one row for each point given. `weights` are how much each point counted
    in the end: its confidence, lowered by how far off it is.
    """

    intrinsics: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    residuals: np.ndarray
    weights: np.ndarray

    @property
    def center(self) -> np.ndarray:
        """Where the camera stands, in the points' own frame."""
        return -self.rotation.T @ self.translation

    def project(self, points) -> np.ndarray:
        """x, y and depth in front of the camera for each point, one row for each."""
        seen = real(points, "points", 3) @ self.rotation.T + self.translation
        behind = np.flatnonzero(seen[:, 2] <= 0)
        if len(behind):
            raise Fault(f"point {behind[0]} is not in front of the camera", "leave out points the camera cannot see")
        flat = seen @ self.intrinsics.T
        return np.column_stack([flat[:, :2] / flat[:, 2:], seen[:, 2]])


def fit_pinhole(points, image, *, focal, principal, confidence=None, soft_px: float = 3.0) -> Pinhole:
    """Experimental: find where a camera stood and faced, from at least six known points it saw.

    Args:
        points: (N, 3) places in a right-handed frame, such as an asset's own (metres, Z up, front -Y). They must
            not all lie in one plane.
        image: (N, 2) where each was seen, in pixels from the picture's top left corner, x right and y down. Lens
            distortion must be removed first.
        focal: the focal length in pixels, or (fx, fy). It is taken as true: a wrong one gives a wrong camera, and
            can still fit the points closely.
        principal: the lens's centre in the same pixels, normally half the width and half the height. For a cropped
            picture, subtract the crop's corner.
        confidence: a weight of 0 or more for each point. A point at 0 does not count, and its residual tests the fit.
        soft_px: a point further off than about this many pixels counts for less and less.
    """
    points, image = real(points, "points", 3), real(image, "image", 2)
    lens, middle = real(focal, "focal"), real(principal, "principal")
    if lens.shape not in ((), (2,)) or lens.min() <= 0:
        raise Fault("focal is not a focal length", "give one positive number of pixels, or (fx, fy)")
    if middle.shape != (2,):
        raise Fault("principal is not a point", "give (x, y) in pixels, normally half the width and half the height")
    if not positive(soft_px):
        raise Fault("soft_px is not a positive number", "give a distance in pixels, such as 3")
    weights = weights_for(confidence, points, image, LEAST_POINTS)
    used = weights > 0
    share, seen = weights[used] / weights.max(), image[used]

    # The solver works on points about their own middle at a size of about one, whatever the unit.
    origin = np.average(points[used], weights=share, axis=0)
    local = points[used] - origin
    size = np.sqrt(np.average((local ** 2).sum(axis=1), weights=share))
    if not _spread(local, share):
        raise Fault("the points lie in one plane, on one line or at one place, which leaves the camera open",
                    "add points at other depths, such as both the front and the back of a box")
    if not _spread(seen - np.average(seen, weights=share, axis=0), share):
        raise Fault("the points fall on one line in the picture, which leaves the camera open",
                    "use points spread over the picture")
    local /= size

    cv = opencv()
    camera = np.array([[lens.flat[0], 0, middle[0]], [0, lens.flat[-1], middle[1]], [0, 0, 1.0]])
    try:
        found, turn, shift = cv.solvePnP(local, seen, camera, None, flags=cv.SOLVEPNP_SQPNP)
    except cv.error:
        found = False
    if not found:
        raise _no_camera()
    pose = np.concatenate([turn.ravel(), shift.ravel()])

    def cost(pose) -> float:
        """The pseudo-Huber cost: squared for small errors, straight for large ones. Infinite if a point is behind."""
        if np.any(local @ cv.Rodrigues(pose[:3])[0][2] + pose[5] <= 0):
            return np.inf
        off = np.linalg.norm(cv.projectPoints(local, pose[:3], pose[3:], camera, None)[0][:, 0] - seen, axis=1)
        return float(share @ (np.hypot(off, soft_px) - soft_px))

    now = cost(pose)
    if not np.isfinite(now):
        raise _no_camera()
    for _ in range(_STEPS):
        flat, slopes = cv.projectPoints(local, pose[:3], pose[3:], camera, None)
        error = flat[:, 0] - seen
        root = np.repeat(np.sqrt(share * soft_px / np.hypot(np.linalg.norm(error, axis=1), soft_px)), 2)
        step, _, rank, _ = np.linalg.lstsq(slopes[:, :6] * root[:, None], error.ravel() * root, rcond=None)
        if rank < 6:
            raise _no_camera()
        while (then := cost(pose - step)) >= now and np.linalg.norm(step) > 1e-11:
            step /= 2
        if then >= now:
            break
        pose, now = pose - step, then

    rotation = cv.Rodrigues(pose[:3])[0]
    fitted = Pinhole(camera, rotation, pose[3:] * size - rotation @ origin, np.empty(0), np.empty(0))
    residuals = fitted.project(points)[:, :2] - image
    return Pinhole(camera, rotation, fitted.translation, residuals,
                   weights * soft_px / np.hypot(np.linalg.norm(residuals, axis=1), soft_px))


def _no_camera() -> Fault:
    return Fault("no camera in front of the points sees them where they were marked",
                 "check that each row names the same point in both lists, that y runs down from the top left corner, and "
                 "that the points' frame is right-handed")


def _spread(rows, share) -> bool:
    """Whether the rows reach in every direction, not only along a line or a plane."""
    reach = np.linalg.svd(rows * np.sqrt(share[:, None]), compute_uv=False)
    return reach[0] > 0 and reach[-1] > 1e-6 * reach[0]
