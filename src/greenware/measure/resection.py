"""Recover a calibrated perspective camera from paired 3D and image points."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .landmarks import _count, _positive, _real


def _columns(a, size):
    x = _real(a)
    if x.ndim != 2 or not len(x) or x.shape[1] != size:
        raise ValueError(f"Expected a nonempty N by {size} array")
    return np.ascontiguousarray(x)


@dataclass(frozen=True)
class Pinhole:
    """Object-to-camera pose in OpenCV convention (+x right, +y down, +z ahead).

    Rotation is proper. Use right-handed object coordinates throughout. Matrix
    maps homogeneous object points to homogeneous image coordinates. Divide
    the first two coordinates by the last, which is also linear eye depth.
    Residuals are predicted minus observed pixels in the supplied row order.
    """

    intrinsics: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    residuals: np.ndarray
    weights: np.ndarray

    @property
    def matrix(self):
        return self.intrinsics @ np.column_stack([self.rotation, self.translation])

    @property
    def center(self):
        return -self.rotation.T @ self.translation

    def project(self, points):
        """Return (x, y, linear depth) per point, suitable for pick_surface."""
        p = _columns(points, 3) @ self.rotation.T + self.translation
        if np.any(p[:, 2] <= 0):
            raise ValueError("Clip to positive eye depth before projection")
        q = p @ self.intrinsics.T
        q[:, :2] /= q[:, 2:]
        if not np.isfinite(q).all():
            raise ValueError("Non-finite projection")
        return q


def fit_pinhole(
    points, image, *, focal, principal, confidence=None, soft_px=3.0, iterations=40
):
    """Estimate pose using SQPnP and robust radial reprojection error.

    Supply corresponding right-handed (N,3) and undistorted pixel (N,2)
    arrays, a focal length in pixels (or fx, fy), and a principal point in
    the *same crop*. Use nonnegative (N,) confidence, with zeros to reserve
    measurements for validation. At least six spatially distributed,
    non-coplanar points are required. All supplied points must be in front
    of the fitted camera. Weights include the pseudo-Huber influence.
    This refines a single object pose at known intrinsics. It does not
    infer object scale, lens distortion or landmark correspondence.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "Install greenware[vision] for perspective resection"
        ) from exc

    p = _columns(points, 3)
    xy = _columns(image, 2)
    lens = _real(focal)
    if lens.shape == ():
        lens = np.repeat(lens, 2)
    uv = _real(principal)
    if lens.shape != (2,) or uv.shape != (2,) or np.min(lens) <= 0:
        raise ValueError(
            "Supply positive focal lengths and the principal point in pixels"
        )
    if not _positive(soft_px) or not _count(iterations):
        raise ValueError(
            "Expected positive soft_px and a positive integer iteration count"
        )
    c = np.ones(len(p)) if confidence is None else _real(confidence)
    if len(xy) != len(p) or c.shape != (len(p),) or (c < 0).any():
        raise ValueError("Use paired points and nonnegative per-row confidence")
    good = c > 0
    if good.sum() < 6:
        raise ValueError("At least six active observations are required")
    w = c[good] / c[good].max()
    origin = np.average(p[good], weights=w, axis=0)
    local = p[good] - origin
    scale = np.sqrt(np.average((local**2).sum(1), weights=w))
    target = xy[good].copy()

    def spans(a):
        singular = np.linalg.svd(a * np.sqrt(w[:, None]), compute_uv=False)
        return singular[-1] > 1e-7 * singular[0]

    if (
        not _positive(scale)
        or not spans(local)
        or not spans(target - np.average(target, weights=w, axis=0))
    ):
        raise ValueError("Need a spatial object and a non-collinear image")
    local /= scale
    camera = np.array([[lens[0], 0, uv[0]], [0, lens[1], uv[1]], [0, 0, 1.0]])
    try:
        ok, r, t = cv2.solvePnP(local, target, camera, None, flags=cv2.SOLVEPNP_SQPNP)
    except cv2.error as exc:
        raise ValueError("No initial perspective pose") from exc
    if not ok:
        raise ValueError("No initial perspective pose")
    theta = np.r_[r[:, 0], t[:, 0]]

    def evaluate(a):
        rot, _ = cv2.Rodrigues(a[:3])
        if np.any(local @ rot[2] + a[5] <= 0):
            return np.inf, None, None
        projected, jac = cv2.projectPoints(local, a[:3], a[3:], camera, None)
        errors = projected.reshape(-1, 2) - target
        norm = np.linalg.norm(errors, axis=1)
        radius = np.hypot(norm, soft_px)
        # Stable form of sqrt(1+r^2)-1, up to a constant factor.
        value = w @ (norm * (norm / (radius + soft_px)))
        root = np.sqrt(np.repeat(w * soft_px / radius, 2))
        return value, errors.ravel() * root, jac[:, :6] * root[:, None]

    for _ in range(iterations):
        loss, diff, jac = evaluate(theta)
        if not np.isfinite(loss):
            raise ValueError("Initial pose does not face the observations")
        step, _, rank, _ = np.linalg.lstsq(jac, diff, rcond=None)
        if rank < 6:
            raise ValueError("Insufficient independent constraints on the pose")
        if np.linalg.norm(step) <= 1e-11:
            break
        for _ in range(15):
            if evaluate(theta - step)[0] < loss:
                theta -= step
                break
            step *= 0.5
        else:
            break
    rotation = cv2.Rodrigues(theta[:3])[0]
    translation = theta[3:] * scale - rotation @ origin
    pose = Pinhole(camera, rotation, translation, np.empty((0, 2)), np.empty(0))
    diff = pose.project(p)[:, :2] - xy
    weights = c * (soft_px / np.hypot(soft_px, np.linalg.norm(diff, axis=1)))
    for a in (camera, rotation, translation, diff, weights):
        a.flags.writeable = False
    return Pinhole(camera, rotation, translation, diff, weights)
