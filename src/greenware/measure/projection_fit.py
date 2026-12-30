"""Adjust shared geometry controls against fixed perspective cameras."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .landmarks import _count, _positive, _real


@dataclass(frozen=True)
class ProjectionFit:
    coefficients: np.ndarray
    residuals: np.ndarray
    initial: np.ndarray
    iterations: int
    converged: bool


def fit_projections(
    points,
    basis,
    cameras,
    image,
    *,
    limits,
    confidence=None,
    regularization=1.0,
    soft_px=3.0,
    iterations=60,
):
    """Fit one coefficient vector to point observations from calibrated views.

    Shapes are (N,3) points, (K,N,3) basis displacements, (N,3,4) cameras
    and (N,2) image coordinates. Stack all views as rows, repeating the
    corresponding projection matrix for every observation. Cameras must
    give positive depth across the supplied coefficient box. Basis rows
    describe one unit of each control, evaluated at the *same sites* as
    points. Return radial pseudo-Huber fits with a zero-centered quadratic
    penalty. limits is a positive scalar or K symmetric bounds about zero.

    Set confidence[i]=0 to exclude row i from both data and optimization,
    while still checking its projection. Observations may come from different
    visible triangle interiors in different views. Validate occlusion and
    visibility separately. Never infer a dense surface solely from this loss.
    """
    try:
        from scipy.optimize import lsq_linear
    except ImportError as exc:
        raise ImportError(
            "Install greenware[runner] for perspective handle fitting"
        ) from exc
    p, b, M, goal, bounds = map(_real, (points, basis, cameras, image, limits))
    if (
        p.ndim != 2
        or not len(p)
        or p.shape[1] != 3
        or b.ndim != 3
        or not len(b)
        or b.shape[1:] != p.shape
        or M.shape != (len(p), 3, 4)
        or goal.shape != (len(p), 2)
    ):
        raise ValueError(
            "Expected point rows, controls, projection matrices and paired pixels"
        )
    if bounds.shape not in ((), (len(b),)) or np.any(bounds <= 0):
        raise ValueError("Supply positive symmetric limits on control magnitudes")
    bounds = np.broadcast_to(bounds, (len(b),))
    c = np.ones(len(p)) if confidence is None else _real(confidence)
    if c.shape != (len(p),) or (c < 0).any() or not np.any(c > 0):
        raise ValueError(
            "Expected nonnegative per-row confidence with active observations"
        )
    if (
        not _positive(regularization)
        or not _positive(soft_px)
        or not _count(iterations)
    ):
        raise ValueError("Supply positive scales and an integer iteration count")
    anchor = np.einsum("nij,nj->ni", M[:, :, :3], p) + M[:, :, 3]
    delta = np.einsum("nij,knj->nik", M[:, :, :3], b)
    if not np.isfinite(anchor).all() or not np.isfinite(delta).all():
        raise ValueError("Camera projection exceeds numerical range")
    if np.any(anchor[:, 2] <= np.abs(delta[:, 2]) @ bounds):
        raise ValueError("Control box must preserve positive camera depth")

    def evaluate(x):
        q = anchor + delta @ x
        xy = q[:, :2] / q[:, 2:]
        residual = xy - goal
        radius = np.linalg.norm(residual, axis=1)
        h = np.hypot(soft_px, radius)
        loss = (
            c @ (radius * (radius / (h + soft_px)))
        ) * soft_px + 0.5 * regularization * (x @ x)
        jac = (delta[:, :2] - xy[:, :, None] * delta[:, 2:]) / q[:, 2:, None]
        return loss, residual, jac, np.sqrt(c * (soft_px / h))

    x = np.zeros(len(b))
    cost, initial, jac, w = evaluate(x)
    errors = initial
    converged = False
    for iteration in range(1, iterations + 1):
        A = (jac * w[:, None, None]).reshape(-1, len(b))
        rhs = A @ x - (errors * w[:, None]).ravel()
        system = np.vstack([A, np.eye(len(b)) * np.sqrt(regularization)])
        fit = lsq_linear(
            system,
            np.r_[rhs, np.zeros_like(x)],
            bounds=(-bounds, bounds),
            method="bvls",
        )
        if not fit.success:
            raise ValueError("Failed to solve the bounded projection step")
        direction = fit.x - x
        # The predicted reduction is zero at an active bound as well
        # as in an unconstrained stationary solution.
        gradient = A.T @ (A @ x - rhs) + regularization * x
        if -gradient @ direction <= 2e-14 * max(cost, 1e-12) or np.linalg.norm(
            direction
        ) <= 1e-8 * (1 + np.linalg.norm(x)):
            converged = True
            break
        for _ in range(20):
            candidate = evaluate(x + direction)
            if candidate[0] < cost:
                cost, errors, jac, w = candidate
                x = x + direction
                break
            direction *= 0.5
        else:
            break
    for a in (x, errors, initial):
        a.flags.writeable = False
    return ProjectionFit(x, errors, initial, iteration, converged)
