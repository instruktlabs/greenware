"""Joint weak-perspective registration of a shape basis and landmark views."""
from dataclasses import dataclass

import numpy as np

from .landmarks import Landmarks, _count, _positive, _real


@dataclass(frozen=True)
class Registration:
    coefficients: np.ndarray
    vertices: np.ndarray
    rotations: np.ndarray
    scales: np.ndarray
    translations: np.ndarray
    residuals: np.ndarray

    def project(self, points, view):
        """Project points in the same local frame as the supplied template."""
        points = _real(points)
        if points.shape[-1:] != (3,) or not isinstance(view, (int, np.integer)) or isinstance(view, bool) or not 0 <= view < len(self.scales):
            raise ValueError("Expected 3D coordinates and a valid zero-based view number")
        xy = points @ self.rotations[view, :2].T
        return self.translations[view] + xy * self.scales[view] * [1, -1]


def register(template, basis, views: list[Landmarks], *, yaw, visible=None,
             regularization=1., sigma_floor=1., iterations=20):
    """Fit one shape to explicit 2D observations, with a camera for every view.

    Template axes are right, up, toward camera. Positive initial yaw in degrees
    shows the positive-X side and turns the object's front toward image left.
    Basis rows are one-standard-deviation offsets, shape (K, V, 3), or None for a rigid template. Views must
    share point order and template indices. Exclude hidden or unreliable points
    explicitly with the (views, points) Boolean mask. Returns residuals in pixels
    including held-out points. Absolute size and hidden surfaces remain unknown.
    """
    try:
        from scipy.spatial.transform import Rotation
    except ImportError as exc:
        raise ImportError("Install greenware[runner] to fit multiple views") from exc

    v = _real(template)
    b = np.empty((0, *v.shape)) if basis is None else _real(basis)
    angle = _real(yaw)
    if not isinstance(views, (tuple, list)) or not all(isinstance(obs, Landmarks) for obs in views):
        raise ValueError("Supply a sequence of Landmarks")
    n = len(views)
    if (not n or v.ndim != 2 or v.shape[1] != 3 or not v.size or b.ndim != 3 or
            b.shape[1:] != v.shape or angle.shape != (n,)):
        raise ValueError("Expected a finite 3D template, matching basis, views and yaw per view")
    if not _positive(regularization) or not _positive(sigma_floor) or not _count(iterations):
        raise ValueError("Expected positive finite fitting parameters and a positive iteration count")
    ids = views[0].vertex
    if ids.max() >= len(v) or any(not np.array_equal(ids, obs.vertex) for obs in views):
        raise ValueError("Views must use identical vertex indices within the template")
    mask = np.ones((n, len(ids)), bool) if visible is None else np.asarray(visible)
    if mask.shape != (n, len(ids)) or mask.dtype != bool or (mask.sum(axis=1) < 4).any():
        raise ValueError("Need a Boolean mask with at least four visible points per view")
    target = np.stack([obs.xy for obs in views])
    sigma = np.maximum(np.stack([obs.sigma for obs in views]), sigma_floor)
    # Center the camera solve near the observations for numerical conditioning.
    origin = v[ids[mask.any(axis=0)]].mean(axis=0)
    local = v[ids] - origin
    modes = b[:, ids].reshape(len(b), 3*len(ids))
    coef = np.zeros(len(b))
    rot = Rotation.from_euler('y', -angle[:, None], degrees=True).as_matrix()
    scale = np.ones(n)
    offset = np.zeros((n, 2))
    for k, keep in enumerate(mask):
        p = (local[keep] @ rot[k, :2].T) * [1, -1]
        q = target[k, keep]
        # Estimate in-plane roll before the first 3D update. Without this,
        # a rotated sensor can cause even an exact yaw prior to fail.
        uncertainty = sigma[k, keep]
        weights = (uncertainty.min()/uncertainty)**2
        weights /= weights.sum()
        a, c = weights @ p, weights @ q
        x, y = p-a, q-c
        if np.linalg.matrix_rank(x) < 2 or np.linalg.matrix_rank(y) < 2:
            raise ValueError("Degenerate view or incompatible initial yaw")
        dot = weights @ np.sum(x*y, axis=1)
        cross = weights @ (x[:, 0]*y[:, 1]-x[:, 1]*y[:, 0])
        scale[k] = np.hypot(dot, cross) / (weights @ np.sum(x*x, axis=1))
        if not _positive(scale[k]):
            raise ValueError("Degenerate projection scale")
        rot[k] = Rotation.from_rotvec([0, 0, -np.arctan2(cross, dot)]).as_matrix() @ rot[k]
        offset[k] = c - scale[k]*(weights @ local[keep]) @ rot[k, :2].T * [1, -1]

    def objective(errors, coefficients):
        # Integrated Cauchy loss. Use the same sigma and robust scale as the Jacobian.
        sq = np.sum((errors[mask]/sigma[mask, None])**2, axis=1)
        return 9*np.log1p(sq/9).sum() + regularization*(coefficients @ coefficients)

    # Small-angle rotation updates, log-scale and translation followed by
    # a single common block of coefficients. Reweight long residuals so
    # uncertain or inconsistent points cannot drag an entire view around.
    first = 6*n
    for step in range(iterations):
        solve_shape = bool(len(b)) and step >= min(3, iterations-1)
        size = first + (len(b) if solve_shape else 0)
        jac = np.zeros((n, len(ids), 2, size))
        e = np.zeros_like(target)
        points = local + (coef @ modes).reshape(-1, 3)
        for k in range(n):
            x, y, z = (points @ rot[k].T).T
            uv = np.stack((x, -y), axis=1)*scale[k]
            e[k] = target[k] - offset[k] - uv
            j = jac[k, :, :, 6*k:6*k+6]
            j[:, 0, 1] = z*scale[k]
            j[:, 0, 2] = -y*scale[k]
            j[:, 1, 0] = z*scale[k]
            j[:, 1, 2] = -x*scale[k]
            j[:, :, 3] = uv
            j[:, :, 4:6] = np.eye(2)
            if solve_shape:
                projected = modes.reshape(len(b), -1, 3) @ rot[k, :2].T
                jac[k, :, :, first:] = (projected * [scale[k], -scale[k]]).transpose(1, 2, 0)
        active = e[mask]
        weights = 1/np.hypot(sigma[mask], np.hypot(*active.T)/3.)
        a = (jac[mask]*weights[:, None, None]).reshape(-1, size)
        rhs = a.T @ (active*weights[:, None]).ravel()
        h = a.T @ a
        if solve_shape:
            h[first:, first:] += np.eye(len(b))*regularization
            rhs[first:] -= regularization*coef
        # Balance camera and shape columns so physical units do not set
        # the damping. Backtrack simultaneous updates that increase loss.
        diagonal = np.sqrt(np.maximum(h.diagonal(), 1.e-24))
        system = (h/diagonal[:, None])/diagonal[None, :]
        delta = np.linalg.solve(system + np.eye(size)*1.e-9, rhs/diagonal)/diagonal
        current = objective(e, coef)
        for _ in range(12):
            camera = delta[:first].reshape(n, 6)
            new_rot = Rotation.from_rotvec(camera[:, :3]).as_matrix() @ rot
            new_scale = scale*np.exp(np.clip(camera[:, 3], -.7, .7))
            new_offset = offset + camera[:, 4:6]
            new_coef = coef + delta[first:] if solve_shape else coef
            candidate = local + (new_coef @ modes).reshape(-1, 3)
            uv = (candidate @ new_rot[:, :2].transpose(0, 2, 1))*new_scale[:, None, None]*[1, -1]
            loss = objective(target - new_offset[:, None, :] - uv, new_coef)
            if loss <= current:
                rot, scale, offset, coef = new_rot, new_scale, new_offset, new_coef
                break
            delta *= .5
        if (solve_shape or not len(b)) and current-loss <= 1.e-12*(1.+current):
            break
    verts = v + np.tensordot(coef, b, axes=(0, 0))
    translation = offset - (rot[:, :2] @ origin)*scale[:, None]*[1, -1]
    projected = (verts[ids] @ rot[:, :2].transpose(0, 2, 1))*scale[:, None, None]*[1, -1]
    if not all(np.isfinite(a).all() for a in (coef, verts, rot, scale, translation, projected)):
        raise ValueError("Nonfinite result, check input extent, uncertainty and yaw")
    return Registration(coef, verts, rot, scale, translation,
                        projected + translation[:, None, :] - target)


def fit_archive(source, destination, *, regularization=1., sigma_floor=1., iterations=20):
    """Fit numeric NPZ data without a detector, export shape, cameras and per-point errors."""
    from pathlib import Path

    with np.load(source, allow_pickle=False) as data:
        missing = {"template", "xy", "sigma", "vertex", "yaw"} - set(data.files)
        if missing:
            raise ValueError("Missing arrays: " + ", ".join(sorted(missing)))
        points, sigmas, vertex = data["xy"], data["sigma"], data["vertex"]
        if points.ndim != 3 or points.shape[-1] != 2 or points.shape[:2] != sigmas.shape:
            raise ValueError("Expected xy (views, points, 2) and sigma (views, points)")
        observations = [Landmarks(p, s, vertex) for p, s in zip(points, sigmas)]
        mask = data.get("visible", np.ones(sigmas.shape, bool))
        result = register(data["template"], data.get("basis"), observations, yaw=data["yaw"], visible=mask,
                          regularization=regularization, sigma_floor=sigma_floor, iterations=iterations)
    errors = np.linalg.norm(result.residuals, axis=-1)
    p50, p90 = np.array([np.percentile(row[use], [50, 90]) for row, use in zip(errors, mask)]).T
    with Path(destination).open("xb") as file:
        np.savez_compressed(file, **vars(result), vertex=vertex, visible=mask,
                            median_px=p50, p90_px=p90)
    return [dict(used=int(keep.sum()), median_px=float(a), p90_px=float(b))
            for keep, a, b in zip(mask, p50, p90)]


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="NPZ with template, xy, sigma, vertex, yaw and optional basis and visible")
    parser.add_argument("destination", help="new NPZ containing the fitted mesh, cameras and residuals")
    parser.add_argument("--regularization", type=float, default=1.)
    parser.add_argument("--sigma-floor", type=float, default=1.)
    parser.add_argument("--iterations", type=int, default=20)
    try:
        print(json.dumps(fit_archive(**vars(parser.parse_args())), indent=2))
    except (ValueError, OSError, ImportError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
