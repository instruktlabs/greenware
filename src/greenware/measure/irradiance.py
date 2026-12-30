"""Recover a low-frequency white diffuse response from registered matte samples."""
from dataclasses import dataclass
from numbers import Real

import numpy as np


def _real(value, field):
    data = np.asarray(value)
    if data.dtype.kind not in "ifu" or not np.isfinite(data).all():
        raise ValueError(f"Expected finite real {field}")
    return data.astype(np.float64, copy=False)


def _basis(normals, degree):
    """Real SH with unit RMS per basis function under uniform spherical sampling."""
    n = _real(normals, "normals")
    if n.ndim != 2 or n.shape[1] != 3 or not len(n):
        raise ValueError("Expected N x 3 normals")
    scale = np.max(np.abs(n), axis=1)
    if not np.all(scale > 0):
        raise ValueError("Normals must be nonzero")
    unit = n / scale[:, None]
    x, y, z = (unit / np.linalg.norm(unit, axis=1)[:, None]).T
    terms = [np.ones_like(x)]
    if degree >= 1:
        terms.extend(np.sqrt(3)*a for a in (x, y, z))
    if degree == 2:
        terms.extend([np.sqrt(15)*x*y, np.sqrt(15)*y*z, np.sqrt(5)*.5*(3*z*z-1),
                      np.sqrt(15)*x*z, np.sqrt(15)*.5*(x*x-y*y)])
    return np.column_stack(terms)


def _blocks(normals, degree):
    # A chart may have millions of texels. Keep the nine-column basis local.
    n = np.asarray(normals)
    if n.ndim != 2 or n.shape[1] != 3 or not len(n):
        raise ValueError("Expected M x 3 query normals")
    for start in range(0, len(n), 32768):
        yield _basis(n[start:start+32768], degree)


def _median(values, weights):
    order = np.argsort(values, kind="stable")
    mass = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(mass, mass[-1]*.5)]])


def _scalar(x):
    return isinstance(x, Real) and not isinstance(x, bool) and np.isfinite(float(x))


@dataclass(frozen=True)
class IrradianceFit:
    """Coefficients map unit-RMS basis values to gain including exposure and 1/pi.

    Residuals are predicted minus observed linear radiance, N x 3. The returned
    weights include confidence, eligibility and the final robust reweighting.
    """

    degree: int
    coefficients: np.ndarray
    weights: np.ndarray
    residuals: np.ndarray
    diagnostics: dict
    _inverse: np.ndarray

    def predict(self, normals):
        """Nonnegative white diffuse RGB gain for M x 3 surface normals."""
        return np.concatenate([np.maximum(basis @ self.coefficients, 0.)
                               for basis in _blocks(normals, self.degree)])

    def leverage(self, normals):
        """Relative directional extrapolation, roughly 1 for uniform coverage.

        Larger values indicate weak angular support in at least one channel.
        This is design geometry with regularization, not a confidence interval.
        """
        pieces = []
        for basis in _blocks(normals, self.degree):
            values = [np.sum((basis @ inv)*basis, axis=1) for inv in self._inverse]
            pieces.append(np.maximum.reduce(values)/basis.shape[1])
        return np.concatenate(pieces)


def fit_irradiance(normals, radiance, albedo, *, confidence=None, degree=2, regularization=.001,
                   clip=1., floor=.02, iterations=6):
    """Fit a smooth distant-light response on known diffuse patches.

    Supply nonzero N x 3 normals in a common frame, N x 3 linear RGB radiance
    and known linear diffuse albedo (N x 3 or one RGB triple). Mask invisible
    or contaminated samples with zero confidence. Rows are discarded if any
    channel clips or has albedo below floor. Use clip=None for unclipped HDR.

    Degree 0, 1 or 2 uses 1, 4 or 9 terms per channel. The constant term is
    unpenalized. Repeating measurements or uniformly rescaling confidence does
    not change regularization. iterations=1 disables robust reweighting.
    """
    if type(degree) is not int or degree not in (0, 1, 2):
        raise ValueError("Choose degree 0, 1 or 2")
    if type(iterations) is not int or not 1 <= iterations <= 32:
        raise ValueError("Choose 1 to 32 iterations")
    if (not _scalar(regularization) or not 0 <= regularization <= 1.e6
            or not _scalar(floor) or not 0 < floor <= 1
            or (clip is not None and (not _scalar(clip) or clip <= 0))):
        raise ValueError("Expected nonnegative regularization up to 1e6, floor in (0,1] and positive clip or None")

    basis = _basis(normals, degree)
    n, k = basis.shape
    rgb = _real(radiance, "linear RGB radiance")
    rho = _real(albedo, "diffuse albedo")
    if rgb.shape != (n, 3) or (rgb < 0).any():
        raise ValueError("Expected nonnegative N x 3 RGB observations")
    if rho.shape not in ((3,), (n, 3)) or (rho < 0).any() or (rho > 1).any():
        raise ValueError("Expected RGB or N x 3 albedo in [0, 1]")
    rho = np.broadcast_to(rho, rgb.shape)
    given = np.ones(n) if confidence is None else np.asarray(confidence)
    if (given.shape != (n,) or given.dtype.kind not in "biuf" or not np.isfinite(given).all()
            or (given < 0).any() or (given > 1).any()):
        raise ValueError("Expected N confidence values in [0, 1]")
    eligible = given > 0
    clipped = eligible & ((rgb >= clip).any(axis=1) if clip is not None else False)
    dim = eligible & ~clipped & (rho.min(axis=1) < floor)
    eligible &= ~(clipped | dim)
    if not eligible.any():
        raise ValueError("No eligible matte observations after masking, albedo and clipping checks")
    base = np.where(eligible, given, 0.).astype(float)
    base /= base.max()
    # Normalize each channel by its measured confidence and albedo energy.
    # Penalize curvature more strongly than first-order variation. Equal
    # penalties within each band avoid privileging any world axis.
    penalty = np.diag([0., 1., 1., 1., 4., 4., 4., 4., 4.][:k])*regularization
    coef = np.empty((k, 3))
    inverse = np.empty((3, k, k))
    ranks, conditions = [], []
    signal = max(float(rgb[eligible].max()), 1.e-100)
    observed = np.where(eligible[:, None], rgb, 0.)/signal
    # Keep a small scale floor. Otherwise regularization bias alone can
    # progressively discard valid grazing samples on a partial calibration.
    minimum_cutoff = .01*_median(observed.max(axis=1), base)
    robust = np.ones(n)
    for step in range(iterations):
        weight = base*robust
        ranks.clear()
        conditions.clear()
        for ch in range(3):
            reflectance = rho[:, ch]
            energy = weight*reflectance**2
            total = energy.sum()
            if not total > 0:
                raise ValueError("Insufficient albedo or confidence for a stable estimate")
            gram = basis.T @ (basis*(energy/total)[:, None])
            rhs = basis.T @ (weight*reflectance*observed[:, ch]/total)
            eigen = np.linalg.eigvalsh(gram)
            rank = int(np.count_nonzero(eigen > 1.e-12*eigen[-1]))
            if rank < k and not regularization:
                raise ValueError("Rank deficient lighting fit. Add directions, lower degree or use regularization")
            ranks.append(rank)
            conditions.append(float(np.sqrt(eigen[-1]/eigen[0])) if rank == k else None)
            try:
                coef[:, ch] = np.linalg.solve(gram+penalty, rhs)
                inverse[ch] = np.linalg.inv(gram+penalty)
            except np.linalg.LinAlgError as exc:
                raise ValueError("Singular lighting fit. Lower degree or increase regularization") from exc
        signed = basis @ coef
        # Keep the signed error during fitting. Clamping before scoring could
        # otherwise hide an overfit negative lobe on black shadow samples.
        error = np.abs(signed*rho-observed).max(axis=1)
        if step+1 == iterations:
            break
        cutoff = max(4.*_median(error, base), minimum_cutoff, 1.e-12)
        updated = (1.-np.minimum(1., error/cutoff)**2)**2
        if np.max(np.abs(robust[eligible]-updated[eligible])) < 1.e-6:
            break
        robust = updated

    weights = np.where(eligible, given*robust, 0.)
    probability = weight/weight.sum()
    normalized_error = np.maximum(signed, 0.)*rho-observed
    residuals = np.maximum(signed, 0.)*signal*rho-rgb
    diagnostics = dict(samples=n, degree=degree, terms=k, iterations=step+1,
                       regularization=float(regularization), masked=int(np.sum(given == 0)),
                       clipped=int(clipped.sum()), dark=int(dim.sum()), eligible=int(eligible.sum()),
                       rejected=int(np.sum(eligible & (robust == 0))),
                       used=int(np.count_nonzero(weights)),
                       effective_samples=float(1./np.sum(probability**2)),
                       rank=min(ranks), condition_by_channel=conditions,
                       weak_coverage=any(c is None or c > 30. for c in conditions),
                       negative_predictions=int(np.sum(eligible & (signed.min(axis=1) < 0))),
                       rmse=float(np.sqrt(probability @ np.mean(normalized_error**2, axis=1))*signal),
                       eligible_p95=float(np.percentile(np.abs(normalized_error[eligible]), 95)*signal))
    return IrradianceFit(degree, coef*signal, weights, residuals, diagnostics, inverse)
