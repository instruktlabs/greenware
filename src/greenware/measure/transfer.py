"""Local 2D thin plate splines and confidence-masked texture transfer."""
from dataclasses import dataclass

import numpy as np

from .landmarks import _count, _positive, _real
from .vision import _opencv


def _points(xy):
    points = _real(xy)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points):
        raise ValueError("Expected nonempty (N, 2) points")
    return points


def _r2(x, y):
    dx = x[:, None, 0] - y[:, 0]
    dy = x[:, None, 1] - y[:, 1]
    return dx*dx + dy*dy


def _kernel(squared):
    # U(r) = r² log r with U(0) = 0.
    return .5*squared*np.log(np.maximum(squared, 1.e-300))


def _normalize(points, weights):
    center = np.average(points, weights=weights, axis=0)
    x = points-center
    scale = np.sqrt(np.average(np.sum(x*x, axis=1), weights=weights))
    if not _positive(scale) or np.linalg.matrix_rank(x) < 2:
        raise ValueError("Need non-collinear anchors in both coordinate systems")
    return x/scale, center, scale


def _chunk(request, anchors):
    if not _count(request):
        raise ValueError("Expected positive integer chunk size")
    return min(request, 16384, max(1, 262144//anchors))


@dataclass(frozen=True)
class ThinPlateSpline:
    centers: np.ndarray
    origin: np.ndarray
    scale: float
    target_origin: np.ndarray
    target_scale: float
    radial: np.ndarray
    affine: np.ndarray
    weights: np.ndarray
    residuals: np.ndarray
    radius: float

    def project(self, xy, *, chunk=4096):
        """Map N x 2 coordinates. This low-level function allows extrapolation."""
        xy = _points(xy)
        step = _chunk(chunk, len(self.centers))
        result = np.empty_like(xy)
        for i in range(0, len(xy), step):
            x = (xy[i:i+step]-self.origin)/self.scale
            k = _kernel(_r2(x, self.centers))
            y = self.affine[0] + x @ self.affine[1:] + k @ self.radial
            result[i:i+step] = y*self.target_scale + self.target_origin
        return result

    def _evaluate(self, xy, radius, hull):
        """Map one bounded block and return analytic determinant and local support."""
        x = (xy-self.origin)/self.scale
        r2 = _r2(x, self.centers)
        log = np.log(np.maximum(r2, 1.e-300))
        y = self.affine[0] + x @ self.affine[1:] + (.5*r2*log) @ self.radial
        log += 1
        dx = self.affine[1] + ((x[:, None, 0]-self.centers[:, 0])*log) @ self.radial
        dy = self.affine[2] + ((x[:, None, 1]-self.centers[:, 1])*log) @ self.radial
        det = dx[:, 0]*dy[:, 1]-dx[:, 1]*dy[:, 0]
        # Maximum supported confidence, fading to zero at the chosen radius.
        d = np.sqrt(r2) * (self.scale/radius)
        np.minimum(d, 1., out=d)
        support = np.max((1-d)**2*(1+2*d)*self.weights[self.weights > 0], axis=1)
        # A nearby point alone cannot justify painting outside the observed hull.
        sides, offsets = hull
        inside = (x @ sides.T >= offsets - 1.e-6).all(axis=1)
        support[~inside] = 0
        return y*self.target_scale + self.target_origin, det, support

    def _hull(self, cv):
        # Suppress outliers when estimating coverage, not just when fitting.
        w = self.weights[self.weights > 0]
        xy = self.centers[w >= .05*w.max()].astype(np.float32)
        if len(xy) < 3:
            raise ValueError("Need three reliable anchors for local texture support")
        p = cv.convexHull(xy, clockwise=False).reshape(-1, 2).astype(float)
        if len(p) < 3:
            raise ValueError("Reliable anchors need area for local texture support")
        edge = np.roll(p, -1, axis=0)-p
        sides = np.column_stack((-edge[:, 1], edge[:, 0]))
        sides /= np.linalg.norm(sides, axis=1, keepdims=True)
        return sides, np.sum(sides*p, axis=1)

    def summary(self):
        active = self.weights > 0
        e = np.linalg.norm(self.residuals[active], axis=1)
        return dict(used=int(active.sum()), median_px=float(np.median(e)),
                    p90_px=float(np.percentile(e, 90)), max_px=float(e.max()))


def fit_tps(source, target, *, confidence=None, smoothing=.001, iterations=4):
    """Fit a regularized, robust 2D map between matched points.

    Zero confidence excludes a pair. Positive confidences in (0,1] set the
    initial precision. Coordinates in each space use a common scale for both
    axes. The smoothing parameter therefore has no pixel or UV units.
    """
    x, y = _points(source), _points(target)
    w = np.ones(len(x)) if confidence is None else _real(confidence)
    if x.shape != y.shape or w.shape != (len(x),) or (w < 0).any() or (w > 1).any():
        raise ValueError("Need paired (N, 2) points with confidence in [0, 1]")
    if not _positive(smoothing) or not _count(iterations):
        raise ValueError("Expected positive smoothing and a positive integer iteration count")
    keep = w > 0
    n = int(keep.sum())
    if not 3 <= n <= 2048:
        raise ValueError("Select 3 to 2048 supported anchors for a sparse fit")
    prior = w[keep]
    u, origin, scale = _normalize(x[keep], prior)
    v, center, target_scale = _normalize(y[keep], prior)
    r2 = _r2(u, u)
    k = _kernel(r2)
    p = np.column_stack((np.ones(n), u))
    system = np.block([[k, p], [p.T, np.zeros((3, 3))]])
    rhs = np.vstack((v, np.zeros((3, 2))))
    diagonal = np.arange(n)
    effective = prior.copy()
    # A grossly misplaced anchor can spoil the neighbors' leave-one-out errors
    # on very small sets. A robust affine warm start isolates obvious failures.
    if iterations > 1 and n >= 6:
        for _ in range(3):
            start = np.linalg.lstsq(p*np.sqrt(effective[:, None]),
                                    v*np.sqrt(effective[:, None]), rcond=None)[0]
            error = np.linalg.norm(p @ start-v, axis=1)
            cutoff = max(.025, 4*np.median(error))
            effective = prior / (1 + (error/cutoff)**4)
    for step in range(iterations):
        system[diagonal, diagonal] = smoothing / effective
        if step+1 == iterations or n < 5:
            coeff = np.linalg.solve(system, rhs)
            break
        # The diagonal of the constrained kernel inverse gives leave-one-out
        # errors without separately fitting N alternate splines. An anchor
        # interpolating its own bad measurement cannot hide behind a tiny error.
        inverse = np.linalg.inv(system)
        coeff = inverse @ rhs
        influence = np.maximum(np.diag(inverse)[:n], 1.e-12)
        loo = np.linalg.norm(coeff[:n], axis=1)/influence
        cutoff = max(.005, 3*np.median(loo))
        updated = prior / (1 + (loo/cutoff)**4)
        if np.allclose(updated, effective, atol=1.e-7):
            break
        effective = updated
    if not np.isfinite(coeff).all():
        raise ValueError("Unstable TPS fit, check anchor spacing and smoothing")
    weights = np.zeros(len(w))
    weights[keep] = effective
    r2[r2 < 1.e-20] = np.inf
    radius = 3*scale*np.median(np.sqrt(r2.min(axis=1)))
    residuals = np.empty_like(x)
    model = ThinPlateSpline(u, origin, scale, center, target_scale, coeff[:n], coeff[n:],
                            weights, residuals, float(radius))
    residuals[:] = model.project(x)-y
    return model


@dataclass(frozen=True)
class TextureTransfer:
    image: np.ndarray
    confidence: np.ndarray
    diagnostics: dict


def _mask(data, shape):
    a = np.asarray(data)
    if a.shape != shape:
        raise ValueError("Mask must match the image height and width")
    if a.dtype == np.uint8:
        return a.astype(np.float32)/255
    if a.dtype.kind not in "bf" or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError("Expected a Boolean, uint8 or [0, 1] float mask")
    return a.astype(np.float32)


def transfer_texture(source_image, size, uv_to_screen, screen_to_source, *, uv_mask=None,
                     source_mask=None, v_flip=False, uv_radius=None, screen_radius=None,
                     orientation=(1, 1), chunk=4096):
    """Sample the source into bind UV texels. Always composite with confidence.

    size is (width, height). By default v=0 is the top of the output. Provide
    one mask per visible, non-overlapping chart. Orientation signs are for the
    fitted maps themselves, independent of the output image row convention.
    """
    cv = _opencv()
    a, b = uv_to_screen, screen_to_source
    if not all(isinstance(m, ThinPlateSpline) for m in (a, b)):
        raise ValueError("Supply two fit_tps maps")
    if not isinstance(size, (list, tuple)) or len(size) != 2 or not all(map(_count, size)):
        raise ValueError("Expected positive (width, height)")
    if (not isinstance(orientation, (tuple, list)) or len(orientation) != 2 or
            any(sign not in (-1, 1) for sign in orientation)):
        raise ValueError("Choose expected determinant signs (1 or -1) for both maps")
    width, height = map(int, size)
    src = np.asarray(source_image)
    if (src.ndim not in (2, 3) or (src.ndim == 3 and src.shape[2] not in (3, 4)) or not src.size
            or max(src.shape[:2]) >= 32767 or src.dtype not in (np.uint8, np.uint16, np.float32, np.float64)
            or not np.isfinite(src).all()):
        raise ValueError("Expected finite grayscale, RGB or RGBA input under 32767 pixels per side")
    ra = a.radius if uv_radius is None else uv_radius
    rb = b.radius if screen_radius is None else screen_radius
    if not _positive(ra) or not _positive(rb):
        raise ValueError("Expected positive finite support radii")
    step = _chunk(chunk, max(len(a.centers), len(b.centers)))
    hull_a, hull_b = a._hull(cv), b._hull(cv)
    keep = None if uv_mask is None else _mask(uv_mask, (height, width)).reshape(-1)
    mask = None if source_mask is None else _mask(source_mask, src.shape[:2])
    colors = src
    if mask is not None:
        colors = src * (mask if src.ndim == 2 else mask[:, :, None])
    out = np.zeros((height*width, *src.shape[2:]), src.dtype)
    confidence = np.zeros(len(out), np.float32)
    stats = dict(uv=a.summary(), screen=b.summary(), evaluated=0, uv_foldovers=0, screen_foldovers=0,
                 unsupported=0, out_of_frame=0, masked_source=0, painted=0)
    for start in range(0, len(out), step):
        ids = np.arange(start, min(len(out), start+step))
        if keep is not None:
            ids = ids[keep[ids] > 0]
            if not len(ids):
                continue
        stats["evaluated"] += len(ids)
        uv = (np.column_stack((ids % width, ids // width))+.5)/[width, height]
        if v_flip:
            uv[:, 1] = 1-uv[:, 1]
        screen, det, wa = a._evaluate(uv, ra, hull_a)
        stats["unsupported"] += int((wa == 0).sum())
        stats["uv_foldovers"] += int(((wa > 0) & (det*orientation[0] <= 1.e-8)).sum())
        chosen = (wa > 0) & (det*orientation[0] > 1.e-8)
        if not chosen.any():
            continue
        ids, wa = ids[chosen], wa[chosen]
        src_xy, det, wb = b._evaluate(screen[chosen], rb, hull_b)
        stats["unsupported"] += int((wb == 0).sum())
        stats["screen_foldovers"] += int(((wb > 0) & (det*orientation[1] <= 1.e-8)).sum())
        chosen = (wb > 0) & (det*orientation[1] > 1.e-8)
        # Retain exact edge pixels after floating point round-off in the two splines.
        framed = ((src_xy >= -1.e-7) & (src_xy <= np.array(src.shape[1::-1])-1+1.e-7)).all(axis=1)
        stats["out_of_frame"] += int((chosen & ~framed).sum())
        chosen &= framed
        if not chosen.any():
            continue
        ids, strength = ids[chosen], wa[chosen]*wb[chosen]
        if keep is not None:
            strength *= keep[ids]
        coords = src_xy[chosen]
        nearest = np.rint(coords)
        coords = np.where(np.abs(coords-nearest) < 1.e-7, nearest, coords).astype(np.float32)[:, None, :]
        samples = cv.remap(colors, coords, None, cv.INTER_LINEAR)[:, 0]
        if mask is not None:
            coverage = cv.remap(mask, coords, None, cv.INTER_LINEAR)[:, 0]
            good = coverage > 1.e-6
            stats["masked_source"] += int((~good).sum())
            ids, strength = ids[good], strength[good]*coverage[good]
            normalizer = coverage[good] if src.ndim == 2 else coverage[good, None]
            samples = samples[good]/normalizer
            if src.dtype.kind == "u":
                samples = np.clip(np.rint(samples), 0, np.iinfo(src.dtype).max)
        out[ids] = samples
        confidence[ids] = strength
        stats["painted"] += len(ids)
    return TextureTransfer(out.reshape(height, width, *src.shape[2:]),
                           confidence.reshape(height, width), stats)
