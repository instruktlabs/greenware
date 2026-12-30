"""Local image landmark registration. Model runtimes and weights are optional."""
from dataclasses import dataclass
import json
from numbers import Integral, Real
from pathlib import Path

import numpy as np


def _positive(number):
    return isinstance(number, Real) and not isinstance(number, bool) and 0 < number < float("inf")


def _count(number):
    return isinstance(number, Integral) and not isinstance(number, bool) and number > 0


def _real(data):
    a = np.asarray(data)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("Expected finite real numbers")
    return a.astype(float, copy=False)


@dataclass(frozen=True)
class Landmarks:
    """Image points, per-point radial uncertainty scale and corresponding vertex IDs.

    Sigma is in the same units as the coordinates. Occluded predictions still need
    a visibility mask. An index is meaningful only on the model's own topology.
    """

    xy: np.ndarray
    sigma: np.ndarray
    vertex: np.ndarray

    def __post_init__(self):
        xy = _real(self.xy)
        sigma = _real(self.sigma)
        vertex = np.asarray(self.vertex)
        if (xy.ndim != 2 or xy.shape[1] != 2 or not xy.size or
                sigma.shape != xy.shape[:1] or vertex.shape != sigma.shape or
                len(np.unique(vertex)) != len(vertex) or
                (sigma < 0).any() or vertex.dtype.kind not in 'iu' or (vertex < 0).any()):
            raise ValueError("Expected finite (N, 2) points, nonnegative (N,) sigmas and unique vertex indices")
        for name, value in (("xy", xy), ("sigma", sigma), ("vertex", vertex)):
            data = value.copy()
            data.flags.writeable = False
            object.__setattr__(self, name, data)

    def aligned(self, start, end):
        """Center two anchors and place them on the x axis at -0.5 and 0.5.

        This removes pixel scale, roll and translation. It cannot undo a viewpoint
        change, perspective distortion, expression or foreshortening.
        """
        anchors = _real([start, end])
        if anchors.shape != (2, 2) or not np.isfinite(anchors).all():
            raise ValueError("Expected two finite 2D anchors")
        u, v = anchors[1] - anchors[0]
        length = np.hypot(u, v)
        if length < 1e-9:
            raise ValueError("Anchors must be distinct")
        basis = np.array([[u, -v], [v, u]]) / length
        return Landmarks((self.xy - anchors.mean(axis=0)) @ basis / length,
                         self.sigma / length, self.vertex)


def local_glr(model, metadata, *, threads=2):
    """Load a local GLR v4 LiteRT image signature once and reuse it across views.

    The returned callable accepts RGB bytes and an explicit (cx, cy, side) square
    in original image pixels including context. The model is never downloaded.
    """
    if not _count(threads):
        raise ValueError("Expected a positive thread count")
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError as exc:
        raise ImportError("For GLR install ai-edge-litert in a compatible authoring environment") from exc
    from .vision import _opencv

    cv = _opencv()
    spec = json.loads(Path(metadata).read_text(encoding='utf-8'))
    try:
        name = spec["default_signature"]
        signature, = (s for s in spec["signatures"] if s["signature_name"] == name)
        task, = (t["landmarks"] for t in signature["tasks"] if 'landmarks' in t)
        vertices = np.asarray(task["landmark_indices"])
        if (vertices.ndim != 1 or vertices.dtype.kind not in "iu" or not vertices.size or
                (vertices < 0).any() or np.unique(vertices).size != vertices.size or
                not all(isinstance(k, str) and k for k in
                        (name, task["image_key"], task["coordinates_key"], task["variances_key"]))):
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Expected one GLR landmark task and unique nonnegative vertex indices") from exc
    interpreter = Interpreter(model_path=str(model), num_threads=threads)
    image, = interpreter.get_input_details()
    batch, h, w, channels = map(int, image["shape"])
    if image["dtype"] != np.uint8 or batch != 1 or w != h or w <= 0 or channels != 3:
        raise ValueError("Expected a square RGB uint8 GLR signature")
    info = interpreter.get_signature_list().get(name)
    if (not info or info["inputs"] != [task["image_key"]] or
            not {task["coordinates_key"], task["variances_key"]}.issubset(info["outputs"])):
        raise ValueError("GLR model signature and landmark metadata disagree")
    run = interpreter.get_signature_runner(name)

    def predict(rgb, crop):
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ValueError("Expected nonempty RGB uint8 image")
        square = _real(crop)
        if square.shape != (3,) or not np.isfinite(square).all() or square[2] <= 0:
            raise ValueError("Expected finite crop center and positive side in pixels")
        side = square[2]
        corner = square[:2] - side / 2
        if (corner >= rgb.shape[1::-1]).any() or (corner + side <= 0).any():
            raise ValueError("Crop misses image")
        transform = np.column_stack((np.eye(2), -corner)) * (w / side)
        patch = cv.warpAffine(rgb, transform, (w, w), flags=cv.INTER_LINEAR)
        raw = run(**{task["image_key"]: patch[None]})
        xy = _real(raw[task["coordinates_key"]])
        var = _real(raw[task["variances_key"]])
        if var.ndim == 2:
            var = var[..., None]
        if (xy.shape != (1, len(vertices), 2) or var.shape != (1, len(vertices), 1) or
                (var < 0).any()):
            raise ValueError("GLR predictions and metadata disagree or variances are invalid")
        return Landmarks(corner + xy[0] * (side / w),
                         np.sqrt(var[0, :, 0]) * (side / w), vertices)

    return predict


@dataclass(frozen=True)
class Similarity:
    """Orientation-preserving source-to-target affine matrix and residuals in target pixels."""
    matrix: np.ndarray
    residuals: np.ndarray

    @property
    def scale(self):
        return float(np.hypot(*self.matrix[:, 0]))

    def project(self, xy):
        points = _real(xy)
        if points.shape[-1:] != (2,):
            raise ValueError("Expected 2D coordinates")
        return points @ self.matrix[:, :2].T + self.matrix[:, 2]

    def warp(self, image, size, *, nearest=False):
        """Resample a source image to target (width, height). Use nearest for ID masks."""
        from .vision import _opencv

        data = np.asarray(image)
        if (data.ndim not in (2, 3) or (data.ndim == 3 and data.shape[2] not in (3, 4)) or not data.size or
                data.dtype not in (np.uint8, np.uint16, np.float32, np.float64) or
                not isinstance(size, (tuple, list)) or len(size) != 2 or not all(map(_count, size))):
            raise ValueError("Expected a grayscale, RGB or RGBA image and a positive (width, height)")
        cv = _opencv()
        return cv.warpAffine(data, self.matrix, tuple(map(int, size)),
                             flags=cv.INTER_NEAREST if nearest else cv.INTER_LINEAR)


def similarity(source: Landmarks, target: Landmarks, *, visible=None, sigma_floor=1., iterations=12):
    """Register corresponding views with isotropic scale, in-plane rotation and translation.

    Both point sets share vertex order. Mask occlusions explicitly. Propagate source
    uncertainty through the estimated scale. Robust reweighting attenuates remaining
    outliers. No mirroring, perspective correction, pose inference or local warping.
    """
    if not isinstance(source, Landmarks) or not isinstance(target, Landmarks) or not np.array_equal(
            source.vertex, target.vertex):
        raise ValueError("Expected matching Landmarks with identical vertex order")
    if not _positive(sigma_floor) or not _count(iterations):
        raise ValueError("Expected positive sigma_floor and a positive iteration count")
    mask = np.ones(len(source.xy), bool) if visible is None else np.asarray(visible)
    if mask.shape != source.sigma.shape or mask.dtype != bool or mask.sum() < 2:
        raise ValueError("Need at least two visible landmarks in a Boolean mask")
    x, y = source.xy[mask], target.xy[mask]
    sx, sy = source.sigma[mask], np.maximum(target.sigma[mask], sigma_floor)
    # Initialize from median radii so a single poor match does not set the pixel scale.
    def radius(points):
        return np.median(np.linalg.norm(points-np.median(points, axis=0), axis=1))

    rx, ry = radius(x), radius(y)
    if min(rx, ry) <= 0:
        raise ValueError("Coincident landmarks do not define a scale")
    scale, residual = ry/rx, np.zeros(len(x))
    previous = None
    for _ in range(iterations):
        sigma = np.hypot(np.hypot(sx*scale, sy), residual/3.)
        weights = (sigma.min()/sigma)**2
        weights /= weights.sum()
        a, b = weights @ x, weights @ y
        p, q = x-a, y-b
        den = weights @ np.sum(p*p, axis=1)
        if den <= 0:
            raise ValueError("Singular similarity fit")
        c = weights @ np.sum(p*q, axis=1)/den
        s = weights @ (p[:, 0]*q[:, 1]-p[:, 1]*q[:, 0])/den
        scale = np.hypot(c, s)
        if not np.isfinite(scale) or scale < 1e-12:
            raise ValueError("Landmarks do not define an orientation-preserving similarity")
        linear = np.array([[c, -s], [s, c]])
        shift = b - linear @ a
        matrix = np.column_stack((linear, shift))
        residual = np.linalg.norm(p @ linear.T - q, axis=1)
        if previous is not None and np.allclose(matrix, previous, rtol=1e-10, atol=1e-10):
            break
        previous = matrix
    return Similarity(matrix, source.xy @ linear.T + shift - target.xy)
