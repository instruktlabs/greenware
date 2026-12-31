"""Experimental: line one flat picture up with another from points marked in both."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenware.errors import Fault
from greenware.measure._pictures import opencv, positive, real, weights_for

_STEPS = 200


@dataclass(frozen=True)
class Similarity:
    """A move, a turn and one scale from source pixels to target pixels: target = matrix @ (x, y, 1).

    `residuals` are fitted less measured target pixels, one row for each point given. `weights` are how much each point
    counted in the end: its confidence, lowered by how far off it is.
    """

    matrix: np.ndarray
    residuals: np.ndarray
    weights: np.ndarray

    @property
    def scale(self) -> float:
        return float(np.hypot(*self.matrix[:, 0]))

    def project(self, points) -> np.ndarray:
        """Where source points land in the target picture."""
        return real(points, "points", 2) @ self.matrix[:, :2].T + self.matrix[:, 2]

    def warp(self, image, size, *, nearest: bool = False) -> np.ndarray:
        """The source picture redrawn in the target's place, `size` being the target's (width, height). Outside the source
        it is 0. `nearest` copies pixels unblended, for a mask or a picture of IDs."""
        image = np.asarray(image)
        if image.dtype not in (np.uint8, np.uint16, np.float32) or image.ndim not in (2, 3) or image.shape[2:] not in ((), (3,)):
            raise Fault("the image is not a grey or RGB picture", "give an array of (height, width) or (height, width, 3) "
                        "in uint8, uint16 or float32. Redraw transparency as a grey picture of its own")
        if not (isinstance(size, (tuple, list)) and len(size) == 2 and all(isinstance(n, (int, np.integer)) for n in size)):
            raise Fault("size is not a picture's size", "give (width, height) in whole pixels")
        if not all(0 < n < 32_767 for n in (*image.shape[:2], *size)):
            raise Fault("both pictures must be 1 to 32,766 pixels on each side", "cut out the part you need")
        cv = opencv()
        # Points here are measured from the picture's corner. OpenCV counts from the first pixel's centre, half a pixel in.
        matrix = self.matrix.copy()
        matrix[:, 2] += matrix[:, :2] @ [0.5, 0.5] - 0.5
        return cv.warpAffine(image, matrix, tuple(map(int, size)), flags=cv.INTER_NEAREST if nearest else cv.INTER_LINEAR)


def similarity(source, target, *, confidence=None, soft_px: float = 3.0) -> Similarity:
    """Experimental: find the move, turn and scale that best lay marked points of one picture over another's.

    It corrects no perspective and never mirrors or bends. Use it for two pictures of one flat thing seen square on.

    Args:
        source, target: (N, 2) the same points in both pictures, in pixels from the top left corner, x right and y down.
            Two are enough for an answer, and more let the residuals show a wrong one.
        confidence: a weight of 0 or more for each point. A point at 0 does not count, and its residual tests the fit.
        soft_px: a point further off than about this many target pixels counts for less and less.
    """
    source, target = real(source, "source", 2), real(target, "target", 2)
    if not positive(soft_px):
        raise Fault("soft_px is not a positive number", "give a distance in pixels, such as 3")
    weights = weights_for(confidence, source, target, 2)
    share = weights / weights.max()
    # The best move, turn and scale for fixed weights have a closed form. The weights then follow from the errors. The
    # cost has one lowest point, so where this starts does not matter.
    matrix, residuals = _best(source, target, share)
    for _ in range(_STEPS):
        last = matrix
        matrix, residuals = _best(source, target, share * soft_px / np.hypot(np.linalg.norm(residuals, axis=1), soft_px))
        if np.allclose(matrix, last, rtol=1e-12, atol=1e-10):
            break
    return Similarity(matrix, residuals, weights * soft_px / np.hypot(np.linalg.norm(residuals, axis=1), soft_px))


def _best(source, target, share) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.average(source, weights=share, axis=0), np.average(target, weights=share, axis=0)
    p, q = source - a, target - b
    reach, aim = share @ (p ** 2).sum(axis=1), share @ (q ** 2).sum(axis=1)
    if reach <= 0 or aim <= 0:
        raise Fault("the points that count all lie at one place in a picture", "mark points that are well apart")
    cos = share @ (p * q).sum(axis=1) / reach
    sin = share @ (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]) / reach
    if np.hypot(cos, sin) < 1e-6 * np.sqrt(aim / reach):
        raise Fault("no turn and scale lays these points over the others",
                    "check that each row names the same point in both lists, and that neither picture is mirrored")
    turn = np.array([[cos, -sin], [sin, cos]])
    return np.column_stack([turn, b - turn @ a]), p @ turn.T - q
