"""Checks helpers make on the numbers they are given. A refusal names the value, what it needs and what it got."""
from __future__ import annotations

import math
from numbers import Integral, Real
from reprlib import repr as shown

import numpy as np


def reals(value, label: str, shape: tuple[int | None, ...] | None = None) -> np.ndarray:
    """`value` as float64, when it holds finite real numbers in `shape`. None in the shape is any length above zero.

    The result can share memory with `value`. Copy it before writing to it.
    """
    wanted = ""
    if shape is not None:
        wanted = f" of shape ({', '.join('n' if k is None else str(k) for k in shape)}{',' if len(shape) == 1 else ''})"
    try:
        raw = np.asarray(value)
    except ValueError:  # rows of different lengths
        raise ValueError(f"{label} needs an array{wanted}, got rows of different lengths") from None
    if raw.dtype.kind not in "fiu":  # complex numbers, booleans and text would convert without a word
        raise ValueError(f"{label} needs real numbers, got {shown(value)}")
    if not raw.size or shape is not None and (
            raw.ndim != len(shape) or any(k is not None and k != n for k, n in zip(shape, raw.shape))):
        raise ValueError(f"{label} needs an array{wanted or ' with values'}, got shape {raw.shape}")
    out = raw.astype(np.float64, copy=False)
    if not np.isfinite(out).all():
        where = np.argwhere(~np.isfinite(out))[0]
        raise ValueError(f"{label} must be finite, got {out[tuple(where)]} at index {[int(i) for i in where]}")
    return out


def real(value, label: str, *, least: float | None = None, above: float | None = None,
         most: float | None = None, below: float | None = None) -> float:
    """One finite real number within the bounds given. `least` and `most` are allowed themselves, `above` and
    `below` are not."""
    bounds = [text for limit, text in ((least, f"{least} or more"), (above, f"above {above}"),
                                       (most, f"at most {most}"), (below, f"below {below}")) if limit is not None]
    if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
            or least is not None and value < least or above is not None and value <= above
            or most is not None and value > most or below is not None and value >= below):
        raise ValueError(f"{label} must be a finite number{', ' + ' and '.join(bounds) if bounds else ''}, "
                         f"got {shown(value)}")
    return float(value)


def whole(value, label: str, least: int, most: int | None = None) -> int:
    """One whole number, `least` or more, and `most` or less where that is given."""
    if (isinstance(value, bool) or not isinstance(value, Integral) or value < least
            or most is not None and value > most):
        raise ValueError(f"{label} must be a whole number, "
                         f"{f'{least} or more' if most is None else f'from {least} to {most}'}, got {shown(value)}")
    return int(value)


def _array(value, label: str) -> np.ndarray:
    try:
        return np.asarray(value)
    except ValueError:
        raise ValueError(f"{label} has rows of different lengths") from None


def flags(value, label: str, shape: tuple[int, ...]) -> np.ndarray:
    """An array of True and False in `shape`. Numbers are refused: a list of indices would pass for a mask."""
    mask = _array(value, label)
    if mask.dtype.kind != "b" or mask.shape != shape:
        raise ValueError(f"{label} needs True or False values of shape {shape}, got shape {mask.shape} of {mask.dtype}")
    return mask


def triples(value, label: str, count: int, *, loose: bool = False) -> np.ndarray:
    """Triangles, as rows of three indices into `count` vertices. `loose` also takes no rows,
    and rows that use a vertex twice."""
    faces = _array(value, label)
    if faces.dtype.kind not in "iu" or faces.ndim != 2 or faces.shape[1] != 3 or not (loose or len(faces)):
        raise ValueError(f"{label} needs rows of three whole vertex numbers, got shape {faces.shape} of {faces.dtype}")
    outside = np.argwhere((faces < 0) | (faces >= count))
    if len(outside):
        row, corner = outside[0]
        raise ValueError(f"{label} row {row} uses vertex {faces[row, corner]}, and there are {count} vertices")
    faces = faces.astype(np.intp, copy=False)
    twice = np.flatnonzero((faces == np.roll(faces, 1, axis=1)).any(axis=1))
    if len(twice) and not loose:
        raise ValueError(f"{label} row {twice[0]} uses one vertex twice, {faces[twice[0]].tolist()}. Leave it out")
    return faces
