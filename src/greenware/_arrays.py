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
         below: float | None = None) -> float:
    """One finite real number within the bounds given. `least` is allowed itself, `above` and `below` are not."""
    bounds = [text for limit, text in ((least, f"{least} or more"), (above, f"above {above}"),
                                       (below, f"below {below}")) if limit is not None]
    if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
            or least is not None and value < least or above is not None and value <= above
            or below is not None and value >= below):
        raise ValueError(f"{label} must be a finite number{', ' + ' and '.join(bounds) if bounds else ''}, "
                         f"got {shown(value)}")
    return float(value)


def whole(value, label: str, least: int) -> int:
    """One whole number, `least` or more."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < least:
        raise ValueError(f"{label} must be a whole number, {least} or more, got {shown(value)}")
    return int(value)
