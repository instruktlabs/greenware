"""Validation shared by the author API and the parts-record reader. No drawing dependencies."""

from __future__ import annotations

import math
import re
from numbers import Integral, Real


def scene_target_spec(*, draw_calls=None, triangles=None, warn=()) -> dict:
    """A scene's own targets: the most it may draw, whole. `warn` names those of them a miss only warns of."""
    spec = {}
    for name, value in (("draw_calls", draw_calls), ("triangles", triangles)):
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a whole number, 0 or more, not {value!r}")
            spec[name] = int(value)
    if not spec:
        raise ValueError("a scene's targets() needs draw_calls=, triangles= or both")
    warnings = [warn] if isinstance(warn, str) else warn
    if not isinstance(warnings, (list, tuple)) or any(not isinstance(w, str) or w not in spec for w in warnings):
        raise ValueError("warn must name targets supplied in the same call: draw_calls, triangles or both")
    if warnings:
        spec["warn"] = list(dict.fromkeys(warnings))
    return spec


def cover_by_level(given: dict) -> dict[str, float]:
    """A cover target by far level, as the record keeps it: {"1": 0.1, "2": 0.3}. A far level not named is not judged for cover."""
    if not given:
        raise ValueError("cover_by_band by level needs at least one far level, as in {1: 0.10, 2: 0.30}; or give one "
                         "share for every far level")
    out: dict[str, float] = {}
    for level, share in given.items():
        if isinstance(level, str) and re.fullmatch(r"0|[1-9][0-9]*", level):
            level = int(level)
        if not isinstance(level, Integral) or isinstance(level, bool) or level < 0:
            raise ValueError(f"cover_by_band names far levels from 1, as in {{1: 0.10, 2: 0.30}}, not {level!r}")
        if level == 0:
            raise ValueError("cover_by_band cannot name level 0: level 0 is the reference the far levels are judged "
                             "against; name far levels from 1")
        if isinstance(share, bool) or not isinstance(share, Real) or not math.isfinite(share) or share < 0:
            raise ValueError(f"cover_by_band for level {level} must be a finite, non-negative number, not {share!r}")
        if str(level) in out:
            raise ValueError(f"two cover targets name level {level}; give each far level once")
        out[str(level)] = float(share)
    return dict(sorted(out.items(), key=lambda pair: int(pair[0])))


def cover_limit(spec: dict | None, level: int) -> float | None:
    """A far level's own cover target: the one share for every far level, or its share by level; None when the
    program sets no cover target or its target by level does not name this level."""
    given = (spec or {}).get("cover_by_band")
    if isinstance(given, dict):
        return given.get(str(level))
    return given


def target_spec(*, cover_by_band=None, triangles=None, max_gap_m=None, closed=None, palette=None,
                texels_per_metre=None, warn=()) -> dict:
    spec = {}
    if palette is not None:
        if palette is not True:
            raise ValueError("use palette=True to enforce the palette, or leave the target out to warn")
        spec["palette"] = True
    if texels_per_metre is not None:
        band = texels_per_metre
        if (not isinstance(band, (tuple, list)) or len(band) != 2
                or any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v <= 0 for v in band)
                or band[0] > band[1]):
            raise ValueError("texels_per_metre needs a positive (lowest, highest) band, such as (220, 280)")
        spec["texels_per_metre"] = list(map(float, band))
    if isinstance(cover_by_band, dict):
        spec["cover_by_band"] = cover_by_level(cover_by_band)
        cover_by_band = None
    for name, value in (("cover_by_band", cover_by_band), ("max_gap_m", max_gap_m)):
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite, non-negative number")
            spec[name] = float(value)
    if triangles is not None:
        if not isinstance(triangles, dict) or not triangles:
            raise ValueError("triangles must map each level to its triangle budget")
        budgets = {}
        for level, limit in triangles.items():
            if isinstance(level, str) and re.fullmatch(r"0|[1-9][0-9]*", level):
                level = int(level)
            if (
                not isinstance(level, Integral)
                or isinstance(level, bool)
                or level < 0
                or not isinstance(limit, Integral)
                or isinstance(limit, bool)
                or limit < 0
            ):
                raise ValueError("triangle budgets and levels must be non-negative whole numbers")
            if str(level) in budgets:
                raise ValueError(f"two triangle budgets name level {level}")
            budgets[str(level)] = int(limit)
        spec["triangles"] = budgets
    if closed is not None:
        groups = [closed] if isinstance(closed, str) else closed
        if (
            not isinstance(groups, (list, tuple))
            or any(not isinstance(g, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", g) for g in groups)
        ):
            raise ValueError("closed takes the name of a group, or a list of group names")
        if groups:
            spec["closed"] = list(dict.fromkeys(groups))
    if not spec:
        raise ValueError("targets() needs a triangle budget, cover tolerance, maximum gap, closed group, "
                         "palette or texels_per_metre band")
    warnings = [warn] if isinstance(warn, str) else warn
    if not isinstance(warnings, (list, tuple)) or any(not isinstance(w, str) or w not in spec for w in warnings):
        raise ValueError("warn must name targets supplied in the same call")
    if warnings:
        spec["warn"] = list(dict.fromkeys(warnings))
    return spec
