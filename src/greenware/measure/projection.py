"""Orthographic silhouettes and side cover, measured from the union of projected faces."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import math
import os

import numpy as np
import shapely

BANDS = 6
BAND_HEIGHT = 0.1
STRIP_WIDTH = 1.2
YAWS = range(0, 360, 45)


def _bin(z):
    nearest = round(z)
    return float(nearest) if abs(nearest - z) < 1e-6 else z


class Strip:
    """Accumulate the integral of occupied width in each physical ten-centimetre row.

    Between two polygon vertices the width changes linearly. A long uninterrupted
    edge contributes just two events regardless of the physical height of the mesh.
    """

    def __init__(self, bottom, height):
        self.bottom = bottom
        self.count = max(1, math.ceil(_bin(height / BAND_HEIGHT)))
        self.events = defaultdict(list)

    def _add(self, start, stop, value, slope=0.0):
        if start < stop:
            self.events[start].append((value, slope))
            self.events[stop].append((-(value + (stop - start) * slope), -slope))

    def polygon(self, union, width, height):
        """Add one view's outline. All or nothing: every piece is worked out before any is added, so a view that
        GEOS fails on part way adds nothing, and can be tried again on the fine grid."""
        if width <= 0 or height <= 0:
            return
        for piece in list(self._pieces(union, width, height)):
            self._add(*piece)

    def _pieces(self, union, width, height):
        half = STRIP_WIDTH / (2 * width)
        clipped = shapely.orient_polygons(shapely.clip_by_rect(union, -half, 0.0, half, 1.0))
        for polygon in shapely.get_parts(clipped):
            if polygon.geom_type != "Polygon":
                continue
            for ring in (polygon.exterior, *polygon.interiors):
                points = np.asarray(ring.coords)
                for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
                    a, b = _bin(y0 * height / BAND_HEIGHT), _bin(y1 * height / BAND_HEIGHT)
                    if a == b:
                        continue
                    sign = 1 if a < b else -1
                    if sign < 0:
                        a, b, x0, x1 = b, a, x1, x0
                    scale = sign * width / (STRIP_WIDTH * len(YAWS))
                    x0, x1 = x0 * scale, x1 * scale
                    slope = (x1 - x0) / (b - a)
                    first, stop = math.ceil(a), math.floor(b)
                    if first > stop:
                        yield (stop, stop + 1, (b - a) * (x0 + x1) / 2)
                        continue
                    if first > a:
                        yield (first - 1, first, (first - a) * (x0 + slope * (first - a) / 2))
                    yield (first, stop, x0 + slope * (first + 0.5 - a), slope)
                    if b > stop:
                        yield (stop, stop + 1, (b - stop) * (x1 - slope * (b - stop) / 2))

    def report(self):
        def clean(v):
            return min(1.0, max(0.0, round(float(v), 12)))

        starts = sorted({0, self.count, *self.events})
        runs = []
        value = slope = 0.0
        for first, stop in zip(starts, starts[1:]):
            changes = self.events[first]
            value = math.fsum([value, *(v for v, _ in changes)])
            slope = math.fsum([slope, *(s for _, s in changes)])
            runs.append([first, stop, clean(value), clean(value + (stop - first - 1) * slope)])
            value += (stop - first) * slope
        report = dict(
            bottom_m=self.bottom,
            count=self.count,
            band_height_m=BAND_HEIGHT,
            strip_width_m=STRIP_WIDTH,
            yaws_deg=list(YAWS),
        )
        if self.count > 4096:
            report["linear_runs"] = runs  # [first row, exclusive end, first fraction, last fraction]
        else:
            report["fractions"] = [clean(v) for start, stop, a, b in runs for v in np.linspace(a, b, stop - start)]
        return report


# The grid of the second try at joining a view's triangles, as a share of the view's width and height:
# a corner moves at most half of it, so 1 nm on a 2 m view and 0.15 um on a 300 m one.
SNAP = 1e-9


def _union(projected, grid_size=None):
    """The outline of a view's triangles, joined into one shape: exactly, or with every corner rounded to a grid."""
    a = projected[:, 1] - projected[:, 0]
    b = projected[:, 2] - projected[:, 0]
    keep = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) != 0
    polygons = shapely.polygons(projected[keep])
    if grid_size is None:
        return shapely.union_all(polygons)
    return shapely.union_all(polygons, grid_size=grid_size)


def _view_pieces(projected, width, height, strip, *, strip_only=False):
    """Compute one view's band areas and strip pieces without mutating `strip` (safe for parallel threads)."""
    if strip_only and strip is not None:
        half = STRIP_WIDTH / (2 * width)
        xs = projected[:, :, 0]
        keep = (xs.max(axis=1) >= -half - 1e-6) & (xs.min(axis=1) <= half + 1e-6)
        projected = projected[keep]
        if not len(projected):
            return [0.0] * BANDS, []
    else:
        edges = np.linspace(0, 1, BANDS + 1)
        boxes = shapely.box(-1.0, edges[:-1], 1.0, edges[1:])
    for grid_size in (None, SNAP):
        try:
            union = _union(projected, grid_size)
            areas = ([0.0] * BANDS if strip_only
                     else (shapely.area(shapely.intersection(union, boxes)) * width * height).tolist())
            pieces = list(strip._pieces(union, width, height)) if strip is not None else []
            return areas, pieces
        except shapely.errors.GEOSException:
            if grid_size is not None:
                raise


def _view(projected, width, height, strip):
    """One view's area in each height band, and its outline added to the strip cover when `strip` is given.

    The first try is exact. GEOS can fail on edges that nearly lie on one another, such as the same face drawn
    twice a hair apart: in the join, where it finds two edges that cross where it found no corner, or later, in
    the overlap with the bands or the clip to the strip. Then the whole view is tried again with every corner
    rounded to the SNAP grid as it joins, which does not fail that way. Sound assets never need it, so their
    numbers do not change. If that fails too, GEOSException is raised; nothing was added to the strip.
    """
    areas, pieces = _view_pieces(projected, width, height, strip, strip_only=False)
    if strip is not None:
        for piece in pieces:
            strip._add(*piece)
    return areas


_DEFAULT_VIEW = _view


UNMEASURED = ("not measured: the triangles seen from this side could not be joined into one outline and measured, "
              "exactly or on a fine grid. The mean silhouette needs every view. "
              "Strip cover needs all eight views at zero elevation.")


def views(levels, strip_only=False):
    """All levels use one origin, one strip centre per yaw and the same band boundaries per view. `strip_only` measures
    the eight side views the strip cover reads and no silhouettes (None in their place): the strip's numbers are the
    same, for half the work. Far-level calibration and the build's summary, which shows no silhouettes, ask for it."""
    # Overlaid copies have the same projected silhouette and must contribute exactly once.
    levels = [np.unique(f.reshape(-1, 9), axis=0).reshape(-1, 3, 3) for f in levels]
    flat = [f.reshape(-1, 3) for f in levels]
    low, high = np.min([v.min(axis=0) for v in flat], axis=0), np.max([v.max(axis=0) for v in flat], axis=0)
    centre = (low + high) / 2
    local = [f - centre for f in levels]
    strips = [Strip(float(low[2]), float(high[2] - low[2])) for _ in levels]
    reports = [[] for _ in levels]
    failed = [[] for _ in levels]
    total_tris = sum(len(f) for f in levels)
    use_fast = _view is _DEFAULT_VIEW
    jobs = []
    for yaw in YAWS:
        c, s = (round(f(math.radians(yaw)), 15) for f in (math.cos, math.sin))
        xs = [f[:, :, 0] * c + f[:, :, 1] * s for f in local]
        width = 2 * max(float(np.abs(x).max()) for x in xs)
        for elevation in (0,) if strip_only else (0, 20):
            cr, sr = math.cos(math.radians(elevation)), math.sin(math.radians(elevation))
            ys = [f[:, :, 2] * cr + (-f[:, :, 0] * s + f[:, :, 1] * c) * sr for f in local]
            bottom, top = min(float(y.min()) for y in ys), max(float(y.max()) for y in ys)
            height = top - bottom
            offset = centre[2] * cr + (-centre[0] * s + centre[1] * c) * sr
            band_edges = (np.linspace(bottom, top, BANDS + 1) + offset).tolist()
            for idx, (x, y) in enumerate(zip(xs, ys)):
                row = dict(yaw_deg=yaw, elevation_deg=elevation, height_edges_m=band_edges)
                if width > 0 and height > 0:
                    projected = np.stack((x / width, (y - bottom) / height), axis=-1)
                    jobs.append((idx, yaw, elevation, row, projected, width, height))
                else:
                    jobs.append((idx, yaw, elevation, row, None, width, height))
    if use_fast and total_tris >= 200 and len(jobs) > 1:
        def _run_job(job):
            idx, _, elevation, _, projected, width, height = job
            if projected is None:
                return [0.0] * BANDS, []
            try:
                return _view_pieces(projected, width, height, strips[idx] if elevation == 0 else None,
                                    strip_only=strip_only)
            except shapely.errors.GEOSException:
                return None, None

        workers = min(8, len(jobs), os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = list(pool.map(_run_job, jobs))
        for (idx, yaw, elevation, row, _, _, _), (areas, pieces) in zip(jobs, outcomes):
            if areas is None:
                row["note"] = UNMEASURED
                failed[idx].append(dict(yaw_deg=yaw, elevation_deg=elevation))
            elif pieces:
                for piece in pieces:
                    strips[idx]._add(*piece)
            reports[idx].append(dict(row, area_m2=areas))
    else:
        for idx, yaw, elevation, row, projected, width, height in jobs:
            areas = [0.0] * BANDS
            if projected is not None:
                strip = strips[idx] if elevation == 0 else None
                try:
                    if use_fast:
                        areas, pieces = _view_pieces(projected, width, height, strip, strip_only=strip_only)
                        if strip is not None:
                            for piece in pieces:
                                strip._add(*piece)
                    else:
                        areas = _view(projected, width, height, strip)
                except shapely.errors.GEOSException:
                    # Even the rounded try failed: this view is not measured, and says so.
                    areas = None
                    row["note"] = UNMEASURED
                    failed[idx].append(dict(yaw_deg=yaw, elevation_deg=elevation))
            reports[idx].append(dict(row, area_m2=areas))
    measured = [_level(report, strip, failures) for report, strip, failures in zip(reports, strips, failed)]
    return [(None, cover) for _, cover in measured] if strip_only else measured


def _level(report, strip, failures):
    """A failed elevated view prevents silhouette means but cannot invalidate a measured side strip."""
    if not failures:
        mean = np.mean([v["area_m2"] for v in report], axis=0).tolist()
        return dict(views=report, mean_area_m2=mean), strip.report()
    note = f"{len(failures)} of {len(report)} views could not be measured (see each view's note)"
    if all(f["elevation_deg"] != 0 for f in failures):
        note += ". The mean silhouette is unavailable. All eight side views supplied strip cover."
        return dict(views=report, mean_area_m2=None, not_measured=failures, note=note), strip.report()
    note += ", so there is no mean and no strip cover for this level"
    cover = {k: v for k, v in strip.report().items() if k not in ("fractions", "linear_runs")}
    return (dict(views=report, mean_area_m2=None, not_measured=failures, note=note),
            dict(cover, not_measured=failures, note=note))
