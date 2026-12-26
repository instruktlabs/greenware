"""Grid cover for the far-level search and band comparisons.

Each view is sampled by NumPy or the optional compiled twin. The final decision, the
targets and every reported number still use the polygon union in `projection.views`.

How a sample counts: a grid point at the centre of each cell is covered when it lies inside or on the edge of any
projected triangle, so overlapping faces count once. A cell's area is all or nothing, which is the same as
supersampling a coarser cell: a grid of `cell` is a grid of `cell * k` sampled k by k. A leaf narrower than a cell
is caught or missed depending on where it falls between sample points; over many leaves that evens out, for one it
does not.

The grid is never held whole. Each triangle is cut along each sample row into one run of covered columns, and the
runs of a row are joined by sorting, so the cost follows the number of (triangle, row) pairs and the memory does
not follow the view's area.

Each view's grid is anchored so that no cell straddles a band: the strip's rows start at the strip's bottom and
its columns at its left edge, 0.6 m from the centre; a view's silhouette rows divide each of its six bands evenly.
"""

from __future__ import annotations

import math

import numpy as np

from greenware.measure.projection import BAND_HEIGHT, BANDS, STRIP_WIDTH, YAWS, _bin

PAIRS = 1 << 21  # (triangle, row) pairs worked at once, to bound the memory of a tall or finely drawn view


def _row_counts(tri, x0, nx, hx, y0, ny, hy):
    from greenware import _native
    return _native.call("grid_counts", tri, x0, nx, hx, y0, ny, hy)


def _row_counts_python(tri, x0, nx, hx, y0, ny, hy):
    """Covered sample points in each of `ny` rows of a grid whose first point is at (x0 + hx/2, y0 + hy/2).

    `tri` is (n, 3, 2). Triangles of zero area are dropped, as the union drops them."""
    counts = np.zeros(ny, dtype=np.int64)
    if not len(tri) or nx <= 0 or ny <= 0:
        return counts
    a = tri[:, 1] - tri[:, 0]
    b = tri[:, 2] - tri[:, 0]
    tri = tri[(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) != 0]
    if not len(tri):
        return counts
    ys = tri[:, :, 1]
    first = np.maximum(np.ceil((ys.min(axis=1) - y0) / hy - 0.5), 0).astype(np.int64)
    last = np.minimum(np.floor((ys.max(axis=1) - y0) / hy - 0.5), ny - 1).astype(np.int64)
    rows_each = np.maximum(last - first + 1, 0)
    xs = tri[:, :, 0]
    keep = (rows_each > 0) & (xs.max(axis=1) >= x0) & (xs.min(axis=1) <= x0 + nx * hx)
    tri, first, rows_each = tri[keep], first[keep], rows_each[keep]
    if not len(tri):
        return counts
    edges = []
    for i in range(3):
        p, q = tri[:, i], tri[:, (i + 1) % 3]
        xa, ya = p[:, 0], p[:, 1]
        xb, yb = q[:, 0], q[:, 1]
        edges.append((xa, ya, xb - xa, yb - ya, np.minimum(ya, yb), np.maximum(ya, yb), ya != yb))
    ends = np.cumsum(rows_each)
    starts_out, ends_out, rows_out = [], [], []
    lo = 0
    while lo < len(tri):
        base = ends[lo - 1] if lo else 0
        hi = int(np.searchsorted(ends, base + PAIRS, side="right"))
        hi = max(hi, lo + 1)
        n = rows_each[lo:hi]
        which = np.repeat(np.arange(lo, hi), n)
        offset = np.arange(len(which)) - np.repeat(np.cumsum(n) - n, n)
        row = first[which] + offset
        y = y0 + (row + 0.5) * hy
        left = np.full(len(which), np.inf)
        right = np.full(len(which), -np.inf)
        for xa_all, ya_all, dx_all, dy_all, ylo_all, yhi_all, non_h_all in edges:
            ok = non_h_all[which] & (ylo_all[which] <= y) & (y <= yhi_all[which])
            if not ok.any():
                continue
            w = which[ok]
            x = xa_all[w] + (y[ok] - ya_all[w]) * dx_all[w] / dy_all[w]
            left[ok] = np.minimum(left[ok], x)
            right[ok] = np.maximum(right[ok], x)
        good = left <= right
        i0 = np.maximum(np.ceil((left[good] - x0) / hx - 0.5), 0).astype(np.int64)
        i1 = np.minimum(np.floor((right[good] - x0) / hx - 0.5), nx - 1).astype(np.int64)
        has = i0 <= i1
        starts_out.append(i0[has])
        ends_out.append(i1[has])
        rows_out.append(row[good][has])
        lo = hi
    i0, i1, row = (np.concatenate(v) for v in (starts_out, ends_out, rows_out))
    if not len(row):
        return counts
    # Join each row's runs: sorted by row then start, a run adds what reaches past every earlier run of its row.
    span = nx + 2
    s_raw = row * span + i0
    order = np.argsort(s_raw)
    s = s_raw[order]
    e = i1[order] + row[order] * span
    reach = np.maximum.accumulate(e)
    before = np.concatenate(([-1], reach[:-1]))
    added = np.maximum(e - np.maximum(s - 1, before), 0)
    return np.bincount(row[order], weights=added, minlength=ny).astype(np.int64)


def _clean(v):
    return min(1.0, max(0.0, round(float(v), 12)))


def strip_report(bottom, height, fractions):
    """The strip cover in the shape `projection.Strip.report` gives."""
    count = len(fractions)
    report = dict(bottom_m=bottom, count=count, band_height_m=BAND_HEIGHT, strip_width_m=STRIP_WIDTH,
                  yaws_deg=list(YAWS))
    cleaned = [_clean(v) for v in fractions]
    if count > 4096:
        runs, start = [], 0
        for i in range(1, count + 1):
            if i == count or cleaned[i] != cleaned[start]:
                runs.append([start, i, cleaned[start], cleaned[start]])
                start = i
        report["linear_runs"] = runs
    else:
        report["fractions"] = cleaned
    return report


def _cells(length, cell):
    """A count of cells that divides `length` evenly, each as near `cell` as it can be and no larger."""
    return max(1, math.ceil(_bin(length / cell)))


def views(levels, cell=0.002, *, silhouette=True, offset=(0.0, 0.0)):
    """Each level's (silhouette, strip cover), as `projection.views` gives them, measured on a grid of `cell` metres.

    The frame is today's: one centre, one width and one bottom for all levels given together, the same eight yaws,
    elevations 0 and 20 for the silhouettes and 0 for the strip. `silhouette=False` measures the strip alone (the
    eight side views), which is all far-level calibration reads; the silhouettes are then None. It does not fail:
    there is no join to go wrong. `offset` moves every sample point by that share of a cell across and up, to see
    how much an answer depends on where the grid falls; the comparison uses it, and the default is none."""
    ox, oy = offset
    levels = [np.unique(np.asarray(f, float).reshape(-1, 9), axis=0).reshape(-1, 3, 3) for f in levels]
    flat = [f.reshape(-1, 3) for f in levels]
    low, high = np.min([v.min(axis=0) for v in flat], axis=0), np.max([v.max(axis=0) for v in flat], axis=0)
    centre = (low + high) / 2
    local = [f - centre for f in levels]
    tall = float(high[2] - low[2])
    count = max(1, math.ceil(_bin(tall / BAND_HEIGHT)))
    sx = _cells(STRIP_WIDTH, cell)
    hx_strip = STRIP_WIDTH / sx
    per_row = _cells(BAND_HEIGHT, cell)
    hy_strip = BAND_HEIGHT / per_row
    strips = [np.zeros(count) for _ in levels]
    reports = [[] for _ in levels]
    for yaw in YAWS:
        c, s = (round(f(math.radians(yaw)), 15) for f in (math.cos, math.sin))
        xs = [f[:, :, 0] * c + f[:, :, 1] * s for f in local]
        width = 2 * max(float(np.abs(x).max()) for x in xs)
        for elevation in (0, 20) if silhouette else (0,):
            cr, sr = math.cos(math.radians(elevation)), math.sin(math.radians(elevation))
            ys = [f[:, :, 2] * cr + (-f[:, :, 0] * s + f[:, :, 1] * c) * sr for f in local]
            bottom, top = min(float(y.min()) for y in ys), max(float(y.max()) for y in ys)
            height = top - bottom
            lift = centre[2] * cr + (-centre[0] * s + centre[1] * c) * sr
            band_edges = (np.linspace(bottom, top, BANDS + 1) + lift).tolist()
            for x, y, report, strip in zip(xs, ys, reports, strips):
                areas = [0.0] * BANDS
                if width > 0 and height > 0:
                    tri = np.stack((x, y), axis=-1)
                    if silhouette:
                        nx = _cells(width, cell)
                        hx = width / nx
                        rows = _cells(height / BANDS, cell)
                        hy = height / BANDS / rows
                        counts = _row_counts(tri, -width / 2 + ox * hx, nx, hx, bottom + oy * hy, BANDS * rows, hy)
                        areas = (counts.reshape(BANDS, rows).sum(axis=1) * hx * hy).tolist()
                    if elevation == 0:
                        counts = _row_counts(tri, -STRIP_WIDTH / 2 + ox * hx_strip, sx, hx_strip, bottom + oy * hy_strip,
                                             count * per_row, hy_strip)
                        strip += counts.reshape(count, per_row).sum(axis=1) * hx_strip * hy_strip / (
                            STRIP_WIDTH * BAND_HEIGHT * len(YAWS))
                report.append(dict(yaw_deg=yaw, elevation_deg=elevation, height_edges_m=band_edges, area_m2=areas))
    out = []
    for report, strip in zip(reports, strips):
        silhouettes = dict(views=report, mean_area_m2=np.mean([v["area_m2"] for v in report], axis=0).tolist())
        out.append((silhouettes if silhouette else None, strip_report(float(low[2]), tall, strip)))
    return out


def strip_frame(levels):
    """The strip's frame for levels measured together, as `views` and today's measure set it: the centre of their
    bounds, their bottom and their count of 10 cm rows."""
    flat = [np.asarray(f, float).reshape(-1, 3) for f in levels]
    low, high = np.min([v.min(axis=0) for v in flat], axis=0), np.max([v.max(axis=0) for v in flat], axis=0)
    return (low + high) / 2, float(low[2]), max(1, math.ceil(_bin(float(high[2] - low[2]) / BAND_HEIGHT)))


def strip(faces, frame, cell=0.005):
    """One level's strip cover by 10 cm row in a given frame (`strip_frame`), as `views(..., silhouette=False)` gives
    it for the same frame. Far-level calibration's search reads this, measuring level 0 once and each try of a far
    level against it (The grid for the search only)."""
    centre, bottom, count = frame
    f = np.unique(np.asarray(faces, float).reshape(-1, 9), axis=0).reshape(-1, 3, 3) - centre
    sx = _cells(STRIP_WIDTH, cell)
    hx = STRIP_WIDTH / sx
    per_row = _cells(BAND_HEIGHT, cell)
    hy = BAND_HEIGHT / per_row
    out = np.zeros(count)
    low = bottom - float(centre[2])
    for yaw in YAWS:
        c, s = (round(fn(math.radians(yaw)), 15) for fn in (math.cos, math.sin))
        tri = np.stack((f[:, :, 0] * c + f[:, :, 1] * s, f[:, :, 2]), axis=-1)
        counts = _row_counts(tri, -STRIP_WIDTH / 2, sx, hx, low, count * per_row, hy)
        out += counts.reshape(count, per_row).sum(axis=1) * hx * hy / (STRIP_WIDTH * BAND_HEIGHT * len(YAWS))
    return np.array([_clean(v) for v in out])
