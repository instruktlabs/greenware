"""Small bright impulses and narrow streaks. Evidence for review, never a repair."""
from dataclasses import dataclass

import numpy as np

from .vision import _opencv


@dataclass(frozen=True)
class _Frame:
    gray: np.ndarray
    median: np.ndarray
    valid: np.ndarray
    delta: np.ndarray


def _frame(rgb, mask=None):
    cv = _opencv()
    a = np.asarray(rgb)
    if (a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8 or min(a.shape[:2]) < 5
            or np.prod(a.shape[:2]) > 16_777_216 or max(a.shape[:2]) >= 32767):
        raise ValueError("Expected uint8 RGB, 5 to 32766 per side, at most 16 megapixels")
    y = cv.cvtColor(a, cv.COLOR_RGB2GRAY)
    coverage = np.ones(y.shape, np.uint8) if mask is None else np.asarray(mask)
    if coverage.shape != y.shape or coverage.dtype not in (np.uint8, bool):
        raise ValueError("Use a matching Boolean mask or uint8 mask with nonzero foreground")
    valid = cv.erode(coverage.astype(np.uint8, copy=False), np.ones((3, 3), np.uint8),
                     borderType=cv.BORDER_CONSTANT, borderValue=0)
    median = cv.medianBlur(y, 3)
    delta = cv.subtract(y, median)
    delta[valid == 0] = 0
    return _Frame(y, median, valid, delta)


def _same_size(a, b):
    if a.gray.shape != b.gray.shape:
        raise ValueError("Matched observations must share a raster size")


def _scan(frame, threshold, control=None):
    cv = _opencv()
    if type(threshold) is not int or not 1 <= threshold <= 255:
        raise ValueError("Choose a sparkle threshold from 1 to 255")
    if control is not None:
        _same_size(frame, control)
    noise = cv.medianBlur(cv.absdiff(frame.gray, frame.median), 5)
    score = cv.subtract(frame.delta, cv.multiply(noise, 3))
    # Bound connected-component memory on pathological patterns. Never silently
    # omit a dense field or split an equal-score bin in raster order.
    count = cv.calcHist([score], [0], None, [256], [0, 256]).ravel().astype(np.int64)
    above = np.cumsum(count[::-1])[::-1]
    effective = threshold
    while effective <= 255 and above[effective] > 65536:
        effective += 1
    yy, xx = np.nonzero(score >= effective)
    result = dict(threshold=threshold, cutoff=effective, valid_px=int(np.count_nonzero(frame.valid)),
                  bright_px=int(above[threshold]), density_limited=effective != threshold,
                  candidates=0, retained=0, events=[])
    if not len(xx):
        return result
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(score >= effective))
    ids = labels[yy, xx]
    del labels
    span = np.maximum(stats[ids, 2], stats[ids, 3])
    area = stats[ids, 4]
    # A point should rise above interpolated opposite neighbours, including on
    # a steep gradient. A thin streak has one bright axis, so test its extent.
    y = frame.gray
    opposing = np.zeros(len(xx), np.int16)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        mean = (y[yy+dy, xx+dx].astype(np.int16) + y[yy-dy, xx-dx]+1)//2
        opposing = np.maximum(opposing, mean)
    strength = score[yy, xx].astype(np.int16)
    streak = (span >= 4) & (span <= 96) & (area <= 2*span)
    point = (span <= 3) & (area <= 5)
    strength = np.where(streak, strength, np.minimum(strength, y[yy, xx]-opposing))
    selected = np.flatnonzero((point | streak) & (strength >= threshold))
    if not len(selected):
        return result
    order = selected[np.argsort(-strength[selected], kind="stable")]
    _, first = np.unique(ids[order], return_index=True)
    best = order[np.sort(first)]
    result["candidates"] = len(best)
    prior = None
    if control is not None:
        prior = cv.dilate(control.delta, np.ones((3, 3), np.uint8))
        # A visible control explains many permanent marks. Give new impulses
        # priority within the bounded list, retaining strength order per group.
        known = prior[yy[best], xx[best]] >= .5*frame.delta[yy[best], xx[best]]
        best = best[np.argsort(known, kind="stable")]
    for i in best[:64]:
        x, v = int(xx[i]), int(yy[i])
        event = dict(pixel=[x, v], box=stats[ids[i], :4].tolist(), area=int(area[i]),
                     kind="streak" if streak[i] else "point", luma=int(y[v, x]),
                     median=int(frame.median[v, x]), delta=int(frame.delta[v, x]),
                     strength=int(strength[i]))
        if prior is not None:
            event["control_delta"] = int(prior[v, x])
            event["control"] = ("unsupported" if not control.valid[v, x] else
                                "matched" if prior[v, x] >= event["delta"]*.5 else "unmatched")
        result["events"].append(event)
    result["retained"] = len(result["events"])
    return result


def _track(current, other, events):
    """Sparse Lucas-Kanade in median-filtered context, never on the glint itself."""
    cv = _opencv()
    _same_size(current, other)
    answers = [dict(status="uncertain") for _ in events]
    if not events or min(current.gray.shape) < 24:
        return answers
    a, b = current.median, other.median
    xy = np.array([e["pixel"] for e in events], np.float32).reshape(-1, 1, 2)
    settings = dict(winSize=(17, 17), maxLevel=2, minEigThreshold=1.e-4)
    uv, ok, err = cv.calcOpticalFlowPyrLK(a, b, xy, None, **settings)
    if uv is None or not ok.any():
        return answers
    uv[ok[:, 0] == 0] = xy[ok[:, 0] == 0]
    back, reverse, _ = cv.calcOpticalFlowPyrLK(b, a, uv, None, **settings)
    if back is None:
        return answers
    for i, event in enumerate(events):
        if not ok[i, 0] or not reverse[i, 0]:
            continue
        distance = np.linalg.norm(back[i, 0]-xy[i, 0])
        if not (distance <= .75 and err[i, 0] <= 10.):
            continue
        x, y = np.rint(uv[i, 0]).astype(int)
        if not (2 <= x < b.shape[1]-2 and 2 <= y < b.shape[0]-2):
            continue
        roi = np.s_[y-2:y+3, x-2:x+3]
        if not other.valid[roi].all():
            continue
        peak = int(other.delta[roi].max())
        # A nearby resolved bright mark may have spread over several sensor
        # pixels, preserving its brightness while losing its median residual.
        bright = int(other.gray[roi].max())-event["median"]
        status = ("repeated" if peak >= event["delta"]*.45 else
                  "uncertain" if bright >= event["delta"]*.7 else "absent")
        answers[i] = dict(pixel=uv[i, 0].tolist(), status=status, delta=peak,
                          round_trip_px=round(float(distance), 4))
    return answers


def _motion(record, previous, current, following):
    events = record["events"]
    before, after = [_track(current, n, events) for n in (previous, following)]
    for e, a, b in zip(events, before, after):
        tags = {a["status"], b["status"]}
        e.update(previous=a, following=b,
                 motion="single-frame" if tags == {"absent"} else
                        "repeated" if "repeated" in tags else "uncertain")


def detect_sparkles(rgb, *, threshold=40, mask=None, control=None, control_mask=None,
                    previous=None, following=None, previous_mask=None, following_mask=None):
    """Find bright RGB-byte outliers in one frame, optionally with matched controls.

    Use original-resolution RGB, Boolean masks, a registered reference and both
    adjacent frames of the same shot. Camera and subject motion are allowed.
    Review uncertain and repeated marks too. Material highlights can be valid.
    """
    if ((previous is None) != (following is None) or (control is None and control_mask is not None)
            or (previous is None and (previous_mask is not None or following_mask is not None))):
        raise ValueError("Supply both neighbours for motion and a frame for every mask")
    frame = _frame(rgb, mask)
    report = _scan(frame, threshold, None if control is None else _frame(control, control_mask))
    if previous is not None:
        _motion(report, _frame(previous, previous_mask), frame, _frame(following, following_mask))
    return report
