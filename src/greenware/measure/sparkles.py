"""Bright specks and thin streaks that stand out from what is around them: fireflies, hot pixels, crawling edges.

A mark is compared with the same place in the other picture of its pair, and followed into the frames before and after
it. Neither says it is a fault: a glint on a buckle is a bright mark too.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenware.measure._pictures import opencv

THRESHOLD = 40  # a good place to start, of 255
MOST_MARKS = 64  # kept for one picture, strongest first
_MOST_PIXELS = 65_536  # looked at one by one. A picture with more bright pixels than this is judged by its brightest


@dataclass(frozen=True)
class Frame:
    grey: np.ndarray
    calm: np.ndarray  # the grey picture with specks and thin lines taken out
    seen: np.ndarray  # where a pixel and all its neighbours are foreground
    above: np.ndarray  # how much brighter a pixel is than the calm picture


def prepare(rgb: np.ndarray, mask: np.ndarray) -> Frame:
    cv = opencv()
    grey = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    seen = cv.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv.BORDER_CONSTANT, borderValue=0)
    calm = cv.medianBlur(grey, 3)
    above = cv.subtract(grey, calm)
    above[seen == 0] = 0
    return Frame(grey, calm, seen > 0, above)


def find(frame: Frame, other: Frame, threshold: int = THRESHOLD) -> dict:
    """The marks of one picture. `other` is the same view in the other picture of the pair."""
    cv = opencv()
    # Grain and foliage are full of small differences, so a mark must also stand three times above those around it.
    around = cv.medianBlur(cv.absdiff(frame.grey, frame.calm), 5)
    score = cv.subtract(frame.above, cv.multiply(around, 3))
    count = cv.calcHist([score], [0], None, [256], [0, 256]).ravel()[::-1].cumsum()[::-1]
    cutoff = threshold
    while cutoff < 256 and count[cutoff] > _MOST_PIXELS:
        cutoff += 1
    found = {"cutoff": cutoff, "bright_px": int(count[threshold]), "marks_found": 0, "marks": []}
    ys, xs = np.nonzero(score >= cutoff)
    if not len(xs):
        return found
    _, labels, stats, _ = cv.connectedComponentsWithStats((score >= cutoff).astype(np.uint8))
    ids = labels[ys, xs]
    span, area = stats[ids, 2:4].max(axis=1), stats[ids, 4]
    point, streak = (span <= 3) & (area <= 5), (span >= 4) & (span <= 96) & (area <= 2 * span)
    # On a steep ramp of light a pixel can pass the median without being a peak. A point must also be brighter than the
    # middle of every pair of opposite neighbours. A streak is as bright as itself along its own line, so it is spared.
    between = np.max([(frame.grey[ys + dy, xs + dx].astype(int) + frame.grey[ys - dy, xs - dx] + 1) // 2
                      for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1))], axis=0)
    strength = score[ys, xs].astype(int)
    strength = np.where(streak, strength, np.minimum(strength, frame.grey[ys, xs] - between))
    order = np.flatnonzero((point | streak) & (strength >= threshold))
    order = order[np.argsort(-strength[order], kind="stable")]
    best = order[np.sort(np.unique(ids[order], return_index=True)[1])]  # the strongest pixel of each area
    found["marks_found"] = len(best)
    near = cv.dilate(other.above, np.ones((3, 3), np.uint8))
    both = 2 * near[ys[best], xs[best]].astype(int) >= frame.above[ys[best], xs[best]]
    # Marks only this picture has come first, so permanent ones cannot fill the list.
    for i in best[np.argsort(both, kind="stable")][:MOST_MARKS]:
        x, y = int(xs[i]), int(ys[i])
        above = int(frame.above[y, x])
        found["marks"].append({
            "pixel": [x, y], "box": stats[ids[i], :4].tolist(), "kind": "streak" if streak[i] else "point",
            "above": above, "other_side": ("not seen" if not other.seen[y, x] else
                                           "also there" if 2 * int(near[y, x]) >= above else "not there")})
    return found


def follow(marks: list[dict], before: Frame, frame: Frame, after: Frame) -> None:
    """Say of each mark whether it is in the frame before or after as well, or in this one alone."""
    sides = [_look(marks, frame, neighbour) for neighbour in (before, after)]
    for mark, one, two in zip(marks, *sides):
        mark["motion"] = ("lasts" if "there" in (one, two) else "one frame only" if one == two == "gone" else "unclear")


def _look(marks: list[dict], frame: Frame, neighbour: Frame) -> list[str]:
    """Where the calm picture around each mark went in a neighbouring frame, and whether the mark went with it."""
    cv = opencv()
    if not marks or min(frame.grey.shape) < 24:
        return ["unclear"] * len(marks)
    here = np.array([mark["pixel"] for mark in marks], np.float32).reshape(-1, 1, 2)
    how = {"winSize": (17, 17), "maxLevel": 2, "minEigThreshold": 1e-4}
    there, found, error = cv.calcOpticalFlowPyrLK(frame.calm, neighbour.calm, here, None, **how)
    there[found[:, 0] == 0] = here[found[:, 0] == 0]
    home, returned, _ = cv.calcOpticalFlowPyrLK(neighbour.calm, frame.calm, there, None, **how)
    height, width = frame.grey.shape
    answers = []
    for i, mark in enumerate(marks):
        x, y = there[i, 0]
        if not (found[i, 0] and returned[i, 0] and error[i, 0] <= 10 and np.linalg.norm(home[i, 0] - here[i, 0]) <= .75
                and 2 <= x < width - 3 and 2 <= y < height - 3):
            answers.append("unclear")
            continue
        x, y = round(float(x)), round(float(y))
        part = np.s_[y-2:y+3, x-2:x+3]
        # A mark that has grown wider keeps its brightness and loses its height above the calm picture.
        px, py = mark["pixel"]
        brighter = int(neighbour.grey[part].max()) - int(frame.calm[py, px])
        answers.append("unclear" if not neighbour.seen[part].all() else
                       "there" if neighbour.above[part].max() >= .45 * mark["above"] else
                       "unclear" if brighter >= .7 * mark["above"] else "gone")
    return answers
