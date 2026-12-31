"""Compare two pictures of one view: which pixels changed, by how much, and whether an outline moved.

Both pictures must come from the same camera at the same size. Nothing is resized, aligned or fitted, so a shifted
part shows as a change. The whole frame counts unless the pair says what is foreground: its alpha, a flat
background colour, or two masks.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from numbers import Integral
import os
from pathlib import Path

import numpy as np

from greenware.errors import Fault
from greenware.measure._pictures import named, on_backdrop, opencv, picture_size, read_picture, strongest

THRESHOLD = 18  # a channel must change by this many of 255 for its pixel to count as changed
TOLERANCE = 12  # how far each channel may be from the background colour and still be background
FOREGROUND = 128  # alpha and mask values from here up are foreground
MOST_REGIONS = 8
MOST_GROUPS = 5  # the largest separate areas of change, each with a crop
LOST, GAINED = (255, 70, 140), (30, 215, 255)  # pink: only the first picture covers it. Cyan: only the second


def _whole(value, count: int, low: int, high: int) -> bool:
    return (isinstance(value, (list, tuple, np.ndarray)) and len(value) == count
            and all(_number(v, low, high) for v in value))


def _number(value, low: int, high: int) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and low <= value <= high


def _regions(value) -> bool:
    return (isinstance(value, dict) and len(value) <= MOST_REGIONS
            and all(short_name(name) and _whole(box, 4, 0, 32_766) for name, box in value.items()))


def short_name(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value.isprintable() and len(value) <= 64


_COLOUR = "three whole numbers from 0 to 255: red, green and blue"
SETTINGS = {
    "alpha": ("True to compare only what the pictures' own alpha covers", lambda v: isinstance(v, (bool, np.bool_))),
    "background": (_COLOUR, lambda v: _whole(v, 3, 0, 255)),
    "masks": ("two picture files, the first for before and the second for after",
              lambda v: isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(p, (str, os.PathLike)) for p in v)),
    "matte": (_COLOUR, lambda v: _whole(v, 3, 0, 255)),
    "regions": (f"up to {MOST_REGIONS} boxes by name, each [x, y, width, height] in whole pixels", _regions),
    "sensor_shift": ("two whole numbers of pixels: right, then down", lambda v: _whole(v, 2, -32_766, 32_766)),
    "threshold": ("a whole number from 1 to 255", lambda v: _number(v, 1, 255)),
    "tolerance": ("a whole number from 0 to 255", lambda v: _number(v, 0, 255)),
}


def _plain(value):
    """The setting as JSON holds it: NumPy's numbers and arrays, tuples and path objects as plain ones."""
    if isinstance(value, dict):
        return {name: _plain(v) for name, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return int(value) if isinstance(value, Integral) else str(value)


def check_settings(given: dict, where: str) -> dict:
    """The same settings as plain values, each checked alone."""
    for name, value in given.items():
        if name not in SETTINGS:
            raise Fault(f"{where} has no setting {str(name)[:40]!r}", f"the settings are {', '.join(SETTINGS)}")
        takes, fits = SETTINGS[name]
        if value is not None and not fits(value):
            text = repr(value)
            raise Fault(f"{where}: {name} takes {takes}, and got {text if len(text) <= 80 else text[:77] + '...'}",
                        f"correct {name}, or leave it out")
    return {name: None if value is None else _plain(value) for name, value in given.items()}


def joined(shared: dict, own: dict, where: str) -> dict:
    """The settings one view is compared with: its own over the shared ones, where None leaves a shared one out."""
    found = {name: value for name, value in {**shared, **own}.items() if value is not None and value is not False}
    chosen = [name for name in ("alpha", "background", "masks") if name in found]
    if len(chosen) > 1:
        raise Fault(f"{where} gives {' and '.join(chosen)}, which each say what is foreground",
                    "keep one of them, or none to compare the whole frame")
    if chosen and "sensor_shift" in found:
        raise Fault(f"{where} gives sensor_shift with {chosen[0]}, and a shifted sensor is compared over the whole frame",
                    f"leave out {chosen[0]}, and name the region to read instead")
    if "tolerance" in found and "background" not in found:
        raise Fault(f"{where} gives tolerance without the background colour it belongs to",
                    "add background, or leave out tolerance")
    return found


def check_sizes(before, after, settings: dict, where: str) -> tuple[int, int]:
    """The size both pictures have. Reads only their headers, so a wrong file is refused before any work."""
    size = picture_size(before)
    for path in (after, *settings.get("masks", ())):
        other = picture_size(path)
        if other != size:
            raise Fault(f"{where}: {named(before)} is {size[0]} by {size[1]} pixels, and {named(path)} is {other[0]} by "
                        f"{other[1]}", "draw both with the same camera at the same size. Pictures are never resized to fit")
    box = _shared_box(size, settings.get("sensor_shift", (0, 0)), where)
    for name, region in settings.get("regions", {}).items():
        x, y, width, height = region
        if min(width, height) < 1 or x < box[0] or y < box[1] or x + width > box[0] + box[2] or y + height > box[1] + box[3]:
            raise Fault(f"{where}: region {name} is {region}, and the part both pictures show is {box}",
                        "give [x, y, width, height] inside it, counted from the top left corner")
    return size


def _shared_box(size, shift, where: str) -> list[int]:
    (width, height), (dx, dy) = size, shift
    if abs(dx) >= width or abs(dy) >= height:
        raise Fault(f"{where}: a sensor_shift of {[dx, dy]} leaves nothing that both {width} by {height} pictures show",
                    "give the whole pixels the camera's window moved by")
    return [max(0, dx), max(0, dy), width - abs(dx), height - abs(dy)]


@dataclass(frozen=True)
class Pair:
    """Two decoded pictures and which of their pixels count. `after` is in the first picture's pixels."""

    before: np.ndarray
    after: np.ndarray
    left: np.ndarray
    right: np.ndarray
    compared: str  # frame, alpha, background or masks
    box: list[int]  # the part both pictures show, as [x, y, width, height]


def load_pair(before, after, settings: dict, where: str) -> Pair:
    """Decode two pictures. `settings` are the ones `joined` returned."""
    check_sizes(before, after, settings, where)
    masks = settings.get("masks", (None, None))
    (a, left), (b, right) = load_side(before, masks[0], settings), load_side(after, masks[1], settings)
    height, width = left.shape
    box = _shared_box((width, height), settings.get("sensor_shift", (0, 0)), where)
    if "sensor_shift" in settings:
        # The window moved by (dx, dy), so what the first picture has at (x, y) the second has at (x - dx, y - dy).
        # Whole pixels are copied: resampling would itself be a difference.
        dx, dy = settings["sensor_shift"]
        x, y, w, h = box
        moved = np.zeros_like(b)
        moved[y:y+h, x:x+w] = b[y-dy:y-dy+h, x-dx:x-dx+w]
        b = moved
        left = np.zeros_like(left)
        left[y:y+h, x:x+w] = True
        right = left
    return Pair(a, b, left, right, _compared(settings), box)


def _compared(settings: dict) -> str:
    return next((name for name in ("alpha", "background", "masks") if name in settings), "frame")


def load_side(path, mask, settings: dict) -> tuple[np.ndarray, np.ndarray]:
    """One picture's RGB bytes, and which of its pixels are foreground."""
    compared = _compared(settings)
    image = read_picture(path)
    if "matte" not in settings and compared != "alpha" and image.getchannel("A").getextrema()[0] < 255:
        raise Fault(f"{named(path)} is partly transparent, and its stored colours are not what a screen shows",
                    "give matte, the colour it is shown over as [r, g, b], or alpha=True to compare what its alpha covers")
    rgb = on_backdrop(image, settings["matte"]) if "matte" in settings else np.asarray(image.convert("RGB"))
    if compared == "frame":
        return rgb, np.ones(rgb.shape[:2], dtype=bool)
    if compared == "masks":
        # A mask is grey, and any alpha of its own is ignored.
        found, source = np.asarray(read_picture(mask).convert("L")) >= FOREGROUND, named(mask)
    elif compared == "alpha":
        found, source = np.asarray(image.getchannel("A")) >= FOREGROUND, named(path)
        if found.all():
            raise Fault(f"{source} is opaque everywhere, so its alpha outlines nothing",
                        "leave out alpha to compare the whole frame, or give background or masks")
    else:
        reach = settings.get("tolerance", TOLERANCE)
        low, high = [tuple(min(max(c + d, 0), 255) for c in settings["background"]) for d in (-reach, reach)]
        found = opencv().inRange(rgb, low, high) == 0
        source = named(path)
    if not found.any():
        raise Fault(f"{source} has no foreground by its {compared}",
                    f"look at the picture and correct {compared}, or leave it out to compare the whole frame")
    return rgb, found


def compare(pair: Pair, *, threshold: int = THRESHOLD, regions: dict | None = None) -> tuple[dict, np.ndarray]:
    """What changed over the whole pair, in each named region and in the largest separate areas; and the picture of it."""
    cv = opencv()
    shared, either = pair.left & pair.right, pair.left | pair.right
    difference = cv.absdiff(pair.before, pair.after)
    difference[~shared] = 0
    delta = strongest(cv, pair.before, pair.after)
    delta[~shared] = 0
    changed = (delta >= threshold) | (pair.left ^ pair.right)

    def measured(box) -> dict:
        x, y, width, height = map(int, box)
        part = np.s_[y:y+height, x:x+width]
        px, both, count = (int(np.count_nonzero(m[part])) for m in (either, shared, changed))
        row = {"box": [x, y, width, height], "px": px, "changed_px": count,
               "changed_fraction": round(count / px, 6) if px else None,
               "mean_delta": round(float(delta[part].sum(dtype=np.int64)) / both, 3) if both else None,
               "rms": round((cv.norm(difference[part], cv.NORM_L2SQR) / (3 * both)) ** 0.5, 4) if both else None,
               "max_delta": int(delta[part].max()) if both else None}
        if pair.compared != "frame":
            row["silhouette_iou"] = round(both / px, 6) if px else None
        return row

    report = {"compared": pair.compared, **measured(pair.box)}
    if pair.compared != "frame":
        report["edge_p95_px"] = _edge_distance(cv, pair.left, pair.right)
    report["regions"] = {name: measured(box) for name, box in (regions or {}).items()}
    report["largest_changes"] = [measured(box) for box in _groups(cv, changed)]

    # Full brightness is about three and a half times the threshold, so what counts as changed is always visible.
    heat = cv.applyColorMap(cv.convertScaleAbs(delta, alpha=72 / threshold), cv.COLORMAP_INFERNO)[:, :, ::-1].copy()
    heat[delta == 0] = 0
    heat[pair.left & ~pair.right] = LOST
    heat[pair.right & ~pair.left] = GAINED
    return report, heat


def _groups(cv, changed: np.ndarray) -> list[list[int]]:
    """The boxes of the largest areas of changed pixels, counting pixels up to four apart as one area."""
    near = cv.dilate(changed.astype(np.uint8), np.ones((5, 5), np.uint8))
    _, labels, stats, _ = cv.connectedComponentsWithStats(near)
    sizes = np.bincount(labels[changed], minlength=len(stats))
    boxes = []
    for i in np.argsort(-sizes, kind="stable")[:MOST_GROUPS]:
        if not sizes[i]:
            break
        x, y, width, height = stats[i, :4]
        rows, columns = np.nonzero(changed[y:y+height, x:x+width] & (labels[y:y+height, x:x+width] == i))
        x, y = x + columns.min(), y + rows.min()
        boxes.append([int(x), int(y), int(np.ptp(columns)) + 1, int(np.ptp(rows)) + 1])
    return boxes


def _edge_distance(cv, a: np.ndarray, b: np.ndarray) -> float | None:
    """How far apart the two outlines are: the 95th percentile, over the edge pixels of both, of the distance to the
    nearest edge pixel of the other. None when only one of them has an edge inside the picture."""
    def edge(mask):  # the border of the picture is not an edge of what it cuts off
        return mask & ~cv.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

    def to(source, target):
        return cv.distanceTransform((~target).astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_PRECISE)[source]

    x, y = edge(a), edge(b)
    if not x.any() or not y.any():
        return 0.0 if np.array_equal(x, y) else None
    return round(float(np.percentile(np.concatenate((to(x, y), to(y, x))), 95)), 3)


def write_picture(pixels: np.ndarray, path: Path) -> None:
    from PIL import Image

    Image.fromarray(pixels).save(path, compress_level=1)


def save(pair: Pair, report: dict, heat: np.ndarray, folder: Path) -> dict[str, np.ndarray]:
    """Write the change picture, the outlines and the crops, and name each crop in the report. Returns the pictures an
    overview shows, by title."""
    folder.mkdir()
    write_picture(heat, folder / "change.png")
    shown = {"before": pair.before, "after": pair.after, "change": heat}
    if pair.compared != "frame":
        outlines = shown["outlines"] = np.zeros_like(pair.before)
        outlines[pair.left & pair.right] = 255
        outlines[pair.left & ~pair.right] = LOST
        outlines[pair.right & ~pair.left] = GAINED
        write_picture(outlines, folder / "outlines.png")
    height, width = pair.left.shape
    for kind, rows, margin in (("region", list(report["regions"].values()), 0), ("change", report["largest_changes"], 8)):
        for i, row in enumerate(rows):
            x, y, w, h = row["box"]
            part = np.s_[max(0, y-margin):min(height, y+h+margin), max(0, x-margin):min(width, x+w+margin)]
            gap = np.full((heat[part].shape[0], 4, 3), 128, np.uint8)
            row["crop"] = f"{kind}-{i}.png"
            write_picture(np.concatenate([pair.before[part], gap, pair.after[part], gap, heat[part]], axis=1),
                          folder / row["crop"])
    return shown


class Overview:
    """One sheet of small pictures: a row for each view, with a line of text above it."""

    TITLES = ("before", "after", "outlines", "change")

    def __init__(self, views: int):
        self.tallest = 340 if views <= 4 else 200
        self.rows: list = []

    def add(self, line: str, pictures: dict[str, np.ndarray]) -> None:
        from PIL import Image

        small = {title: Image.fromarray(pixels) for title, pixels in pictures.items()}
        for image in small.values():
            image.thumbnail((500, self.tallest))
        self.rows.append((line, small))

    def save(self, path: Path) -> None:
        from PIL import Image, ImageDraw

        titles = [title for title in self.TITLES if any(title in small for _, small in self.rows)]
        across = 1536 // len(titles)
        for _, small in self.rows:
            for image in small.values():
                image.thumbnail((across - 12, self.tallest))
        heights = [max(image.height for image in small.values()) + 56 for _, small in self.rows]
        sheet = Image.new("RGB", (1536, sum(heights)), "#14161b")
        ink, top = ImageDraw.Draw(sheet), 0
        for (line, small), height in zip(self.rows, heights):
            ink.text((10, top + 6), line, fill="#efc690", font_size=17)
            for title, image in small.items():
                left = titles.index(title) * across
                ink.text((left + 10, top + 28), title, fill="#9aa3ad", font_size=14)
                sheet.paste(image, (left + 6, top + 48))
            top += height
        sheet.save(path)


def review(views: dict[str, tuple], out: Path, shown) -> dict[str, dict]:
    """Compare every named view in turn, and write its folder, the overview and the whole report under `out`."""
    overview, reports = Overview(len(views)), {}
    for i, (name, (before, after, settings)) in enumerate(views.items()):
        pair = load_pair(before, after, settings, f"view {name}")
        report, heat = compare(pair, threshold=settings.get("threshold", THRESHOLD), regions=settings.get("regions"))
        folder = f"view-{i:02}"
        pictures = save(pair, report, heat, out / folder)
        if "sensor_shift" in settings:  # the second picture as it was given, not moved
            pictures["after"] = load_side(after, None, settings)[0]
        overview.add(caption(name, report), pictures)
        told = {k: [shown(p) for p in v] if k == "masks" else v for k, v in settings.items()}
        reports[name] = {"folder": folder, "before": shown(before), "after": shown(after), "settings": told, **report}
    overview.save(out / "overview.png")
    whole = json.dumps({"opencv": opencv().__version__, "views": reports}, indent=2, allow_nan=False)
    (out / "views.json").write_text(whole + "\n", encoding="utf-8", newline="\n")
    return reports


def caption(name: str, report: dict) -> str:
    """One view in one line."""
    share = f" ({report['changed_fraction']:.2%})" if report["px"] else ""
    line = f"{name}   {report['changed_px']:,} of {report['px']:,} pixels changed{share}"
    if "silhouette_iou" in report:
        line += f"   outlines overlap {report['silhouette_iou']:.4f}"
        if report["edge_p95_px"] is not None:
            line += f", 95% of their edges within {report['edge_p95_px']} px"
    return line
