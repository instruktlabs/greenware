"""What changes from frame to frame of one continuous shot, measured on the screen.

A step is a frame and the one before it: how much colour changed, whether nothing changed at all, and how far corners
that could be followed moved. Nothing here knows what an object is, and the camera's own movement counts too.
"""
from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path

import numpy as np

from greenware.errors import Fault
from greenware.measure._pictures import named, opencv, strongest

CLIP_PIXELS = 1_000_000_000  # frames times pixels read from one clip: about 480 frames of 1920 x 1080
LEAST_SIDE = 8  # a region smaller than this holds too little to follow
LEAST_TRACKS = 4
CORNERS = 180
ROUND_TRIP_PX = 1.0  # followed forward and back again, a corner must come home to within this


def measure(frames: Iterable[tuple[int, np.ndarray]], regions: dict | None = None) -> dict[str, dict]:
    """The steps of each region, from (number, RGB bytes) in order. Without regions, of the whole frame.

    Frames are read one at a time. A region is a fixed box, [x, y, width, height] in pixels from the top left.
    """
    cv, rows, before = opencv(), {}, None
    for number, image in frames:
        height, width = image.shape[:2]
        if before is None:
            rows = {name: {"box": box, "steps": []}
                    for name, box in checked_regions(regions, (width, height)).items()}
        elif image.shape != before.shape:
            raise Fault(f"frame {number} is {width} by {height} pixels, and the one before it is {before.shape[1]} by "
                        f"{before.shape[0]}", "measure each size as a shot of its own")
        else:
            for row in rows.values():
                x, y, w, h = row["box"]
                part = np.s_[y:y+h, x:x+w]
                row["steps"].append({"frame": number, **_step(cv, before[part], image[part])})
        before = image
    if before is None or not next(iter(rows.values()))["steps"]:
        raise Fault("there is no frame to measure" if before is None else "there is only one frame, and movement needs two",
                    "give at least two frames of one continuous shot")
    for row in rows.values():
        steps = row["steps"]
        row["repeated"] = [step["frame"] for step in steps if step["repeated"]]
        row["largest_change"] = max(steps, key=lambda step: step["mean_delta"])["frame"]
        row["not_followed"] = sum(step["p90_px"] is None for step in steps)
    return rows


def checked_regions(regions: dict | None, size: tuple[int, int]) -> dict[str, list[int]]:
    """The named boxes, or the whole frame when there are none."""
    from greenware.measure.vision import SETTINGS

    width, height = size
    if regions is None:
        regions = {"frame": [0, 0, width, height]}
    elif not regions or not SETTINGS["regions"][1](regions):
        raise Fault(f"regions takes {SETTINGS['regions'][0]}", "correct regions, or leave it out for the whole frame")
    for name, (x, y, w, h) in regions.items():
        if min(w, h) < LEAST_SIDE or x + w > width or y + h > height:
            raise Fault(f"region {name} is {[x, y, w, h]}, and the frame is {width} by {height} pixels",
                        f"give a box inside it, at least {LEAST_SIDE} pixels on each side")
    return {name: list(map(int, box)) for name, box in regions.items()}


def _step(cv, a: np.ndarray, b: np.ndarray) -> dict:
    delta = strongest(cv, a, b)
    step = {"mean_delta": round(float(delta.mean()), 4), "repeated": not delta.any(), "tracks": 0, "median_px": None,
            "p90_px": None}
    first, second = (cv.cvtColor(image, cv.COLOR_RGB2GRAY) for image in (a, b))
    corners = cv.goodFeaturesToTrack(first, CORNERS, .012, 5)
    if corners is None:
        return step

    def follow(start, end, points):
        return cv.calcOpticalFlowPyrLK(start, end, points, None, winSize=(17, 17), maxLevel=2)[:2]

    there, found = follow(first, second, corners)
    home, returned = follow(second, first, there)
    inside = ((there >= 0) & (there < first.shape[::-1])).all(axis=2)
    kept = (found > 0) & (returned > 0) & inside & (np.linalg.norm(home - corners, axis=2) <= ROUND_TRIP_PX)
    moved = np.linalg.norm(there - corners, axis=2)[kept]
    step["tracks"] = len(moved)
    if len(moved) >= LEAST_TRACKS:
        step["median_px"], step["p90_px"] = (round(float(n), 3) for n in np.percentile(moved, [50, 90]))
    return step


def timeline(rows: dict[str, dict], path: Path) -> None:
    """Movement and change over the shot, one pair of plots a region, on scales the regions share."""
    from PIL import Image, ImageDraw

    sheet = Image.new("RGB", (1080, 44 + 160 * len(rows)), "#14161b")
    ink = ImageDraw.Draw(sheet)
    ink.text((24, 12), "A red line marks a frame that repeats the one before it. A gap is a step that could not be followed.",
             fill="#9aa3ad", font_size=15)
    for column, (key, title, colour) in enumerate((("p90_px", "movement, px a step", "#7ce4d9"),
                                                   ("mean_delta", "change, of 255", "#efc690"))):
        top = max((step[key] or 0 for row in rows.values() for step in row["steps"]), default=0)
        for i, (name, row) in enumerate(rows.items()):
            left, up, steps, last = 24 + column * 536, 46 + i * 160, row["steps"], None
            ink.text((left, up), f"{name}   {title}, 0 to {top:.2f}", fill=colour, font_size=15)
            ink.rectangle((left, up + 22, left + 486, up + 122), fill="#20262d")
            for j, step in enumerate(steps):
                x = left + round(486 * (j + .5) / len(steps))
                if step["repeated"]:
                    ink.line((x, up + 22, x, up + 122), fill="#cb5353", width=2)
                if step[key] is None:
                    last = None
                    continue
                point = (x, up + 120 - round(96 * step[key] / (top or 1)))
                ink.line((last or (x - 1, point[1]), point), fill=colour, width=2)
                last = point
            ink.text((left, up + 125), str(steps[0]["frame"]), fill="#9aa3ad", font_size=13)
            ink.text((left + 486, up + 125), str(steps[-1]["frame"]), fill="#9aa3ad", font_size=13, anchor="ra")
    sheet.save(path)


def review(clip, out, *, start: int = 0, stop: int | None = None, regions: dict | None = None) -> dict:
    """Measure one continuous shot of a local video, and write motion.json and timeline.png to a new folder.

    Args:
        clip: a video file that OpenCV's FFmpeg can read. Its frames are counted from 0 as they are decoded.
        out: a new folder.
        start: the first frame to measure.
        stop: the frame to stop before. The clip's end when not given.
        regions: boxes to measure by name, as [x, y, width, height]. The whole frame when not given.
    """
    file, out, name = Path(clip).expanduser(), Path(out).expanduser(), named(clip)
    for value, what in ((start, "start"), (stop, "stop")):
        if value is not None and (type(value) is not int or value < 0):
            raise Fault(f"{what} is {value!r}, not a frame number", "count frames from 0")
    if stop is not None and stop < start + 2:
        raise Fault(f"frames {start} to {stop} hold fewer than two frames", "give a stop at least 2 above start")
    if not file.is_file():
        raise Fault(f"{name} is a folder, not a video" if file.is_dir() else f"there is no video at {name}",
                    "give the video file. Pictures of single frames go in a qa_run manifest")
    if out.exists():
        raise Fault(f"{named(out)} already exists", "give a new folder")
    cv = opencv()
    opened = cv.VideoCapture(str(file.resolve()), cv.CAP_FFMPEG)
    try:
        if not opened.isOpened():
            raise Fault(f"{name} cannot be read as a video", "check that it plays, or export it again as an MP4 with H.264. "
                        "You can also save its frames as PNG pictures and list them in a qa_run manifest")
        pixels = int(opened.get(cv.CAP_PROP_FRAME_WIDTH)) * int(opened.get(cv.CAP_PROP_FRAME_HEIGHT))
        held = int(opened.get(cv.CAP_PROP_FRAME_COUNT))  # what the file says, which can be missing or wrong
        fps = opened.get(cv.CAP_PROP_FPS)
        # Frames before `start` are decoded too. They are counted again while reading, for a file that does not say.
        _within(min(held, stop or held) if held > 0 else 0, pixels, name)
        rows = measure(_frames(cv, opened, name, start, stop, pixels), regions)
    finally:
        opened.release()
    report = {"clip": name, "fps": round(float(fps), 3) if np.isfinite(fps) and fps > 0 else None,
              "opencv": cv.__version__, "regions": rows}
    out.mkdir(parents=True)
    timeline(rows, out / "timeline.png")
    (out / "motion.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return report


def _within(frames: int, pixels: int, name: str) -> None:
    if frames * pixels > CLIP_PIXELS:
        raise Fault(f"{name} asks for {frames:,} frames of {pixels:,} pixels to be read, {frames * pixels / 1e6:,.0f} million "
                    f"pixels, and one review reads at most {CLIP_PIXELS / 1e6:,.0f} million",
                    f"give a stop of at most {CLIP_PIXELS // pixels:,}, cut the shot out of a longer clip, or export it smaller")


def _frames(cv, opened, name: str, start: int, stop: int | None, pixels: int):
    number = 0
    while stop is None or number < stop:
        read, frame = opened.read()
        if not read:
            if not number:
                raise Fault(f"{name} opens as a video but holds no frame that can be read", "export it again")
            if number <= start or stop is not None:
                raise Fault(f"{name} ends after {number} frames, before frame {start if number <= start else stop - 1}",
                            f"give start and stop within 0 to {number}")
            return
        number += 1
        _within(number, pixels, name)
        if number > start:
            yield number - 1, cv.cvtColor(frame, cv.COLOR_BGR2RGB)
