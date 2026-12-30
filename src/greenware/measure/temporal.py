"""Screen-space motion diagnostics. Use one continuous shot at a time."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _opencv():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("Install greenware[vision] to analyse image sequences") from exc
    return cv2


def _step(cv, a, b):
    # The difference survives on textureless surfaces. Optical flow is only
    # reported where corners survived a round trip to within one pixel.
    delta = cv.absdiff(a, b).max(axis=2)
    row = dict(mean_delta=round(float(delta.mean()), 4), duplicate=not delta.any(),
               tracks=0, median_px=None, p90_px=None)
    prev, cur = (cv.cvtColor(im, cv.COLOR_RGB2GRAY) for im in (a, b))
    features = cv.goodFeaturesToTrack(prev, 180, .012, 5)
    if features is None:
        return row
    def move(u, v, points):
        return cv.calcOpticalFlowPyrLK(u, v, points, None, winSize=(17, 17), maxLevel=2)[:2]

    forward, valid = move(prev, cur, features)
    back, returned = move(cur, prev, forward)
    y, x = prev.shape
    inside = ((forward >= 0) & (forward < [x, y])).all(axis=2)
    keep = valid.astype(bool) & returned.astype(bool) & inside & (np.linalg.norm(back-features, axis=2) <= 1.)
    distances = np.linalg.norm(forward-features, axis=2)[keep]
    row["tracks"] = len(distances)
    if len(distances) >= 4:
        row["median_px"], row["p90_px"] = [round(float(n), 3) for n in np.percentile(distances, [50, 90])]
    return row


def analyse(frames, *, fps, regions=None, first=0):
    """Stream RGB byte arrays. Return a per-region series with absolute, zero-based frame numbers."""
    if not np.isfinite(fps) or fps <= 0 or not isinstance(first, int) or first < 0:
        raise ValueError("Use a positive frame rate and nonnegative first frame")
    cv = _opencv()
    shape = None
    previous = {}
    count = 0
    for number, image in enumerate(frames, first):
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected H x W x 3 RGB uint8 arrays")
        if shape is None:
            shape = image.shape
            h, w = shape[:2]
            boxes = regions if regions is not None else {"frame": [0, 0, w, h]}
            if not boxes:
                raise ValueError("Supply at least one region")
            rows = {}
            for name, box in boxes.items():
                x, y, width, height = box
                if (not all(isinstance(v, int) for v in box) or min(x, y) < 0 or
                        min(width, height) < 8 or x+width > w or y+height > h):
                    raise ValueError(f"Invalid pixel region {name} for {w} by {h}")
                rows[name] = dict(box=list(box), steps=[])
        if image.shape != shape:
            raise ValueError("Resolution changed within the shot")
        count += 1
        for name, item in rows.items():
            x, y, width, height = item["box"]
            current = image[y:y+height, x:x+width].copy()
            if name in previous:
                step = _step(cv, previous[name], current)
                item["steps"].append(dict(frame=number, seconds=round(number/fps, 6), **step))
            previous[name] = current
    if count < 2:
        raise ValueError("Need at least two decoded frames")
    for item in rows.values():
        steps = item["steps"]
        item["duplicates"] = [s["frame"] for s in steps if s["duplicate"]]
        item["largest_change"] = max(steps, key=lambda s: s["mean_delta"])["frame"]
        item["untracked"] = sum(s["p90_px"] is None for s in steps)
    return dict(fps=float(fps), first=first, count=count, opencv=cv.__version__, regions=rows)


def timeline(data, path):
    """Fixed scales across regions. Blank sections mean insufficient tracking evidence."""
    rows = data["regions"]
    sheet = Image.new("RGB", (1080, 72+168*len(rows)), "#12161c")
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 14), "P90 travel (px/frame)      |      RGB change (byte scale)      |      Duplicate frames marked in red",
              fill="white", font_size=17)
    series = [("p90_px", "#7ce4d9"), ("mean_delta", "#f2be68")]
    for col, (key, colour) in enumerate(series):
        peak = max((s[key] or 0 for r in rows.values() for s in r["steps"]), default=0)
        for i, (name, row) in enumerate(rows.items()):
            steps = row["steps"]
            x, y = 24+col*536, 66+i*168
            draw.text((x, y-12), f"{name}   /   {key}    0 to {peak:.2f}", fill=colour, font_size=16)
            draw.rectangle((x, y+18, x+486, y+122), fill="#1e252d")
            last = None
            for j, step in enumerate(steps):
                px = x+round(486*j/max(1, len(steps)-1))
                if step["duplicate"]:
                    draw.line((px, y+18, px, y+122), fill="#cb5353")
                if step[key] is None:
                    last = None
                    continue
                pt = (px, y+121-round(102*step[key]/max(peak, 1e-6)))
                draw.line((last or pt, pt), fill=colour, width=2)
                last = pt
            for j in range(5):
                idx = round((len(steps)-1)*j/4)
                draw.text((x+119*j, y+125), str(steps[idx]["frame"]), fill="#b8c2ca", font_size=13)
    sheet.save(path)


def review(path, out, *, start=0, stop=None, regions=None):
    """Read a local constant-rate video. stop is exclusive. Never follow a URL."""
    path, out = Path(path).resolve(), Path(out)
    if not path.is_file():
        raise FileNotFoundError(path)
    if start < 0 or (stop is not None and stop < start+2):
        raise ValueError("Invalid frame range")
    cv = _opencv()
    capture = cv.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("Cannot open the clip with this OpenCV build")
        def frames():
            i = 0
            while stop is None or i < stop:
                ok, frame = capture.read()
                if not ok:
                    if stop is not None:
                        raise ValueError(f"Clip ended before requested frame {stop}")
                    break
                if i >= start:
                    yield cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                i += 1

        data = analyse(frames(), fps=capture.get(cv.CAP_PROP_FPS), first=start, regions=regions)
    finally:
        capture.release()
    out.mkdir(parents=True, exist_ok=True)
    timeline(data, out/"timeline.png")
    (out/"motion.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--regions", type=Path, help="JSON object of named [x,y,width,height] boxes")
    args = parser.parse_args()
    regions = json.loads(args.regions.read_text(encoding="utf8")) if args.regions else None
    review(args.clip, args.out, start=args.start, stop=args.stop, regions=regions)
