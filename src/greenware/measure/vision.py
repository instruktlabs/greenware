"""Compare matched renders in image space. Run with python -m greenware.measure.vision."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _opencv():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("Install greenware[vision] for render comparisons") from exc
    return cv2


def display_rgb(image, matte):
    """Flatten a Pillow image over a solid RGB backdrop in display byte space.

    Use on decoded straight-alpha PNGs before any resizing. Keep masks and
    geometry passes separate. This assumes matching transfer functions and an
    opaque page background without a CSS filter or a second image layer.
    """
    bg = np.asarray(matte)
    if bg.shape != (3,) or bg.dtype.kind not in "iu" or bg.min() < 0 or bg.max() > 255:
        raise ValueError("Expected three RGB bytes for the display backdrop")
    rgba = image.convert("RGBA")
    canvas = Image.new("RGBA", rgba.size, (*map(int, bg), 255))
    return np.asarray(Image.alpha_composite(canvas, rgba).convert("RGB"))


def _inputs(path, mask, background, tolerance, speckle, frame, matte):
    cv = _opencv()
    with Image.open(path) as source:
        rgba = source.convert("RGBA")
    rgb = (display_rgb(rgba, matte) if matte is not None else np.asarray(rgba.convert("RGB")))
    if frame:
        return rgb, np.ones(rgb.shape[:2], dtype=bool), "frame"
    if mask is not None:
        with Image.open(mask) as image:
            if image.size != (rgb.shape[1], rgb.shape[0]):
                raise ValueError("Mask dimensions must match its image")
            foreground = np.asarray(image.convert("L")) >= 128
        method = "mask"
    elif background is not None:
        bg = np.asarray(background)
        if bg.shape != (3,) or bg.dtype.kind not in "iu" or bg.min() < 0 or bg.max() > 255:
            raise ValueError("Expected three RGB bytes for background")
        foreground = cv.inRange(rgb, tuple(map(int, bg-tolerance)), tuple(map(int, bg+tolerance))) == 0
        # Compressed previews can have tiny dark islands in the object
        # and ringing outside it. Never filter ID masks or true alpha.
        if speckle:
            for value in (True, False):
                _, labels, stats, _ = cv.connectedComponentsWithStats((foreground == value).astype("uint8"))
                small = stats[:, cv.CC_STAT_AREA] <= speckle
                small[0] = False
                foreground[small[labels]] = not value
        method = "key"
    else:
        foreground = np.asarray(rgba.getchannel("A")) >= 128
        method = "alpha"
    if not foreground.any() or (method == "alpha" and foreground.all()):
        raise ValueError("Need visible foreground and a useful alpha channel, mask or RGB background")
    return rgb, foreground, method


def _edge_distance(a, b):
    cv = _opencv()
    def outline(mask):
        return mask & ~cv.erode(mask.astype("uint8"), np.ones((3, 3), "uint8")).astype(bool)

    x, y = outline(a), outline(b)
    if not x.any() or not y.any():
        return None
    def distances(source, target):
        field = cv.distanceTransform((~target).astype("uint8"), cv.DIST_L2, cv.DIST_MASK_PRECISE)
        return field[source]

    return round(float(np.percentile(np.concatenate((distances(x, y), distances(y, x))), 95)), 3)


def compare(before, after, out, *, background=None, tolerance=12, masks=None, matte=None,
            regions=None, threshold=18, gain=4, speckle=0, frame=False, sensor_shift=None):
    """Write silhouettes, change maps and matched crops. Regions are named [x,y,width,height] pixels."""
    cv = _opencv()
    if not (0 <= speckle and 0 <= tolerance <= 255 and 1 <= threshold <= 255 and 0 < gain <= 255):
        raise ValueError("Invalid key tolerance, change threshold or display gain")
    if frame and (masks is not None or background is not None):
        raise ValueError("Choose frame, masks or background")
    if masks is not None and (len(masks) != 2 or None in masks or background is not None):
        raise ValueError("Supply two masks or a background")
    ma, mb = masks if masks is not None else (None, None)
    a, left, method = _inputs(before, ma, background, tolerance, speckle, frame, matte)
    b, right, _ = _inputs(after, mb, background, tolerance, speckle, frame, matte)
    if a.shape != b.shape:
        raise ValueError("Render matching camera frames at equal dimensions")
    h, w = left.shape
    valid = (0, 0, w, h)
    if sensor_shift is not None:
        # A camera window displaced by (dx,dy) sees reference point (x,y)
        # at (x-dx,y-dy). Slice exact pixels without fitting or resampling.
        if (not frame or len(sensor_shift) != 2 or any(type(n) is not int for n in sensor_shift)):
            raise ValueError("Use frame=True and a pair of integer sensor offsets")
        dx, dy = sensor_shift
        if abs(dx) >= w or abs(dy) >= h:
            raise ValueError("The shifted frame has no overlap")
        x, y, width, height = valid = (max(0, dx), max(0, dy), w-abs(dx), h-abs(dy))
        aligned = np.zeros_like(b)
        aligned[y:y+height, x:x+width] = b[y-dy:y-dy+height, x-dx:x-dx+width]
        b = aligned
        left.fill(False)
        left[y:y+height, x:x+width] = True
        right = left
    shared, union = left & right, left | right
    delta = cv.absdiff(a, b).max(axis=2)
    delta[~shared] = 0
    changed = (delta >= threshold) | (left ^ right)
    heat = cv.applyColorMap(np.clip(delta.astype(float)*gain, 0, 255).astype("uint8"), cv.COLORMAP_INFERNO)
    heat = cv.cvtColor(heat, cv.COLOR_BGR2RGB)
    heat[delta == 0] = 0
    heat[left & ~right] = (255, 70, 140)
    heat[right & ~left] = (30, 215, 255)

    def measure(box):
        x, y, width, height = box
        if not all(isinstance(n, int) for n in box) or min(x, y) < 0 or min(width, height) < 1 or x+width > w or y+height > h:
            raise ValueError(f"Region {box} outside {w} by {h}")
        r = np.s_[y:y+height, x:x+width]
        n, m = int(shared[r].sum()), int(union[r].sum())
        residual = {}
        if sensor_shift is not None:
            if n != width * height:
                raise ValueError(f"Region {box} extends outside the reprojected overlap {valid}")
            diff = cv.absdiff(a[r], b[r])
            # Aggregate over RGB components, separately from changed pixels.
            sse = int(round(cv.norm(diff, cv.NORM_L2SQR)))
            residual = dict(residual=dict(channels=diff.size, sum_squared=sse,
                                          rms=round((sse / diff.size)**.5, 6), max=int(diff.max()),
                                          changed_channels=int(np.count_nonzero(diff >= threshold))))
        return dict(box=list(box), union_px=m, shared_px=n, changed_px=int(changed[r].sum()), **residual,
                    silhouette_iou=round(n/m, 6) if m and not frame else None,
                    mean_rgb_max_delta=round(float(delta[r].sum())/n, 3) if n else None)

    result = dict(**measure(valid), edge_p95_px=None if frame else _edge_distance(left, right),
                  segmentation=method, background=background, tolerance=tolerance, threshold=threshold,
                  speckle=speckle, heat_gain=gain, opencv=cv.__version__, regions={})
    if matte is not None:
        result["matte"] = list(map(int, matte))
    if sensor_shift is not None:
        result["sensor_shift"] = [dx, dy]
    for name, box in (regions or {}).items():
        result["regions"][name] = measure(box)
    # Group nearby changed pixels for inspection. A connected region is a
    # candidate for review and need not indicate a problem with either asset.
    grouped = cv.dilate(changed.astype("uint8"), np.ones((5, 5), "uint8"))
    if sensor_shift is not None:
        # Dilation may grow a cluster into the excluded border.
        grouped[~shared] = 0
    _, _, stats, _ = cv.connectedComponentsWithStats(grouped)
    result["clusters"] = [measure(row[:4].tolist()) for row in sorted(
        stats[1:], key=lambda row: -int(row[4]))[:5]]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, pixels in (("before-mask", left.astype("uint8")*255),
                         ("after-mask", right.astype("uint8")*255), ("heat", heat)):
        Image.fromarray(pixels).save(out / (name+".png"))
    for i, item in enumerate(list(result["regions"].values()) + result["clusters"]):
        x, y, width, height = item["box"]
        strip = np.concatenate([v[y:y+height, x:x+width] for v in (a, b, heat)], axis=1)
        item["crop"] = f"crop-{i:02}.png"
        Image.fromarray(strip).save(out / item["crop"])
    (out / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    return result


def review(manifest, out):
    """Evaluate view pairs independently and build an overview sheet."""
    manifest, out = Path(manifest), Path(out)
    data = json.loads(manifest.read_text(encoding="utf8"))
    return review_pairs(data["views"], out, defaults=data.get("defaults", {}), root=manifest.parent)


def review_pairs(views, out, *, defaults=None, root=Path(".")):
    """Compare named pairs of pictures relative to root, with optional shared settings."""
    root, out = Path(root), Path(out)
    if not views:
        raise ValueError("Supply at least one named view")
    sheet = Image.new("RGB", (1500, 52+234*len(views)), "#14161b")
    ink = ImageDraw.Draw(sheet)
    for i, title in enumerate(("BEFORE", "AFTER", "MASK A", "MASK B", "CHANGE")):
        ink.text((300*i+16, 12), title, fill="white", font_size=18)
    reports = {}
    for i, (name, spec) in enumerate(views.items()):
        folder = out / f"view-{i:02}"
        args = {**(defaults or {}), **spec}
        a, b = (root / args.pop(k) for k in ("before", "after"))
        if "masks" in args:
            args["masks"] = [root / k for k in args["masks"]]
        r = compare(a, b, folder, **args)
        reports[name] = dict(**r, folder=folder.name, before=spec["before"], after=spec["after"])
        y = 52+234*i
        caption = ("full frame" if r["segmentation"] == "frame" else
                   f"IoU {r['silhouette_iou']}    |    P95 edge shift {r['edge_p95_px']} px")
        if "sensor_shift" in r:
            caption = f"sensor {r['sensor_shift']} px    |    RMS {r['residual']['rms']}"
        ink.text((16, y), f"{name}    |    {caption}    |    {r['changed_px']} changed pixels", fill="#efc690", font_size=16)
        for j, path in enumerate([a, b, folder/'before-mask.png', folder/'after-mask.png', folder/'heat.png']):
            if r["segmentation"] == "frame" and j in (2, 3) and "sensor_shift" not in r:
                ink.text((300*j+16, y+104), "Full frame", fill="#999da2", font_size=16)
                continue
            with Image.open(path) as image:
                tile = (Image.fromarray(display_rgb(image, args["matte"])).convert("RGBA")
                        if j < 2 and args.get("matte") is not None else image.convert("RGBA"))
                tile.thumbnail((294, 200))
                sheet.paste(tile, (j*300+(300-tile.width)//2, y+24), tile)
    sheet.save(out / "overview.png")
    (out / "views.json").write_text(json.dumps(reports, indent=2)+"\n", encoding="utf8")
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    review(args.manifest, args.out)
