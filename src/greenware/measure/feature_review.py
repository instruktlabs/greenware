"""Matched image feature measurements for a validated capture pair."""
from html import escape

import numpy as np
from PIL import Image, ImageDraw

from .trace import trace_feature


def _line(cv, rgb, coverage, spec):
    # Only convert the searchable strip's bounding box. Keep the extra pixel
    # for bilinear probes and report positions in the original image frame.
    guide = np.asarray(spec.guide)
    size = np.array(rgb.shape[1::-1])
    if np.any(guide < 0) or np.any(guide > size - 1):
        raise ValueError("Feature guide lies outside the image")
    pad = spec.radius + int(np.ceil(spec.width)) + 2
    origin = np.maximum(0, guide.min(axis=0).astype(int) - pad)
    x, y = origin
    u, v = np.minimum(size, np.ceil(guide.max(axis=0)).astype(int) + pad + 1)
    gray = cv.cvtColor(rgb[y:v, x:u], cv.COLOR_RGB2GRAY)
    settings = spec.model_dump(exclude={"guide", "min_contrast", "min_fraction"})
    trace = trace_feature(gray, guide-origin, **settings)
    points = trace.xy + origin
    ix, iy = np.floor(points + .5).astype(int).T
    return dict(xy=points, offset=trace.offset, contrast=trace.contrast,
                weak=trace.contrast <= spec.min_contrast, clipped=trace.clipped,
                masked=~coverage[iy, ix])


def _overlay(path, images, lines, guide, valid, focus):
    # A fixed local window keeps hairline differences readable on large frames.
    w, h = images[0].shape[1::-1]
    width, height = min(112, w), min(72, h)
    x = int(np.clip(round(focus[0])-width//2, 0, w-width))
    y = int(np.clip(round(focus[1])-height//2, 0, h-height))
    scale = 4
    size = width*scale, height*scale
    sheet = Image.new("RGB", (size[0]*2+4, size[1]*2+4), "#141a24")

    def screen(xy):
        return tuple(np.rint((xy-[x, y]+.5)*scale-.5).astype(int))

    for i, (source, line, color) in enumerate(zip(images, lines, ("#5ef2ff", "#ffce62"))):
        crop = Image.fromarray(source[y:y+height, x:x+width]).resize(size, Image.Resampling.NEAREST)
        sheet.paste(crop, ((size[0]+4)*i, 0))
        marked = crop.point(lambda value: round(.55*value))
        draw = ImageDraw.Draw(marked)
        for g in guide:
            draw.point(screen(g), fill="white")
        for j, p in enumerate(line["xy"]):
            u, v = screen(p)
            if valid[j]:
                if j and valid[j-1]:
                    draw.line([screen(line["xy"][j-1]), (u, v)], fill=color, width=2)
                draw.ellipse((u-2, v-2, u+2, v+2), fill=color)
            else:
                for d in (-3, 3):
                    draw.line((u-3, v-d, u+3, v+d), fill="#ff667e", width=2)
        sheet.paste(marked, ((size[0]+4)*i, size[1]+4))
    sheet.save(path)
    return dict(file=path.name, box=[x, y, width, height], scale=scale)


def _measure(cv, folder, number, spec, images, masks, ids, labels, hits):
    a, b = lines = [_line(cv, rgb, mask, spec) for rgb, mask in zip(images, masks)]
    reasons = {reason: a[reason] | b[reason] for reason in ("weak", "clipped", "masked")}
    ok = ~np.logical_or.reduce(list(reasons.values()))
    shift = b["offset"]-a["offset"]
    # Avoid reporting a precise bend from a few surviving pixels on a lost path.
    supported = bool(ok.sum() >= 2 and ok.mean() >= spec.min_fraction)
    median = float(np.median(shift[ok])) if supported else None
    centered = shift - (median or 0.)
    points = np.floor(b["xy"]+.5).astype(int)
    values = ids[points[:, 1], points[:, 0]] if ids is not None else None

    def peak(signal):
        i = int(np.argmax(np.where(ok, abs(signal), -1.)))
        pixel = points[i].tolist()
        result = dict(site=i, pixel=pixel, signed_px=float(signal[i]))
        if values is not None:
            owner = int(values[i])
            x, y = pixel
            nearby = np.unique(ids[max(0,y-1):y+2, max(0,x-1):x+2])
            result.update(id=owner, label=labels.get(str(owner)) if owner else None,
                          nearby_ids=nearby.tolist())
        if isinstance(hits, list):
            for j, hit in enumerate(hits[:24]):
                if isinstance(hit, dict) and hit.get("pixel") == pixel:
                    result["surface_hit_index"] = j
                    break
        return result

    peak_shift = peak(shift) if supported else None
    peak_shape = peak(centered) if supported else None
    focus = (peak_shape if peak_shape and abs(peak_shape["signed_px"]) >= .25 else peak_shift)
    centre = b["xy"][focus["site"]] if focus else np.asarray(spec.guide[len(ok)//2])
    crop = _overlay(folder/f"feature-{number:02}.png", images, lines, np.asarray(spec.guide), ok, centre)
    result = dict(feature=spec.feature, crop=crop, sites=len(ok), supported=int(ok.sum()),
                  fraction=float(ok.mean()), **{k: int(v.sum()) for k, v in reasons.items()},
                  shift_median_px=median, peak_shift=peak_shift, peak_shape=peak_shape,
                  shape_mae_px=float(np.mean(abs(centered[ok]))) if supported else None,
                  valid=ok.tolist(), shift_px=[float(s) if v else None for s, v in zip(shift, ok)])
    for side, line in zip(("before", "after"), lines):
        result[side] = {k: value.tolist() for k, value in line.items()}
    if values is not None:
        result["after"]["ids"] = values.tolist()
    return result


def measure_features(cv, folder, view, images, masks, ids, labels):
    """Keep masks and ID coordinates tied to each side's tracked position."""
    result = {}
    for number, (name, spec) in enumerate(view.features.items()):
        try:
            result[name] = _measure(cv, folder, number, spec, images, masks, ids, labels,
                                    view.metadata.get("surface_hits"))
        except ValueError as exc:
            raise ValueError(f"Feature {name[:32]} in {view.name[:32]}: {exc}") from exc
    return result


def summarize(rows):
    """Summarize support and worst magnitudes within one pre-assigned split."""
    entries = [(row["capture"]["name"], name, f)
               for row in rows for name, f in row.get("features", {}).items()]
    if not entries:
        return None

    def worst(key):
        eligible = [(view, name, f[key]) for view, name, f in entries if f[key] is not None]
        if not eligible:
            return None
        view, name, value = max(eligible, key=lambda r: abs(r[2]))
        return dict(view=view, feature=name, value_px=value)

    return dict(guides=len(entries), sites=sum(f["sites"] for _, _, f in entries),
                supported=sum(f["supported"] for _, _, f in entries),
                insufficient=sum(f["shift_median_px"] is None for _, _, f in entries),
                largest_median_shift=worst("shift_median_px"), largest_shape_mae=worst("shape_mae_px"))


def feature_html(row):
    parts = []
    for name, f in row.get("features", {}).items():
        shift, shape = f["shift_median_px"], f["shape_mae_px"]
        stats = "Insufficient support" if shift is None else f"median {shift:+z.2f} px"
        if shape is not None:
            stats += f" · shape MAE {shape:.2f} px"
        parts.append(f"<details><summary>{escape(name)} · {f['feature']} · {stats} · "
                     f"{f['supported']}/{f['sites']} sites</summary>"
                     f"<p>Weak {f['weak']} · clipped {f['clipped']} · masked {f['masked']}. "
                     "Shared exclusions in pink. White points mark the guide.</p>"
                     "<p>Baseline left in cyan · candidate right in amber · original samples above.</p>"
                     f"<img loading='lazy' style='max-width:900px' src='{row['folder']}/{f['crop']['file']}' "
                     "alt='Nearest-neighbour detail and supported paths'>")
        for title, peak in (("Peak shift", f["peak_shift"]), ("Peak centered residual", f["peak_shape"])):
            if peak:
                owner = ""
                if "id" in peak:
                    owner = " · ID " + str(peak["id"]) + " " + escape(peak.get("label") or "")
                    if len(peak["nearby_ids"]) > 1:
                        owner += f" · boundary {peak['nearby_ids']}"
                if "surface_hit_index" in peak:
                    owner += f" · surface sample {peak['surface_hit_index']+1}"
                parts.append(f"<p>{title} {peak['signed_px']:+z.2f} px at {peak['pixel']}{owner}</p>")
        parts.append("</details>")
    return "".join(parts)


def tracks(rows, reports):
    """Preserve replay ticks, including missing evidence. No cross-split matching."""
    result = {}
    for row in rows:
        report = reports[row.name]
        for name, f in report.get("features", {}).items():
            result.setdefault(name, []).append(dict(
                frame=row.frame, view=row.name, supported=f["supported"], sites=f["sites"],
                shift_median_px=f["shift_median_px"], shape_mae_px=f["shape_mae_px"],
                crop=report["folder"]+"/"+f["crop"]["file"]))
    return result


def track_html(seq):
    parts = []
    for name, rows in seq["features"].items():
        parts.append(f"<details><summary>{escape(name)} · {len(rows)} guided frames</summary>")
        if len(rows) == len(seq["frames"]):
            files = ",".join(r["crop"] for r in rows)
            parts.append(f"<img loading='lazy' data-crops='{files}' src='{rows[0]['crop']}' "
                         "style='max-width:900px' alt='Local feature overlay at replay tick'>")
        parts.append("<table style='border-spacing:1em .4em;text-align:right;font-variant-numeric:tabular-nums'>"
                     "<tr><th>Frame</th><th>Support</th><th>Shift px</th><th>Shape MAE px</th></tr>")
        for row in rows:
            shift, shape = row["shift_median_px"], row["shape_mae_px"]
            cells = ("<td colspan='2'>Insufficient support</td>" if shift is None
                     else f"<td>{shift:+z.2f}</td><td>{shape:.2f}</td>")
            parts.append(f"<tr><td><a href='{row['crop']}'>{row['frame']}</a></td>"
                         f"<td>{row['supported']}/{row['sites']}</td>{cells}</tr>")
        parts.append("</table></details>")
    return "".join(parts)
