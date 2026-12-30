"""Pixel and geometry evidence for validated, matched capture sets."""
from collections import defaultdict
from hashlib import sha256
from html import escape
import json
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from . import temporal, vision


def manifest_schema():
    """Return the portable JSON Schema for a greenware.capture/1 manifest."""
    from greenware.ops.qa_run import _Capture

    data = _Capture.model_json_schema(by_alias=True)
    data["title"] = "Greenware capture manifest v1"
    data["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    return data


def _load(file, *, mode="RGB", shape=None, matte=None):
    with Image.open(file) as im:
        if shape and im.size != shape[::-1]:
            raise ValueError("Geometry passes and render dimensions differ")
        if mode is None and im.mode not in ("I;16", "I", "L", "RGB", "RGBA"):
            raise ValueError("Use 8/16-bit grayscale or RGB geometry passes")
        if matte is not None:
            return vision.display_rgb(im, matte)
        return np.asarray(im.convert(mode) if mode else im)


def _heat(cv, path, delta, valid, full_scale):
    scale = np.clip(delta*(255/full_scale), 0, 255).astype(np.uint8)
    heat = cv.applyColorMap(scale, cv.COLORMAP_INFERNO)[:, :, ::-1].copy()
    heat[~valid | (scale == 0)] = 0
    Image.fromarray(heat).save(path)


def _summary(values):
    if not values.size:
        return dict(mean=None, p95=None, maximum=None)
    return dict(mean=float(np.mean(values)), p95=float(np.percentile(values, 95)),
                maximum=float(np.max(values)))


def _id_map(root, view, shape):
    if not view.ids:
        return None
    ids = _load(root/view.ids, mode=None, shape=shape)
    if ids.ndim == 3:
        return ids[:, :, :3].astype(np.int32) @ np.array([1, 256, 65536], dtype=np.int32)
    return ids


def _geometry(cv, root, folder, view, shared, changed, labels, ids):
    """Measure both buffers in common coverage. ID ownership is candidate-only."""
    result = {}
    events = {"rgb_or_coverage": changed}
    if view.depth:
        a, b = [_load(root/file, mode=None, shape=shared.shape) for file in view.depth]
        if a.ndim != 2 or b.ndim != 2 or a.dtype != b.dtype:
            raise ValueError("Depth needs a matched pair of grayscale PNGs with linear samples")
        delta = np.abs(a.astype(float)-b)*view.depth_scale
        hit = (delta > view.depth_threshold) & shared
        events["depth"] = hit
        result["depth"] = dict(_summary(delta[shared]), changed_px=int(hit.sum()),
                               threshold=view.depth_threshold, scale=view.depth_scale)
        _heat(cv, folder/"depth.png", delta, shared, result["depth"]["maximum"] or 1.)
    if view.normals:
        def unit(file):
            image = _load(root/file, mode=None, shape=shared.shape)
            if image.ndim != 3:
                raise ValueError("Normals need RGB PNGs in a shared coordinate frame")
            v = image[:, :, :3].astype(np.float32)/127.5-1
            norm = np.linalg.norm(v, axis=2)
            return v/np.maximum(norm[:, :, None], .001), norm > .25

        a, left = unit(view.normals[0])
        b, right = unit(view.normals[1])
        valid = shared & left & right
        # Chord length is stable at zero, including exactly equal normal codes.
        delta = np.degrees(2*np.arcsin(np.minimum(np.linalg.norm(a-b, axis=2)*.5, 1.)))
        hit = (delta > view.normal_degrees) & valid
        events["normal"] = hit
        result["normal_degrees"] = dict(_summary(delta[valid]), changed_px=int(hit.sum()),
                                        threshold=view.normal_degrees, valid_px=int(valid.sum()))
        _heat(cv, folder/"normals.png", delta, valid, 90.)
    if ids is not None:
        changed_any = np.logical_or.reduce(list(events.values()))
        values, counts = np.unique(ids[changed_any], return_counts=True)
        ranked = np.argsort(-counts, kind="stable")[:17]
        result["background_events"] = int(np.count_nonzero(changed_any & (ids == 0)))
        result["objects_changed"] = len(values) - int(0 in values)
        owners = []
        for i in ranked:
            value, count = int(values[i]), int(counts[i])
            if not value:
                continue
            mask = ids == value
            box = list(cv.boundingRect((mask & changed_any).astype(np.uint8)))
            owners.append(dict(id=value, label=labels.get(str(value)), box=box,
                               affected_px=count, visible_px=int(mask.sum()),
                               events={name: int((mask & event).sum()) for name, event in events.items()}))
            if len(owners) == 16:
                break
        result["owners"] = owners
    return result


def _detail(cv, image, mask):
    if not mask.any():
        return None
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    lap = cv.Laplacian(gray, cv.CV_32F)
    return round(float(np.mean(np.abs(lap[mask]))), 5)


def _sparkle_input(path, rgb, mask):
    from .sparkles import _frame

    # Partial alpha in a beauty pass can be a hair, leaf or edge sample.
    with Image.open(path) as image:
        if "A" in image.getbands() or "transparency" in image.info:
            mask = mask & (np.asarray(image.convert("RGBA").getchannel("A")) >= 250)
    return _frame(rgb, mask)


def _sparkle_pair(folder, args, threshold, a, b, left, right):
    from .sparkles import _scan

    first = _sparkle_input(args["before"], a, left)
    second = _sparkle_input(args["after"], b, right)
    pair = dict(before=_scan(first, threshold, second), after=_scan(second, threshold, first))
    # Up to six nearest-neighbour insets, including baseline-only changes.
    chosen = {}
    examples = pair["after"]["events"][:3] + pair["before"]["events"][:3]
    for event in sorted(examples, key=lambda e: (e["control"] != "unmatched", -e["strength"])):
        chosen.setdefault(tuple(event["pixel"]), event)
    if chosen:
        sheet = Image.new("RGB", (348, len(chosen)*183), "#171c24")
        pen = ImageDraw.Draw(sheet)
        for i, ((x, y), event) in enumerate(chosen.items()):
            pen.text((8, i*183+2), f"Before +{first.delta[y, x]}    [{x}, {y}]", fill="white")
            pen.text((182, i*183+2), f"After +{second.delta[y, x]}    {event['control']}", fill="white")
            for j, im in enumerate((a, b)):
                crop = im[max(0, y-15):y+16, max(0, x-15):x+16]
                patch = Image.fromarray(crop).resize((crop.shape[1]*5, crop.shape[0]*5), Image.Resampling.NEAREST)
                xx, yy = 9+j*174, 22+i*183
                sheet.paste(patch, (xx, yy))
                u, v = xx+min(x, 15)*5+2, yy+min(y, 15)*5+2
                pen.ellipse((u-11, v-11, u+11, v+11), outline="#19ffbd", width=1)
        sheet.save(folder/"sparkles.png")
        pair["crop"] = "sparkles.png"
    return pair


def _pair(cv, root, stage, view, args, index, labels, ppd, sparkles=None):
    folder = stage/f"view-{index:03}"
    report = vision.compare(out=folder, **args)
    a, b = (_load(args[key], matte=view.matte) for key in ("before", "after"))
    left, right = (_load(folder/f"{key}-mask.png", mode="L") > 0 for key in ("before", "after"))
    shared = left & right
    changed = ((cv.absdiff(a, b).max(axis=2) >= report["threshold"]) & shared) | (left ^ right)
    result = {**report, "folder": folder.name, "capture": view.model_dump(exclude_none=True)}
    labels = {**labels, **view.labels}
    ids = _id_map(root, view, shared.shape)
    result["geometry"] = _geometry(cv, root, folder, view, shared, changed, labels, ids)
    if view.features:
        from .feature_review import measure_features

        result["features"] = measure_features(cv, folder, view, (a, b), (left, right), ids, labels)
    del ids
    if sparkles is not None:
        result["sparkles"] = _sparkle_pair(folder, args, sparkles, a, b, left, right)
    interior = cv.erode(shared.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    result["detail"] = {}
    for name, box in [("full", report["box"]), *view.regions.items()]:
        x, y, width, height = box
        roi = np.s_[y:y+height, x:x+width]
        da, db = [_detail(cv, rgb[roi], interior[roi]) for rgb in (a, b)]
        result["detail"][name] = dict(before=da, after=db, ratio=round(db/da, 5) if da else None)
    if ppd is not None:
        from .perceptual import flip_error

        error = flip_error(a, b, ppd=ppd)
        union = left | right
        _heat(cv, folder/"flip.png", error, union, 1.)
        result["flip"] = dict(ppd=ppd, **_summary(error[union]), regions={})
        for name, (x, y, width, height) in view.regions.items():
            roi = np.s_[y:y+height, x:x+width]
            result["flip"]["regions"][name] = _summary(error[roi][union[roi]])
    owners = result["geometry"].get("owners", [])
    if owners:
        outline = Image.fromarray(b)
        pen = ImageDraw.Draw(outline)
        for obj in owners:
            x, y, width, height = obj["box"]
            pen.rectangle((x, y, x+width-1, y+height-1), outline="#62ffcf", width=2)
            pen.text((x, max(0, y-20)), str(obj["id"]), fill="#62ffcf", stroke_width=2,
                     stroke_fill="#152629", font_size=16)
        outline.save(folder/"owners.png")
    if view.anchors:
        points = np.asarray(list(view.anchors.values()))
        if (points < 0).any() or (points >= a.shape[1::-1]).any():
            raise ValueError("Anchor coordinates must fall within the frame")
        errors = np.linalg.norm(points[:, 1:]-points[:, :1], axis=2)
        result["anchors_px"] = dict(before=_summary(errors[:, 0]), after=_summary(errors[:, 1]),
                                    per_anchor={name: row.tolist() for name, row in zip(view.anchors, errors)})
        overlay = Image.fromarray(np.concatenate([a, b], axis=1))
        pen = ImageDraw.Draw(overlay)
        for ref, before, after in points:
            for offset, candidate in ((0, before), (a.shape[1], after)):
                x, y = ref + [offset, 0]
                u, v = candidate + [offset, 0]
                pen.line((x, y, u, v), fill="white", width=2)
                pen.ellipse((x-4, y-4, x+4, y+4), outline="#4ce1ff", width=2)
                pen.ellipse((u-2, v-2, u+2, v+2), fill="#ffe559")
        overlay.save(folder/"anchors.png")
    result["pixels_sha256"] = {k: sha256(im.tobytes()).hexdigest()
                                for k, im in (("before", a), ("after", b))}
    for name, rgb in (("before", a), ("after", b)):
        preview = Image.fromarray(rgb)
        preview.thumbnail((1280, 960))
        preview.save(folder/f"{name}.png")
    return result


def _sparkle_motion(rows, key, reports, pairs, stage):
    from .sparkles import _motion

    def read(view):
        source = pairs[view.name][key]
        folder = stage/reports[view.name]["folder"]
        mask = _load(folder/f"{key}-mask.png", mode="L") > 0
        return _sparkle_input(source, _load(source, matte=view.matte), mask)

    timeline = []
    previous = current = following = None
    last = -2
    for i in range(1, len(rows)-1):
        record = reports[rows[i].name]["sparkles"][key]
        if not record["events"]:
            continue
        if last+1 == i:
            previous, current, following = current, following, read(rows[i+1])
        else:
            previous = current = following = None
            previous, current, following = map(read, rows[i-1:i+2])
        last = i
        _motion(record, previous, current, following)
        singles = [e for e in record["events"] if e["motion"] == "single-frame"]
        timeline.append(dict(frame=rows[i].frame, view=rows[i].name, single_frame=len(singles),
                             unmatched=sum(e["control"] == "unmatched" for e in singles)))
    return timeline


def _motions(views, pairs, stage, fps, dense_flow, reports=None):
    groups = defaultdict(list)
    for v in views:
        if v.sequence:
            groups[(v.split, v.camera, v.light, v.sequence)].append(v)
    sequences = []
    for index, ((split, camera, light, name), rows) in enumerate(groups.items()):
        rows.sort(key=lambda v: v.frame)
        frames = [v.frame for v in rows]
        rates = {v.fps or fps for v in rows}
        stride = np.diff(frames)
        if len(rows) < 2 or min(stride) <= 0 or len(set(stride)) > 1 or len(rates) != 1:
            raise ValueError("Need at least two unique, evenly spaced replay frames with a common fps")
        folder = stage/f"sequence-{index:03}"
        folder.mkdir()
        data = dict(split=split, camera=camera, light=light, name=name, frames=frames,
                    folder=folder.name, fps=rates.pop(), stride=int(stride[0]))
        with Image.open(pairs[rows[0].name]["before"]) as frame:
            boxes = {"full": [0, 0, *frame.size]}
        for region, box in rows[0].regions.items():
            if min(box[2:]) >= 8 and all(r.regions.get(region) == box for r in rows):
                boxes[region] = box
        for key in ("before", "after"):
            images = (_load(pairs[r.name][key], matte=r.matte) for r in rows)
            item = temporal.analyse(images, fps=data["fps"]/data["stride"], regions=boxes)
            for row in item["regions"].values():
                row["duplicates"] = [frames[i] for i in row["duplicates"]]
                row["largest_change"] = frames[row["largest_change"]]
                for step in row["steps"]:
                    step["frame"] = frames[step["frame"]]
                    step["seconds"] = round(step["frame"]/data["fps"], 6)
            item.update(first=frames[0], fps=data["fps"], stride=data["stride"])
            temporal.timeline(item, folder/f"{key}.png")
            if dense_flow:
                from .flow import motion_residual

                previous = _load(pairs[rows[0].name][key], matte=rows[0].matte)
                aligned = []
                worst = -1
                for view in rows[1:]:
                    current = _load(pairs[view.name][key], matte=view.matte)
                    metrics, residual = motion_residual(previous, current)
                    previous = current
                    aligned.append(dict(frame=view.frame, **metrics))
                    score = metrics["aligned_mean"]
                    if score is not None and score > worst:
                        worst = score
                        valid = np.isfinite(residual)
                        _heat(vision._opencv(), folder/f"{key}-residual.png",
                              np.nan_to_num(residual), valid, 64.)
                        item["largest_residual"] = view.frame
                item["motion_compensated"] = aligned
            if reports is not None and "sparkles" in reports[rows[0].name]:
                item["sparkles"] = _sparkle_motion(rows, key, reports, pairs, stage)
            data[key] = item
        data["new_duplicates"] = sorted(set(data["after"]["regions"]["full"]["duplicates"]) -
                                        set(data["before"]["regions"]["full"]["duplicates"]))
        if reports is not None and any(row.features for row in rows):
            from .feature_review import tracks

            data["features"] = tracks(rows, reports)
        sequences.append(data)
    return sequences


def _evidence(items):
    by_split = {s: [r for r in items if r["capture"]["split"] == s] for s in ("train", "holdout")}
    splits, warnings = {}, []
    for key, rows in by_split.items():
        if not rows:
            warnings.append(f"No {key} views supplied.")
            continue
        captures = [row["capture"] for row in rows]
        changed = sum(row["changed_px"] for row in rows)
        coverage = sum(row["union_px"] for row in rows)
        drops = [r["capture"]["name"] for r in rows if any(
            d["ratio"] is not None and d["ratio"] < .8 for d in r["detail"].values())]
        splits[key] = dict(count=len(rows), cameras=len({v["camera"] for v in captures}),
                           lights=len({v["light"] for v in captures}), poses=len({v["pose"] for v in captures}),
                           changed_px=changed, union_px=coverage,
                           changed_fraction=round(changed/coverage, 6) if coverage else None,
                           detail_drop_count=len(drops))
        if drops:
            warnings.append(f"Review local detail loss in {len(drops)} {key} pair(s).")
        if any("features" in row for row in rows):
            from .feature_review import summarize

            summary = summarize(rows)
            splits[key]["features"] = summary
            excluded = summary["sites"] - summary["supported"]
            if excluded:
                warnings.append(f"Review {excluded} weak, clipped or masked feature site(s) in {key}.")
            if summary["insufficient"]:
                warnings.append(f"Insufficient support for {summary['insufficient']} feature guide(s) in {key}.")
    if by_split["train"] and by_split["holdout"]:
        for attr in ("camera", "light", "pose", "sequence"):
            def labels(split):
                return {r["capture"][attr] for r in by_split[split] if attr in r["capture"]}

            new = labels("holdout")-labels("train")
            splits["holdout"][f"new_{attr}s"] = sorted(new)
            if attr in ("camera", "sequence") and labels("train") and not new:
                warnings.append(f"No independent {attr} in holdout.")
        train = {digest for row in by_split["train"] for digest in row["pixels_sha256"].values()}
        reused = [r["capture"]["name"] for r in by_split["holdout"]
                  if train.intersection(r["pixels_sha256"].values())]
        splits["holdout"]["reused_pixels"] = reused
        if reused:
            warnings.append(f"{len(reused)} holdout pair(s) repeat training pixels. Check capture independence.")
    if len({r["capture"]["light"] for r in items}) < 2:
        warnings.append("Only one lighting environment supplied.")
    return splits, warnings


def _overview(items, stage):
    # Bound the single MCP response. The local interactive report covers every view.
    ordered = []
    for split in ("holdout", "train"):
        rows = [r for r in items if r["capture"]["split"] == split]
        ordered.extend(rows[:3])
    ordered.extend(r for r in items if r not in ordered and len(ordered) < 6)
    sheet = Image.new("RGB", (1152, 50+248*len(ordered)), "#131921")
    draw = ImageDraw.Draw(sheet)
    for i, title in enumerate(("BASELINE", "CANDIDATE", "CHANGE")):
        draw.text((16+i*384, 14), title, fill="#9bc8d0", font_size=17)
    for j, row in enumerate(ordered):
        view = row["capture"]
        text = f"{view['split'].upper()}    {view['name']}    /    {view['light']}    /    {view['pose']}"
        draw.text((16, 48+j*248), text[:108], fill="white", font_size=15)
        for i, name in enumerate(("before", "after", "heat")):
            with Image.open(stage/row["folder"]/f"{name}.png") as im:
                im.thumbnail((370, 215))
                sheet.paste(im, (i*384+(384-im.width)//2, 72+j*248+(215-im.height)//2))
    sheet.save(stage/"overview.png")


def _surface_table(samples):
    """Include local studio candidates. Imported captures may carry arbitrary metadata."""
    if not isinstance(samples, list) or not samples:
        return ""
    rows = []

    def cell(value):
        if not isinstance(value, dict):
            return ""
        if value.get("status") != "candidate":
            return escape(str(value.get("status", "")))
        text = f"{value.get('label')} · material {value.get('material')} {value.get('material_name')} · face {value.get('triangle')}"
        uv = value.get("uv0")
        if (isinstance(uv, list) and len(uv) == 2
                and all(type(x) in (int, float) and abs(x) <= 1.e6 for x in uv)):
            text += f" · UV ({uv[0]:.4f}, {uv[1]:.4f})"
        return escape(text)

    for p in samples[:24]:
        if isinstance(p, dict):
            rows.append(f"<tr><td>{escape(str(p.get('pixel')))}</td><td>{escape(str(p.get('delta')))}</td>"
                        f"<td>{cell(p.get('before'))}</td><td>{cell(p.get('after'))}</td></tr>")
    return ("<details><summary>Surface candidates</summary><p>Use the GLB source order. Check edges and "
            "overlapping surfaces in another view.</p><table><tr><th>Pixel</th><th>Δ</th><th>Baseline</th>"
            "<th>Candidate</th></tr>" + "".join(rows) + "</table></details>")


def _html(data, stage):
    title = escape(data["asset"]+" / "+data["scene"])
    markup = ["""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Greenware capture review</title>
<style>
body{background:#12171e;color:#e7edef;font:16px system-ui;max-width:1160px;margin:auto;padding:2rem}
a{color:#9cd8dc} h2{margin:.5em 0} article,section{border-top:1px solid #607580;padding:1.2em 0}
nav{position:sticky;top:0;z-index:1;background:#12171e;padding:.6em 0}
button,input{accent-color:#98dbee;margin-right:.6em} button{padding:.5em .9em}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:.7em;align-items:center}
.wipe{position:relative}.wipe img+img{position:absolute;inset:0;clip-path:inset(0 50% 0 0)}
img{display:block;width:100%;height:auto} details{margin:1em 0}summary{cursor:pointer;color:#9cd8dc}
small{color:#a6bbc5} .warnings{color:#ffc499}
</style>""", f"<h1>{title}</h1><a href='qa.json'>Structured evidence</a> · "
             "<a href='overview.png'>Contact sheet</a><p>Drag to reveal the candidate on the left. "
             "Baseline on the right. Compare the heatmap and open local crops below.</p>"]
    markup.extend(f"<p class='warnings'>{escape(w)}</p>" for w in data["warnings"])
    markup.append("""<nav><button onclick="choose('')">All</button>
        <button onclick="choose('train')">Training</button>
        <button onclick="choose('holdout')">Holdouts</button></nav>""")
    for row in data["views"].values():
        v, folder = row["capture"], row["folder"]
        heading = escape(" / ".join(v[k] for k in ("name", "camera", "light", "pose")))
        markup.append(f"""<article data-split="{v['split']}"><small>{v['split'].upper()}</small>
<h2>{heading}</h2><p>{row['changed_px']} changed pixels · Detail ratio {row['detail']['full']['ratio']}
 · Silhouette IoU {row['silhouette_iou']}</p>
<div class="pair"><div><div class="wipe"><img loading="lazy" src="{folder}/before.png" alt="Baseline">
<img loading="lazy" src="{folder}/after.png" alt="Candidate"></div>
<input type="range" style="width:100%" aria-label="Candidate coverage"
oninput="this.previousElementSibling.lastElementChild.style.clipPath='inset(0 '+(100-this.value)+'% 0 0)'"></div>
<a href="{folder}/heat.png"><img loading="lazy" src="{folder}/heat.png" alt="Difference heatmap"></a></div>""")
        for kind, key in [("depth", "depth"), ("normals", "normal_degrees")]:
            if key in row["geometry"]:
                markup.append(f"<a href='{folder}/{kind}.png'>{kind} · "
                              f"{row['geometry'][key]['changed_px']} affected pixels</a> ")
        if "flip" in row:
            markup.append(f"<p><a href='{folder}/flip.png'>FLIP at {row['flip']['ppd']} pixels per degree</a>"
                          f" · mean {row['flip']['mean']:.4f} · p95 {row['flip']['p95']:.4f}</p>")
        if row["geometry"].get("owners"):
            markup.append(f"<p><a href='{folder}/owners.png'>Object ID boxes</a></p>")
        if "anchors_px" in row:
            anchors = row["anchors_px"]
            markup.append(f"<p><a href='{folder}/anchors.png'>Reference anchors</a> · mean error "
                          f"{anchors['before']['mean']:.2f} → {anchors['after']['mean']:.2f} px</p>")
        if "features" in row:
            from .feature_review import feature_html

            markup.append(feature_html(row))
        if "sparkles" in row:
            pair = row["sparkles"]
            a, b = pair["before"], pair["after"]
            markup.append(f"<details><summary>Bright points and streaks · {a['candidates']} before, "
                          f"{b['candidates']} after</summary><p>Nearest-neighbour crops. "
                          "Repeated marks, intended glints and thin lines may be legitimate.</p>")
            if pair.get("crop"):
                markup.append(f"<img style='width:348px;max-width:100%' loading='lazy' "
                              f"src='{folder}/sparkles.png' alt='Paired magnified bright peaks'>")
            for key in ("before", "after"):
                ranked = sorted(pair[key]["events"], key=lambda e: e.get("motion") != "single-frame")
                for e in ranked[:6]:
                    markup.append(f"<p>{key} · {e['kind']} at {e['pixel']} · +{e['delta']} luma "
                                  f"· {e['control']} control · {e.get('motion', 'no temporal check')}</p>")
            markup.append("</details>")
        markup.append(_surface_table(v.get("metadata", {}).get("surface_hits")))
        for owner in row["geometry"].get("owners", []):
            label = escape(owner["label"] or str(owner["id"]))
            markup.append(f"<p>{label} · {owner['affected_px']} affected pixels · box {owner['box']}</p>")
        crops = list(row["regions"].items())+[(f"Change {i+1}", c) for i, c in enumerate(row["clusters"])]
        for name, crop in crops:
            ratio = row["detail"].get(name, {}).get("ratio")
            detail = f" · detail ratio {ratio}" if ratio is not None else ""
            markup.append(f"<details><summary>{escape(name)} · {crop['changed_px']} changed pixels{detail}</summary>"
                          f"<img loading='lazy' src='{folder}/{crop['crop']}' alt='Baseline, candidate, change'></details>")
        markup.append("</article>")
    for seq in data["sequences"]:
        title = escape(" / ".join(seq[key] for key in ("name", "camera", "light")))
        markup.append(f"<section data-split='{seq['split']}'><h2>Motion · {title}</h2>")
        if seq["new_duplicates"]:
            markup.append(f"<p class='warnings'>New repeat at replay frames {seq['new_duplicates']}</p>")
        for side in ("before", "after"):
            for sample in seq[side].get("sparkles", []):
                if sample["unmatched"]:
                    markup.append(f"<p>{side} · frame {sample['frame']} · "
                                  f"{sample['unmatched']} unmatched single-frame bright events</p>")
        folders = [r["folder"] for r in sorted(
            (r for r in data["views"].values() if all(r["capture"].get(k) == seq[k]
             for k in ("split", "camera", "light")) and r["capture"].get("sequence") == seq["name"]),
            key=lambda r: r["capture"]["frame"])]
        markup.append(f"""<div class="motion" data-folders="{','.join(folders)}" data-start="{seq['frames'][0]}"
data-step="{seq['stride']}" data-rate="{seq['fps']/seq['stride']}">
<div class="pair"><img src="{folders[0]}/before.png" alt="Baseline"><img src="{folders[0]}/after.png" alt="Candidate"></div>
<button onclick="play(this)">Play</button><input type="range" min="0" max="{len(folders)-1}" value="0"
style="width:60%" aria-label="Synchronized frame" oninput="seek(this)"><output>{seq['frames'][0]}</output>""")
        if "features" in seq:
            from .feature_review import track_html

            markup.append(track_html(seq))
        markup.append("</div>")
        for key in ("before", "after"):
            if "largest_residual" in seq[key]:
                markup.append(f"<a href='{seq['folder']}/{key}-residual.png'>Largest {key} aligned residual"
                              f" at tick {seq[key]['largest_residual']}</a>")
            markup.append(f"<p>{key}</p><img loading='lazy' src='{seq['folder']}/{key}.png' alt='Motion timeline'>")
        markup.append("</section>")
    markup.append("""<script>
function seek(slider){
    const parent=slider.parentElement, data=parent.dataset;
    const folder=data.folders.split(',')[+slider.value], imgs=parent.querySelectorAll('img');
    imgs[0].src=folder+'/before.png'; imgs[1].src=folder+'/after.png';
    parent.querySelectorAll('img[data-crops]').forEach(img=>img.src=img.dataset.crops.split(',')[+slider.value]);
    parent.querySelector('output').value=(+data.start)+slider.value*data.step;
}
function play(button){
    const slider=button.nextElementSibling, parent=button.parentElement;
    if (button.timer){clearInterval(button.timer);button.timer=null;button.textContent='Play';return;}
    button.textContent='Pause';
    button.timer=setInterval(()=>{slider.value=(+slider.value+1)%(+slider.max+1);seek(slider)},
                             1000/parent.dataset.rate)
}
function choose(split){document.querySelectorAll('[data-split]').forEach(
        node=>node.hidden=!!split && node.dataset.split!==split)}</script>""")
    (stage/"index.html").write_text("\n".join(markup), encoding="utf8")


def inspect_capture(capture, pairs, root, stage):
    """Build inspection artifacts in an empty staging directory."""
    start = perf_counter()
    cv = vision._opencv()
    reports = {v.name: _pair(cv, root, stage, v, pairs[v.name], i, capture.labels, capture.flip_ppd,
                             capture.sparkles)
               for i, v in enumerate(capture.views)}
    sequences = _motions(capture.views, pairs, stage, capture.fps, capture.dense_flow, reports)
    items = list(reports.values())
    splits, warnings = _evidence(items)
    if capture.metadata.get("renderer") == "look-1" and capture.metadata.get("comparison") == "clay versus authored materials":
        warnings.insert(0, "Clay versus authored materials. Colour differences are expected in this study.")
    if capture.metadata.get("renderer") == "look-1" and capture.metadata.get("pose") == "neutral bind":
        warnings.insert(0, "Neutral bind study only. No animation, host shaders, simulation or gameplay was evaluated.")
    if capture.sparkles is not None:
        limited = sum(r["sparkles"][key]["density_limited"] or
                      r["sparkles"][key]["retained"] < r["sparkles"][key]["candidates"]
                      for r in items for key in ("before", "after"))
        if limited:
            warnings.append(f"Bright peak lists limited in {limited} image(s). Mask a smaller region to inspect.")
        n = sum(t["unmatched"] for s in sequences for t in s["after"]["sparkles"])
        if n:
            warnings.append(f"Review {n} unmatched single-frame bright event(s) in candidate sequences.")
    stalled = [s for s in sequences if s["new_duplicates"]]
    if stalled:
        warnings.append(f"Review new repeated frames in {len(stalled)} sequence(s).")
    worse = [r for r in items if "anchors_px" in r and
             r["anchors_px"]["after"]["mean"] > r["anchors_px"]["before"]["mean"]+.5]
    if worse:
        warnings.append(f"Mean reference error rose by over half a pixel in {len(worse)} pair(s).")
    _overview(items, stage)
    data = dict(schema="greenware.qa/1", asset=capture.asset, scene=capture.scene,
                metadata=capture.metadata, telemetry=capture.telemetry, opencv=cv.__version__,
                splits=splits, warnings=warnings, views=reports, sequences=sequences)
    if capture.recording:
        from .perceptual import record_inspection

        data["recording"] = record_inspection(data, stage)
    _html(data, stage)
    data["inspection_seconds"] = round(perf_counter()-start, 4)
    (stage/"qa.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    return data
