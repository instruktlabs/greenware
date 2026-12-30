"""Bounded local search on trusted render callbacks. No code or commands in captures."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw

from .vision import _opencv


@dataclass(frozen=True)
class Control:
    """One continuous editable value and the stable positive ID codes it can change."""
    value: float
    low: float
    high: float
    step: float
    owners: tuple[int, ...]


@dataclass(frozen=True)
class View:
    camera: str
    light: str
    pose: str
    sequence: str | None = None
    frame: int = 0
    fps: float = 30.


@dataclass(frozen=True)
class Frame:
    """Matched RGB bytes, discrete part IDs (0 background) and optional landmark pixels."""
    rgb: np.ndarray
    ids: np.ndarray
    anchors: dict[str, tuple[float, float]] = field(default_factory=dict)


def _validate(controls, train, holdout, rounds, budget):
    if not controls or len(controls) > 32 or not 1 <= rounds <= 10 or not 1 <= budget <= 128:
        raise ValueError("Use 1..32 controls, 1..10 rounds and 1..128 trial renders")
    for name, c in controls.items():
        if (not re.fullmatch("[A-Za-z_][A-Za-z0-9_]{0,63}", name)
                or not np.all(np.isfinite([c.value, c.low, c.high, c.step]))
                or not c.low <= c.value <= c.high or not 0 < c.step <= c.high-c.low
                or not c.owners or any(type(o) is not int or not 1 <= o <= 65535 for o in c.owners)):
            raise ValueError("Check control names, bounds, steps and positive 16-bit owner IDs")
    if not train or not holdout or len(train)+len(holdout) > 256:
        raise ValueError("Require training and holdout views, at most 256 total")
    for key in ("camera", "light", "sequence"):
        a, b = ({getattr(v, key) for v in views} - {None} for views in (train, holdout))
        if a & b:
            raise ValueError(f"Reserve independent holdout {key} labels")
    if any(v.sequence for v in train) and not any(v.sequence for v in holdout):
        raise ValueError("Reserve a separate motion sequence")
    for views in (train, holdout):
        tracks = defaultdict(list)
        for v in views:
            if not all(tag and tag.isprintable() and len(tag) <= 128 for tag in (v.camera, v.light, v.pose)):
                raise ValueError("Use short printable view identifiers")
            if v.sequence is not None:
                if not v.sequence or not np.isfinite(v.fps) or v.fps <= 0 or type(v.frame) is not int or v.frame < 0:
                    raise ValueError("Provide a named clip, nonnegative ticks and a positive fps")
                tracks[v.camera, v.light, v.sequence].append(v)
        for track in tracks.values():
            ticks = np.diff([v.frame for v in track])
            if len(track) < 2 or min(ticks) <= 0 or len(set(ticks)) != 1 or len({v.fps for v in track}) != 1:
                raise ValueError("Provide evenly spaced increasing ticks at a common rate")


def _capture(folder, views, callback):
    folder.mkdir(parents=True)
    rows, total_pixels = [], 0
    for index, frame in enumerate(callback(folder)):
        if index >= len(views):
            raise ValueError("Unexpected extra rendered view")
        a, ids = np.asarray(frame.rgb), np.asarray(frame.ids)
        if (a.dtype != np.uint8 or a.shape != (*ids.shape, 3) or ids.ndim != 2
                or min(ids.shape) < 16 or ids.size > 16_777_216 or ids.dtype.kind not in "iu"
                or ids.min() != 0 or not 0 < ids.max() <= 65535):
            raise ValueError("Expected RGB bytes with matching visible 16-bit IDs and background")
        if any(len(p) != 2 or not (0 <= p[0] < a.shape[1] and 0 <= p[1] < a.shape[0])
               for p in frame.anchors.values()):
            raise ValueError("Landmarks must be XY pairs inside the capture")
        total_pixels += ids.size
        if total_pixels > 32_000_000:
            raise ValueError("Limit each split to 32 megapixels total or use shorter replays")
        anchors = {key: tuple(map(float, point)) for key, point in frame.anchors.items()}
        row = Frame(a.copy(), ids.astype(np.uint16), anchors)
        rows.append(row)
        for suffix, pixels in (("", row.rgb), ("-ids", row.ids), ("-mask", (row.ids > 0).astype('uint8')*255)):
            Image.fromarray(pixels).save(folder/f"{index}{suffix}.png")
    if len(rows) != len(views):
        raise ValueError("Return exactly one Frame per requested view")
    return rows


def _matched(ref, other):
    if ref.ids.shape != other.ids.shape or ref.anchors.keys() != other.anchors.keys():
        raise ValueError("Match camera resolution and landmark keys across revisions")


def _locate(cv, refs, bases, controls):
    counts, boxes = Counter(), []
    for a, b in zip(refs, bases):
        _matched(a, b)
        changed = ((a.ids != b.ids) | ((cv.absdiff(a.rgb, b.rgb).max(axis=2) >= 12)
                                        & ((a.ids > 0) | (b.ids > 0))))
        for plane in (a.ids, b.ids):
            unique, freq = np.unique(plane[changed], return_counts=True)
            counts.update({int(i): int(n) for i, n in zip(unique, freq) if i})
        boxes.append(list(cv.boundingRect(changed.astype("uint8"))) if changed.any() else None)
    weight = {key: sum(counts[i] for i in set(c.owners)) for key, c in controls.items()}
    return dict(owner_hits=dict(counts.most_common()), boxes=boxes,
                controls=sorted((k for k in weight if weight[k]), key=lambda key: (-weight[key], key)))


def _score(cv, views, refs, bases, frames, owners):
    rows, guards, previous = [], [], {}
    kernel = np.ones((3, 3), np.uint8)
    for i, (view, a, b, c) in enumerate(zip(views, refs, bases, frames)):
        _matched(a, c)
        region = np.isin(a.ids, owners) | np.isin(b.ids, owners)
        support = cv.dilate(region.astype("uint8"), kernel, iterations=2) > 0
        fixed = (a.ids != 0) | (b.ids != 0)
        visible = fixed | (c.ids > 0)
        changed = (b.ids != c.ids) | (cv.absdiff(b.rgb, c.rgb).max(axis=2) >= 12)
        leaked = int(np.count_nonzero(changed & ~support & visible))
        if leaked > max(2, fixed.sum()*.003):
            guards.append(f"{i} outside permitted region")
        mismatch = (a.ids != c.ids).astype(np.float32)
        silhouette = (a.ids > 0) != (c.ids > 0)
        color = cv.absdiff(a.rgb, c.rgb).mean(axis=2)/255
        error = color + .5*mismatch + .5*silhouette
        local = float(error[support].mean()) if support.any() else 0.
        overall = float(error[visible].sum()/fixed.sum())
        # Track edges in owner space. A stripe moving with a lengthened part
        # can leave the old silhouette entirely without losing any detail.
        detail = {}
        def energies(x):
            gray = cv.cvtColor(x.rgb, cv.COLOR_RGB2GRAY)
            energy = np.abs(cv.Laplacian(gray, cv.CV_32F))
            interior = cv.erode((x.ids > 0).astype("uint8"), kernel) > 0
            selected = cv.erode(np.isin(x.ids, owners).astype("uint8"), kernel) > 0
            return [(float(energy[m].sum()), int(m.sum())) for m in (interior, selected)]
        for key, (orig, n), (edited, _) in zip(("asset", "local"), energies(b), energies(c)):
            if n >= 25 and orig > n:
                ratio = edited/orig
                detail[key] = ratio
                if ratio < .80 or ratio > 1.35:
                    guards.append(f"{i} {key} detail changed")
        for key, point in a.anchors.items():
            def distance(x):
                return np.linalg.norm(np.subtract(x.anchors[key], point))
            if distance(c) > distance(b)+.5:
                guards.append(f"{i} landmark drift {key}")
        temporal = 0.
        if view.sequence:
            group = (view.sequence, view.camera, view.light)
            if group in previous:
                old_a, old_b, old_c = previous[group]
                if a.rgb.shape != old_a.rgb.shape:
                    raise ValueError("Match resolution within each sequence")
                def delta(x, last):
                    return x.rgb.astype(np.int16)-last.rgb
                movement = delta(c, old_c)
                if not movement.any() and not np.array_equal(b.rgb, old_b.rgb):
                    guards.append(f"{i} new frozen frame")
                temporal = float(np.abs(delta(a, old_a)-movement).sum()/(3*255*fixed.sum()))
            previous[group] = (a, b, c)
        rows.append(dict(local=local, overall=overall, silhouette=int(silhouette.sum()),
                         detail=detail, leaked=leaked, temporal=temporal,
                         loss=local+overall+temporal))
    return dict(loss=float(np.mean([r["loss"] for r in rows])), guards=guards, views=rows)


def _guard(report, baseline):
    for i, (a, b) in enumerate(zip(baseline["views"], report["views"])):
        for metric in ("overall", "local", "temporal"):
            if b[metric] > a[metric]*1.01+.0001:
                report["guards"].append(f"{i} worse {metric}")
        if b["silhouette"] > a["silhouette"]+2:
            report["guards"].append(f"{i} worse silhouette")


def _write(file, data):
    file.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")


def _review(out, asset, labels, sets):
    from greenware import qa_run

    manifests = {key: [] for key in ("change", "residual")}
    for split, (views, refs, bases, frames, target) in sets.items():
        for i, (v, a, b, c) in enumerate(zip(views, refs, bases, frames)):
            def path(prefix, layer=""):
                return f"{split}/{prefix}/{i}{layer}.png"
            for kind, src in (("change", "base"), ("residual", "reference")):
                row = dict(name=f"{split}-{i}", split=split, camera=v.camera, light=v.light,
                           pose=v.pose, before=path(src), after=path(target),
                           masks=[path(src,"-mask"),path(target,"-mask")], ids=path(target,"-ids"),
                           anchors={k: [a.anchors[k], (b if src=="base" else a).anchors[k], c.anchors[k]]
                                    for k in a.anchors})
                if v.sequence:
                    row.update(sequence=v.sequence, frame=v.frame, fps=v.fps)
                manifests[kind].append(row)
    for key, views in manifests.items():
        source = out/f"{key}.json"
        _write(source, dict(schema="greenware.capture/1", asset=asset, scene=key,
                            views=views, labels={str(k): v for k, v in labels.items()}))
        qa_run(manifest=str(source), out=str(out/key))


def _sheet(out, sets, decision):
    sheet = Image.new("RGB", (960, 66+320*len(sets)), "#101820")
    pen = ImageDraw.Draw(sheet)
    for x, title in enumerate(("Reference", "Incumbent", "Trial")):
        pen.text((320*x+12, 10), title, font_size=18)
    for y, (split, (_, refs, bases, frames, _)) in enumerate(sets.items()):
        k = len(refs)//2
        for x, color in enumerate((refs[k], bases[k], frames[k])):
            preview = Image.fromarray(color.rgb)
            preview.thumbnail((314, 294))
            sheet.paste(preview, (320*x+(320-preview.width)//2, 40+320*y+(294-preview.height)//2))
        pen.text((12, 334+320*y), split.upper(), font_size=14, fill="#d5cdab")
    pen.text((12, sheet.height-26), decision, font_size=16)
    sheet.save(out/"comparison.png")


def refine(*, asset, controls, train, holdout, reference, render, out, labels=None, rounds=3, budget=24):
    """Search a fresh output folder with trusted Python callbacks and return the review record.

    reference(views, folder) and render(params, views, folder) yield Frame objects in
    order. Supply explicit View sequences. Holdouts open once after training freezes.
    The incumbent is never overwritten, including on positive recommendations.
    """
    cv = _opencv()
    train, holdout = tuple(train), tuple(holdout)
    _validate(controls, train, holdout, rounds, budget)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    base = {key: float(control.value) for key, control in controls.items()}
    data = dict(schema="greenware.refine/1", asset=asset, labels=labels or {},
                controls={key: asdict(c) for key, c in controls.items()},
                plan={k: [asdict(view) for view in v] for k, v in (("train", train), ("holdout", holdout))},
                rounds=rounds, budget=budget, trials=[])
    _write(out/"plan.json", data)

    def sample(split, views, path, params=None):
        folder = out/split/path
        def run(dest):
            if params is None:
                return reference(views, dest)
            _write(dest/"params.json", params)
            return render(params.copy(), views, dest)
        return _capture(folder, views, run)

    refs = sample("train", train, "reference")
    bases = sample("train", train, "base", base)
    where = _locate(cv, refs, bases, controls)
    active = where["controls"]
    owners = sorted({o for name in active for o in controls[name].owners})
    best = initial = _score(cv, train, refs, bases, bases, owners)
    data.update(localization=where, baseline=initial)
    seen = {tuple(base.values())}
    params, frames, path = base, bases, "base"
    for level in range(rounds):
        for key in active:
            c = controls[key]
            start = params
            for direction in (-1, 1):
                value = np.clip(start[key]+direction*c.step/(2**level), c.low, c.high)
                trial = {**start, key: float(value)}
                code = tuple(trial.values())
                if code in seen or len(seen) > budget or best["loss"] <= 1.e-10:
                    continue
                seen.add(code)
                name = f"trial-{len(seen)-1:03}"
                images = sample("train", train, name, trial)
                result = _score(cv, train, refs, bases, images, owners)
                _guard(result, initial)
                improved = not result["guards"] and result["loss"] < best["loss"]-1.e-8
                data["trials"].append(dict(folder=name, params=trial, control=key, improved=improved, **result))
                if improved:
                    best, params, frames, path = result, trial, images, name
    data.update(training_choice=path, proposal=params, training_loss=best["loss"])
    data["ranked_eligible"] = [r["folder"] for r in sorted(data["trials"], key=lambda r: r["loss"])
                               if not r["guards"] and r["loss"] < initial["loss"]-1.e-8]
    _write(out/"frozen.json", data)
    sets = {"train": (train, refs, bases, frames, path)}
    decision = "keep incumbent"
    if path != "base":
        target = sample("holdout", holdout, "reference")
        previous = sample("holdout", holdout, "base", base)
        chosen = sample("holdout", holdout, path, params)
        before = _score(cv, holdout, target, previous, previous, owners)
        after = _score(cv, holdout, target, previous, chosen, owners)
        _guard(after, before)
        def digests(rows):
            return {sha256(f.rgb.tobytes()).digest() for f in rows}
        if digests(refs+bases+frames) & digests(target+previous+chosen):
            after["guards"].append("repeated training pixels")
        if after["loss"] >= before["loss"]-1.e-8:
            after["guards"].append("no held-out improvement")
        data.update(holdout_before=before, holdout_after=after)
        if not after["guards"]:
            decision = "await human review"
        sets["holdout"] = (holdout, target, previous, chosen, path)
    data["decision"] = decision
    data["incumbent"] = base
    data["approved"] = False
    data["captures"] = {
        split: [{role: sha256(frame.rgb.tobytes()).hexdigest()
                 for role, frame in zip(("reference", "before", "trial"), row)}
                for row in zip(*groups[1:4])] for split, groups in sets.items()
    }
    _review(out, asset, labels or {}, sets)
    _sheet(out, sets, decision)
    _write(out/"result.json", data)
    return data
