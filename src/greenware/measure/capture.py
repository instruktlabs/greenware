"""Review a set of matched pictures that an engine or another program saved: every view before and after a change.

A manifest beside the pictures says which belong together. Each pair is compared as compare_views does. Data pictures
can add which object, depth or surface direction changed, and views that follow each other in time are measured as motion.
"""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from greenware.errors import Fault
from greenware.measure import flow, sparkles, temporal, vision
from greenware.measure._pictures import named, opencv, strongest

SCHEMA = "greenware.capture/1"
MOST_VIEWS = 256
WORK_PIXELS = 256_000_000  # pictures times pixels in one review: about 60 pairs of 1920 x 1080
MANIFEST_BYTES = 4 * 1024 * 1024
MOST_OWNERS = 16
SETTINGS = ("alpha", "background", "masks", "matte", "regions", "threshold", "tolerance")  # as compare_views has them
DETAIL_KEPT = .8  # a view that keeps less of its fine detail than this is named in the warnings
_SHAPES = {"grey": ("L", "I;16", "I"), "colour": ("RGB", "RGBA")}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class View(_Strict):
    name: str
    before: str
    after: str
    split: Literal["train", "holdout"] = "train"
    camera: str = ""
    light: str = ""
    pose: str = ""
    # Checked by compare_views' own rules, so that both refuse alike.
    alpha: Any = None
    background: Any = None
    masks: Any = None
    matte: Any = None
    regions: Any = None
    threshold: Any = None
    tolerance: Any = None
    ids: str | None = None
    depth: list[str] | None = Field(None, min_length=2, max_length=2)
    depth_scale: float = Field(1.0, gt=0)
    depth_threshold: float = Field(0.0, ge=0)
    normals: list[str] | None = Field(None, min_length=2, max_length=2)
    normal_degrees: float = Field(5.0, ge=0, le=180)
    sequence: str | None = None
    frame: int | None = Field(None, ge=0)


class Manifest(_Strict):
    version: Literal["greenware.capture/1"] = Field(alias="schema")
    asset: str = ""
    scene: str = ""
    labels: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    views: list[View] = Field(min_length=1, max_length=MOST_VIEWS)


class Shot:
    """One view with its files found and its settings checked."""

    def __init__(self, view: View, folder: Path):
        self.view, self.where = view, f"view {view.name}"

        def local(name: str) -> Path:
            return _beside(folder, name, self.where)

        self.before, self.after = local(view.before), local(view.after)
        given = vision.check_settings({name: getattr(view, name) for name in SETTINGS}, self.where)
        self.settings = vision.joined({}, given, self.where)
        if "masks" in self.settings:
            self.settings["masks"] = [local(name) for name in self.settings["masks"]]
        self.size = vision.check_sizes(self.before, self.after, self.settings, self.where)
        self.ids = local(view.ids) if view.ids is not None else None
        self.depth = [local(name) for name in view.depth or ()]
        self.normals = [local(name) for name in view.normals or ()]
        for path, kinds in ((self.ids, ("grey", "colour")), *((p, ("grey",)) for p in self.depth),
                            *((p, ("colour",)) for p in self.normals)):
            if path is not None:
                _check_data(path, kinds, self.size, self.where)
        self.pictures = 2 + len(self.settings.get("masks", ())) + (self.ids is not None) + len(self.depth) + len(self.normals)

    def side(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """RGB bytes and foreground of the picture before (0) or after (1)."""
        return vision.load_side((self.before, self.after)[i], self.settings.get("masks", (None, None))[i], self.settings)


def _beside(folder: Path, name: str, where: str) -> Path:
    """A file the manifest names. It must be in the manifest's own folder, so a set can be moved, and so a manifest from
    elsewhere cannot reach other files."""
    path = Path(name)
    if not name.strip() or any(ord(letter) < 32 for letter in name):
        raise Fault(f"{where} has an empty file name" if not name.strip() else
                    f"{where} names {name!r}, and a file name cannot hold that character",
                    "name each picture from the manifest's folder, such as before/front.png")
    if path.anchor or ".." in path.parts or ":" in name:
        raise Fault(f"{where} names {name!r}, which is not inside the manifest's folder",
                    "keep the pictures beside the manifest or below it, and name them from there, such as before/front.png")
    found = folder / path
    if found.exists() and not found.resolve().is_relative_to(folder.resolve()):
        raise Fault(f"{where} names {name}, a link that leaves the manifest's folder", "copy the picture into the folder")
    return found


def _check_data(path: Path, kinds, size, where: str) -> None:
    from PIL import Image

    if not path.is_file():
        raise Fault(f"{where}: there is no picture at {named(path)}", "check the name. It starts at the manifest's folder")
    try:
        with Image.open(path, formats=("PNG",)) as image:
            found, mode = image.size, image.mode
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise Fault(f"{where}: {named(path)} is not a PNG", "save IDs, depth and normals as PNG, which keeps every value") from None
    if mode not in [m for kind in kinds for m in _SHAPES[kind]]:
        wanted = " or ".join({"grey": "8-bit or 16-bit grey", "colour": "RGB"}[kind] for kind in kinds)
        raise Fault(f"{where}: {named(path)} is a PNG of kind {mode}, and it should be {wanted}", f"save it as {wanted}")
    if found != size:
        raise Fault(f"{where}: {named(path)} is {found[0]} by {found[1]} pixels, and the view's pictures are {size[0]} by "
                    f"{size[1]}", "draw every picture of a view at one size")


def _data(path: Path) -> np.ndarray:
    from PIL import Image

    try:
        with Image.open(path, formats=("PNG",)) as image:
            pixels = np.asarray(image)
    except (OSError, SyntaxError, ValueError):
        raise Fault(f"{named(path)} is damaged or cut short", "save that picture again") from None
    return pixels[:, :, :3] if pixels.ndim == 3 else pixels


def _once(pairs):
    found = dict(pairs)
    if len(found) < len(pairs):
        names = [name for name, _ in pairs]
        raise Fault(f"the manifest gives {next(n for n in names if names.count(n) > 1)!r} twice in one place", "keep one")
    return found


def read_manifest(path) -> tuple[Manifest, list[Shot]]:
    """The manifest and its views, every file found, sized and allowed for, and nothing decoded yet."""
    path = Path(os.path.abspath(Path(path).expanduser()))
    name = named(path)
    if path.is_dir():
        inside = sorted(p.name for p in path.glob("*.json"))
        raise Fault(f"{name} is a folder, not a capture manifest",
                    f"give the JSON file itself{', such as ' + name + '/' + inside[0] if inside else ''}")
    if not path.is_file():
        raise Fault(f"there is no manifest at {name}", "check the path. Paths start at the folder you work in")
    if path.stat().st_size > MANIFEST_BYTES:
        raise Fault(f"{name} is larger than 4 MiB", "split the set into several manifests")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_once)
    except UnicodeDecodeError:
        raise Fault(f"{name} is not UTF-8 text, so it is not a capture manifest", "give the JSON manifest, not a picture "
                    "or a video") from None
    except json.JSONDecodeError as exc:
        raise Fault(f"{name} is not JSON: line {exc.lineno}, column {exc.colno}: {exc.msg}", "correct it there") from None
    except RecursionError:
        raise Fault(f"{name} is nested too deeply to be a capture manifest", "see docs/qa.md for its fields") from None
    try:
        manifest = Manifest.model_validate(data)
    except ValidationError as exc:
        error = exc.errors()[0]
        at = "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in error["loc"]).lstrip(".")
        what = {"extra_forbidden": "is not a field a manifest has", "missing": "is missing"}.get(
            error["type"], "is wrong: " + error["msg"][:1].lower() + error["msg"][1:])
        raise Fault(f"{name}: {at or 'the manifest'} {what}", "discover(ids=['api:qa_run']) lists the fields") from None
    shots, seen = [], set()
    for view in manifest.views:
        texts = {"name": view.name, "camera": view.camera or "-", "light": view.light or "-", "pose": view.pose or "-",
                 "sequence": view.sequence if view.sequence is not None else "-"}
        for field, text in texts.items():
            if not vision.short_name(text):
                raise Fault(f"a view's {field} is {text[:70]!r}", "use 1 to 64 printable characters")
        if view.name in seen:
            raise Fault(f"two views are named {view.name}", "give each view a name of its own")
        seen.add(view.name)
        if (view.sequence is None) != (view.frame is None):
            raise Fault(f"view {view.name} gives {'frame without sequence' if view.sequence is None else 'sequence without frame'}",
                        "give both for a view that is part of a motion, or neither")
        shots.append(Shot(view, path.parent))
    work = sum(shot.size[0] * shot.size[1] * shot.pictures for shot in shots)
    if work > WORK_PIXELS:
        count = sum(shot.pictures for shot in shots)
        raise Fault(f"{name} names {count:,} pictures with {work / 1e6:,.0f} million pixels in all, and one review reads at "
                    f"most {WORK_PIXELS / 1e6:,.0f} million",
                    f"keep about {WORK_PIXELS / work:.0%} of them: every second frame of a sequence, smaller pictures, or "
                    "several manifests")
    return manifest, shots


def _sequences(shots: list[Shot]) -> list[list[Shot]]:
    """The views of each motion in order: one sequence, camera, light and split."""
    groups = defaultdict(list)
    for shot in shots:
        view = shot.view
        if view.sequence is not None:
            groups[view.sequence, view.camera, view.light, view.split].append(shot)
    for (name, *_), rows in groups.items():
        rows.sort(key=lambda shot: shot.view.frame)
        frames = [shot.view.frame for shot in rows]
        gaps = set(np.diff(frames).tolist())
        if len(rows) < 2:
            raise Fault(f"sequence {name} has one frame for camera {rows[0].view.camera or '-'}, light {rows[0].view.light or '-'} "
                        f"and split {rows[0].view.split}", "give at least two frames that share all of these")
        if len(gaps) != 1 or 0 in gaps:
            at = next(i for i in range(1, len(frames)) if frames[i] - frames[i - 1] != frames[1] - frames[0] or not frames[i] - frames[i - 1])
            raise Fault(f"sequence {name} goes from frame {frames[at - 1]} to {frames[at]}, and it started in steps of "
                        f"{frames[1] - frames[0]}", "give each frame once, evenly spaced. A frame may be missing")
        sizes = {shot.size for shot in rows}
        if len(sizes) > 1:
            raise Fault(f"sequence {name} has pictures of {len(sizes)} sizes", "draw a whole sequence at one size")
    return list(groups.values())


def inspect(manifest: Manifest, shots: list[Shot], out: Path, *, find_sparkles: int | None = None,
            follow_motion: bool = False) -> dict:
    """Compare every view, then every sequence, and write qa.json, index.html, overview.png and a folder for each."""
    sequences = _sequences(shots)
    if follow_motion:
        if not sequences:
            raise Fault("flow follows motion, and no view is part of a sequence", "give the views sequence and frame, or "
                        "leave flow out")
        if small := [s for rows in sequences for s in rows if min(s.size) < flow.LEAST_SIDE]:
            raise Fault(f"{small[0].where} is smaller than {flow.LEAST_SIDE} pixels on a side, too small for flow",
                        "leave flow out")
    # Six views stand for the set in the overview: views held back first, then the ones that changed most.
    views, digests, pictures = {}, {}, {}
    for i, shot in enumerate(shots):
        folder = f"view-{i:03}"
        row, pictures[shot.view.name], digests[shot.view.name] = _view(shot, manifest.labels, out / folder, find_sparkles)
        views[shot.view.name] = {"folder": folder, **row}
        pictures = {name: pictures[name] for name in _first(views, 6)}
    overview = vision.Overview(len(pictures))
    for name, small in pictures.items():
        overview.add(vision.caption(name, views[name]), small)
    overview.save(out / "overview.png")
    motions = [_motion(rows, views, out, f"sequence-{i:03}", find_sparkles, follow_motion) for i, rows in enumerate(sequences)]
    report = {"greenware": "qa-1", "opencv": opencv().__version__, "asset": manifest.asset, "scene": manifest.scene,
              "metadata": manifest.metadata, "splits": _splits(views), "warnings": _warnings(views, motions, digests),
              "views": views, "sequences": motions}
    (out / "qa.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    (out / "index.html").write_text(_page(report), encoding="utf-8", newline="\n")
    return report


def _share(row: dict) -> float:
    return row["changed_fraction"] or 0.0


def _first(views: dict[str, dict], count: int) -> list[str]:
    return sorted(views, key=lambda name: (views[name]["split"] != "holdout", -_share(views[name])))[:count]


def _small(pixels: np.ndarray) -> np.ndarray:
    from PIL import Image

    image = Image.fromarray(pixels)
    image.thumbnail((768, 768))
    return np.asarray(image)


def _view(shot: Shot, labels: dict[str, str], folder: Path, find_sparkles: int | None) -> tuple[dict, dict, set]:
    view, cv = shot.view, opencv()
    pair = vision.load_pair(shot.before, shot.after, shot.settings, shot.where)
    threshold = shot.settings.get("threshold", vision.THRESHOLD)
    report, heat = vision.compare(pair, threshold=threshold, regions=shot.settings.get("regions"))
    small = {title: _small(pixels) for title, pixels in vision.save(pair, report, heat, folder).items()}
    for title in ("before", "after"):
        vision.write_picture(small[title], folder / f"{title}.png")
    told = {name: value for name, value in shot.settings.items() if name not in ("masks", "regions")}
    row = {"split": view.split, "camera": view.camera, "light": view.light, "pose": view.pose,
           "files": {"before": view.before, "after": view.after}, "settings": told, **report,
           "detail_kept": {"frame": _detail(cv, pair, pair.box),
                           **{name: _detail(cv, pair, r["box"]) for name, r in report["regions"].items()}}}
    if view.sequence is not None:
        row |= {"sequence": view.sequence, "frame": view.frame}
    row |= _data_changes(cv, shot, pair, threshold, labels, folder)
    if find_sparkles is not None:
        sides = [sparkles.prepare(rgb, seen) for rgb, seen in ((pair.before, pair.left), (pair.after, pair.right))]
        row["sparkles"] = {"before": sparkles.find(*sides, find_sparkles), "after": sparkles.find(*sides[::-1], find_sparkles)}
        _marks_picture(pair, row["sparkles"], folder)
    return row, small, {sha256(rgb.tobytes()).hexdigest() for rgb in (pair.before, pair.after)}


def _detail(cv, pair: vision.Pair, box) -> float | None:
    """How much fine detail the second picture has for each part of it the first had: the mean of the local contrast from
    pixel to pixel. A blurred or lower-resolution texture has less, and so has a flatter light."""
    x, y, width, height = box
    part = np.s_[y:y+height, x:x+width]
    inside = cv.erode((pair.left & pair.right).astype(np.uint8), np.ones((3, 3), np.uint8))[part] > 0
    if not inside.any():
        return None
    had, has = (float(np.abs(cv.Laplacian(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), cv.CV_32F)[part][inside]).mean())
                for rgb in (pair.before, pair.after))
    return round(has / had, 4) if had else None


def _data_changes(cv, shot: Shot, pair: vision.Pair, threshold: int, labels: dict, folder: Path) -> dict:
    """What the data pictures say changed, and which objects it was."""
    if not (shot.depth or shot.normals or shot.ids):
        return {}
    view, both = shot.view, pair.left & pair.right
    events = {"picture": ((strongest(cv, pair.before, pair.after) >= threshold) & both) | (pair.left ^ pair.right)}
    found: dict = {}

    def heat(name: str, delta: np.ndarray, valid: np.ndarray, full: float) -> None:
        level = np.where(valid, np.clip(delta * (255 / (full or 1)), 0, 255), 0).astype(np.uint8)
        colour = cv.applyColorMap(level, cv.COLORMAP_INFERNO)[:, :, ::-1].copy()
        colour[level == 0] = 0
        vision.write_picture(colour, folder / name)

    def summary(delta: np.ndarray, valid: np.ndarray, limit: float) -> dict:
        values = delta[valid]
        if not len(values):
            return {"px": 0, "changed_px": 0, "mean": None, "p95": None, "max": None}
        return {"px": len(values), "changed_px": int(np.count_nonzero(values > limit)), "mean": round(float(values.mean()), 6),
                "p95": round(float(np.percentile(values, 95)), 6), "max": round(float(values.max()), 6)}

    if shot.depth:
        a, b = map(_data, shot.depth)
        if a.dtype != b.dtype:
            raise Fault(f"{shot.where}: one depth picture is 8-bit and the other 16-bit", "save both the same way")
        delta = np.abs(a.astype(float) - b) * view.depth_scale
        events["depth"] = both & (delta > view.depth_threshold)
        found["depth"] = summary(delta, both, view.depth_threshold)
        heat("depth.png", delta, both, found["depth"]["max"] or 1)
    if shot.normals:
        ways = [_data(path).astype(np.float32) / 127.5 - 1 for path in shot.normals]
        long = [np.linalg.norm(way, axis=2) for way in ways]
        valid = both & (long[0] > .25) & (long[1] > .25)  # shorter ones hold no direction, such as an empty background
        a, b = (way / np.maximum(size, .25)[:, :, None] for way, size in zip(ways, long))
        delta = np.degrees(2 * np.arcsin(np.minimum(np.linalg.norm(a - b, axis=2) / 2, 1)))
        events["normals"] = valid & (delta > view.normal_degrees)
        found["normals"] = summary(delta, valid, view.normal_degrees)
        heat("normals.png", delta, valid, 90)
    if shot.ids:
        found["objects"] = _objects(_data(shot.ids), events, labels)
    return found


def _objects(ids: np.ndarray, events: dict[str, np.ndarray], labels: dict[str, str]) -> dict:
    """Which of the second picture's objects the changes fall on, most changed first. ID 0 is the background."""
    if ids.ndim == 3:
        ids = ids.astype(np.int64) @ [1, 256, 65_536]
    changed = np.logical_or.reduce(list(events.values()))
    values, counts = np.unique(ids[changed], return_counts=True)
    rows = []
    for i in [i for i in np.argsort(-counts, kind="stable") if values[i]][:MOST_OWNERS]:
        mine = ids == values[i]
        ys, xs = np.nonzero(mine & changed)
        rows.append({"id": int(values[i]), "label": labels.get(str(values[i])), "changed_px": int(counts[i]),
                     "px": int(np.count_nonzero(mine)),
                     "box": [int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1],
                     "by": {name: int(np.count_nonzero(mine & event)) for name, event in events.items()}})
    return {"changed": int(np.count_nonzero(values)), "background_px": int(counts[values == 0].sum()), "most_changed": rows}


def _marks_picture(pair: vision.Pair, found: dict, folder: Path) -> None:
    """The strongest marks of each side, five times larger, before and after side by side."""
    from PIL import Image, ImageDraw

    marks = [("after", m) for m in found["after"]["marks"][:3]] + [("before", m) for m in found["before"]["marks"][:3]]
    if not marks:
        return
    sheet = Image.new("RGB", (340, 186 * len(marks)), "#14161b")
    ink = ImageDraw.Draw(sheet)
    for i, (side, mark) in enumerate(marks):
        x, y = mark["pixel"]
        ink.text((8, 186 * i + 4), f"{side} [{x}, {y}]   +{mark['above']}   {mark['other_side']} in the other",
                 fill="#efc690", font_size=14)
        for column, rgb in enumerate((pair.before, pair.after)):
            left, top = max(0, x - 15), max(0, y - 15)
            crop = Image.fromarray(rgb[top:y+16, left:x+16])
            at = 8 + 168 * column, 186 * i + 24
            sheet.paste(crop.resize((crop.width * 5, crop.height * 5), Image.Resampling.NEAREST), at)
            u, v = at[0] + (x - left) * 5 + 2, at[1] + (y - top) * 5 + 2
            ink.ellipse((u - 11, v - 11, u + 11, v + 11), outline="#1ed7ff")
    sheet.save(folder / "sparkles.png")


def _motion(rows: list[Shot], views: dict, out: Path, name: str, find_sparkles: int | None, follow_motion: bool) -> dict:
    """Both sides of one sequence, each frame against the one before it."""
    first, frames, folder = rows[0].view, [shot.view.frame for shot in rows], out / name
    folder.mkdir()
    # A box is followed only if every frame of the sequence has it in the same place.
    size = rows[0].size
    boxes = {"frame": [0, 0, *size]} | {
        region: box for region, box in rows[0].settings.get("regions", {}).items()
        if min(box[2:]) >= temporal.LEAST_SIDE and all(s.settings.get("regions", {}).get(region) == box for s in rows)}
    report = {"sequence": first.sequence, "camera": first.camera, "light": first.light, "split": first.split,
              "folder": name, "frames": frames}
    for i, side in enumerate(("before", "after")):
        moved, flashes, worst = [], [], -1.0

        def played():
            nonlocal worst
            window: list = []
            for at, shot in enumerate(rows):
                rgb, seen = shot.side(i)
                if follow_motion and window:
                    row, left = flow.motion_residual(window[-1][0], rgb)
                    moved.append({"frame": frames[at], **row})
                    if (row["left_mean"] or 0) > worst:
                        worst = row["left_mean"] or 0
                        vision.write_picture(_left_picture(left), folder / f"{side}-flow.png")
                window = [*window[-2:], (rgb, seen)]
                if find_sparkles is not None and len(window) == 3:
                    found = views[rows[at - 1].view.name]["sparkles"][side]["marks"]
                    if found:
                        sparkles.follow(found, *(sparkles.prepare(*held) for held in window))
                        alone = [m for m in found if m["motion"] == "one frame only"]
                        if alone:
                            flashes.append({"frame": frames[at - 1], "marks": len(alone),
                                            "not_on_other_side": sum(m["other_side"] == "not there" for m in alone)})
                yield frames[at], rgb

        regions = temporal.measure(played(), boxes)
        temporal.timeline(regions, folder / f"{side}.png")
        report[side] = {"regions": regions}
        if follow_motion:
            report[side]["flow"] = moved
        if find_sparkles is not None:
            report[side]["flashes"] = flashes
    before, after = (report[side]["regions"]["frame"]["repeated"] for side in ("before", "after"))
    report["new_repeats"] = sorted(set(after) - set(before))
    return report


def _left_picture(left: np.ndarray) -> np.ndarray:
    cv = opencv()
    level = np.clip(np.nan_to_num(left) * 4, 0, 255).astype(np.uint8)
    colour = cv.applyColorMap(level, cv.COLORMAP_INFERNO)[:, :, ::-1].copy()
    colour[level == 0] = 0
    return colour


def _splits(views: dict[str, dict]) -> dict[str, dict]:
    splits = {}
    for split in ("train", "holdout"):
        rows = [row for row in views.values() if row["split"] == split]
        if rows:
            px, changed = sum(row["px"] for row in rows), sum(row["changed_px"] for row in rows)
            splits[split] = {"views": len(rows), "px": px, "changed_px": changed,
                             "changed_fraction": round(changed / px, 6) if px else None}
    return splits


def _warnings(views: dict[str, dict], motions: list[dict], digests: dict[str, set]) -> list[str]:
    """What a reader should look at first. Each is a reason to look, not a fault."""
    def some(names: list[str]) -> str:
        return ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")

    found = []
    if soft := [name for name, row in views.items() if any(v is not None and v < DETAIL_KEPT for v in row["detail_kept"].values())]:
        found.append(f"less fine detail after, in the frame or a region: {some(soft)}")
    for motion in motions:
        what = f"sequence {motion['sequence']}{' from ' + motion['camera'] if motion['camera'] else ''}"
        if motion["new_repeats"]:
            found.append(f"{what} stands still after, where it moved before: frames {some(list(map(str, motion['new_repeats'])))}")
        flashes = [f for f in motion["after"].get("flashes", []) if f["not_on_other_side"]]
        if flashes:
            found.append(f"{what} has bright marks in one frame only, after: frames {some([str(f['frame']) for f in flashes])}")
    seen = {split: [name for name, row in views.items() if row["split"] == split] for split in ("train", "holdout")}
    trained = set().union(*(digests[name] for name in seen["train"]))
    if same := [name for name in seen["holdout"] if digests[name] & trained]:
        found.append(f"held-out views that repeat a training picture exactly, so they test nothing new: {some(same)}")

    def setting(name: str) -> tuple:
        return tuple(views[name].get(key) for key in ("camera", "light", "pose", "sequence"))

    known = {setting(name) for name in seen["train"]}
    if alike := [name for name in seen["holdout"] if setting(name) in known and name not in same]:
        found.append(f"held-out views with the camera, light, pose and sequence of a training view: {some(alike)}")
    return found[:16]


_STYLE = """body{background:#14161b;color:#e6e9ec;font:16px/1.5 system-ui;max-width:1160px;margin:auto;padding:2rem}
a,summary{color:#7ce4d9}article{border-top:1px solid #454d57;padding:1rem 0}img{display:block;width:100%}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:.8rem}.wipe{position:relative}
.wipe img+img{position:absolute;inset:0;clip-path:inset(0 50% 0 0)}input{width:100%}.warn{color:#efc690}small{color:#9aa3ad}"""


def _page(report: dict) -> str:
    """One page to look through every pair by eye. It loads nothing from elsewhere."""
    title = escape(" / ".join(filter(None, (report["asset"], report["scene"]))) or "Capture review")
    page = [f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f"<title>{title}</title><style>{_STYLE}</style><h1>{title}</h1>"
            "<p>Drag a slider to uncover the picture after over the one before. "
            '<a href="qa.json">All measures</a></p>']
    page += [f'<p class="warn">{escape(line[:1].upper() + line[1:])}</p>' for line in report["warnings"]]
    for name, row in report["views"].items():
        folder = row["folder"]
        about = " / ".join(filter(None, (row["split"], row["camera"], row["light"], row["pose"], row.get("sequence"))))
        links = [(f"{folder}/{file}.png", text) for file, text, shown in (
            ("outlines", "outlines", row["compared"] != "frame"), ("depth", "depth", "depth" in row),
            ("normals", "surface direction", "normals" in row),
            ("sparkles", "bright marks", any(side["marks"] for side in row.get("sparkles", {}).values()))) if shown]
        links += [(f"{folder}/{r['crop']}", region) for region, r in row["regions"].items()]
        links += [(f"{folder}/{r['crop']}", f"change {i + 1}") for i, r in enumerate(row["largest_changes"])]
        page.append(f'<article><small>{escape(about)}</small><h2>{escape(name)}</h2>'
                    f"<p>{escape(vision.caption('', row).strip())}</p>"
                    f'<div class="pair"><div><div class="wipe"><img loading="lazy" src="{folder}/before.png" alt="Before">'
                    f'<img loading="lazy" src="{folder}/after.png" alt="After"></div><input type="range" aria-label="After" '
                    "oninput=\"this.previousElementSibling.lastElementChild.style.clipPath='inset(0 '+(100-this.value)+'% 0 0)'\">"
                    f'</div><a href="{folder}/change.png"><img loading="lazy" src="{folder}/change.png" alt="Change"></a></div><p>'
                    + " · ".join(f'<a href="{link}">{escape(text)}</a>' for link, text in links) + "</p>")
        if row.get("objects", {}).get("most_changed"):
            page.append("<p>Changed objects: " + ", ".join(
                escape(f"{o['label'] or 'ID ' + str(o['id'])} ({o['changed_px']:,} px)") for o in row["objects"]["most_changed"][:6]) + "</p>")
        page.append("</article>")
    for motion in report["sequences"]:
        what = " / ".join(filter(None, (motion["sequence"], motion["camera"], motion["light"], motion["split"])))
        page.append(f"<article><h2>{escape(what)}</h2>")
        page += [f'<details open><summary>{side}</summary><img loading="lazy" src="{motion["folder"]}/{side}.png" alt="Motion {side}">'
                 + (f'<a href="{motion["folder"]}/{side}-flow.png">largest change left after movement</a>'
                    if any(step["left_mean"] is not None for step in motion[side].get("flow", [])) else "") + "</details>"
                 for side in ("before", "after")]
        page.append("</article>")
    return "\n".join(page) + "\n"
