"""`picture`: views of a bundle from cameras the author chooses, on one labelled sheet, with the cameras saved."""
from __future__ import annotations

from pydantic import Field

from greenware.ops.sheet import PictureResult, SheetResult
from greenware.ops.table import operation

FOLDER = "pictures"  # inside the bundle's folder, outside its file inventory
CAMERAS = "cameras-3"
MAX_SAVED_LABEL = 240  # the longest label picture makes for itself is well under this

# What picture writes in a cameras file. Every key is read back and checked; a key picture does not write is refused.
HEAD_KEYS = {"greenware": "text", "asset": "text", "name": "text", "bundle_generation": "text", "level": "level",
             "frames": "dict", "device": "dict", "sheet": "dict", "layout": "dict", "views": "list"}
VIEW_KEYS = ("ask", "label", "eye", "target", "up", "fov_deg", "ortho_height", "size", "note", "rectangle", "file",
             "gltf", "device")
SOMETIMES = ("note", "file")  # written only for some views: a note when there is one, a file with each
REWRITE = "give the cameras file as picture wrote it, or give views in its place"


def preview_warnings(folder, generation: str) -> list[str]:
    """Custom pictures belong to the user. Flag old ones without modifying them."""
    import json
    import re
    from itertools import islice
    from greenware.bundle.storage import relative_file
    from greenware.errors import GreenwareError
    from greenware.record.received import bounded

    try:
        pictures = relative_file(folder, FOLDER)
        if not pictures.is_dir():
            return []
        names = list(islice(pictures.glob("*.cameras.json"), 65))
    except (OSError, GreenwareError, RuntimeError):
        return ["Could not inspect custom pictures. Check their camera generations before delivery."]
    old = []
    for file in names[:64]:
        try:
            head = json.loads(bounded(relative_file(folder, FOLDER + "/" + file.name), 256 * 1024))
            if (isinstance(head, dict) and head.get("greenware") == CAMERAS
                    and head.get("bundle_generation") != generation):
                name = file.name.removesuffix(".cameras.json")
                old.append(name if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) else "custom view")
        except (OSError, ValueError, GreenwareError, RuntimeError):
            continue
    notes = []
    if old:
        notes.append("Earlier bundle generation for custom pictures: " + ", ".join(sorted(old)[:6])
                     + ". Review the new build and replay their cameras with picture under fresh names.")
    if len(names) > 64:
        notes.append("Only 64 custom camera files were checked. Compare remaining bundle generations.")
    return notes


class CameraPictureResult(PictureResult):
    asset: str
    bundle_generation: str
    triangles: int | None = Field(default=None, exclude_if=lambda v: v is None,
                                  description="for a scene, full-detail triangles across all placements")
    level: int = Field(description="the far level every view was drawn at; 0 is the full detail. A replay draws the "
                                   "cameras file's level unless the call names one")
    cameras: str = Field(description="the cameras file: every view's ask and resolved camera. Give it back as "
                                     "cameras= to draw the same views again")
    folder: str = Field(description="where the picture, the cameras file and any per-view files are")
    sheet_size: list[int] = Field(description="the sheet's width and height in pixels")
    layout: dict = Field(description="sheet kind, grid, overlays, isolated groups and presentation for replay")
    image_tokens_estimate: int = Field(description="about how many tokens a model spends to read the sheet")
    views: list[dict] = Field(
        description="each view's resolved camera in the asset's frame (metres, Z up, front -Y): label, eye, target, "
                    "up, fov_deg or ortho_height, size, and its rectangle [x0, y0, x1, y1] on the sheet; `file` is "
                    "its own picture in `folder` when each was asked for; `note` when its up was chosen for it; "
                    "and any selected `attachment_labels` and `attachment_facing`. A replay lists previously "
                    "selected names absent from the current bundle as `unavailable_attachments`")
    notes: list[str] = Field(default_factory=list, description="what to know about the picture, each with its view: "
                             "an eye inside a part's box, a part aimed at that covers no pixels, a surface too near "
                             "the eye to draw, far surfaces that may show through each other, label characters no "
                             "font here draws, a replay drawn at another level than its cameras file's, or of a "
                             "bundle changed since, a missing attachment, or attachment labels without room")

    def text(self) -> str:
        width, height = self.sheet_size
        lines = [f"{self.asset}   level {self.level}   {self.device['name']} ({self.device['backend']})",
                 f"{self.pictures[0]}   {width} x {height} px, about {self.image_tokens_estimate} image tokens",
                 self.cameras]
        if self.triangles is not None:
            lines.append(f"{self.triangles:,} triangles across all placements")
        if self.clay:
            lines.append("clay   opaque matte gray, including glass and cutouts")
        lines += [f"  {n}  {view['label']}" + (f"   {view['file']}" if "file" in view else "")
                  for n, view in enumerate(self.views, start=1)]
        lines += [f"note: {note}" for note in self.notes]
        return "\n".join(lines)


def _places(stored, record):
    """Where the asset's groups and attachment points are, as measure reports them."""
    import numpy as np

    from greenware.measure.report import attachment_frames, group_bounds
    from greenware.measure.surface import read_surfaces
    from greenware.view.asks import Places

    surfaces, _ = read_surfaces(stored, 0, record.parts)
    groups = {row["group"]: (np.array(row["min"]), np.array(row["max"])) for row in group_bounds(surfaces, record.parts)}
    points = {row["name"]: np.array(row["position_m"]) for row in attachment_frames(record)}
    return Places(groups=groups, points=points, bounds=stored.bounds())


# Stands in for a step a relayed refusal lacks: each of resolve_one's own names one.
_FILE_STEP = "correct the cameras file as the message says, or give views in place of the file"


def _bad(message: str, next: str):
    from greenware.errors import GreenwareError

    return GreenwareError("BAD_CAMERAS", message, next)


def _real(value) -> bool:
    import numbers

    from greenware.view.asks import _finite

    return isinstance(value, numbers.Real) and not isinstance(value, bool) and _finite(value)


def _whole(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _checked_view(view, where: str) -> None:
    """Refuse a saved view whose keys or their kinds are not what picture writes. Values are checked later, as an
    author's view is."""
    from greenware.view.asks import ATTACHMENT_KEYS, _said

    if not isinstance(view, dict):
        raise _bad(f"{where} takes a dict of a view's keys, and got {_said(view)}", REWRITE)
    allowed = (*VIEW_KEYS, *ATTACHMENT_KEYS, "unavailable_attachments")
    for key in view:
        if key not in allowed:
            raise _bad(f"{where} has the key {str(key)!r}, which picture does not write",
                       f"remove it. A saved view's keys are {', '.join(allowed)}")
    lenses = [key for key in ("fov_deg", "ortho_height") if key in view]
    if len(lenses) != 1:
        raise _bad(f"{where} gives {' and '.join(lenses) or 'neither fov_deg nor ortho_height'}; a saved view has "
                   "one of the two", "keep fov_deg for a perspective view or ortho_height for an orthographic one")
    kinds = {"ask": ("a dict", lambda v: isinstance(v, dict)),
             "label": (f"text of 1 to {MAX_SAVED_LABEL} characters on one line",
                       lambda v: isinstance(v, str) and v.strip() and len(v) <= MAX_SAVED_LABEL and v.isprintable()),
             "eye": ("three numbers [x, y, z]", lambda v: isinstance(v, list) and len(v) == 3 and all(map(_real, v))),
             "size": ("[width, height] in whole pixels",
                      lambda v: isinstance(v, list) and len(v) == 2 and all(map(_whole, v))),
             "rectangle": ("four whole numbers [x0, y0, x1, y1]",
                           lambda v: isinstance(v, list) and len(v) == 4 and all(map(_whole, v))),
             "gltf": ("a dict of eye, target and up", lambda v: isinstance(v, dict)),
             "device": ("a dict", lambda v: isinstance(v, dict)),
             "note": ("text", lambda v: isinstance(v, str)),
             "file": ("text", lambda v: isinstance(v, str))}
    kinds["target"] = kinds["up"] = kinds["eye"]
    kinds[lenses[0]] = ("a number", _real)
    for key, (word, fits) in kinds.items():
        if key not in view:
            if key in SOMETIMES:
                continue
            raise _bad(f"{where} lacks {key}, which picture writes there", REWRITE)
        if view[key] is None:
            raise _bad(f"{where}.{key} is null; it takes {word}", REWRITE)
        if not fits(view[key]):
            raise _bad(f"{where}.{key} takes {word}, and got {_said(view[key])}", REWRITE)
    from greenware.view.asks import MAX_SIDE, MIN_SIDE, _px

    width, height = view["size"]
    if not (MIN_SIDE <= width <= MAX_SIDE and MIN_SIDE <= height <= MAX_SIDE):
        # Checked here, before anything divides by a side.
        raise _bad(f"{where}.size is {_px(width)} by {_px(height)} px; each side is from {MIN_SIDE} to {MAX_SIDE} px",
                   f"give each side of size from {MIN_SIDE} to {MAX_SIDE} px, as picture wrote it, or give views in "
                   "place of the cameras file")
    gltf = view["gltf"]
    if sorted(gltf) != ["eye", "target", "up"] or not all(isinstance(gltf[k], list) and len(gltf[k]) == 3
                                                            and all(map(_real, gltf[k])) for k in gltf):
        raise _bad(f"{where}.gltf takes eye, target and up, each three numbers, and got {_said(gltf)}", REWRITE)
    from greenware.view.camera import in_gltf

    import numpy as np

    same = in_gltf(view)
    if not all(np.allclose(gltf[key], same[key], rtol=0.0, atol=1e-6) for key in same):
        raise _bad(f"{where}.gltf is not the same camera as its eye, target and up",
                   "the gltf block is the camera in the GLB's frame, where the asset's (x, y, z) is (x, z, -y): edit "
                   "it with eye, target and up, or give views in place of the cameras file")


def _saved(path: str, asset: str, *, ancestors: tuple[str, ...] = (), follow: bool = True) -> tuple[dict, list[dict]]:
    """The head and the views of a cameras file an earlier picture wrote, each key checked."""
    import json
    import re

    from greenware.errors import GreenwareError
    from greenware.ops.paths import resolve
    from greenware.view.asks import MAX_VIEWS, _said

    def unread(why: str):
        return GreenwareError("BAD_CAMERAS", f"{resolve(path).name} cannot be read as a cameras file: {why}",
                              "give the <name>.cameras.json an earlier picture wrote, in the bundle's pictures "
                              "folder, or give views in its place")

    try:
        # utf-8-sig: an editor or Windows PowerShell 5.1 may save the file with a byte-order mark.
        saved = json.loads(resolve(path).read_text(encoding="utf-8-sig"))
    except OSError:
        raise unread("there is no such file, or it cannot be opened") from None
    except ValueError:
        raise unread("it is not JSON text") from None
    if not isinstance(saved, dict):
        raise unread(f"it holds {_said(saved)}, not a dict")
    marked = saved.get("greenware")
    if marked != CAMERAS:
        if isinstance(marked, str) and re.fullmatch(r"cameras-[0-9]+", marked):
            raise _bad(f"the cameras file is in the format {marked}, and this Greenware reads {CAMERAS}",
                       "give the ask of each of its views as views in its place, with the kind, grid, parts and overlays its "
                       "layout holds, leaving out any that are empty, and picture writes a new cameras file")
        raise unread(f'its greenware mark is {_said(marked)}, not "{CAMERAS}"' if "greenware" in saved
                     else f'it has no greenware mark, "greenware": "{CAMERAS}"')
    for key in saved:
        if key not in HEAD_KEYS:
            raise _bad(f"the cameras file has the key {str(key)!r}, which picture does not write",
                       f"remove it. A cameras file's keys are {', '.join(HEAD_KEYS)}")
    words = {"text": "text", "level": "a far level, a whole number from 0", "dict": "a dict", "list": "a list of views"}
    fits = {"text": lambda v: isinstance(v, str), "level": lambda v: _whole(v) and v >= 0,
            "dict": lambda v: isinstance(v, dict), "list": lambda v: isinstance(v, list)}
    for key, kind in HEAD_KEYS.items():
        if key not in saved:
            raise _bad(f"the cameras file lacks {key}, which picture writes", REWRITE)
        if saved[key] is None:
            raise _bad(f"the cameras file's {key} is null; it takes {words[kind]}", REWRITE)
        if not fits[kind](saved[key]):
            raise _bad(f"the cameras file's {key} takes {words[kind]}, and got {_said(saved[key])}", REWRITE)
    # Camera names are labels, not proof of origin. Only reuse the numeric frame.
    # A parent and its remix can use the same name for different parts.
    if saved["asset"] != asset and (follow or saved["asset"] not in ancestors):
        step = (f"to compare this remix with {saved['asset']}, pass follow=False (--no-follow) to keep its "
                "fixed cameras" if saved["asset"] in ancestors else
                f"give a cameras file a picture of {asset} wrote, or give its views as views")
        raise _bad(f"the cameras file is for the asset {saved['asset']!r}, and this bundle is {asset!r}",
                   step)
    views = saved["views"]
    if not views or len(views) > MAX_VIEWS:
        raise _bad(f"the cameras file holds {len(views)} views; a picture holds 1 to {MAX_VIEWS}", REWRITE)
    _checked_layout(saved["layout"], len(views))
    for i, view in enumerate(views):
        _checked_view(view, f"the cameras file's views[{i}]")
    return saved, views


def _checked_layout(layout, views: int) -> None:
    from greenware.errors import GreenwareError
    from greenware.view.asks import SHEET_KINDS, SHEET_OVERLAYS, checked_grid

    if not isinstance(layout, dict) or set(layout) != {"kind", "grid", "parts", "overlays", "decorated"}:
        raise _bad("the cameras file's layout takes kind, grid, parts, overlays and decorated",
                   "give the layout as picture wrote it, with all five keys")
    kind, grid, parts, overlays = (layout[k] for k in ("kind", "grid", "parts", "overlays"))
    if kind not in SHEET_KINDS:
        raise _bad("the cameras file's layout names an unknown kind", "choose camera, orbit, sides or parts")
    if layout["decorated"] is not True:
        raise _bad("the cameras file's layout.decorated takes true", "write true, as picture wrote it")
    if grid is not None or kind != "camera":
        if not isinstance(grid, list):
            raise _bad("the cameras file's layout.grid takes [rows, columns]",
                       "give a grid such as [2, 3] for two rows of three cells")
        try:
            checked_grid(grid, views)
        except GreenwareError as exc:
            raise _bad(exc.message, "give [rows, columns] with room for every view and at most nine cells") from None
    if not isinstance(parts, list) or any(not isinstance(part, str) or not part for part in parts):
        raise _bad("the cameras file's layout.parts takes group names",
                   "give a list of group names, or [] when there is no group filter")
    if (kind == "parts" and (len(parts) != views or len(parts) != len(set(parts)))) or (kind != "parts" and parts):
        raise _bad("the cameras file's layout.parts must name one distinct group per parts view",
                   "give the group names in view order for kind parts, or [] for another kind")
    if (not isinstance(overlays, list) or any(overlay not in SHEET_OVERLAYS for overlay in overlays)
            or len(overlays) != len(set(overlays))):
        raise _bad("the cameras file's layout.overlays takes attachments and colliders without repeats",
                   "give attachments, colliders, both once each, or [] for no overlays")


def _stand_in(ask: dict, target):
    """Places that hold whatever the ask names, so its shape can be checked whatever the bundle holds now."""
    import numpy as np

    from greenware.view.asks import Places

    centre = np.asarray(target, dtype=float)
    box = (centre - 0.5, centre + 0.5)
    at = ask.get("at")
    if not isinstance(at, str):
        return Places(bounds=box)
    kind, _, bare = at.partition(":")
    if kind == "point" and bare:
        return Places(points={bare: centre}, bounds=box)
    return Places(groups={bare if kind == "group" and bare else at: box}, bounds=box)


def _again(saved: list[dict], places, follow: bool, *, changed: bool) -> tuple[list[dict], list[dict]]:
    """Saved views as (asks to keep, resolved views). With follow, a view aimed at a named thing is resolved again
    from its ask, so it still looks at the thing after an edit; every other view is its saved camera exactly."""
    from greenware.errors import GreenwareError
    from greenware.view.asks import ATTACHMENT_KEYS, _listed, _said, attachment_options, resolve_one, straight_note

    asks, resolved = [], []
    for i, view in enumerate(saved):
        where = f"the cameras file's views[{i}]"
        ask, size = view["ask"], view["size"]
        at = ask.get("at")
        if "at" in ask and (not isinstance(at, str) or not at.strip()):
            # Said here, with the bundle's own names: the stand-in places below know none.
            raise _bad(f"{where}.ask.at takes the name of a group or an attachment point, as text, and got {_said(at)}",
                       f"give at as a name in quotes, or give views in place of the cameras file. The groups are "
                       f"{_listed(places.groups)}; the attachment points are {_listed(places.points)}")
        # Check the ask against stand-ins. Check stored marker choices against the ask and the current bundle.
        try:
            requested = attachment_options(ask, f"{where}.ask")
            selected = attachment_options(view, where)
            if selected != requested:
                raise _bad(f"{where} has different attachment selections from its ask", REWRITE)
            names = list(selected.get("attachment_labels", []))
            facing = selected.get("attachment_facing")
            if facing is not None and facing not in names:
                names.append(facing)
            missing = [name for name in names if name not in places.points]
            prior_missing = view.get("unavailable_attachments", [])
            if (not isinstance(prior_missing, list)
                    or [name for name in names if name in prior_missing] != prior_missing):
                raise _bad(f"{where}.unavailable_attachments takes selected names in their original order", REWRITE)
            if not changed and missing != prior_missing:
                if not prior_missing:
                    attachment_options(view, where, places)
                raise _bad(f"{where}.unavailable_attachments differs from the names missing from this bundle", REWRITE)
            aim = {key: value for key, value in ask.items() if key not in ATTACHMENT_KEYS}
            resolve_one(aim, f"{where}.ask", _stand_in(aim, view["target"]), size)
        except GreenwareError as refused:
            raise _bad(refused.message, refused.next or _FILE_STEP) from None
        # The saved camera too, though a followed view is drawn from its ask: every number in the file is sound.
        camera = {key: view[key] for key in ("eye", "target", "up", "fov_deg", "ortho_height", "size") if key in view}
        try:
            resolve_one(camera, where, places, size)
        except GreenwareError as refused:
            raise _bad(refused.message, refused.next or _FILE_STEP) from None
        if follow and "at" in ask:
            try:
                found = resolve_one({"size": size, **aim}, where, places, size)
            except GreenwareError as refused:
                # The file is sound; the bundle has changed, so the named thing may be gone.
                raise GreenwareError(refused.code, refused.message, refused.next + ". To draw the saved camera as it "
                                     "is, pass follow=False (--no-follow)") from None
        else:
            found = resolve_one(camera, where, places, size)
            # The saved label is kept as it is: one picture made for itself can be longer than one an author may type.
            found["label"] = view["label"]
            # A note is what picture said of the view, not part of the camera: it is worked out again.
            note = straight_note(found["eye"], found["target"]) if "up" not in ask else None
            if note:
                found["note"] = note
        found.update(selected)
        if missing:
            found["unavailable_attachments"] = missing
        asks.append(ask)
        resolved.append(found)
    return asks, resolved


def _aimed(ask, places):
    """The group a view aims at, as (name, corners), or None for a view at an attachment point or an eye."""
    from greenware.errors import GreenwareError
    from greenware.view.asks import _place

    if not isinstance(ask, dict) or not isinstance(ask.get("at"), str):
        return None
    try:
        kind, name, _, corners = _place(ask["at"], "", places)
    except GreenwareError:
        return None  # drawn without follow, after the thing was renamed or removed
    return (name, corners) if kind == "group" else None


def _length(metres: float) -> str:
    if metres < 0.01:
        return f"{metres * 1000:.2g} mm"
    if metres < 1.0:
        return f"{metres * 100:.2g} cm"
    return f"{metres:.3g} m"


def _depth_notes(view: dict, drawn: dict) -> list[str]:
    """What the near plane could not do: a surface in the frame nearer the eye than the nearest a picture draws; and
    a near plane so close that far surfaces near each other may show through each other."""
    import math

    from greenware.view.camera import MIN_NEAR_M, PLANE_RATIO

    notes = []
    nearest, near, far = drawn.get("nearest"), drawn.get("near"), drawn.get("far")
    if nearest is not None and near is not None and nearest < near:
        notes.append(f"a surface in the frame is {_length(nearest)} from the eye, nearer than the {_length(MIN_NEAR_M)} "
                     "a picture draws: it is cut away, and what is behind it shows. Stand the eye farther from it")
    # Only when near was pulled in, for a near surface or a near target: a view with the usual near plane is drawn as
    # every picture is, and standing back would not help it.
    pulled_in = near is not None and far is not None and near < far * PLANE_RATIO * 0.999
    if pulled_in and drawn.get("depth_step") and "fov_deg" in view:
        deepest, step = drawn["depth_step"]
        # A pixel's width at that depth: surfaces further apart than that are told apart in the picture, so the depth
        # buffer should tell them apart too.
        pixel = deepest * 2.0 * math.tan(math.radians(view["fov_deg"]) / 2.0) / view["size"][1]
        if step > pixel:
            notes.append(f"the near plane is {_length(near)} from the eye, so {deepest:.3g} m away, surfaces closer "
                         f"together than {_length(step)} may show through each other: stand the eye farther back to "
                         "draw far parts cleanly")
    return notes


def _notes(view: dict, places, covered: int | None, level: int = 0, drawn: dict | None = None,
           aimed: bool = True) -> list[str]:
    """What is worth knowing about a drawn view: an eye inside a part's box, a part aimed at that covers no pixels,
    a surface too near the eye, label characters no font here has. Worked out on every draw, so a replay says it
    again."""
    import numpy as np

    from greenware.view import labelled
    from greenware.view.asks import _listed

    notes = []
    eye = np.asarray(view["eye"], dtype=float)
    inside, near_face = [], []
    for name, (low, high) in places.groups.items():
        # An authored eye can land on either side of a stored single-precision face.
        low, high = np.asarray(low), np.asarray(high)
        low_tol = np.maximum(1e-6, np.abs(np.spacing(low.astype(np.float32))))
        high_tol = np.maximum(1e-6, np.abs(np.spacing(high.astype(np.float32))))
        if np.any(eye < low - low_tol) or np.any(eye > high + high_tol):
            continue
        if np.any(eye <= low + low_tol) or np.any(eye >= high - high_tol):
            near_face.append(name)
        else:
            inside.append(name)
    if near_face:
        faces = f"a face of the box of {near_face[0]}" if len(near_face) == 1 else (
            f"faces of the boxes of {_listed(near_face, limit=4)}")
        notes.append(f"the eye is on or near {faces}. A surface there can be cut away. "
                     "Move the camera farther outside the box")
    if inside:
        boxes = f"the box of {inside[0]}" if len(inside) == 1 else f"the boxes of {_listed(inside)}"
        step = "give a larger distance, or fit: true" if aimed else "move the eye outside the box"
        notes.append(f"the eye is inside {boxes}, so the view may show its inside or nothing of it: to see it from "
                     f"outside, {step}")
    if covered == 0 and level:
        notes.append(f"the part it aims at covers no pixels: level {level} may leave it out, or it is hidden behind "
                     "other parts, or too small to see from here. Give level 0 to see it at full detail")
    elif covered == 0:
        notes.append("the part it aims at covers no pixels: it is hidden behind other parts, or too small to see from "
                     "here. Give a smaller distance, or fit: true, or another from")
    notes += _depth_notes(view, drawn or {})
    lacking = labelled.missing(view["label"])
    if lacking:
        notes.append(f"the label has characters no font here can draw, shown as boxes: {' '.join(lacking)}")
    return notes


def _picture_receipt(asset, name, files):
    """Only temporary bundles are cleaned up automatically. Record the bytes as we write them."""
    import hashlib
    import json

    record = {"greenware": "picture-files-1", "asset": asset, "name": name,
              "sha256": {n: hashlib.sha256(data).hexdigest() for n, data in files.items()}}
    data = json.dumps(record, sort_keys=True).encode("utf-8")
    return f".gw-picture-{hashlib.sha256(data).hexdigest()}.json", data


def verified_pictures(bundle_folder, asset):
    """Return only original names with their original content, never edited files or a renamed copy."""
    import hashlib
    import json
    import re

    from greenware.bundle.storage import relative_file
    from greenware.errors import GreenwareError

    owned = {}
    folder = relative_file(bundle_folder, FOLDER)
    for candidate in folder.glob(".gw-picture-*.json"):
        try:
            raw = relative_file(folder, candidate.name).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if candidate.name != f".gw-picture-{digest}.json":
                continue
            record = json.loads(raw)
            name = record["name"]
            if (record["greenware"] != "picture-files-1" or record["asset"] != asset
                    or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name)):
                continue
            expected = record["sha256"]
            if (not isinstance(expected, dict) or f"{name}.png" not in expected
                    or f"{name}.cameras.json" not in expected
                    or not all(re.fullmatch(re.escape(name) + r"\.(?:cameras\.json|(?:[1-9]\.)?png)", n)
                               for n in expected)):
                continue
            for member, checksum in expected.items():
                path = relative_file(folder, member)
                if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == checksum:
                    owned[f"{FOLDER}/{member}"] = checksum
            owned[f"{FOLDER}/{candidate.name}"] = digest
        except (KeyError, TypeError, ValueError, OSError, GreenwareError):
            continue
    return owned


def _write(stored, name: str, files: dict[str, bytes]) -> None:
    """Put the picture's files in <bundle>/pictures, replacing an earlier picture of the same name."""
    import os
    import re
    import tempfile

    from PIL import Image

    from greenware.bundle.storage import _replace, bundle_session, relative_file
    from greenware.errors import GreenwareError

    with bundle_session(stored.path) as bundle_folder:
        folder = relative_file(bundle_folder, FOLDER)
        tracked = bundle_folder.parent.name == f"{stored.asset}.extremes" or "failed" in stored.sidecar
        if tracked:
            receipt, data = _picture_receipt(stored.asset, name, files)
            files = {**files, receipt: data}
        try:
            folder.mkdir(exist_ok=True)
            for filename, data in files.items():
                handle, pending = tempfile.mkstemp(dir=folder, prefix=".gw-picture-")
                try:
                    with os.fdopen(handle, "wb") as out:
                        out.write(data)
                    _replace(pending, folder / filename)
                finally:
                    if os.path.exists(pending):
                        os.unlink(pending)
            # An earlier picture of this name may have written more per-view files than this one.
            mark = f"look-1/{stored.asset}/picture/{name}/"
            verified = verified_pictures(bundle_folder, stored.asset) if tracked else {}
            for old in folder.iterdir():
                if re.fullmatch(re.escape(name) + r"\.[0-9]+\.png", old.name) and old.name not in files:
                    if tracked and f"{FOLDER}/{old.name}" not in verified:
                        continue
                    with Image.open(old) as image:
                        ours = str(image.info.get("Greenware", "")).startswith(mark)
                    if ours:
                        old.unlink()
        except OSError as exc:
            raise GreenwareError("PICTURE_WRITE_FAILED", f"could not write the picture into {FOLDER}/",
                                 "close any file in use, check the bundle's folder, and retry") from exc


def _cameras_text(head: dict, views: list[dict]) -> str:
    """The cameras file: one line for each fact about the sheet, then one line for each view."""
    import json

    def line(value) -> str:
        return json.dumps(value, ensure_ascii=False)

    lines = [f" {line(key)}: {line(value)}," for key, value in head.items()]
    lines.append(' "views": [')
    lines += [f"  {line(view)}" + ("," if n < len(views) - 1 else "") for n, view in enumerate(views)]
    return "\n".join(["{", *lines, " ]", "}"]) + "\n"


# The review sheet's presets, with what `sheet` is asked for and the pictures kept. They use its own fixed cameras.
REVIEWS = {"sheet": ({}, None), "distances": ({"sides": ["front"]}, "sheet.png"),
           "values": ({"sides": ["front"]}, "values.png"), "wind": ({"wind": True}, "wind.png")}


def _review(bundle: str, kind: str, parts, device: str, framing: list[str], *, clay: bool = False):
    from greenware.errors import GreenwareError
    from greenware.ops.sheet import sheet

    if framing:
        raise GreenwareError(
            "BAD_ARGUMENT", f"the review sheet has its own cameras, and picture was given {', '.join(framing)} with it",
            "for the review sheet give bundle, and kind, parts or device. For cameras of your own give views, for "
            "example views=[{'at': 'asset:all', 'from': 'front_right', 'fit': True}]")
    from greenware.view.sheets import CLOSE_UPS

    if clay and kind == "values":
        raise GreenwareError("BAD_ARGUMENT", "clay hides the false-colour values",
                             "leave out clay to inspect values, or ask for clay without kind='values'")
    asked, kept = REVIEWS[kind]
    token = CLOSE_UPS.set(kind != "values")  # values.png alone needs no far level close up
    try:
        drawn = sheet(bundle, parts=parts, device=device, clay=clay, **asked)
    finally:
        CLOSE_UPS.reset(token)
    if kept is not None:
        keep = [i for i, path in enumerate(drawn.pictures) if path.endswith(kept)]
        images = drawn._image_bytes
        drawn.pictures = [drawn.pictures[i] for i in keep]
        drawn._image_bytes = tuple(images[i] for i in keep)
        wanted = {"sheet.png": ("side", "distance", "scale", "pose"), "values.png": ("value",), "wind.png": ("wind",)}[kept]
        drawn.tiles = [tile for tile in drawn.tiles if tile["kind"] in wanted]
    return drawn


def _asset_source(bundle: str):
    """What `picture` draws an asset from: its bundle, read as one generation, its parts record, where its groups and
    attachment points are, each group's parts and the bundle's file inventory."""
    from greenware.bundle.read import open_bundle
    from greenware.bundle.storage import bad_bundle, file_inventory, relative_file
    from greenware.ops.paths import resolve
    from greenware.record.schema import PartsRecord

    with open_bundle(resolve(bundle), looking=True) as stored:
        try:
            record = PartsRecord.model_validate_json(
                relative_file(stored.path, f"{stored.asset}.parts.json").read_bytes())
            places = _places(stored, record)
            side = stored.sidecar
            inventory = file_inventory(stored.path, side["files"], stored.asset)[0]
            members = {}
            for part in side["parts"]:
                members.setdefault(part["group"], []).append(int(part["id"]))
        except (OSError, ValueError, IndexError, KeyError, TypeError) as exc:
            raise bad_bundle("the geometry or the parts record is malformed") from exc
    return stored, record, places, members, inventory


@operation("picture", pictures=True)
def picture(
    bundle: str,
    views: list[dict] | None = None,
    cameras: str | None = None,
    size: int = 384,
    level: int | None = None,
    each: bool = False,
    follow: bool = True,
    name: str | None = None,
    device: str = "auto",
    kind: str | None = None,
    grid: list[int] | None = None,
    parts: list[str] | None = None,
    overlays: list[str] | None = None,
    clay: bool = False,
    pose: dict[str, float] | None = None,
) -> CameraPictureResult | SheetResult:
    """Draw an asset sheet or an eight-view scene orbit, or choose cameras. Aim at a scene node like "house.1".
    Use metres, Z up, front -Y. Cameras replace pictures/<name>.png and <name>.cameras.json in the bundle.

    Args:
        bundle: out/<asset> or out/<scene>.
        views: up to 9 dicts. Give "eye" and "target" as [x,y,z], or "at" a group or attachment
            with "distance" in metres or "fit": true. "from" accepts front_right (default), front,
            back, left, right, top, bottom, front_left, back_left, back_right or [x,y,z] toward the camera.
            Options include "up", "fov_deg" (40) or "ortho_height" in metres, "projection": "orthographic"
            with fit, "size" in pixels or [width,height], "label". Draw sockets by exact name with
            "attachment_labels" (list) or "attachment_facing" (one forward arrow).
        cameras: replay a saved camera file instead of views.
        size: default view side in pixels, 64 to 1024.
        level: far level, default 0 (full detail) or the saved level.
        each: also write `<name>.<n>.png` per view.
        follow: replay follows named targets. False keeps fixed cameras, also from a recorded remix parent.
        name: camera filename stem, clay for clay previews or picture otherwise.
        device: auto retries hardware once then falls back to software. gpu or cpu requires that device.
        kind: with no cameras, the review sheet: sheet (the default), distances, values or wind. Else camera, or
            orbit, sides or parts, whose preset cameras views override in order ({} keeps one).
        grid: [rows, columns], up to 9 cells filled by row.
        parts: with kind="parts" or a review sheet, the groups to draw alone. Defaults to all groups.
        overlays: attachments draws unlabeled dots; colliders draws fitted wireframes. A replay keeps its overlays.
        clay: inspect the shape in opaque matte gray, without paint, maps or glow. Glass and cutouts look solid.
            Defaults to six asset angles or a scene orbit, named clay. Reuse cameras without clay to see the paint.
        pose: move joints for this picture, by moving part: {"jib": 35} in degrees for a hinge, metres for a slide,
            within its limits. The bundle keeps its rest pose. Defaults to an orbit.
    """
    import re

    import numpy as np
    from PIL import Image

    from greenware.bundle.frame import TO_GLTF
    from greenware.errors import GreenwareError
    from greenware.ops.paths import resolve, shown
    from greenware.view import labelled
    from greenware.view.asks import (ATTACHMENT_KEYS, MAX_SIDE, MAX_VIEWS, MIN_SIDE, SHEET_KINDS, SHEET_OVERLAYS,
                                     WHOLE_ASSET, sheet_asks, sheet_grid)
    from greenware.view.asks import resolve as resolve_asks
    from greenware.view.camera import in_gltf
    from greenware.view.pictures import draw_views

    cameras_given = {"views": views, "cameras": cameras, "grid": grid, "overlays": overlays}
    from greenware.ops.scene_ops import picture_refusal, picture_source, scene_of

    scene = scene_of(resolve(bundle))
    if scene is not None:
        picture_refusal(resolve(bundle), kind=kind, level=level, overlays=overlays, views=views, reviews=REVIEWS)
        if not clay and kind is None and all(v is None for v in cameras_given.values()):
            kind = "orbit"  # a scene has no review sheet: the whole scene from all round
    if pose is not None:
        if scene is not None:
            raise GreenwareError("BAD_ARGUMENT", "pose moves one asset's joints, and this bundle is a scene",
                                 "give the bundle of the asset itself, in the scene's assets folder")
        if not pose:
            raise GreenwareError("BAD_ARGUMENT", "pose names no moving part",
                                 'give at least one, for example pose={"lid": 40}, or leave pose out')
        if kind in REVIEWS:
            raise GreenwareError("BAD_ARGUMENT", f"the {kind} review is drawn at rest and takes no pose",
                                 "leave kind out for an orbit of the posed asset, or give views")
        if overlays or any(isinstance(v, dict) and (v.get("attachment_labels") or v.get("attachment_facing"))
                           for v in views or []):
            raise GreenwareError("BAD_ARGUMENT", "overlays and attachment labels are drawn at rest and take no pose",
                                 "leave out the overlays and labels, or leave out pose")
        if kind is None and views is None and cameras is None:
            kind = "orbit"
    if clay and kind is None and views is None and cameras is None:
        if parts is not None:
            kind = "parts"
        elif scene is not None:
            kind = "orbit"
        else:
            from greenware.view.asks import shape_views

            views = shape_views()
            grid = [2, 3] if grid is None else grid
        cameras_given.update(views=views, grid=grid)
    if kind in REVIEWS or kind is None and all(v is None for v in cameras_given.values()):
        framing = {"size": size != 384, "level": level is not None, "each": each, "follow": not follow,
                   "name": name not in (None, "picture"), **{k: v is not None for k, v in cameras_given.items()}}
        return _review(bundle, kind or "sheet", parts, device, [k for k, given in framing.items() if given], clay=clay)
    if name is None:
        name = "clay" if clay else "picture"
    if views is not None and cameras is not None:
        raise GreenwareError("BAD_ARGUMENT", "picture was given both views and cameras",
                             "give views for new cameras, or cameras to draw saved ones again, not both. For "
                             "example views=[{'at': 'lid', 'from': 'front_right', 'fit': True}]")
    if cameras is not None and any(value is not None for value in (kind, grid, parts, overlays)):
        raise GreenwareError("BAD_ARGUMENT", "picture was given cameras together with layout options",
                             "keep the layout saved in the cameras file, or give the layout options without cameras")
    kind = "camera" if kind is None else kind
    if kind not in SHEET_KINDS:
        raise GreenwareError("BAD_ARGUMENT", f"unknown picture kind {kind!r}",
                             f"choose {', '.join(REVIEWS)}, camera, orbit, sides or parts")
    if parts is not None and kind != "parts":
        raise GreenwareError("BAD_ARGUMENT", "picture parts names groups for the parts kind",
                             "give kind='parts' (on the command line --kind parts), or leave parts out")
    if overlays is not None and any(overlay not in SHEET_OVERLAYS for overlay in overlays):
        raise GreenwareError("BAD_ARGUMENT", "overlays takes attachments and colliders",
                             "give overlays=['attachments', 'colliders'], or either name alone")
    if overlays is not None and len(set(overlays)) != len(overlays):
        raise GreenwareError("BAD_ARGUMENT", "overlays gives the same name more than once", "give each overlay once")
    if views is None and cameras is None and kind == "camera":
        raise GreenwareError("BAD_ARGUMENT", "picture needs views or cameras, and got neither",
                             "give views, for example views=[{'eye': [1.2, -2, 0.8], 'target': [0, 0, 0.4]}]; on "
                             "the command line, --views '[{\"eye\": [1.2, -2, 0.8], \"target\": [0, 0, 0.4]}]'")
    if cameras is None and follow is False:
        raise GreenwareError("BAD_ARGUMENT", "picture was given follow=False with views",
                             "follow is about the views of a cameras file: leave it out with views, and give "
                             "follow=False with cameras to draw saved cameras exactly")
    if views is not None and not all(isinstance(view, dict) for view in views):
        # MCP's schema refuses this before the operation runs, in the table's words: the same words here.
        from greenware.ops.table import wrong_type

        raise wrong_type("picture", picture, "views", views)
    if not MIN_SIDE <= size <= MAX_SIDE:
        from greenware.view.asks import _px

        raise GreenwareError("BAD_ARGUMENT", f"size is {_px(size)} px; a view's side is from {MIN_SIDE} to {MAX_SIDE} px",
                             f"give size from {MIN_SIDE} to {MAX_SIDE}; the largest is {MAX_SIDE}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise GreenwareError("BAD_ARGUMENT", f"name takes letters, digits, _ and -, up to 64 characters, and got {name!r}",
                             "give a plain name such as lid_closeup; the files are <name>.png and <name>.cameras.json")
    if device not in ("auto", "gpu", "cpu"):
        raise GreenwareError("BAD_ARGUMENT", f"unknown device {device!r}", "choose auto, gpu or cpu")

    if scene is not None:
        stored, places, members, inventory = picture_source(resolve(bundle), scene)
        record = None
    else:
        stored, record, places, members, inventory = _asset_source(bundle)
        if pose is not None:
            from dataclasses import replace

            from greenware.view.posed import pose_bundle, spelt

            stored, points = pose_bundle(stored, places, pose)
            places = replace(_places(stored, record), points=points)
    last = len(stored.levels) - 1
    if level is not None and not 0 <= level <= last:
        raise GreenwareError("BAD_ARGUMENT", f"the bundle has no level {level}; its levels are 0 to {last}",
                             f"give level from 0 to {last}; 0 is the full detail")

    sheet_notes = [] if pose is None else [
        f"posed: {spelt(pose, stored.sidecar['joints'])}. The cameras file does not keep the pose: give it again to "
        "draw the same picture"]
    if cameras is not None:
        ancestors = tuple(p["asset"] for p in stored.sidecar.get("remixed_from", []))
        head, saved = _saved(cameras, stored.asset, ancestors=ancestors, follow=follow)
        if head["asset"] != stored.asset:
            sheet_notes.append(f"comparing this remix with fixed cameras labelled for {head['asset']!r}")
        layout = head["layout"]
        grid = layout["grid"]
        overlays = layout["overlays"]
        if pose is not None and (overlays or any(view.get(key) for view in saved for key in ATTACHMENT_KEYS)):
            raise GreenwareError("BAD_ARGUMENT", "this cameras file draws overlays or attachment labels, which take no pose",
                                 "give the views again without them, or leave out pose")
        if scene is not None:
            # Saved layouts arrive after the ordinary argument check. A scene
            # has no single parts record for drawing sockets or collision.
            try:
                picture_refusal(resolve(bundle), kind=layout["kind"], level=None, overlays=overlays or None,
                                views=saved, reviews=REVIEWS)
            except GreenwareError as exc:
                raise _bad(f"the cameras file requests asset overlays on a scene. {exc.message}",
                           "use a scene cameras file without overlays or draw a fresh orbit with kind='orbit'") from None
        parts = layout["parts"]
        generation_changed = head["bundle_generation"] != stored.generation
        asks, resolved = _again(saved, places, follow, changed=generation_changed)
        for n, view in enumerate(resolved, start=1):
            if unavailable := view.get("unavailable_attachments"):
                names = ", ".join(map(repr, unavailable))
                sheet_notes.append(f"view {n}: these selected attachment points are absent from this bundle: {names}")
        if follow:
            for n, (prior, current) in enumerate(zip(saved, resolved), start=1):
                side = prior["ask"].get("from", "front_right") if "at" in prior["ask"] else None
                if side not in ("left", "right", "front_left", "front_right", "back_left", "back_right"):
                    continue
                old_x = prior["eye"][0] - prior["target"][0]
                new_x = current["eye"][0] - current["target"][0]
                if old_x * new_x < 0:
                    sheet_notes.append(f"view {n}: {side} now uses +X for right and -X for left. "
                                       "Pass follow=False (--no-follow) to draw the saved camera")
        if level is None:
            if head["level"] > last:
                raise _bad(f"the cameras file was drawn at level {head['level']}, and this bundle's levels are 0 to "
                           f"{last}", f"give level from 0 to {last} to draw its views at another level")
            level = head["level"]
        elif level != head["level"]:
            sheet_notes.append(f"drawn at level {level}, as this call asked; the cameras file was drawn at level "
                               f"{head['level']}")
        if generation_changed:
            sheet_notes.append("the bundle has changed since the cameras file was drawn: "
                               + ("views aimed at a part look at it where it is now, and views from an eye are as saved"
                                  if follow else "every view is its saved camera, wherever the parts are now"))
        if not follow:
            for n, ask in enumerate(asks, start=1):
                if "at" not in ask or ask["at"] == WHOLE_ASSET:
                    continue
                kind, _, bare = ask["at"].partition(":")
                if kind in ("group", "point") and bare:
                    there = bare in (places.groups if kind == "group" else places.points)
                else:
                    there = ask["at"] in places.groups or ask["at"] in places.points
                if not there:
                    sheet_notes.append(f"view {n}: it was aimed at {ask['at']}, which this bundle no longer has; the "
                                       "saved camera shows where it was")
        own_sizes = len(resolved)
    else:
        level = 0 if level is None else level
        if kind == "parts":
            parts = list(places.groups) if parts is None else parts
            if not parts or len(parts) > MAX_VIEWS or len(parts) != len(set(parts)):
                raise GreenwareError("BAD_ARGUMENT", "a parts sheet needs one to nine distinct groups",
                                     "give up to nine distinct group names in parts; ask for more in another picture")
        asks = sheet_asks(kind, views, parts or [])
        resolved = resolve_asks(asks, places, [size, size])
        grid = sheet_grid(kind, len(resolved), grid)
        layout = {"kind": kind, "grid": grid, "parts": parts or [], "overlays": overlays or [], "decorated": True}
        own_sizes = sum("size" in ask for ask in asks)

    if parts:
        unknown = next((group for group in parts if group not in members), None)
        if unknown is not None:
            from greenware.view.asks import _listed

            raise GreenwareError("BAD_ARGUMENT", f"the parts sheet names {unknown!r}, which is not a group",
                                 f"give groups from this bundle: {_listed(members)}")

    header = f"{stored.asset}   /   {name}   /   look-1" + (f"   /   level {level}" if level else "")
    if pose is not None:
        header += "   /   posed"
    if clay and name != "clay":
        header += "   /   clay"
    triangles = stored.sidecar["triangles"] if scene is not None else None
    if triangles is not None:
        header += f"   /   {triangles:,} triangles across all placements"
    labels = [view["label"] for view in resolved]
    plan = labelled.layout([view["size"] for view in resolved], labels, header, grid, decorated=True)
    width, height = plan["size"]
    if width * height > labelled.MAX_SHEET_PIXELS:
        fits = labelled.largest_square(labels, header, MIN_SIDE, MAX_SIDE, grid, decorated=True)
        if own_sizes == len(resolved):
            step = f"give each view a size of {fits} or less (each view sets its own size, so size= does not change it)"
        elif own_sizes:
            step = f"give size {fits} or less, and each view that sets its own size a size of {fits} or less"
        else:
            step = f"give size {fits} or less"
        raise GreenwareError(
            "BAD_ARGUMENT",
            f"the sheet of these {len(resolved)} views would be {width} by {height} px, {width * height:,} pixels; a "
            f"sheet holds {labelled.MAX_SHEET_PIXELS:,} at most",
            f"the largest square size at which {len(resolved)} views fit is {fits} px: {step}, or ask for fewer views "
            "in one picture")
    produced = [f"{name}.png", f"{name}.cameras.json"] + ([f"{name}.{n}.png" for n in range(1, len(resolved) + 1)]
                                                           if each else [])
    taken = {member.casefold() for member in inventory}
    for filename in produced:
        if f"{FOLDER}/{filename}".casefold() in taken:
            raise GreenwareError("BAD_ARGUMENT", f"{FOLDER}/{filename} is one of the bundle's own files",
                                 "give picture another name")

    wire = []
    for n, (ask, view) in enumerate(zip(asks, resolved)):
        sent = {**{key: view[key] for key in ("fov_deg", "ortho_height", "size") if key in view}, **in_gltf(view)}
        # The thing the view aims at stays between the near and far planes: its target, and the part's box.
        hold = [view["target"]]
        aimed = _aimed(ask, places)
        if aimed:
            hold += [list(corner) for corner in aimed[1]]
            sent["probe"] = members.get(aimed[0], [])
        sent["hold"] = [[float(x) + 0.0 for x in TO_GLTF @ np.asarray(point, dtype=float)] for point in hold]
        if parts:
            sent["parts"] = members[parts[n]]
        sent["modern"] = True
        if clay:
            sent["clay"] = True
        wire.append(sent)
    from greenware.view.scene import clay_view

    drawn = draw_views(clay_view(stored) if clay else stored, level=level, device=device, views=wire)["views"]
    notes = list(sheet_notes)
    for n, (ask, view, d) in enumerate(zip(asks, resolved, drawn), start=1):
        view_notes = _notes(view, places, d.get("covered"), level, d, aimed="at" in ask)
        notes += [f"view {n}: {note}" for note in view_notes]
    images = [Image.frombytes("RGB", tuple(d["size"]), d["rgb"]) for d in drawn]
    if all(all(low == high for low, high in image.getextrema()) for image in images):
        raise GreenwareError("BAD_PICTURE", "the views drew only flat colour, with no visible detail",
                             "try kind='sides' at level 0 to see the whole asset, or change the camera or drawing device")
    from greenware.view.overlays import paint

    for n, (image, view, sent) in enumerate(zip(images, resolved, wire), start=1):
        if overlays or any(view.get(key) for key in ATTACHMENT_KEYS):
            omitted = paint(image, {**view, "parts": sent.get("parts")}, stored, record, overlays or [])
            if omitted:
                names = ", ".join(map(repr, omitted))
                notes.append(f"view {n}: these requested attachment labels did not fit: {names}")
    info = drawn[0]["device"]
    mark = f"look-1/{stored.asset}/picture/{name}" + ("/clay" if clay else "")
    composed = labelled.compose(images, plan, resolved)
    sheet = labelled.png(composed, mark)
    files = {produced[0]: sheet}
    saved_views, shown_views = [], []
    for n, (ask, view, d, rectangle) in enumerate(zip(asks, resolved, drawn, plan["rectangles"]), start=1):
        entry = {**view, "rectangle": rectangle}
        if each:
            entry["file"] = f"{name}.{n}.png"
            files[entry["file"]] = labelled.png(images[n - 1], f"{mark}/{n}")
        saved_views.append({"ask": ask, **entry, "gltf": in_gltf(view), "device": d["device"]})
        shown_views.append({**entry, **({"device": d["device"]} if d["device"] != info else {})})
    files[produced[1]] = _cameras_text({
        "greenware": CAMERAS, "asset": stored.asset, "name": name, "bundle_generation": stored.generation,
        "level": level,
        "frames": {"asset": "metres, Z up, front -Y", "gltf": "the same cameras as the GLB holds them: Y up, front +Z"},
        "device": info, "sheet": {"file": produced[0], "size": plan["size"]},
        "layout": layout,
    }, saved_views).encode("utf-8")
    _write(stored, name, files)

    folder = stored.path / FOLDER
    result = CameraPictureResult(
        asset=stored.asset, bundle_generation=stored.generation, level=level, device=info,
        pictures=[shown(folder / produced[0])], cameras=shown(folder / produced[1]), folder=shown(folder),
        sheet_size=plan["size"], image_tokens_estimate=labelled.image_tokens(plan["size"]), views=shown_views,
        notes=notes, layout=layout, triangles=triangles, clay=clay,
    )
    result._image_bytes = (sheet,)
    return result
