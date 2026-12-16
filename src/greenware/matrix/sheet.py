"""M2-08: each engine's picture taken with the review sheet's camera and light, and compared with the sheet.

The views are the sheet's own side views (front, right and top): orthographic, at far level 0, fitted as the sheet
fits them, lit by the sheet's one sun (look-1's SUN). Greenware works each camera out once, in the GLB's frame, and
gives every engine the same camera and sun in that engine's own frame and units (`sheet-views.json` in its matrix
folder). Each engine draws the views on a clear background and keeps the alpha, so its outline is its own.

The sheet's side of the comparison is drawn by the sheet's own code (greenware.view: level_mesh and the renderer),
without the floor, on a clear background, so a fault in how the sheet draws shows here too. Which pixel shows which
part comes from the same camera through the renderer's part-number pass; the same masks are laid on the engine's
picture, so every engine is compared part by part, the same way (a proposal: no engine draws its own part masks).

Compared, for each view using tolerances calibrated across five engines:
- the outline: of the pixels either picture covers (alpha over one half), the share only one of them covers;
- each part's mean colour, as the author names the part (its group), over the pixels both pictures cover inside it
  (one pixel in from its edge), in 8-bit sRGB: the largest of the three channels' differences, after one gain,
  fitted over the view's opaque parts, takes out how much brighter or darker the engine lights everything.
"""
from __future__ import annotations

import base64
import json
from contextvars import ContextVar
from pathlib import Path

import numpy as np

from greenware.matrix.engines import FRAMES

VIEWS = ("front", "right", "top")

SIZE = 256  # the sheet's tile size
DETAIL_VIEW = ContextVar("greenware detailed comparison", default=False)
SCENE_SIZE = 1024  # preserve small placements across a street or landscape
FILE = "sheet-{}.png"
VIEWS_FILE = "sheet-views.json"
# Compare each far level with its own reference view.
FAR_VIEW = "front"
FAR_FILE = "far-{}.png"
MIN_PIXELS = 30  # a part showing fewer pixels than this inside its edge is too small to compare its colour

# Compare the engine image with the matching sheet using the calibrated tolerances.
PICTURE_ALLOWED = {"outline": 0.15, "colour": 60, "cover": 0.90, "hue": 20, "brightness": (0.55, 1.9),
                   "light_gain": (0.75, 1.6), "see_through": 0.05}
HUE_CHROMA = 15  # a part's hue is compared where its mean colour in the sheet spans this many steps or more
BRIGHT_FLOOR = 40  # a part's brightness is compared where the sheet's is this many steps or more

# glTF's frame (Y up, front +Z) to the program's (Z up, front -Y): program = (x, -z, y).
_FROM_GLTF = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


def views(bundle) -> list[dict]:
    """The sheet's side views of level 0, in the GLB's frame, as greenware.view.sheets fits them."""
    from greenware.view.device import camera
    from greenware.view.scene import bounds, level_mesh, wind_roots
    from greenware.view.sheets import SIDES

    meshes = level_mesh(bundle, 0, None, wind_roots(bundle))
    lo, hi = bounds(meshes)
    centre = (hi + lo) * 0.5
    radius = max(float(np.linalg.norm(hi - lo) * 0.57), 0.0001)
    out = []
    for name in VIEWS:
        back = np.asarray(SIDES[name], dtype=np.float64)
        width = 1.14 * max(float(np.max((hi - lo)[back == 0])), 1e-8)
        cam, eye = camera(centre, back, radius * 4.0, width / 2)
        # The camera's own up, from its view matrix's second row: the image's up in the GLB's frame.
        view = _projection_free(cam, width / 2, radius * 4.0)
        out.append({"name": name, "eye": eye.tolist(), "target": centre.tolist(), "up": view[1, :3].tolist(),
                    "height": width, "radius": radius, "cam": cam})
    return out


def _projection_free(cam, half, distance):
    """The view matrix inside an orthographic camera matrix (device.camera's)."""
    proj = np.diag([1 / half, 1 / half, -1 / (distance * 2), 1])
    return np.linalg.inv(proj) @ cam


def sun_gltf() -> np.ndarray:
    from greenware.view.device import SUN

    return np.asarray(SUN, dtype=np.float64)


def _size(bundle):
    return SCENE_SIZE if DETAIL_VIEW.get() or "scene" in bundle.sidecar else SIZE


def engine_views(engine: str, bundle) -> dict:
    """The views and the sun as one engine takes them: points, directions and sizes in its own frame and units."""
    frame = FRAMES[engine]

    def point(v):
        return (frame.scale * (frame.axes @ (_FROM_GLTF @ np.asarray(v, dtype=np.float64)))).tolist()

    def direction(v):
        d = frame.axes @ (_FROM_GLTF @ np.asarray(v, dtype=np.float64))
        return (d / np.linalg.norm(d)).tolist()

    from greenware.view.device import SKY_DIFFUSE, look1_light, sky_picture

    light = look1_light()
    if engine in ("three", "godot", "blender", "unreal"):
        sky = sky_picture()
        light["environment"] = {"width": sky.width, "height": sky.height, "diffuse": SKY_DIFFUSE,
                                "linear_rgba": base64.b64encode(sky.tobytes()).decode("ascii")}
    return {
        "size": _size(bundle),
        "file": FILE,
        "level": 0,
        # Toward the sun, as look-1's SUN: the light travels the other way.
        "sun": direction(sun_gltf()),
        # look-1's light as the sheet draws it (greenware.view.device, the one place): each engine lights the views
        # with it. Linear light; a matte surface returns albedo * sun_lambert * n.l from the sun, and albedo * the
        # sky term for its normal, between up, horizon and down along `up` (this engine's up).
        "light": {"sun_colour": light["sun_colour"], "sun_strength": light["sun_strength"],
                  "sun_lambert": light["sun_lambert"], "sky": light["sky"], "up": direction([0.0, 1.0, 0.0]),
                  "tone": light["tone"], "shadows": light["shadows"],
                  **({"sky_diffuse": SKY_DIFFUSE} if engine == "unity" else {}),
                  **({"environment": light["environment"]} if "environment" in light else {})},
        "views": [{"name": v["name"], "eye": point(v["eye"]), "target": point(v["target"]), "up": direction(v["up"]),
                   "height": v["height"] * frame.scale, "near": 0.0, "far": v["radius"] * 8.0 * frame.scale}
                  for v in views(bundle)],
        **({"far": {"view": FAR_VIEW, "levels": list(range(1, len(bundle.levels))), "file": FAR_FILE}}
           if len(bundle.levels) > 1 else {}),
    }


def write_views(engine: str, bundle, folder: Path) -> None:
    (folder / VIEWS_FILE).write_text(json.dumps(engine_views(engine, bundle), indent=1), encoding="utf-8")


def draw_reference(bundle, device: str = "auto") -> dict:
    """The sheet's side of the comparison, for each view: (RGBA pixels, part number of each pixel, -1 for none).
    Drawn in this process by the sheet's own code, without its floor, on a clear background."""
    from greenware.view.device import camera, drawing, SUN
    from greenware.view.scene import level_mesh, value_column, wind_roots

    side = bundle.sidecar
    size = _size(bundle)
    meshes = level_mesh(bundle, 0, None, wind_roots(bundle))
    field = side["values"].get("part")
    out = {}
    with drawing(device) as gpu:
        batches = [gpu.upload(m) for m in meshes]
        id_batches = []
        for m in meshes:
            numbered = type(m)(m.vertices.copy(), m.indices)
            if field is not None:
                slot = 2 * (field["set"] - 1) + "xy".index(field["channel"])
                part = np.rint(numbered.vertices[:, value_column(slot)]).astype(np.int64) + 1
            else:  # one part
                part = np.ones(len(numbered.vertices), dtype=np.int64)
            numbered.vertices[:, 8] = (part % 256) / 255.0
            numbered.vertices[:, 9] = (part // 256) / 255.0
            numbered.vertices[:, 10:12] = 0.0
            id_batches.append(gpu.upload(numbered))
        for v in views(bundle):
            centre = np.asarray(v["target"])
            light, _ = camera(centre, SUN, v["radius"] * 4.0, v["radius"] * 1.5)
            picture = gpu.view(batches, v["cam"], np.asarray(v["eye"]), light, (size, size), clear=(0, 0, 0, 0))
            out[v["name"]] = (np.asarray(picture, dtype=np.uint8), gpu.ids(id_batches, v["cam"], (size, size)))
    return out


def far_masks(bundle, device: str = "auto") -> dict[int, np.ndarray]:
    """Where each level covers the front view, as the sheet's own renderer draws it with the camera the engines draw
    the far levels with (FAR_VIEW, fitted to level 0): {level: bool (SIZE, SIZE)}, level 0 included."""
    from greenware.view.device import camera, drawing, SUN
    from greenware.view.scene import level_mesh, wind_roots

    v = next(v for v in views(bundle) if v["name"] == FAR_VIEW)
    roots = wind_roots(bundle)
    out = {}
    with drawing(device) as gpu:
        light, _ = camera(np.asarray(v["target"]), SUN, v["radius"] * 4.0, v["radius"] * 1.5)
        for k in range(len(bundle.levels)):
            batches = [gpu.upload(m) for m in level_mesh(bundle, k, None, roots)]
            picture = gpu.view(batches, v["cam"], np.asarray(v["eye"]), light, (SIZE, SIZE), clear=(0, 0, 0, 0))
            out[k] = np.asarray(picture)[..., 3] > 127
    return out


FAR_ALLOWED = 0.15  # the outline share by which an engine's far-level picture may differ from its own level's (a proposal)


def far_check(engine_alpha: np.ndarray, masks: dict[int, np.ndarray], level: int) -> dict:
    """An engine's picture of one far level against the sheet renderer's outlines of every level: `outline`, the share
    of the covered pixels only one of the engine's picture and its own level covers; `nearest`, the level whose outline
    it is nearest; `cover`, its covered pixels over its own level's. It shows its level when `nearest` is that level
    and `outline` is within FAR_ALLOWED, so a picture of level 0 drawn again fails."""
    seen = engine_alpha > 127

    def apart(mask):
        return float((seen ^ mask).sum() / max((seen | mask).sum(), 1))

    shares = {k: apart(m) for k, m in masks.items()}
    nearest = min(shares, key=lambda k: (shares[k], k))
    return {"level": level, "outline": round(shares[level], 4), "nearest": nearest,
            "apart": {str(k): round(s, 4) for k, s in shares.items()},
            "cover": round(float(seen.sum() / max(masks[level].sum(), 1)), 4),
            "passed": nearest == level and shares[level] <= FAR_ALLOWED}


def _inner(mask: np.ndarray) -> np.ndarray:
    """A mask one pixel in from its edge."""
    m = mask.copy()
    m[1:, :] &= mask[:-1, :]
    m[:-1, :] &= mask[1:, :]
    m[:, 1:] &= mask[:, :-1]
    m[:, :-1] &= mask[:, 1:]
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = False
    return m


def compare_view(engine_rgba: np.ndarray, sheet_rgba: np.ndarray, ids: np.ndarray, groups: dict[int, str],
                 metal: frozenset = frozenset(), see_through: dict[str, float] | None = None,
                 engine: str = "", *, project_ids: frozenset[int] = frozenset()) -> dict:
    """One view, measured part by part (each part as the author names it, its group), over the pixels one in from
    the edge of where the sheet's camera sees it:
    - cover: the share of where the sheet draws the part that the engine draws too (a part the engine leaves out);
    - colour: the mean colour's largest channel difference, after one light gain fitted over the view's opaque parts;
    - hue: for a part whose colour has a clear hue in the sheet, how far round the colour wheel the engine's is;
    - a see-through part (BLEND): its mean coverage as a level, against the sheet's, in place of cover;
    and the whole view's outline and light gain. A part in `metal` is measured but its colour not compared: what a
    metal shows is the sky it reflects, and each engine's sky here is its own, not look-1's (a proposal). Each part
    left out of a measure says why, in `left_out`. Project paint is identified by part number, since a group
    can also contain parts that still use the supplied colours. Keep all parts in the shape checks."""
    see_through = see_through or {}
    sheet_alpha = sheet_rgba[..., 3].astype(np.float64)
    if engine == "unity" and see_through:
        # Unity blends a see-through surface's alpha with itself (a*a, not a), so over the same background its
        # coverage is a*(1-a) under the sheet's. Allowed for, from the material's own alpha, wherever that part is
        # the one in front, in the outline and the part's level alike.
        sheet_alpha = sheet_alpha.copy()
        for g, a in see_through.items():
            front = np.isin(ids, [i for i, name in groups.items() if name == g])
            sheet_alpha[front] -= 255 * a * (1 - a)
    covered_e = engine_rgba[..., 3] > 127
    covered_s = sheet_alpha > 127
    either = covered_e | covered_s
    differ = covered_e ^ covered_s
    share = float(differ.sum() / max(either.sum(), 1))
    where: dict[str, int] = {}
    labels = np.vectorize(lambda i: groups.get(int(i), "nothing"))(ids[differ]) if differ.any() else []
    for label in labels:
        where[label] = where.get(label, 0) + 1
    parts: dict[str, dict] = {}
    fit_samples: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}
    left_out: dict[str, str] = {}
    by_group: dict[str, set[int]] = {}
    for i, g in groups.items():
        by_group.setdefault(g, set()).add(i)
    for g, numbers in sorted(by_group.items()):
        seen = _inner(np.isin(ids, list(numbers)))
        if g in see_through:
            n = int(seen.sum())
            if n < MIN_PIXELS:
                if n:
                    left_out[g] = f"too small to measure ({n} px)"
                continue
            level_s = float(sheet_alpha[seen].mean() / 255)  # Unity's own blending allowed for, above
            level_e = float(engine_rgba[..., 3][seen].mean() / 255)
            parts[g] = {"pixels": n, "see_through": True, "level": round(level_e, 3), "sheet_level": round(level_s, 3),
                        "level_off": round(abs(level_e - level_s), 3)}
        else:
            drawn = seen & covered_s
            n = int(drawn.sum())
            if n < MIN_PIXELS:
                if n:
                    left_out[g] = f"too small to measure ({n} px)"
                continue
            parts[g] = {"pixels": n, "cover": round(float((drawn & covered_e).sum() / n), 3)}
        both = seen & covered_s & covered_e
        p = parts[g]
        if int(both.sum()) < MIN_PIXELS:
            left_out[g] = "its colour: not drawn by the engine where the sheet draws it"
            p["compared"] = False
            continue
        painted = numbers & project_ids
        if painted:
            override = np.isin(ids, list(painted))
            p["project_pixels"] = int((both & override).sum())
            plain = both & ~override
            p["colour_pixels"] = int(plain.sum())
            if p["project_pixels"]:
                left_out[g] = "its project material's colour: the project supplies that role"
                if p["colour_pixels"] >= MIN_PIXELS:
                    both = plain
                elif p["colour_pixels"]:
                    left_out[g] += f" (only {p['colour_pixels']} other pixels)"
        p["engine"] = engine_rgba[..., :3][both].mean(axis=0)
        p["sample_pixels"] = int(both.sum())
        p["sheet"] = sheet_rgba[..., :3][both].mean(axis=0)
        # The light-gain fit below uses only confidently opaque pixels, so one partially covered pixel cannot
        # remove a whole part from it (or leave the part judged by a gain fitted without it). `solid` says the
        # part has enough such pixels to take part; `opaque_pixels` keeps how many beside the full sample.
        opaque = both & (sheet_rgba[..., 3] >= 250)
        p["opaque_pixels"] = int(opaque.sum())
        p["solid"] = p["opaque_pixels"] >= MIN_PIXELS
        p["compared"] = g not in metal and p.get("colour_pixels", n) >= MIN_PIXELS
        if p["compared"] and p["solid"] and g not in see_through:
            fit_samples[g] = (p["opaque_pixels"], engine_rgba[..., :3][opaque].mean(axis=0),
                              sheet_rgba[..., :3][opaque].mean(axis=0))
        if g in metal and not p.get("project_pixels"):
            left_out[g] = "its colour: a metal, which shows the engine's own sky"
    # Each engine lights the view its own way (its sky and ambient are not look-1's), which brightens or darkens every
    # part alike. One gain, fitted over two parts or more by their confidently opaque pixels (see-through, metal
    # and project-painted pixels stay out, above), takes that out (over one, it would take that part's own error
    # out); it is held to PICTURE_ALLOWED["light_gain"], so a view drawn far too dark or too bright fails. The raw
    # difference is kept beside it.
    gain = None
    fit = list(fit_samples.values())
    if len(fit) >= 2:
        n = np.array([count for count, _, _ in fit], dtype=np.float64)[:, None]
        e = np.array([engine_mean for _, engine_mean, _ in fit])
        s = np.array([sheet_mean for _, _, sheet_mean in fit])
        gain = float((n * e * s).sum() / max(float((n * e * e).sum()), 1e-9))
    for g, p in parts.items():
        if "engine" not in p:
            continue
        e, s = p["engine"], p["sheet"]
        p.update(engine=[round(float(c), 1) for c in e], sheet=[round(float(c), 1) for c in s],
                 raw_off=round(float(np.abs(e - s).max()), 1),
                 off=round(float(np.abs((gain or 1.0) * e - s).max()), 1) if p["compared"] else None)
        p["hue_off"] = None
        p["brightness"] = None
        if p["compared"]:
            if _luma(s) >= BRIGHT_FLOOR:
                p["brightness"] = round(float(_luma((gain or 1.0) * e) / _luma(s)), 3)
            else:
                left_out.setdefault(g, "its brightness: too dark in the sheet to measure")
            if float(s.max() - s.min()) >= HUE_CHROMA:
                p["hue_off"] = round(_hue_apart(e, s), 1)
            else:
                left_out.setdefault(g, "its hue: no clear hue in the sheet")
    sampling = {}
    if round(share, 4) > PICTURE_ALLOWED["outline"]:
        # Occupancy describes the raster alone. It is not a geometric width or a cause.
        def coverage(mask):
            pixels = int(mask.sum())
            span = max(int(mask.any(axis=0).sum()), int(mask.any(axis=1).sum()), 1)
            return {"pixels": pixels, "mean_cross_section_px": round(pixels / span, 2)}
        sampling["sampling"] = {"sheet": coverage(covered_s), "engine": coverage(covered_e)}
    return {**sampling, "outline": round(share, 4), "outline_pixels": int(differ.sum()),
            "outline_where": dict(sorted(where.items(), key=lambda kv: -kv[1])[:3]),
            "light_gain": None if gain is None else round(gain, 3), "parts": parts, "left_out": left_out}


def _luma(c) -> float:
    """A colour's brightness in 8-bit steps (Rec. 709 weights)."""
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def _hue_apart(e: np.ndarray, s: np.ndarray) -> float:
    """Degrees round the colour wheel between two colours' hues."""
    import colorsys

    he = colorsys.rgb_to_hsv(*(np.asarray(e, dtype=np.float64) / 255))[0]
    hs = colorsys.rgb_to_hsv(*(np.asarray(s, dtype=np.float64) / 255))[0]
    d = abs(he - hs) * 360
    return float(min(d, 360 - d))


def view_faults(view: str, engine: str, found: dict) -> list[str]:
    """One view's mismatches, each naming the view, the part and the engine, against PICTURE_ALLOWED."""
    allowed, out = PICTURE_ALLOWED, []
    if found["outline"] > allowed["outline"]:
        where = ", ".join(f"{k} {v} px" for k, v in found["outline_where"].items())
        out.append(f"pictures: {view} outline differs from the sheet's over {found['outline']:.1%} of it "
                   f"(allowed {allowed['outline']:.0%}), most over: {where}")
        if sample := found.get("sampling"):
            ref, got = sample["sheet"], sample["engine"]
            out[-1] += (f". Sheet {ref['pixels']} px, {engine} {got['pixels']} px. "
                        f"Mean occupied cross-section {ref['mean_cross_section_px']} vs "
                        f"{got['mean_cross_section_px']} px.")
            if min(ref["mean_cross_section_px"], got["mean_cross_section_px"]) <= 2:
                out[-1] += " Check missing geometry and pixel sampling in this view before changing the model."
    lo, hi = allowed["light_gain"]
    if found["light_gain"] == 0:
        out.append(f"pictures: {view}: {engine} has no measurable light gain against the sheet")
    elif found["light_gain"] is not None and not lo <= found["light_gain"] <= hi:
        out.append(f"pictures: {view}: {engine} draws the whole view {1 / found['light_gain']:.2f} times as bright as "
                   f"the sheet (allowed {1 / hi:.2f} to {1 / lo:.2f})")
    for part, p in found["parts"].items():
        if p.get("cover") is not None and p["cover"] < allowed["cover"]:
            out.append(f"pictures: {view} part {part} is not drawn by {engine} where the sheet draws it: it covers "
                       f"{p['cover']:.0%} of the sheet's {p['pixels']} px (allowed at least {allowed['cover']:.0%})")
        if p.get("level_off") is not None and p["level_off"] > allowed["see_through"]:
            out.append(f"pictures: {view} see-through part {part} covers {p['level']:.0%} in {engine}, the sheet's "
                       f"{p['sheet_level']:.0%} (allowed {allowed['see_through']:.0%} apart)")
        if p.get("off") is not None and p["off"] > allowed["colour"]:
            out.append(f"pictures: {view} part {part}'s mean colour is {p['engine']} in {engine}, the sheet's "
                       f"{p['sheet']}: off by {p['off']:g} of 255 beside the view's other parts, allowed "
                       f"{allowed['colour']}")
        lo_b, hi_b = allowed["brightness"]
        if p.get("brightness") is not None and not lo_b <= p["brightness"] <= hi_b:
            out.append(f"pictures: {view} part {part} is drawn {p['brightness']:.2f} times as bright as the sheet draws it in "
                       f"{engine}, beside the view's other parts (allowed {lo_b:g} to {hi_b:g})")
        if p.get("hue_off") is not None and p["hue_off"] > allowed["hue"]:
            out.append(f"pictures: {view} part {part}'s hue is {p['hue_off']:.0f} degrees from the sheet's in {engine} "
                       f"(its colour {p['engine']}, the sheet's {p['sheet']}; allowed {allowed['hue']} degrees)")
            if "sample_pixels" in p:
                out[-1] += f" Compared {p['sample_pixels']} shared pixels. Check adjacent colours at this scale."
    return out


def _picture_groups(bundle) -> tuple[dict[int, str], frozenset[str], dict[str, float]]:
    """Measure like surfaces together. Distinguish glass, metal and opaque siblings
    in the same group, including slots named for groups instead of materials."""
    doc, _ = bundle.levels[0]
    surfaces = {}
    for material in doc.get("materials", []):
        pbr = material.get("pbrMetallicRoughness", {})
        opacity = (float(pbr.get("baseColorFactor", [1, 1, 1, 1])[3])
                   if material.get("alphaMode") == "BLEND" else None)
        surfaces[material["name"]] = (float(pbr.get("metallicFactor", 1.0)) >= .5, opacity)
    rows, kinds = [], {}
    for p in bundle.sidecar.get("parts", []):
        slot = p.get("slot") or p.get("material")
        group = str(p["group"])
        kind = surfaces.get(slot, (False, None))
        kinds.setdefault(group, set()).add(kind)
        rows.append((int(p["id"]), group, slot, kind))
    groups, metal, glass = {}, set(), {}
    for number, group, slot, (shiny, alpha) in rows:
        label = group if len(kinds[group]) == 1 else f"{group} [{slot}]"
        groups[number] = label
        if shiny:
            metal.add(label)
        if alpha is not None:
            glass[label] = alpha
    return groups, frozenset(metal), glass


def metal_groups(bundle) -> frozenset:
    return _picture_groups(bundle)[1]


def see_through_groups(bundle) -> dict[str, float]:
    return _picture_groups(bundle)[2]


NOT_TAKING_PART = ("the receipt carries no sheet_views, so the pictures are unverified. "
                   "Use the importer packaged with this version of Greenware and run matrix again.")


def compare_pictures(engine: str, receipt: dict, folder: Path, reference: dict | str | None,
                     bundle, *, project_slots: frozenset[str] = frozenset()) -> tuple[list[str], dict]:
    """(mismatches, checks) for an engine's sheet views against the sheet's, once the matrix has handed the engine
    the views. An importer of M2-08 or later carries `sheet_views` in its receipt even when it drew none, so a
    missing view is a mismatch. A receipt without the key cannot establish a picture match, even with
    a valid geometry report. `reference` is the
    sheet's own drawing, or why Greenware could not draw it, which fails the engine too."""
    from PIL import Image

    if "sheet_views" not in receipt:
        return [f"pictures: {engine}: {NOT_TAKING_PART}"], {"not_compared": NOT_TAKING_PART}
    if isinstance(reference, str) or reference is None:
        why = reference or "nothing was drawn"
        return [f"pictures: Greenware could not draw the sheet's side to compare {engine}'s pictures with "
                f"(matrix/sheet.py draw_reference): {why}"], {"failed": why}
    given = receipt.get("sheet_views")
    if given is None:
        given = {}
    if not isinstance(given, dict):
        return [f"pictures: {given!r} is not a table of pictures by view"], {}
    groups, metal, glass = _picture_groups(bundle)
    # Only compare_bound's verified slots, never a claim taken straight from the receipt.
    project_ids = frozenset(int(p["id"]) for p in bundle.sidecar.get("parts", [])
                            if (p.get("slot") or p.get("material")) in project_slots)
    out: list[str] = []
    checks: dict = {"allowed": dict(PICTURE_ALLOWED), "views": {}}
    for name in VIEWS:
        file = given.get(name)
        expected = FILE.format(name)
        if file is None:
            out.append(f"pictures: the {name} view with the sheet's camera is missing from the receipt ({engine} was "
                       f"handed the sheet's views in {VIEWS_FILE})")
            continue
        # Only this run's file may prove a match. An absolute or relative path can name a good
        # picture left by an older run, even when this importer failed to draw anything.
        path = folder / expected
        if file != expected:
            out.append(f"pictures: {engine} must report {expected} from this run for the {name} view")
            continue
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
                out.append(f"pictures: {engine} did not supply its own {expected} for this run")
                continue
            with Image.open(path, formats=["PNG"]) as image:
                size = _size(bundle)
                if image.size != (size, size):
                    out.append(f"pictures: the {name} view is {image.width}x{image.height}, the sheet's {size}x{size}")
                    continue
                pixels = np.asarray(image.convert("RGBA"), dtype=np.uint8)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            out.append(f"pictures: {engine} could not supply a readable PNG for {name} ({type(exc).__name__})")
            continue
        sheet, ids = reference[name]
        if pixels.shape != sheet.shape:
            out.append(f"pictures: the {name} view is {pixels.shape[1]}x{pixels.shape[0]}, the sheet's {size}x{size}")
            continue
        found = compare_view(pixels, sheet, ids, groups, metal, glass, engine, project_ids=project_ids)
        checks["views"][name] = found
        out += view_faults(name, engine, found)
    checks.update(summary(checks["views"]))
    if metal:
        checks["not_compared_metal"] = sorted(metal)
    if project_ids:
        checks["project_colour_parts"] = sorted(project_ids)
    return out, checks


def summary(views: dict) -> dict:
    """The worst of each measure over the views, with the part and view it was on, and what was left out: what the
    answer's one line says (`worst_outline`, `worst_cover`, `worst_colour`, `worst_hue`, `worst_see_through`,
    `light_gain` as [lowest, highest], `left_out` as {reason: count of part views})."""
    out: dict = {"worst_outline": max((v["outline"] for v in views.values()), default=None)}

    def worst(key, pick=max):
        rows = [(p[key], part, view) for view, v in views.items() for part, p in v["parts"].items()
                if p.get(key) is not None]
        if rows:
            value, part, view = pick(rows)
            return {"value": value, "part": part, "view": view}
        return None

    for name, key, pick in (("worst_cover", "cover", min), ("worst_colour", "off", max), ("worst_hue", "hue_off", max),
                            ("worst_see_through", "level_off", max), ("darkest", "brightness", min),
                            ("brightest", "brightness", max)):
        found = worst(key, pick)
        if found:
            out[name] = found
    if "worst_colour" in out:  # as before the review: {"off", "part", "view"}
        out["worst_colour"]["off"] = out["worst_colour"]["value"]
    gains = [v["light_gain"] for v in views.values() if v["light_gain"] is not None]
    if gains:
        out["light_gain"] = [min(gains), max(gains)]
    left: dict[str, int] = {}
    for v in views.values():
        for why in v["left_out"].values():
            reason = why.split(" (")[0]
            left[reason] = left.get(reason, 0) + 1
    out["left_out"] = left
    out["compared"] = {"parts": sum(1 for v in views.values() for p in v["parts"].values() if p.get("off") is not None)}
    return out
