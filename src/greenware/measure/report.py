"""Build and query the CPU measures for a single decoded generation."""

from __future__ import annotations

import json
import math
from bisect import bisect_right

import numpy as np

from greenware.bundle.storage import bad_bundle
from greenware.errors import GreenwareError
from greenware.measure.inside import checked as checked_inside
from greenware.measure.projection import views
from greenware.measure.surface import flush_faces, meshed, part_gap, read_surfaces, self_crossings


def _part(name, parts, present):
    ids = [p.id for p in parts if name == str(p.id) or name == p.group]
    if len(ids) != 1:
        reason = "names several parts" if ids else "does not name a part"
        raise GreenwareError("BAD_ARGUMENT", f"{name!r} {reason}", "give a unique group name or a part number")
    if ids[0] not in present:
        raise GreenwareError(
            "BAD_ARGUMENT", f"part {ids[0]} is absent at this level", "choose a level that draws it"
        )
    return ids[0]


def _compressed_fractions(cover):
    """A piecewise-linear series reaches its largest relative deviation at an interval endpoint."""
    runs = cover["linear_runs"]
    starts = [first for first, _, _, _ in runs]

    def at(i):
        first, stop, a, b = runs[bisect_right(starts, i) - 1]
        return a if stop - first == 1 else a + (b - a) * ((i - first) / (stop - first - 1))

    return at, {i for first, stop, _, _ in runs for i in (first, stop - 1)}


# A band is judged against level 0's cover, or against this share of the strip where level 0 covers less (a
# proposal, M1-13): so a band empty or nearly empty at level 0 stays defined, and a far level may add or lose up to
# the target's share of 5% of the strip there (0.5% of it for a target of 0.10) without failing on a leaf's tip.
COVER_FLOOR = 0.05


def band_change(ref: float, value: float) -> float:
    """One band's change from level 0, as a cover target judges it."""
    return abs(value - ref) / max(ref, COVER_FLOOR)


def _whole_silhouettes(levels):
    """Sum the six non-overlapping bands averaged over the same 16 views at every level."""
    base = None
    for level in levels:
        silhouette = level["silhouette"]
        bands = silhouette["mean_area_m2"]
        total = None if bands is None else math.fsum(bands)
        if level["level"] == 0:
            base = total
        silhouette["mean_total_area_m2"] = total
        silhouette["area_ratio_to_level_0"] = total / base if base and total is not None else None


def _cover_comparison(base, far):
    if "not_measured" in base or "not_measured" in far:
        return None  # a level whose cover could not be measured has nothing to compare
    if "fractions" in base:
        rows = enumerate(zip(base["fractions"], far["fractions"]))
    else:
        a, left = _compressed_fractions(base)
        b, right = _compressed_fractions(far)
        rows = ((i, (a(i), b(i))) for i in sorted(left | right))
    worst, band = 0.0, 0
    ratios = []
    for i, (ref, value) in rows:
        if ref != 0.0:
            ratios.append(value / ref)
        share = band_change(ref, value)
        if share > worst:
            worst, band = share, i
    return dict(
        min_ratio=min(ratios, default=None),
        max_ratio=max(ratios, default=None),
        relative_difference=worst,
        band=band,
    )


OPEN_SHOWN = 8  # open parts named in summaries and target failures; the full measure names every one
FLUSH_SHOWN = 32  # flush-face pairs a level named in a summary that must be cut; the full measure names every one


def targets(spec, parts, levels, *, full, settled=None):
    result = []

    def add(name, passed, message, **detail):
        result.append(
            dict(name=name, passed=bool(passed), warning=name in spec.get("warn", []), message=message, **detail)
        )

    for index, budget in sorted(spec.get("triangles", {}).items(), key=lambda pair: int(pair[0])):
        i = int(index)
        actual = levels[i]["triangles"] if i < len(levels) else None
        detail = f"{actual} triangles" if actual is not None else "level absent"
        passed = actual is not None and actual <= budget
        if not passed and i and actual is not None:
            from greenware.draw.curved import full_steps

            held = [f"part {n} ({p.group})" for n, p in enumerate(parts) if full_steps(p.shape)]
            if held:
                detail += (f"; {', '.join(held)} {'creases' if len(held) == 1 else 'crease'}, so a twisted sweep keeps "
                           "its full-detail twist steps at every level: give it less twist or fewer outline corners")
        add(
            "triangles",
            passed,
            f"level {i}: {detail}, budget {budget}",
            level=i,
            found=actual,
            limit=budget,
        )
    if "cover_by_band" in spec:
        from greenware.author.targets import cover_limit

        given = spec["cover_by_band"]
        stopped = settled.stopped if settled is not None else None
        for level in levels[1:] or ([] if stopped else levels[:1]):
            i = level["level"]
            # A target by level judges only the far levels it names (a proposal, M1-13); with no far level, level 0
            # is judged against itself under the tightest share given, as a single share always was.
            limit = cover_limit(spec, i) if i else (min(given.values()) if isinstance(given, dict) else given)
            if limit is None:
                continue
            change = level["cover"]["against_level_0"]
            if change is None:
                # Not measured is not a pass: the target fails and says why.
                which = [n["level"] for n in (levels[0], level) if "not_measured" in n["cover"]]
                add("cover_by_band", False, f"level {i}: the strip cover of level {which[0]} could not be measured, "
                    "so this target cannot be checked", level=i, band=None, relative_difference=None, limit=limit)
                continue
            error, band = change["relative_difference"], change["band"]
            detail = f"{error:.2%} change" if error is not None else "cover added to an empty reference band"
            if "card" in level:
                detail = f"crossed card cover {detail}"
            fix = ""
            if "card" in level and (error is None or error > limit):
                fix = (". Check the last distance view. To keep just the full mesh, omit levels() "
                       "and remove its far-level targets" if i == 1 else
                       ". Check the last distance view. Keep the previous mesh by removing last=card() "
                       "and its level from count and the targets")
            add(
                "cover_by_band",
                error is not None and error <= limit,
                f"level {i}, height band {band}: {detail}, allowed {limit:.2%}{fix}",
                level=i,
                band=band,
                relative_difference=error,
                limit=limit,
            )
        if stopped:  # the level calibration left out, and why: not judged, and not a failure (M1-13)
            add("cover_by_band", True, f"level {len(levels)}: not judged: {stopped}", level=len(levels), band=None,
                relative_difference=None, limit=cover_limit(spec, len(levels)), judged=False)
    if "max_gap_m" in spec:
        limit = spec["max_gap_m"]
        for level in levels:
            join = level["joins"]
            value, pair = join["largest_m"], join["parts"]
            detail = f"parts {pair}: gap {value:.8g} m" if value is not None else "no joined parts"
            add(
                "max_gap_m",
                value is None or value <= limit,
                f"level {level['level']}, {detail}, allowed {limit:g} m",
                level=level["level"],
                parts=pair,
                found=value,
                limit=limit,
            )
    for group in spec.get("closed", []):
        ids = [str(p.id) for p in parts if p.group == group]
        for level in levels:
            closure = level["closure"]
            present = [i for i in ids if i in closure]
            broken = [int(i) for i in present if not closure[i]["closed"]]
            if not ids or present:
                sample = broken if full else broken[:OPEN_SHOWN]
                left = len(broken) - len(sample)
                detail = "unknown group" if not ids else f"open parts {sample}" if broken else "closed"
                omitted = {}
                if left:
                    omitted["open_parts_not_shown"] = left
                    detail += f" and {left:,} more"
                    if "closed" in spec.get("warn", []):
                        detail += ' (see measure(bundle, detail="full") for every ID)'
                add(
                    "closed",
                    bool(ids) and not broken,
                    f"level {level['level']}, group {group}: {detail}",
                    level=level["level"],
                    group=group,
                    open_parts=sample,
                    **omitted,
                )
    return result


def _open_by_group(closure: dict, parts) -> dict[str, list[int]]:
    """A level's open parts by group, every one, in part order."""
    out: dict[str, list[int]] = {}
    for i in sorted(int(i) for i, c in closure.items() if not c["closed"]):
        out.setdefault(parts[i].group, []).append(i)
    return out


REPORT_CHARS = 32_000
BUILD_OWN_CHARS = 7_200  # the most the build's own fields take, with their lists at their shares
SUMMARY_CHARS = REPORT_CHARS - BUILD_OWN_CHARS
FRAMES_CHARS = 9_600
ATTACHMENT_CHARS = 5_600
CROSSING_CHARS = 12_000
SHOWING_CHARS = 8_800
OPEN_CHARS = 4_000
TARGETS_CHARS = 6_000
WARNINGS_CHARS = 4_800
FLUSH_CHARS = 6_400
MATERIALS_CHARS = 2_400
FILES_CHARS = 2_400
# What a cut summary says in its JSON, as its text says "ask with detail full" on each line it cuts.
REST = 'the summary left rows out: measure(bundle, detail="full") lists every one'
DEVICE_CHARS = 160
EDIT_CHARS = 120
# An asset build's timing_s at its longest, with its comma: every stage at 99999.99 s, which no build comes near;
# functions only when a value or colours are functions (M2-06).
TIMING_STAGES = ("program", "functions", "drawing", "far_levels", "measuring", "pictures", "writing", "total")
TIMING_CHARS = len(json.dumps({"timing_s": {k: 99999.99 for k in TIMING_STAGES}}, separators=(",", ":"))) - 1
SUMMARY_LEAVES_OUT = ("node", "right")  # node is socket_<name>; right follows from front and up
PICTURES = ("sheet.png", "values.png", "wind.png")  # the most a build draws; view/sheets.py draws these


def cut_by_size(rows: list, cap: int) -> tuple[list, int]:
    """The first rows whose JSON, each with its comma, takes at most `cap` characters, and how many are left out."""
    used, n = 0, 0
    for row in rows:
        used += _chars(row)
        if used > cap:
            break
        n += 1
    return list(rows[:n]), len(rows) - n


def own_chars(bundle, record, bounds: dict, files: list[str], whole: bool = False) -> int:
    """What the build's own fields take of the build report, worked out from the bundle and its parts record alone,
    so the build and `measure` give the summary the same room: every field as the build gives it, with the bundle
    under out/<asset>, the files and materials as the build lists them, and fixed allowances for the device, edit's
    two fields and the times. With `whole`, every material and file, as a report given whole shows them."""
    from greenware.ops.build import Bounds, BuildResult, LevelReport
    from greenware.ops.measure import MeasureResult

    asset, side = bundle.asset, bundle.sidecar
    folder = f"out/{asset}"
    materials, left = cut_by_size(list(side["materials"]), material_share(whole))
    history, shown_files, files_left = report_files(asset, files, whole)
    hexed = "0" * 64
    empty = MeasureResult(asset="", source="", fingerprint="", bundle_generation="")
    skeleton = BuildResult(
        device={}, pictures=[f"{folder}/{name}" for name in PICTURES], asset=asset, fingerprint=hexed, source=hexed,
        recipe_id=hexed, output_id=hexed, bundle_generation=hexed,
        levels=[LevelReport(level=i, file=lv["file"], triangles=lv["triangles"], draw_calls=len(bundle.levels[i][1]))
                for i, lv in enumerate(side["levels"])],
        bounds=Bounds(**bounds), measures=empty, materials=materials, materials_not_shown=left,
        parts=len(record.parts), bundle=folder, history=history,
        files=shown_files, files_not_shown=files_left,
        warnings_not_shown=0 if whole else 99_999,
    )
    taken = len(skeleton.model_dump_json()) - len(empty.model_dump_json()) - len("[]")  # the warnings' brackets
    return taken + DEVICE_CHARS + EDIT_CHARS + TIMING_CHARS


def report_files(asset: str, names, whole: bool) -> tuple[str, list[str], int]:
    """Name the ledger once. A short report folds it into the bounded inventory
    so one count covers every omitted non-picture file. A full report gives it
    its own field and retains the original list of build outputs.
    """
    history = f"{asset}.history.json"
    files = listed_files(n for n in names if n != history)
    if whole:
        return history, files, 0
    shown, left = cut_by_size(listed_files([*files, history]), FILES_CHARS)
    return "", shown, left


def bundle_files(bundle) -> list[str]:
    """The files a build lists for a bundle on disk: its inventory's, and the inventory, less the pictures, the
    sidecar first, as write_bundle gives them."""
    from greenware.bundle.storage import file_inventory

    inventory, _ = file_inventory(bundle.path, bundle.sidecar["files"], bundle.asset)
    # History is written after measurement. report_files charges it once in both paths.
    return listed_files([name for name in [*inventory, bundle.sidecar["files"]]
                         if name != f"{bundle.asset}.history.json"])


def listed_files(names) -> list[str]:
    return sorted({n for n in names if n not in PICTURES}, key=lambda n: (not n.endswith(".gw.json"), n))


def material_share(whole: bool) -> int | float:
    """The characters the build's materials may take: all of them in a report given whole, else their share."""
    return float("inf") if whole else MATERIALS_CHARS


def summary_room(own: int) -> int:
    """The room the summary and the build's warnings have, after the build's own fields, when its lists must be cut."""
    return REPORT_CHARS - own


def whole_room(own: int) -> int:
    """The room a summary given whole may take: all that the build's own fields leave of REPORT_CHARS."""
    return REPORT_CHARS - own


def _rounded(v) -> list[float]:
    return [round(float(x), 4) + 0.0 for x in v]


def _turn_degrees(r: np.ndarray) -> list[float]:
    """A turn= that gives this rotation: degrees about X, then Y, then Z (R = Rz @ Ry @ Rx). A half turn is 180,
    never -180."""
    sy = -float(r[2, 0])
    if abs(sy) < 1.0 - 1e-9:
        x, y, z = np.arctan2(r[2, 1], r[2, 2]), np.arcsin(sy), np.arctan2(r[1, 0], r[0, 0])
    else:  # looking straight along the Y turn: X and Z turn about one line, so put it all on Z
        x, y, z = 0.0, np.copysign(np.pi / 2, sy), np.arctan2(-r[0, 1], r[1, 1])
    turned = [round(float(a), 3) + 0.0 for a in np.degrees([x, y, z])]
    return [180.0 if a == -180.0 else a for a in turned]


def attachment_frames(record) -> list[dict]:
    """Each attachment point's frame at rest. In the asset's own frame (metres, Z up, front -Y): its place, the way
    its front (-Y), its up (+Z) and its right (+X) point, and a turn= that gives that frame in the asset's frame.
    Beside it, labelled `gltf`, the same place and directions in the GLB's scene (Y up, front +Z): where the node
    is at rest after its parents, which is not the translation the node itself holds when it has a parent. `under`
    names that parent node, a moving part's or a bone's; it is absent for a node in the asset's root."""
    from greenware.bundle.frame import TO_GLTF
    from greenware.draw.merge import world_transforms
    from greenware.draw.nodes import nodes, sockets

    if not record.attachments:
        return []
    worlds = world_transforms(record, 0)
    joints, rides = nodes(record, worlds)
    out = []
    for s in sockets(record, worlds, rides, joints):
        r = s.world[:3, :3]
        front, up, right = -r[:, 1], r[:, 2], r[:, 0]
        gltf = {"position_m": _rounded(TO_GLTF @ s.world[:3, 3]), "front": _rounded(TO_GLTF @ front),
                "up": _rounded(TO_GLTF @ up)}
        if s.parent is not None:
            gltf["under"] = s.parent
        out.append({
            "name": s.attachment, "node": s.name, "part": s.part, "group": record.parts[s.part].group,
            "position_m": _rounded(s.world[:3, 3]), "front": _rounded(front), "up": _rounded(up),
            "right": _rounded(right), "turn_deg": _turn_degrees(r), "gltf": gltf,
        })
    return out


def group_bounds(surfaces, parts) -> list[dict]:
    """Each group's box at level 0, in the asset's frame, in the order the groups first appear. `size` is the
    reported `max` less the reported `min`."""
    boxes: dict[str, list] = {}
    for i in sorted(surfaces):
        lo, hi = surfaces[i].faces.min(axis=(0, 1)), surfaces[i].faces.max(axis=(0, 1))
        box = boxes.setdefault(parts[i].group, [lo, hi, 0])
        box[0], box[1], box[2] = np.minimum(box[0], lo), np.maximum(box[1], hi), box[2] + 1
    out = []
    for g, (lo, hi, n) in boxes.items():
        lo, hi = _rounded(lo), _rounded(hi)
        out.append({"group": g, "parts": n, "min": lo, "max": hi, "size": _rounded(np.subtract(hi, lo))})
    return out


NOT_CHECKED = ("too large to check for crossing itself; a note, not a fault. To have it checked, build it as "
               "several smaller mesh() parts, or with fewer triangles")


def _skinned(bundle) -> dict[int, tuple]:
    """Each skinned part's positions and normals in the asset at rest, as the GLB stores them, its triangles, and its
    stored joints and weights."""
    from greenware.bundle.frame import from_gltf

    layout, out = bundle.sidecar["values"]["part"], {}
    for prim in bundle.levels[0][1]:
        if prim.joints is None:
            continue
        owner = prim.uv_sets[layout["set"]][:, "xy".index(layout["channel"])]
        pos = from_gltf(np.asarray(prim.positions, np.float64))
        nrm = from_gltf(np.asarray(prim.normals, np.float64))
        for part in np.unique(owner[prim.indices[:, 0]]).astype(int):
            tri = prim.indices[owner[prim.indices[:, 0]] == part]
            used, local = np.unique(tri, return_inverse=True)
            out[int(part)] = (pos[used], nrm[used], local.reshape(-1, 3), np.asarray(prim.joints)[used],
                              np.asarray(prim.weights, np.float64)[used])
    return out


def crossings(surfaces, parts, worlds) -> list[dict]:
    """The mesh() parts, bevelled ones too, whose surface passes through itself, and those too large to check. Parts of other kinds
    are not checked. `worlds` holds each part's place in the asset at rest, by part number.

    A row for a part that crosses itself: `pairs`, how many pairs of its triangles cross; `triangles`, the first
    pair, as rows of the author's `indices` from 0; `near_m`, the middle of the stretch those two share, in the
    asset's frame; `near_part_m`, the same place in the part's own frame. A row for a part too large to check has
    `checked` false, `triangle_count` and a note: it is not a fault and `build` does not warn of it. The parts that
    cross come first, then those not checked, each in part order.

    A part that crosses itself in more than one separate place also has `place_count`, and `places` with those three
    and `pairs` for each, the first place first. `places_not_shown` counts any the row leaves out."""
    out = []
    for i in sorted(surfaces):
        if meshed(parts[i].shape) is None:
            continue
        found = self_crossings(surfaces[i])
        if not found:
            continue
        row = {"part": i, "group": parts[i].group, "checked": found["checked"]}
        if found["checked"]:
            world = np.asarray(worlds[i], dtype=float)

            def where(spot):
                near = np.append(np.asarray(spot["near"], dtype=float), 1.0)
                if surfaces[i].own is not None:  # checked in the mesh's own frame: carry the place out to the part's
                    own = surfaces[i].own[1] @ near
                    near = world @ own
                else:
                    own = np.linalg.inv(world) @ near
                return {"pairs": spot["pairs"], "triangles": spot["triangles"], "near_m": _rounded(near[:3]),
                        "near_part_m": _rounded(own[:3])}

            row.update(where(found))
            if found["place_count"] > 1:
                row.update(place_count=found["place_count"], places=[where(spot) for spot in found["places"]])
                if more := found["place_count"] - len(found["places"]):
                    row["places_not_shown"] = more
        else:
            row.update(triangle_count=found["triangle_count"], note=NOT_CHECKED)
        out.append(row)
    return sorted(out, key=lambda row: not row["checked"])  # a stable sort: part order within each kind


def number(x: float) -> str:
    """A stored place or size in words: to the 0.1 mm the answer holds (four decimals of a metre), with no zeros
    after the last digit that counts and never a negative zero. 4000.1334 reads 4000.1334, 2.2 reads 2.2."""
    text = f"{float(x):.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def place(xyz) -> str:
    return "(" + ", ".join(number(x) for x in xyz) + ")"


def crossing_message(row: dict) -> str:
    """One row in words: a warning for a part that crosses itself, a note for one that was not checked."""
    if not row["checked"]:
        return (f"part {row['part']} ({row['group']}) was not checked for crossing itself: it is too large to "
                f"compare, with {row['triangle_count']:,} triangles and too many of them close together. This is a "
                "note, not a fault. Long thin triangles side by side, or many triangles in one place, each lie close "
                "to too many others to compare in time. To have it checked, build it as several smaller mesh() "
                "parts, or with fewer triangles: each part is checked on its own, though not against the others")
    first, second = row["triangles"]
    pairs = "1 pair" if row["pairs"] == 1 else f"{row['pairs']:,} pairs"
    verb = "passes" if row["pairs"] == 1 else "pass"
    return (f"part {row['part']} ({row['group']}) crosses itself: {pairs} of its triangles {verb} through each other, "
            f"the first triangles {first} and {second} (rows of indices, from 0) near {place(row['near_m'])} m in the "
            f"asset's frame, {place(row['near_part_m'])} m in the part's own frame. "
            + (f"It does so in {row['place_count']:,} separate places: `places` in measure's self_crossing row gives "
               "each. " if row.get("place_count") else "") +
            "A closed surface can still do this. Look at the part there, and move the points or the path so the "
            "surface does not pass through itself")


def more_crossing(measures) -> str:
    """The warning for the parts that cross themselves which the summary left out, with how many cross in all."""
    more = measures.self_crossing_not_shown
    total = more + sum(1 for row in measures.self_crossing if row["checked"])
    what = "part crosses itself" if more == 1 else "parts cross themselves"
    return (f"and {more:,} more mesh() {what} ({total:,} in all) that this summary leaves out. See each one with "
            "measure(bundle, detail=\"full\")")


def showing_message(row: dict) -> str:
    """One row in words: a warning of a place where a part shows through another."""
    inner, outer = f"{row['inner']} (part {row['part']})", f"{row['outer']} (part {row['outer_part']})"
    if "wholly_outside" in row:
        return (f"{inner} is wholly outside {outer}: nearest at {place(row['near_m'])} m in the asset's frame, "
                f"{row['out_m'] * 1000:.3g} mm away. Move {row['inner']} inside. If it is meant to be there, leave it out "
                "of inside()")
    margin = row["margin_m"] * 1000
    if row["out_m"] is None:
        how = f"shows through {outer}: how far it stands out was not measured,"
    elif row["out_m"] > 0:
        how = f"shows through {outer}: it stands {row['out_m'] * 1000:.3g} mm out"
    else:
        how = f"is too close to {outer}: {abs(row['out_m']) * 1000:.3g} mm inside it, with a margin of {margin:.3g} mm"
    if "pose" in row:
        where = (f"with {row['pose']} (second {row['pose_s']:g} of the test clip), at the place that at rest is "
                 f"{place(row['near_m'])} m in the asset's frame")
    else:
        where = f"at {place(row['near_m'])} m in the asset's frame"
        if "worst" in row:
            worst = row["worst"]
            stands = "stands " if worst["out_m"] > 0 else ""
            where += (f", and {stands}{abs(worst['out_m']) * 1000:.3g} mm {'out' if stands else 'inside'} with "
                      f"{worst['pose']} (second {worst['pose_s']:g} of the test clip)")
    if "pose" in row:  # a limb that swings through a skirt is no distance to move it by
        step = (f"To use that pose, make {row['outer']} wider there, or have it follow the bones {row['inner']} does. "
                "If the pose is never used, or it is meant to show,")
    else:
        # A seventh more than the distance: a bulge made smaller is not deepest where it was.
        by = f" by {math.ceil((row['out_m'] + row['margin_m']) * 1.15e4 + 0.5) / 10:g} mm" if row["out_m"] is not None else ""
        step = f"Move {row['inner']} in there{by}, or {row['outer']} out. If it is meant to show,"
    return f"{inner} {how} {where}. {step} leave that part out of inside()"


def more_showing(measures) -> str:
    more = measures.shows_through_not_shown
    what = "place where a part shows" if more == 1 else "places where a part shows"
    return (f"and {more:,} more {what} through another, which this summary leaves out. See each one with "
            "measure(bundle, detail=\"full\")")


def more_targets(measures) -> str:
    """The warning for the targets not met which the summary left out."""
    more = measures.targets_not_met_not_shown
    what = "target is" if more == 1 else "targets are"
    return (f"and {more:,} more {what} not met that this summary leaves out. See each one with "
            "measure(bundle, detail=\"full\")")


def more_warnings(more: int) -> str:
    """The warning for the parts record's warnings which the build report left out."""
    what = "warning" if more == 1 else "warnings"
    return (f"and {more:,} more {what} from the parts record that this report leaves out. See each one in the "
            "warnings of measure(bundle, detail=\"full\")")


def build_warnings(measures, record_shown: list[str], record_left: int) -> list[str]:
    """Every warning the build gives, in order: the parts record's warnings shown, and a line for those left out;
    each part shown that crosses itself, and a line for those left out; each place shown where a part comes out of
    the one it sits in, and a line for those left out; each target not met that is shown, and a
    line for those left out. The summary's cut charges exactly these lines."""
    return (list(record_shown) + ([more_warnings(record_left)] if record_left else [])
            + [crossing_message(row) for row in measures.self_crossing if row["checked"]]
            + ([more_crossing(measures)] if measures.self_crossing_not_shown else [])
            + [showing_message(row) for row in measures.shows_through]
            + ([more_showing(measures)] if measures.shows_through_not_shown else [])
            + [row["message"] for row in measures.targets if not row["passed"]]
            + ([more_targets(measures)] if measures.targets_not_met_not_shown else []))


def _chars(row) -> int:
    """A row's length in the MCP text, with the comma after it."""
    return len(json.dumps(row, separators=(",", ":"), ensure_ascii=False)) + 1


def _fit(identity: dict, levels: list, checked: list, extra: dict, opens: list, own_warnings: list[str],
         room: int, whole: int | None = None):
    """The summary whole, when it and the build's warnings take at most `whole` characters (see whole_room); else
    its lists cut so that they take at most `room` (see summary_room). `opens` holds each level's open parts by group; the lists in `extra`, the targets, each level's
    flush faces and the parts record's warnings are whole."""
    from greenware.ops.measure import MeasureResult

    crossing = extra.pop("self_crossing", [])
    showing_rows = extra.pop("shows_through", [])
    points = [{k: v for k, v in row.items() if k not in SUMMARY_LEAVES_OUT} for row in extra.pop("attachments", [])]
    boxes = extra.pop("groups", [])
    images = extra.pop("uvs", [])
    density = extra.pop("texel_density", [])
    glow = extra.pop("glow", [])
    flush = [item.get("flush_faces", []) for item in levels]
    # The targets not met come first; those shown keep their order.
    order = ([i for i, row in enumerate(checked) if not row["passed"]]
             + [i for i, row in enumerate(checked) if row["passed"]])
    # Each level's open groups to list: a far level leaves out those whose open parts are level 0's.
    first = opens[0] if opens else {}
    listed, alike = [], []
    for k, groups in enumerate(opens):
        same = {g: ids for g, ids in groups.items() if k and first.get(g) == ids}
        alike.append(same)
        listed.append([(g, {"count": len(ids), "parts": ids[:OPEN_SHOWN]}) for g, ids in groups.items()
                       if g not in same])
    shown = {"targets": 0, "warnings": 0, "flush": [0] * len(levels), "crossing": 0, "showing": 0, "open": [0] * len(levels),
             "attachments": 0, "groups": 0, "uvs": 0, "texel_density": 0, "glow": 0}

    def answer():
        out = dict(extra)
        picked = sorted(order[:shown["targets"]])
        out["targets_not_shown"] = len(checked) - len(picked)
        out["targets_not_met_not_shown"] = sum(1 for i in order[shown["targets"]:] if not checked[i]["passed"])
        rows = crossing[:shown["crossing"]]
        out["self_crossing"] = rows
        left = crossing[shown["crossing"]:]
        out["self_crossing_not_shown"] = sum(1 for row in left if row["checked"])
        out["not_checked_not_shown"] = len(left) - out["self_crossing_not_shown"]
        out["shows_through"] = showing_rows[:shown["showing"]]
        out["shows_through_not_shown"] = len(showing_rows) - shown["showing"]
        for name, all_rows in (("attachments", points), ("groups", boxes), ("uvs", images),
                               ("texel_density", density), ("glow", glow)):
            out[name] = all_rows[:shown[name]]
            out[f"{name}_not_shown"] = len(all_rows) - shown[name]
        cut = []
        for k, item in enumerate(levels):
            closure = dict(item["closure"])
            closure["open"] = dict(listed[k][:shown["open"][k]])
            if alike[k]:
                closure["open_as_level_0"] = {"groups": len(alike[k]), "parts": sum(map(len, alike[k].values()))}
            rest = listed[k][shown["open"][k]:]
            if rest:
                closure["open_not_shown"] = {"groups": len(rest), "parts": sum(e["count"] for _, e in rest)}
            entry = dict(item, closure=closure)
            if flush[k]:
                faces = flush[k][:shown["flush"][k]]
                if faces:
                    entry["flush_faces"] = faces
                else:
                    del entry["flush_faces"]
                if len(flush[k]) > len(faces):
                    entry["flush_faces_not_shown"] = len(flush[k]) - len(faces)
            cut.append(entry)
        if (any(img.get("groups_not_shown") or any(lv.get("maps_not_shown") for lv in img["levels"])
                for img in out["uvs"]) or any(out[k] for k in out if k.endswith("_not_shown")) or any(
                "open_not_shown" in e["closure"] or e.get("flush_faces_not_shown") for e in cut)):
            out["rest"] = REST
        return MeasureResult(**identity, levels=cut, targets=[checked[i] for i in picked], **out)

    def fits(within: int | None = None) -> bool:
        res = answer()
        warnings = build_warnings(res, own_warnings[:shown["warnings"]], len(own_warnings) - shown["warnings"])
        return len(res.model_dump_json()) + _chars(warnings) - 1 <= (room if within is None else within)

    def done(given_whole: bool = False):
        res = answer()
        res._whole = given_whole  # the build then shows every material too
        res._all_targets = checked
        res._record_warnings = (own_warnings[:shown["warnings"]], len(own_warnings) - shown["warnings"])
        return res

    # 0. Every row of every list, when they all fit: nothing is left out below REPORT_CHARS.
    if whole is not None:
        shown.update(targets=len(checked), warnings=len(own_warnings), flush=[len(f) for f in flush],
                     crossing=len(crossing), showing=len(showing_rows), open=[len(rows) for rows in listed],
                     attachments=len(points), groups=len(boxes), uvs=len(images), texel_density=len(density), glow=len(glow))
        if fits(whole):
            return done(True)
        shown.update(targets=0, warnings=0, flush=[0] * len(levels), crossing=0, showing=0, open=[0] * len(levels),
                     attachments=0, groups=0, uvs=0, texel_density=0, glow=0)

    if images:
        from greenware.measure.uvs import compact_image

        images = [compact_image(row) for row in images]
    image_costs = [(r, _chars(r)) for r in images]
    density_costs = [(r, _chars(r)) for r in density]
    glow_costs = [(r, _chars(r)) for r in glow]

    def grow(key, rows, cap, used, keep_first=False, level=None):
        """Show more of one list while each next row fits its cap and the room. Gives the characters it used, and
        whether it stopped before the list's end."""
        count = shown[key] if level is None else shown[key][level]
        while count < len(rows):
            cost = rows[count][1]
            keep = keep_first and count == 0
            if not keep and used + cost > cap:
                break
            if level is None:
                shown[key] = count + 1
            else:
                shown[key][level] = count + 1
            if not keep and not fits():
                if level is None:
                    shown[key] = count
                else:
                    shown[key][level] = count
                break
            used += cost
            count += 1
        return used, count < len(rows)

    def warned(row) -> int:
        """A row's characters, with its warning, quoted, with its comma, when the build warns of it."""
        return _chars(row) + (len(json.dumps(row["message"], ensure_ascii=False)) + 1 if not row["passed"] else 0)

    # 1. The targets, those not met first, each charged with its warning; always one not met.
    grow("targets", [(checked[i], warned(checked[i])) for i in order], TARGETS_CHARS, 0,
         keep_first=bool(order) and not checked[order[0]]["passed"])
    # 2. The parts record's warnings; always one.
    grow("warnings", [(w, _chars(w)) for w in own_warnings], WARNINGS_CHARS, 0, keep_first=True)
    grow("uvs", image_costs, FRAMES_CHARS, 0)
    grow("glow", glow_costs, FRAMES_CHARS, 0)
    grow("texel_density", density_costs, FRAMES_CHARS, 0)
    # 3. The flush faces, level 0 first, at most FLUSH_SHOWN a level, over one share.
    used = 0
    for k, faces in enumerate(flush):
        if not faces:
            continue
        used, stopped = grow("flush", [(r, _chars(r)) for r in faces[:FLUSH_SHOWN]], FLUSH_CHARS, used, level=k)
        if stopped:
            break
    # 4. The crossing rows, each charged with its warning, quoted, with its comma.
    grow("crossing", [(r, _chars(r) + len(crossing_message(r)) + 3) for r in crossing], CROSSING_CHARS, 0,
         keep_first=True)
    grow("showing", [(r, _chars(r) + len(showing_message(r)) + 3) for r in showing_rows], SHOWING_CHARS, 0,
         keep_first=True)
    # 5. The open parts by group, level 0 first, over one share; at least one group in all.
    used, kept = 0, False
    for k, entries in enumerate(listed):
        if not entries:
            continue
        used, stopped = grow("open", [(e, _chars({e[0]: e[1]})) for e in entries], OPEN_CHARS, used,
                             keep_first=not kept, level=k)
        kept = True
        if stopped:
            break
    # 6. The attachment points, then the groups.
    used, _ = grow("attachments", [(r, _chars(r)) for r in points], ATTACHMENT_CHARS, 0)
    grow("groups", [(r, _chars(r)) for r in boxes], FRAMES_CHARS, used)
    # 7. The room the shares left, to the lists in the same order, past their shares.
    endless = float("inf")
    grow("targets", [(checked[i], warned(checked[i])) for i in order], endless, 0)
    grow("warnings", [(w, _chars(w)) for w in own_warnings], endless, 0)
    grow("uvs", image_costs, endless, 0)
    grow("glow", glow_costs, endless, 0)
    grow("texel_density", density_costs, endless, 0)
    for k, faces in enumerate(flush):
        grow("flush", [(r, _chars(r)) for r in faces], endless, 0, level=k)
    grow("crossing", [(r, _chars(r) + len(crossing_message(r)) + 3) for r in crossing], endless, 0)
    grow("showing", [(r, _chars(r) + len(showing_message(r)) + 3) for r in showing_rows], endless, 0)
    for k, entries in enumerate(listed):
        grow("open", [(e, _chars({e[0]: e[1]})) for e in entries], endless, 0, level=k)
    grow("attachments", [(r, _chars(r)) for r in points], endless, 0)
    grow("groups", [(r, _chars(r)) for r in boxes], endless, 0)
    return done()


def _by_risk(flush: list[dict], record) -> list[dict]:
    """Name each pair's materials, and put the pairs that can flicker first, largest area first. Two flush faces
    look the same whichever is drawn when both parts have one opaque material without pictures, neither has
    colours or values of its own, and both are lit as flat faces there: a round part's smooth normals catch the
    light differently from a flat face in the same place."""
    from greenware.draw.merge import _mesh_has_colors, _mesh_value_names

    def plain(part) -> bool:
        shape = part.shape.model_dump()
        made = (record.materials or {}).get(part.material)
        return (made is not None and made.alpha_mode in (None, "OPAQUE") and part.per_vertex is None
                and not _mesh_has_colors(shape) and not _mesh_value_names(shape)
                and all(getattr(made, name) is None for name in ("base_map", "mr_map", "normal_map", "occlusion_map",
                                                                 "atlas")))

    for row in flush:
        a, b = (record.parts[i] for i in row["parts"])
        row["materials"] = [a.material, b.material]
        row["looks_same"] = (row.pop("flat") and a.material == b.material and a.values == b.values
                             and plain(a) and plain(b))
        if row["looks_same"]:
            row["advice"] = "both faces have one plain material, so they look the same whichever is drawn"
    return sorted(flush, key=lambda row: row["looks_same"])


def report(bundle, record, gap=None, level=0, detail="summary", frames=False, files=None, known=None, *,
           gaps=None, contacts=False):
    """The measures of every level. The summary, the build report's (at most 32,000 characters), keeps each level's
    triangles, draw_calls, bounds, value ranges, joins, flush_faces (when present), closure counts with open
    parts by group, and cover summary only when a cover target asks for it; detail="full" adds every part's
    closure, the silhouettes and the 1.2 m strip cover bands for any asset. Every mesh() part that crosses itself
    is named or counted: the summary names the first few, always at least one, and counts the rest. `frames` adds
    each attachment point's frame and each group's bounds: the measure operation and the build report both ask for
    them, so the two answers are equal. Past the report's size the summary cuts the targets, the flush faces, the
    crossing rows, those two lists and the open parts by group by size, says how many it left out, and leaves `node` and `right` out of each
    frame row; detail="full" keeps every row and field, adds the parts record's warnings, has no size limit, and
    says its size."""
    from greenware.ops.measure import MeasureResult

    if detail not in ("summary", "full"):
        raise GreenwareError("BAD_ARGUMENT", f"detail must be summary or full, not {detail!r}",
                             "omit detail for the summary, or give full")

    if record.asset != bundle.asset or record.source != bundle.sidecar["source"]:
        raise bad_bundle("the parts record belongs to another asset or source")
    parts = record.parts
    identity = dict(
        asset=record.asset,
        source=record.source,
        fingerprint=bundle.sidecar["fingerprint"],
        bundle_generation=bundle.generation,
    )
    if contacts:
        from greenware.measure.contacts import connected, contact_report

        if gap is not None or gaps is not None:
            raise GreenwareError("BAD_ARGUMENT", "contacts, gap and gaps are separate queries",
                                 "omit gap and gaps for contacts, or omit contacts to measure specific pairs")
        if type(level) is not int or not 0 <= level < len(bundle.levels):
            raise GreenwareError("BAD_ARGUMENT", "contacts needs an existing level", "omit level to use level 0")
        if bundle.sidecar["levels"][level].get("card"):
            raise GreenwareError("BAD_ARGUMENT", "a distant card replaces the individual parts",
                                 "omit level to measure the full geometry")
        surfaces, _ = read_surfaces(bundle, level, parts)
        if record.damage_states():
            hidden = {pid for state in bundle.sidecar["gameplay"]["damage"][1:] for pid in state["parts"]}
            surfaces = {pid: surface for pid, surface in surfaces.items() if pid not in hidden}
        return contact_report(identity, parts, level, connected(surfaces), detail)
    if gaps is not None:
        if gap is not None:
            raise GreenwareError("BAD_ARGUMENT", "give gap or gaps, one at a time",
                                 "omit gap and add that pair to gaps as first:second")
        if type(level) is not int or not 0 <= level < len(bundle.levels):
            raise GreenwareError("BAD_ARGUMENT", "these gaps need an existing level", "omit level to use level 0")
        surfaces, _ = read_surfaces(bundle, level, parts)
        ids, cache, rows = {}, {}, []
        for i, request in enumerate(gaps):
            fields = request.split(":") if isinstance(request, str) else []
            if len(fields) != 2 or not all(fields):
                raise GreenwareError("BAD_ARGUMENT", f"pair {i + 1} needs two parts, got {request!r}",
                                     "use first:second for each pair, using two part IDs or unique group names")
            try:
                for field in fields:
                    if field not in ids:
                        ids[field] = _part(field, parts, surfaces)
            except GreenwareError as exc:
                raise GreenwareError(exc.code, f"pair {i + 1} ({request}): {exc.message}",
                                     exc.next or "give two different part numbers drawn at this level") from None
            first, second = (ids[s] for s in fields)
            if first == second:
                raise GreenwareError("BAD_ARGUMENT", f"pair {i + 1} ({request}) names one part twice",
                                     "give two different parts for each pair")
            key = (first, second)
            if key not in cache:
                from greenware.measure.surface import part_gap_points

                metres, pa, pb = part_gap_points(parts, surfaces, first, second)
                cache[key] = (metres, pa, pb)
                cache[(second, first)] = (metres, pb, pa)
            metres, pa, pb = cache[key]
            rows.append(dict(level=level, parts=[first, second], metres=metres, point_a=pa, point_b=pb))
        result = MeasureResult(**identity, gaps=rows)
        if detail == "full":
            return result.sized()
        if len(result.model_dump_json()) <= REPORT_CHARS:
            return result
        # Retain the longest prefix that fits, including the count and recovery hint.
        result.rest = "Use detail=full (--detail full) for every requested gap in order."
        low, high = 0, len(rows)
        while low + 1 < high:
            count = (low + high) // 2
            result.gaps, result.gaps_not_shown = rows[:count], len(rows) - count
            if len(result.model_dump_json()) <= REPORT_CHARS:
                low = count
            else:
                high = count
        result.gaps, result.gaps_not_shown = rows[:low], len(rows) - low
        return result
    if gap is not None:
        if (
            not isinstance(gap, list)
            or len(gap) != 2
            or not all(isinstance(s, str) for s in gap)
            or type(level) is not int
            or not 0 <= level < len(bundle.levels)
        ):
            raise GreenwareError(
                "BAD_ARGUMENT",
                "a gap needs two parts and an existing level",
                "give two group names or part numbers and a level starting at zero",
            )
        surfaces, _ = read_surfaces(bundle, level, parts)
        pair = [_part(name, parts, surfaces) for name in gap]
        if pair[0] == pair[1]:
            raise GreenwareError("BAD_ARGUMENT", "both names select the same part", "name two different parts")
        from greenware.measure.surface import part_gap_points

        metres, point_a, point_b = part_gap_points(parts, surfaces, *pair)
        return MeasureResult(
            **identity, gap=dict(level=level, parts=pair, metres=metres, point_a=point_a, point_b=point_b)
        )
    if level != 0:
        raise GreenwareError("BAD_ARGUMENT", "level selects the level of a gap query", "give a gap or omit level")
    levels, geometry = [], []
    extra: dict = {}
    collision_notes: list[str] = []
    drawn_levels = []  # each level's surfaces, for what unwrap() gave
    from greenware.bundle.glb import read_glow

    for index in range(len(bundle.levels)):
        surfaces, values = read_surfaces(bundle, index, parts)
        for material in bundle.levels[index][0].get("materials", []):
            if light := read_glow(material):
                extra.setdefault("glow", []).append({"level": index, "material": material["name"], **light})
        card = bundle.sidecar["levels"][index].get("card")
        if not card and any(p.base_image or p.mr_image or p.normal_image or p.occlusion_image
                            for p in bundle.levels[index][1]):
            from greenware.measure.finish import densities

            extra.setdefault("texel_density", []).extend(densities(record, bundle, index, surfaces))
        if record.unwrap and not card:
            drawn_levels.append(surfaces)
        if index == 0:
            from greenware.draw.collision import collider_warnings
            from greenware.draw.merge import world_transforms

            collision_notes = collider_warnings(bundle.sidecar.get("gameplay", {}), surfaces)
            if record.bones:
                from greenware.draw.skin import over_joints, skin_warnings

                collision_notes += over_joints(record, _skinned(bundle)) + skin_warnings(bundle.sidecar)
            extra["self_crossing"] = crossings(surfaces, parts, world_transforms(record, 0))
            extra["shows_through"], extra["inside_not_checked"] = checked_inside(bundle, record)
            if frames:
                extra["groups"] = group_bounds(surfaces, parts)
                extra["attachments"] = attachment_frames(record)
        faces = np.concatenate([s.faces for s in surfaces.values()])
        if card:
            from greenware.levels.card import cover_faces

            # Retain actual triangle counts. Only silhouette and cover use the alpha-tested shape.
            geometry.append(cover_faces(bundle, index))
            # The part number anchors the proxy. Its planes do not belong to the trunk,
            # an unwrap, a join or any other author's group.
            surfaces = {}
        elif record.damage_states():
            hidden = {pid for state in bundle.sidecar["gameplay"]["damage"][1:] for pid in state["parts"]}
            geometry.append(np.concatenate([s.faces for pid, s in surfaces.items() if pid not in hidden]))
        else:
            geometry.append(faces)
        joins = [
            (part_gap(parts, surfaces, parts[i].on, i), [parts[i].on, i])
            for i in sorted(surfaces)
            if parts[i].on in surfaces
        ]
        size, pair = max(joins, key=lambda item: item[0], default=(None, None))
        lo, hi = faces.min(axis=(0, 1)), faces.max(axis=(0, 1))
        entry = dict(
            level=index,
            triangles=len(faces),
            draw_calls=len(bundle.levels[index][1]),
            bounds_m=dict(min=np.round(lo, 6).tolist(), max=np.round(hi, 6).tolist()),
            values=values,
            joins=dict(count=len(joins), largest_m=size, parts=pair),
            closure={str(i): s.topology[2] for i, s in sorted(surfaces.items())},
        )
        if card:
            entry["card"] = card
        states = record.damage_states()
        if states:
            # Costs above include every resident mesh. Show the cost of drawing each state as well.
            nodes = {s.node for s in states}
            entry["damage"] = []
            for state in states:
                visible = [p for p in bundle.levels[index][1] if p.node not in nodes or p.node == state.node]
                entry["damage"].append({"name": state.name, "triangles": sum(len(p.indices) for p in visible),
                                        "draw_calls": len(visible)})
        flush = _by_risk(flush_faces(surfaces, parts, alternatives=record.damage_nodes()), record)
        if flush:
            entry["flush_faces"] = flush
            if alike := sum(row["looks_same"] for row in flush):
                entry["flush_faces_look_same"] = alike
        levels.append(entry)
    if record.unwrap:
        from greenware.measure.uvs import uv_measures

        extra["uvs"], uv_warnings = uv_measures(record, bundle, drawn_levels)
        collision_notes += uv_warnings
    full = detail == "full"
    spec = record.targets or {}
    covered = full or "cover_by_band" in spec  # the strip cover only for a cover target or a full measure
    if covered:
        measured = None
        if known is not None and not full:  # the calibration measured these very triangles' strip, today's way
            from copy import deepcopy

            from greenware.levels.calibrate import digest

            measured = deepcopy(known[1]) if known[0] == digest(geometry) else None
        for item, (silhouette, cover) in zip(levels, measured or views(geometry, strip_only=not full)):
            item.update(silhouette=silhouette, cover=cover)
            cover["against_level_0"] = _cover_comparison(levels[0]["cover"], cover)
        if full:
            _whole_silhouettes(levels)
    checked = targets(spec, parts, levels, full=full,
                      settled=record.levels.calibrated if record.levels is not None else None)
    if record.palette or "texels_per_metre" in spec:
        from greenware.measure.finish import check_finish

        check_finish(record, bundle, extra.get("texel_density", []), checked, collision_notes)
    from greenware.ops.build import record_warnings

    warned = record_warnings(record) + collision_notes
    if full:  # no limit: every row, the parts record's warnings too, and it says its size
        return MeasureResult(**identity, levels=levels, targets=checked, warnings=warned, **extra).sized()
    opens = []
    for item in levels:
        closure = item["closure"]
        opens.append(_open_by_group(closure, parts))
        item["closure"] = {"parts": len(closure), "closed": sum(1 for c in closure.values() if c["closed"])}
        item.pop("silhouette", None)
        if "cover" in item:
            item["cover"] = {k: v for k, v in item["cover"].items() if k not in ("fractions", "linear_runs")}
    files = bundle_files(bundle) if files is None else listed_files(files)
    own = own_chars(bundle, record, levels[0]["bounds_m"], files)
    every = own_chars(bundle, record, levels[0]["bounds_m"], files, whole=True)
    return _fit(identity, levels, checked, extra, opens, warned, summary_room(own), whole_room(every))
