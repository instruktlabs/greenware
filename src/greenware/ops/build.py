"""`build`: run a program, draw, merge, and write the bundle."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from greenware.ops.measure import MeasureResult
from greenware.ops.extremes import ExtremesResult
from greenware.ops.scene import SceneResult
from greenware.ops.sheet import PictureResult
from greenware.ops.table import operation


class Bounds(BaseModel):
    min: list[float] = Field(description="lowest corner, metres, program frame (Z up, front -Y)")
    max: list[float] = Field(description="highest corner, metres, program frame")


class LevelReport(BaseModel):
    level: int
    file: str
    triangles: int
    draw_calls: int = Field(default=1, description="glTF primitive draw batches at this level")
    draw_calls_added: int | None = Field(default=None, exclude_if=lambda v: v is None,
                                         description="extra primitive batches compared with merge by material")


class BuildResult(PictureResult):
    asset: str
    fingerprint: str
    source: str
    recipe_id: str = Field(description="identity of the recorded native recipe and its toolchain")
    output_id: str = Field(description="rounded geometry, emitted materials and engine-facing sidecar fields")
    bundle_generation: str = Field(description="SHA-256 of the published bundle's exact file inventory")
    levels: list[LevelReport]
    bounds: Bounds
    measures: MeasureResult
    materials: list[str]
    materials_not_shown: int = Field(default=0, exclude_if=lambda v: not v,
                                     description="materials the report left out: every one is in the bundle's "
                                                 "<asset>.gw.json, under materials")
    parts: int
    bundle: str = Field(description="the bundle's folder")
    history: str = Field(default="", exclude_if=lambda value: not value,
                         description="revision ledger. Short reports count it under files instead.")
    files: list[str]
    files_not_shown: int = Field(default=0, exclude_if=lambda v: not v,
                                 description="non-picture files omitted from the report. See <asset>.files.json.")
    warnings: list[str] = Field(default_factory=list)
    warnings_not_shown: int = Field(default=0, exclude_if=lambda v: not v,
                                    description="warnings from the parts record the report left out: every one is in "
                                                "the warnings of measure(bundle, detail=\"full\")")
    size: dict | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="only when the report could not be kept inside its limit even with every list cut to its count: "
                    "`characters`, the length of this JSON answer, and `limit`, the characters it should fit in")
    duplicate_image_bytes: int = Field(default=0, exclude_if=lambda v: not v,
                                       description="bytes of embedded images repeated across far-level GLBs; "
                                                   "set levels(..., shared_images=True) to embed maps in level 0 only")
    timing_s: dict[str, float] = Field(
        default_factory=dict,
        description="how long this build took, in seconds, by stage: program (running and reading it), functions "
                    "(only when a part's colours or values come from one: drawing those parts at each level and "
                    "calling the functions, in the program's process and within its time limit), drawing "
                    "(level 0), far_levels, measuring (inside()'s check among it), pictures, writing (the bundle and its revision), and total. "
                    "Times differ from run to run, so they are in no fingerprint, recipe or revision, and check "
                    "compares none")

    def within(self):
        """Keep the whole report inside REPORT_CHARS as MCP text. The summary was given what the build's own fields
        leave; when a longer out folder or device name than it allowed for takes the report past the limit, the
        files give way, then the materials, each with its count. If it is still too long, it is given as it is and
        says its size."""
        from greenware.measure.report import REPORT_CHARS, TIMING_CHARS

        def steady() -> int:
            # The times' digits differ from run to run, so what is cut is decided on the rest with a fixed allowance
            # for them: every route and every run cuts the same rows.
            return len(self.model_dump_json(exclude={"timing_s"})) + TIMING_CHARS

        self.size = None
        for name in ("files", "materials"):
            rows = getattr(self, name)
            while rows and steady() > REPORT_CHARS:
                rows.pop()
                setattr(self, f"{name}_not_shown", getattr(self, f"{name}_not_shown") + 1)
        chars = len(self.model_dump_json())
        if chars > REPORT_CHARS:  # the times as they are: size says the report is over only when it is
            self.size = {"characters": 0, "limit": REPORT_CHARS}
            while chars != self.size["characters"]:
                self.size["characters"] = chars
                chars = len(self.model_dump_json())
        return self

    def text(self) -> str:
        lv = "   ".join(
            f"{x.level}: {x.triangles:,} triangles ({x.draw_calls} draws"
            + (f", +{x.draw_calls_added} by group" if x.draw_calls_added is not None else "") + ")"
            for x in self.levels
        )
        size = " x ".join(f"{b - a:.3f}" for a, b in zip(self.bounds.min, self.bounds.max))
        lines = [
            f"{self.asset:<10} fingerprint {self.fingerprint[:4]}..   source {self.source[:4]}..",
            f"{'levels':<10} {lv}",
            f"{'size':<10} {size} m   {self.parts} parts   materials {', '.join(self.materials)}"
            + (f" and {self.materials_not_shown} more" if self.materials_not_shown else ""),
        ]
        cover, gaps = [], []
        for level in self.measures.levels:
            cov = level.get("cover")
            if cov and "against_level_0" in cov and level["level"] and cov["against_level_0"] is None:
                cover.append(f"level {level['level']} not measured")
            elif cov and "against_level_0" in cov and level["level"]:
                change = cov["against_level_0"]
                span = (f"{change['min_ratio']:.3g} to {change['max_ratio']:.3g}"
                        if change["min_ratio"] is not None else "empty reference")
                if change["relative_difference"] is None:
                    span += f", cover added at band {change['band']}"
                cover.append(f"level {level['level']} {span}")
            join = level["joins"]
            if join["count"]:
                pairs = "pair" if join["count"] == 1 else "pairs"
                gaps.append(f"level {level['level']} {join['largest_m']:.4g} m at parts {join['parts']}"
                            f" ({join['count']} {pairs})")
        if cover:
            lines.append(f"{'cover':<10} " + " | ".join(cover) + " against level 0")
        lines.append(f"{'gaps':<10} " + ("on= joins only, largest " + " | ".join(gaps)
                                        if gaps else "no on= joins, use measure --gap for a specific pair"))
        alike = [(lv["level"], lv.get("flush_faces_look_same", 0)) for lv in self.measures.levels]
        risks = [(lv["level"], len(lv.get("flush_faces", [])) + lv.get("flush_faces_not_shown", 0) - same, lv)
                 for lv, (_, same) in zip(self.measures.levels, alike)]

        def pairs(rows) -> str:
            return " | ".join(f"level {level} ({count} pair{'s' if count != 1 else ''})" for level, count in rows if count)

        same = (f"{pairs(alike)} of one plain material look the same whichever is drawn." if any(n for _, n in alike)
                else "")
        if any(count for _, count, _ in risks):
            worst = next((lv["flush_faces"][0] for _, count, lv in risks if count and lv.get("flush_faces")), None)
            named = ""
            if worst:
                size = "area not measured" if worst["area_m2"] is None else f"{worst['area_m2']:.4g} m²"
                named = (f" Largest: {size} at parts {worst['parts']}, {worst['materials'][0]} on "
                         f"{worst['materials'][1]}.")
            lines.append(f"{'overlaps':<10} {pairs([row[:2] for row in risks])}. Faces may flicker.{named} See "
                         f"flush_faces in measure --detail full.{' Also ' + same if same else ''}")
        elif same:
            lines.append(f"{'overlaps':<10} {same}")
        ranges = self.measures.levels[0]["values"]
        lines.append(f"{'values':<10} " + "   ".join(f"{n} {lo:.4g} to {hi:.4g}" for n, (lo, hi) in ranges.items()))
        lines.append(f"{'sheets':<10} {self.device['name']} ({self.device['backend']})" if self.pictures
                     else f"{'sheets':<10} not drawn, as asked. greenware picture --bundle {self.bundle} draws them")
        lines.extend(f"           {path}" for path in self.pictures)
        lines.append(f"{'bundle':<10} {self.bundle}/")
        if self.bundle_generation:
            lines.append(f"{'generation':<10} {self.bundle_generation}")
        if self.duplicate_image_bytes:
            kb = self.duplicate_image_bytes / 1024
            size_str = f"{kb / 1024:.2f} MB" if kb >= 1024 else f"{kb:.1f} KB"
            lines.append(f"{'images':<10} far levels duplicate {size_str} of embedded images; "
                         "use levels(..., shared_images=True) to embed maps in level 0 only")
        lines += [f"{'note':<10} {note}" for note in self.measures.inside_not_checked]
        if self.timing_s:
            lines.append(f"{'time':<10} " + "   ".join(f"{k.replace('_', ' ')} {v:.2f} s" for k, v in self.timing_s.items()))
        lines += [f"{'warning':<10} {w}" for w in self.warnings]
        lines += [f"{'target':<10} {row['message']}" for row in self.measures.targets if row["passed"]]
        if self.size:
            lines.append(f"{'report':<10} {self.size['characters']:,} characters as JSON, over its limit of "
                         f"{self.size['limit']:,}. See all measures with measure(bundle, detail=\"full\"). "
                         f"Find materials in {self.asset}.gw.json and files in {self.asset}.files.json, "
                         "which is itself a bundle file.")
        return "\n".join(lines)


def _program_path(program: str, text: str | None):
    from greenware.errors import GreenwareError
    from greenware.ops.paths import resolve
    from greenware.record.limits import LIMITS

    limit = LIMITS["program_bytes"]
    too_large = GreenwareError("PROGRAM_TOO_LARGE", f"the program is over {limit} bytes",
                               "split the program, or import shared parts from another file")
    path = resolve(program)
    if text is not None:
        if len(text.encode("utf-8")) > limit:
            raise too_large
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise GreenwareError("PROGRAM_EXISTS", f"{path.name} exists with different text",
                                 "build it by path, or use edit to change it")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    if not path.is_file():
        from greenware.ops.paths import shown

        # The path with its folders, as results show paths: `programs/nope.gw.py`, not `nope.gw.py`.
        raise GreenwareError("NO_PROGRAM", f"no program at {shown(path)}", "give the path of a .gw.py file")
    if not path.name.endswith(".gw.py"):
        raise GreenwareError("NOT_A_PROGRAM", f"{path.name} is not a .gw.py program", "name programs name.gw.py")
    if path.stat().st_size > limit:
        raise too_large
    return path


@dataclass(frozen=True)
class Ran:
    """A program that has run, and what it was run from. Nothing is drawn."""

    path: Path
    text: str  # the program's, normalised
    raw: dict  # what its build(p) returned: a parts record, or a scene's plan
    binary: bytes
    script: dict
    declared: dict[str, bytes]
    functions_s: float | None = None  # of the program's time, the drawing for its functions and their calls (M2-06)
    parameters: dict | None = None  # what its declared PARAMS allow, and its families (MS-16); None if none declared
    execution: object | None = None  # reviewed snapshot, also inherited by scenes' asset programs
    runtime: dict | None = None  # determined by the host, never read from a parts record
    outside: list = field(default_factory=list)  # the author's modules that `recipe` could not hold
    helper_dirs: tuple[Path, ...] = ()  # declared workspace helper folders (and bundle _helpers)

    @property
    def is_scene(self) -> bool:
        return self.raw["greenware"] == "scene-plan-1"

    def recipe(self, merge: str = "material"):
        """The recipe of this run, and the local inputs it lists. Takes what the run reported of them out of `raw`."""
        from greenware.run.recipe import capture_recipe

        rules = [r.get("rule") for r in self.raw.get("skin") or [] if isinstance(r, dict)]
        used = ()
        if "smooth" in rules or "transfer" in rules:
            from greenware.draw.smooth import libigl

            libigl(transfer="transfer" in rules)
            used = ("libigl", "scipy") if "transfer" in rules else ("libigl",)
        outside = self.raw.pop("_outside", [])
        made = capture_recipe(self.path, self.text, self.raw["params"], self.raw.pop("_modules"),
                              self.raw.pop("_external"), self.raw.pop("_observed"), self.script, self.declared,
                              merge=merge, used=used, unwrapped=bool(self.raw.get("unwrap")), runtime=self.runtime,
                              helper_dirs=self.helper_dirs)
        self.outside.extend(outside)
        return made


@dataclass(frozen=True)
class Authored:
    """One asset's validated record, with what drawing and packing it need."""

    record: object  # record.schema.PartsRecord
    ran: Ran
    recipe: dict
    inputs: dict[str, bytes]
    reader: object  # record.binary.BinaryReader, or None


def run_checked(program: str, params: dict | None, text: str | None, *, trust: bool, what: str, execution=None) -> Ran:
    """Run a program in its own process, once everything that can refuse it has."""
    from greenware.bundle.ids import normalise_text
    from greenware.errors import GreenwareError
    from greenware.ops.trust import require_program
    from greenware.record.plain import plain_fault
    from greenware.run.native import run_program
    from greenware.run.recipe import declared_inputs, require_declared_packages

    path = _program_path(program, text)
    if execution is None:
        execution = require_program(path, trust, what)
        if execution is not None:
            path = execution.path / execution.entry
    elif not path.is_relative_to(execution.path):
        raise GreenwareError("BAD_BUNDLE", "the program is outside its verified inputs", "review the bundle files")
    try:
        program_text = normalise_text(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        raise GreenwareError("BAD_PROGRAM", f"{path.name} is not UTF-8 text", "save the program as UTF-8") from None
    from greenware.workspace import workspace_helpers

    helper_dirs = tuple(workspace_helpers(path))
    script, declared = declared_inputs(path, program_text)
    runtime = None
    if execution is not None and execution.isolated:
        from greenware.run.isolate import run_isolated

        raw = run_isolated(execution.path, path, params or {}, script, declared)
        runtime = raw.pop("_runtime", None)
    else:
        from greenware.run.packages import locked, versions
        packages = locked(script, declared.get(path.name + ".lock"))
        if packages is None:
            require_declared_packages(script)
            raw = run_program(path, params or {}, helper_dirs=helper_dirs)
        else:
            runtime = {"mode": "native-locked", "packages": versions(packages)}
            raw = run_program(path, params or {}, packages=packages, helper_dirs=helper_dirs)
    binary = raw.pop("_binary", b"")
    functions_s = raw.pop("_functions_s", None)
    parameters = raw.pop("_declared", None)
    if normalise_text(path.read_text(encoding="utf-8")) != program_text:
        raise GreenwareError("SOURCE_CHANGED", "the program changed during the build", "retry the build")
    for name, value in raw["params"].items():
        if fault := plain_fault(name, finite=False) or plain_fault(value, finite=False):
            raise GreenwareError("BAD_RECORD", f"{path.name} gives {name!r} in its PARAMS a value that {fault}",
                                 f"give {name!r} a simpler value in the program's PARAMS, then build again")
    return Ran(path, program_text, raw, binary, script, declared, functions_s, parameters, execution, runtime,
               helper_dirs=helper_dirs)


def author_asset(ran: Ran, merge: str = "material") -> Authored:
    """The validated record of a program that returned an Asset."""
    from pydantic import ValidationError

    from greenware.errors import GreenwareError
    from greenware.record.binary import BinaryReader
    from greenware.record.schema import PartsRecord

    path, raw = ran.path, ran.raw
    scene_file = path.name.endswith(".scene.gw.py")
    if ran.is_scene and scene_file:
        raise GreenwareError("NOT_AN_ASSET", f"{path.name} is a scene's program, and an asset's is needed here",
                             "give the .gw.py program of one asset")
    if ran.is_scene:
        expected = f"{raw['scene']}.scene.gw.py"
        raise GreenwareError("NOT_AN_ASSET", f"{path.name} returned a Scene, and a scene's program is named {expected}",
                             f"name the file {expected}, or return the Asset you made")
    if scene_file:
        raise GreenwareError("NOT_A_SCENE", f"{path.name} returned an Asset, and a .scene.gw.py program returns a Scene",
                             f"name the file {raw['asset']}.gw.py, or return the Scene you made")
    recipe, inputs = ran.recipe(merge)
    raw["source"] = recipe["source"]
    if isinstance(raw.get("levels"), dict) and "calibrated" in raw["levels"]:
        raise GreenwareError("BAD_RECORD", "the parts record gives levels.calibrated, which only a build writes",
                             "leave it out: the build calibrates the far levels to the program's cover target")
    try:
        record = PartsRecord.model_validate(raw)
    except ValidationError as e:
        raise _bad_record(e.errors()[0], raw) from None
    expected = f"{record.asset}.gw.py"
    if path.name != expected:
        raise GreenwareError("NAME_MISMATCH", f"the asset is named {record.asset} but the file is {path.name}",
                             f"name the file {expected}, or the asset after the file")
    reader = None
    if record.binary is not None:
        try:
            reader = BinaryReader(ran.binary, expected_sha256=record.binary.sha256,
                                  expected_bytes=record.binary.bytes)
            if record.clips:
                from greenware.record.clips import read_samples
                for clip in record.clips:
                    read_samples(clip, reader)
        except ValueError as e:
            raise GreenwareError("BAD_RECORD", f"the binary parts data is invalid: {e}",
                                 "rebuild the bundle from its program") from None
    if merge == "group":
        _check_group_slots(record)
    _check_joints_at_full_detail(record)
    return Authored(record, ran, recipe, inputs, reader)


def _levels_text(levels: list[int]) -> str:
    if len(levels) == 1:
        return f"level {levels[0]}"
    return "levels " + ", ".join(map(str, levels[:-1])) + f" and {levels[-1]}"


def _check_joints_at_full_detail(record) -> None:
    """MS-10 (a proposal): a part that moves on a joint is there at full detail. One drawn only at far levels
    builds, and then has nothing to move where the joint is read, so it is refused before anything is drawn."""
    from greenware.errors import GreenwareError
    from greenware.levels.rules import level_count, present

    if record.levels is None:
        return
    shown = [present(record, k) for k in range(level_count(record))]
    for part in record.parts:
        if part.moves is None or shown[0][part.id]:
            continue
        at = [k for k, drawn in enumerate(shown) if drawn[part.id]]
        name = f"group {part.group}" + (f", key {part.key}" if part.key else "")
        where = f"it appears only at far {_levels_text(at)}" if at else "it appears at no level"
        raise GreenwareError(
            "JOINT_NOT_AT_FULL_DETAIL",
            f"part {part.id} ({name}) moves on a joint but has no geometry at full detail: {where}",
            "hang the far stand-in under a part that is there at every level: give part() on= that part, and "
            "leave moves= off the stand-in so it rides with the part it hangs under")


def _check_merge(merge: str) -> None:
    from greenware.errors import GreenwareError

    if merge not in ("material", "group"):
        raise GreenwareError("BAD_ARGUMENT", "merge must be material or group",
                             'use merge="group" for group slots, or leave merge out')


def draw_asset(made: Authored, merge: str = "material", times: dict | None = None, cover: list | None = None,
               *, recorded: bool = False, inherited: list[dict] | None = None):
    """An asset's record drawn and packed: (record, levels, bundle dict). Given `times`, it adds the seconds spent
    calibrating the far levels to a cover target (`calibrating`), drawing level 0 (`drawing`), the far levels
    (`far_levels`) and packing the bundle (`writing`). Given `cover`, it puts there the calibration's measure of the
    levels it kept, (digest, views), for the report to use."""
    from time import perf_counter

    from greenware.bundle.write import make_bundle

    times = {} if times is None else times
    if made.ran.execution is not None and made.ran.execution.isolated:
        from greenware.run.geometry import draw_received

        record, levels = draw_received(made.record, made.ran.binary, merge, times)
    else:
        record, levels = _geometry(made.record, made.reader, merge, times, cover, recorded=recorded)
    started = perf_counter()
    bundle = make_bundle(record, levels, made.ran.text, recipe=made.recipe, inputs=made.inputs,
                         binary=made.reader, binary_bytes=made.ran.binary or None, parameters=made.ran.parameters,
                         inherited=inherited)
    times["writing"] = times.get("writing", 0.0) + perf_counter() - started
    return record, levels, bundle


def _reduction_notes(levels, *, missed=None):
    """Keep the final attempt in a summary, or the first rejection on each missed far-level budget."""
    rows = [row for lv in levels for row in lv.reduction_notes]
    if missed is not None:
        budgets = {row["level"] for row in missed if row["name"] == "triangles" and row["level"]}
        first = {}
        for level, note in rows:
            if level in budgets:
                first.setdefault(level, note)
        notes = list(first.values())
    else:
        notes = [note for _, note in rows]
    if missed is None and len(notes) > 4:
        notes = notes[:3] + [f"The report omits {len(notes) - 4} more.", notes[-1]]
    if notes:
        notes[-1] += " Try a larger fraction in simplify() or put small details in a separate group."
    return notes


def _geometry(record, reader, merge, times, cover, *, recorded=False, limited=False):
    """Draw one validated record. This operation needs no access to the author's program or files."""
    from time import perf_counter

    from greenware.draw.merge import draw_level
    from greenware.levels.calibrate import calibrate
    from greenware.levels.rules import level_count

    started = perf_counter()
    record, known = (record, None) if recorded else calibrate(record, reader)
    if known is not None:
        times["calibrating"] = perf_counter() - started
        if cover is not None:
            cover.append(known)
    levels = []
    baking = record.levels is not None and record.levels.card is not None
    from greenware.record.schema import BlockRecord, DropRecord, ShowFromRecord, SimplifyRecord

    reducing = record.levels and any(isinstance(rule, SimplifyRecord) for rule in record.levels.rules.values())
    source = {} if record.bones and level_count(record) > 1 else None
    for k in range(level_count(record) - int(baking)):
        started = perf_counter()
        levels.append(draw_level(record, k, binary=reader, group_slots=merge == "group", skin_source=source))
        if limited:
            from greenware.record.received import MAX_WORK, refused
            if levels[-1].triangles > MAX_WORK:
                raise refused(f"The received level draws more than {MAX_WORK:,} triangles.")
        stage = "far_levels" if k else "drawing"
        times[stage] = times.get(stage, 0.0) + perf_counter() - started
        if (source is not None or reducing) and k and levels[-1].triangles >= levels[-2].triangles:
            from greenware.errors import GreenwareError

            rejected = levels[-1].reduction_notes
            cause = " " + rejected[0][1] if rejected else ""
            for name, rule in record.levels.rules.items():
                if isinstance(rule, (BlockRecord, ShowFromRecord)) and (getattr(rule, "block", 0)
                                                                      or getattr(rule, "show_from", 0)) > k:
                    raise GreenwareError("BAD_RECORD", f"Level {k} saves no triangles before {name} changes.{cause}",
                                         f"change {name} by level {k} or drop a detail group sooner")
                if isinstance(rule, DropRecord) and rule.drop > k:
                    raise GreenwareError("BAD_RECORD", f"{name} drops from level {rule.drop}, which is never "
                                         f"reached. Level {k} saves no triangles over level {k - 1}.{cause}",
                                         f"drop {name} from level {k}, or thin another group sooner")
            if record.levels.calibrated is not None:
                fix = f"use levels({k})" if k > 1 else "omit levels()"
                message = f"Calibrated level {k} saves no triangles over level {k - 1}.{cause}"
                raise GreenwareError("BAD_RECORD", message,
                                     f"Drop a detail group at level {k}, or {fix} and revise its targets.")
            if reducing and (k == 1 or baking):
                if rejected:
                    raise GreenwareError("BAD_RECORD", f"simplify saved no triangles at level {k}.{cause}",
                                         "Try a larger fraction in simplify(), drop a detail group or omit levels().")
                raise GreenwareError("BAD_RECORD", f"simplify saved no triangles at level {k}. "
                                     "Small parts, seams and locked boundaries can stop reduction.",
                                     "Simplify a denser group, increase error, drop a detail group or omit levels().")
            if k == 1:
                raise GreenwareError("BAD_RECORD", "far levels for an asset with bones must reduce its geometry. "
                                     f"Level 1 saves no triangles over the original {levels[0].triangles}.",
                                     "drop a detail group from level 1, use rounded parts or remove levels()")
            levels.pop()  # stop at the last useful reduction
            for attempt, note in rejected:
                levels[-1].reduction_notes.append((attempt, f"{note} The chain stopped before writing this level."))
            break
    if baking:
        from greenware.errors import GreenwareError
        from greenware.levels.card import crossed

        if len(levels) != record.levels.count - 1:
            raise GreenwareError("BAD_RECORD", f"Cover calibration stopped before the cards. "
                                 f"{record.levels.calibrated.stopped}",
                                 f"use {len(levels) + 1} levels including last=card() or revise the cover target")
        if levels[-1].triangles <= 4:
            raise GreenwareError("BAD_RECORD", "Two crossed cards would save no triangles",
                                 "keep the existing mesh and omit last=card()")
        started = perf_counter()
        check_drawn(levels)
        levels.append(crossed(record, levels[0], reader, len(levels)))
        times["far_levels"] = times.get("far_levels", 0.) + perf_counter() - started
    times.setdefault("far_levels", 0.0)
    check_drawn(levels)
    return record, levels


def build_bundle(program: str, params: dict | None = None, text: str | None = None, *, merge: str = "material",
                 trust: bool = True, what: str = "build", execution=None):
    """Build an asset in memory: (record, levels, bundle dict). Used by check. `trust` False refuses to run a program
    that came in a bundle (greenware.ops.trust), for what `what` names."""
    _check_merge(merge)
    ran = run_checked(program, params, text, trust=trust, what=what, execution=execution)
    return draw_asset(author_asset(ran, merge), merge)


def _check_group_slots(record) -> None:
    """All targets must be able to name and edit each group slot independently."""
    from greenware.errors import GreenwareError

    roles: dict[str, set[str]] = {}
    spellings: dict[str, str] = {}
    for part in record.parts:
        group = part.group
        existing = spellings.setdefault(group.casefold(), group)
        if existing != group:
            raise GreenwareError(
                "GROUP_SLOT_CONFLICT", f"group slots {existing!r} and {group!r} differ only by letter case",
                'rename one group so editors can distinguish the slots, or leave merge="material"',
            )
        roles.setdefault(group, set()).add(part.material)
    for group, materials in roles.items():
        if len(materials) > 1:
            names = ", ".join(sorted(materials))
            raise GreenwareError(
                "GROUP_SLOT_CONFLICT", f"group {group!r} uses several material roles: {names}",
                'put each role in its own named group to keep all the materials, or leave merge="material"',
            )


def check_drawn(levels) -> None:
    """The last guard before anything is written: every level draws triangles, and every number it stores is
    finite as the float32 the GLB holds, with each normal of unit length. A NaN fails every comparison, so
    each test is written to pass only on good values."""
    import numpy as np

    from greenware.errors import GreenwareError

    for lv in levels:
        if not any(len(p.mesh.indices) for p in lv.primitives):
            raise GreenwareError("BAD_GEOMETRY", f"level {lv.index} draws no triangles",
                                 "keep at least one group to the last level")
        for p in lv.primitives:
            where = f"level {lv.index}, material {p.material}"
            with np.errstate(over="ignore", invalid="ignore"):
                positions = np.asarray(p.mesh.positions, dtype=np.float32)
                lengths = np.linalg.norm(np.asarray(p.mesh.normals, dtype=np.float32), axis=1)
                uv0 = np.asarray(p.mesh.uv0, dtype=np.float32)
                values = {n: np.asarray(v, dtype=np.float32) for n, v in p.mesh.values.items()}
            if not np.all(np.isfinite(positions)):
                raise GreenwareError("BAD_GEOMETRY", f"{where} drew a position a 32-bit float cannot hold",
                                     "check the sizes and places of its parts")
            if not np.all(np.abs(lengths - 1.0) <= 1e-3):
                raise GreenwareError("BAD_GEOMETRY", f"{where} drew a normal that is not of unit length (a face "
                                     "with no area, or one folded through itself)",
                                     "check its parts' shapes: a loft's outlines, a part's sizes")
            if not np.all(np.isfinite(uv0)):
                raise GreenwareError("BAD_GEOMETRY", f"{where} drew a texture coordinate that is not finite",
                                     "check its parts' sizes")
            for name, v in values.items():
                if not np.all(np.isfinite(v)):
                    raise GreenwareError("BAD_GEOMETRY", f"{where} stores value {name} beyond what a 32-bit "
                                         "float holds", f"keep {name} within about 3.4e38")
            if p.mesh.colors is not None:
                cols = np.asarray(p.mesh.colors, dtype=np.float32)
                if not np.all(np.isfinite(cols)) or float(cols.min()) < 0.0 or float(cols.max()) > 1.0:
                    raise GreenwareError("BAD_GEOMETRY", f"{where} has vertex colors outside [0, 1]",
                                         "keep mesh() colors finite and between 0 and 1")


def _lost_parent_warnings(record, level_count: int) -> list[str]:
    """Warn when a non-empty far level drops a kept or show_from group because an ancestor is left out."""
    if record.levels is None or level_count < 2:
        return []
    from greenware.levels.rules import all_lost_with_parent

    notes: list[str] = []
    seen: set[tuple[str, str]] = set()
    for k in range(1, level_count):
        for child, ancestor in all_lost_with_parent(record, k):
            if (child, ancestor) not in seen:
                seen.add((child, ancestor))
                notes.append(
                    f"levels: {child} is not drawn at level {k} because it sits on {ancestor}, which is left out "
                    f"there; keep {ancestor}, or put {child} on a part that stays"
                )
    return notes


def _upright_frame_warnings(record) -> list[str]:
    """Warn when a loft(path=...) or sweep(...) without explicit up= starts leaning near the 2.56-degree upright flip."""
    import math
    import numpy as np

    near_upright = math.cos(math.radians(20.0))
    notes: list[str] = []
    seen_groups: set[str] = set()

    def visit(shape, group: str) -> None:
        if shape.kind in ("loft", "sweep") and "path" in shape.params and "up" not in shape.params:
            path = np.asarray(shape.params["path"], dtype=np.float64)
            closed = bool(shape.params.get("closed", False))
            if len(path) >= 2:
                steps = (np.roll(path, -1, axis=0) - path) if closed else np.diff(path, axis=0)
                lengths = np.linalg.norm(steps, axis=1)
                if lengths.min() > 1e-12:
                    unit = steps / lengths[:, None]
                    t0 = unit[0] + unit[-1] if closed else unit[0]
                    t0_len = float(np.linalg.norm(t0))
                    if t0_len > 1e-12:
                        az = abs(float(t0[2]) / t0_len)
                        if near_upright <= az < 1.0 - 1e-6 and group not in seen_groups:
                            seen_groups.add(group)
                            rule = "+Y (upright rule)" if az >= 0.999 else "+Z (non-upright rule)"
                            deg = math.degrees(math.acos(min(1.0, az)))
                            notes.append(
                                f"{shape.kind} in {group} starts {deg:.1f} degrees from vertical and placed its "
                                f"outline's y toward {rule}; pass up=(0, 1, 0) or up=(0, 0, 1) to fix its orientation"
                            )
        for child in shape.operands or ():
            visit(child, group)

    for p in record.parts:
        visit(p.shape, p.group)
    return notes


@operation("build", pictures=True)
def build(program: str, params: dict | None = None, out: str = "out", text: str | None = None,
          merge: Literal["material", "group"] = "material", trust: bool = False,
          extremes: int | None = None, pictures: bool = True) -> BuildResult | SceneResult | ExtremesResult:
    """Run a program, draw its parts, and write the bundle. By default, parts merge by material.

    A build that misses a target fails with TARGET_FAILED and leaves `out/<asset>/` as it was. What it drew goes to
    `out/<asset>.failed/` with its sheet, to look at with picture, measure and read; check and matrix refuse that
    folder, and the next build that meets its targets clears what Greenware wrote there.

    Args:
        program: path of the program, name.gw.py, or a scene's, name.scene.gw.py.
        params: values that replace the program's PARAMS, by name.
        out: folder that holds bundles; the bundle goes in `out/<asset>/`.
        text: the program's text, written to `program` first if given (it must not differ from an
            existing file).
        merge: "group" gives each named group its own material slot on its existing object.
        trust: run a program from inside a bundle someone else made, once you have read it.
        extremes: instead of one build, at most this many (1 to 32): the defaults, then each declared parameter alone
            at its lowest and highest, each other option of a choice, the other state of a toggle. Each is checked as
            a build is, into `out/<asset>.extremes/` with one sheet of them side by side; `out/<asset>/` is untouched.
        pictures: False (--no-pictures) skips the review sheets, for batch rebuilds or a busy GPU. Draw them later
            with picture. The geometry, measures and targets are the same.
    """
    from greenware.bundle.write import add_pictures, write_bundle
    from greenware.view.sheets import review
    from greenware.errors import GreenwareError
    from greenware.declare import family_warnings
    from greenware.levels.showing import far_level_notes
    from greenware.measure.report import build_warnings, cut_by_size, material_share, report_files
    from greenware.ops import revisions, trust as trusted
    from greenware.ops.paths import resolve, shown

    from time import perf_counter

    begun = perf_counter()
    _check_merge(merge)
    if extremes is not None:
        if not pictures:
            raise GreenwareError("BAD_ARGUMENT", "extremes compares its builds on one sheet, so it draws pictures",
                                 "leave out pictures=False (--no-pictures), or build one set of params at a time")
        from greenware.ops.extremes import build_extremes

        return build_extremes(program, extremes, params=params, out=out, text=text, merge=merge, trust=trust,
                              begun=begun)
    ran = run_checked(program, params, text, trust=trust, what="build")
    if ran.is_scene and ran.path.name.endswith(".scene.gw.py"):
        from greenware.ops.scene import build_scene

        times = {"program": perf_counter() - begun}
        result = build_scene(ran, out, merge=merge, trust=trust, times=times)
        result.timing_s = _seconds(times, begun)
        return result
    made = author_asset(ran, merge)
    times = {"program": perf_counter() - begun}
    if ran.functions_s is not None:  # shown as its own stage, out of the program's time (M2-06)
        times["functions"] = ran.functions_s
        times["program"] -= ran.functions_s
    cover: list = []
    record, levels, bundle = draw_asset(made, merge, times, cover)
    started = perf_counter()
    side = bundle["sidecar"]
    scene, measures = measure_drawn(record, bundle, known=cover[0] if cover else None)
    times["measuring"] = perf_counter() - started
    # Pass or fail on every target, not only those the summary shows.
    missed = [row for row in measures._all_targets if not row["passed"] and not row["warning"]]
    if missed:
        # A failed preview needs the same chosen parts and stop reason as
        # the geometry we measured, including levels omitted for cover.
        preview = keep_failed(replace(made, record=record), levels, scene, out, missed, draw=pictures)
        if record.levels and (calibration := record.levels.calibrated) and calibration.stopped:
            preview = f"{calibration.stopped}. {preview}"
        reductions = _reduction_notes(levels, missed=missed)
        if reductions:
            preview = " ".join([*reductions, preview])
        raise GreenwareError("TARGET_FAILED", missed_message(missed, out, record.asset),
                             preview)
    # Finish geometry-dependent advice before replacing an author's last good folder.
    shown_warnings, warnings_left = measures._record_warnings
    notes = build_warnings(measures, shown_warnings, warnings_left)
    notes += _reduction_notes(levels)
    notes += _lost_parent_warnings(record, len(levels))
    notes += _upright_frame_warnings(record)
    notes += far_level_notes(record, [lv.sizes for lv in levels], side, max(
        hi - lo for lo, hi in zip(measures.levels[0]["bounds_m"]["min"], measures.levels[0]["bounds_m"]["max"])))
    family = family_warnings(ran.parameters)
    started = perf_counter()
    info, _, drawn = review(scene) if pictures else ({}, None, {})
    add_pictures(bundle, drawn)
    times["pictures"] = perf_counter() - started
    started = perf_counter()
    from greenware.bundle import history

    from greenware.run.remix import origin

    out_dir = resolve(out) / record.asset
    parent = origin(ran.text, bundle["files"])
    ledger = history.for_program(resolve(program), side, out_dir, origin=parent)
    history.attach(bundle, ledger)
    measures.bundle_generation = bundle["generation"]
    # Every build keeps its revision under its source id (M0-21), before its bundle is written.
    recipe, made = bundle["recipe"], bundle["files"]
    entry, inputs = f"{record.asset}.gw.py", {name: made[name] for name in recipe["files"]}
    program_text = made[entry].decode("utf-8")
    if ran.execution is None or not ran.execution.isolated:
        revisions.store(resolve(program), program_text, recipe, inputs, history=ledger)
    notes += helper_warnings(ran.outside)
    if ran.execution is None:
        notes += trusted.remember(recipe["source"])
    history_name, files, files_left = report_files(record.asset, write_bundle(bundle, out_dir), measures._whole)
    from greenware.ops.picture import preview_warnings
    notes += preview_warnings(out_dir, bundle["generation"])
    if ran.execution is not None:
        from greenware.ops.permissions import after_build
        notes += after_build(ran.execution)
    materials, materials_left = cut_by_size(list(side["materials"]), material_share(measures._whole))
    failed_dir = resolve(out) / f"{record.asset}.failed"
    try:
        left = _left_note(shown(failed_dir), drop_failed(failed_dir, record.asset))
    except (OSError, GreenwareError) as e:  # it is marked failed, so nothing takes it for this bundle
        left = f"{shown(failed_dir)} could not be cleared: {getattr(e, 'message', None) or getattr(e, 'strerror', None) or e}"
    times["writing"] += perf_counter() - started
    dup_image_bytes = 0
    if len(levels) > 1 and not side.get("shared_images"):
        for doc, _ in scene.levels[1:]:
            bvs = doc.get("bufferViews", [])
            dup_image_bytes += sum(bvs[idx]["byteLength"] for idx in {img["bufferView"] for img in doc.get("images", [])})
    result = BuildResult(
        device=info,
        pictures=[shown(out_dir / name) for name in drawn],
        asset=record.asset,
        fingerprint=side["fingerprint"],
        source=record.source,
        recipe_id=bundle["recipe"]["id"],
        output_id=side["output_id"],
        bundle_generation=bundle["generation"],
        duplicate_image_bytes=dup_image_bytes,
        levels=[LevelReport(
            level=lv.index, file=x["file"], triangles=x["triangles"], draw_calls=len(lv.primitives),
            draw_calls_added=(len(lv.primitives) - len({(p.node, p.swap_slot, p.material) for p in lv.primitives})
                              if merge == "group" else None),
        ) for lv, x in zip(levels, side["levels"])],
        bounds=Bounds(**measures.levels[0]["bounds_m"]),
        measures=measures,
        materials=materials,
        materials_not_shown=materials_left,
        parts=len(record.parts),
        bundle=shown(out_dir),
        history=history_name,
        files=files,
        files_not_shown=files_left,
        warnings=notes + ([left] if left else []) + family,
        warnings_not_shown=warnings_left,
        timing_s=_seconds(times, begun),
    ).within()
    result._image_bytes = tuple(drawn.values())
    return result


def measure_drawn(record, bundle: dict, *, known=None):
    """A drawn bundle read back in memory, as a reader of its folder would see it, and its measures: (Bundle,
    MeasureResult). Every target is in the measures' _all_targets, met or missed."""
    from greenware.bundle.read import Bundle, decode_level
    from greenware.measure.report import report
    from greenware.record.binary import BinaryReader

    side = bundle["sidecar"]
    decoded = [decode_level(bundle["files"][lv["file"]]) for lv in side["levels"]]
    stored = bundle["files"].get(record.binary.file) if record.binary is not None else None
    scene = Bundle(Path("."), side, decoded, bundle["generation"], skin=bundle["glb_skin"],
                   binary=BinaryReader(stored) if stored else None)
    return scene, report(scene, record, frames=True, files=bundle["files"], known=known)


def _marked_failed(folder: Path, asset: str) -> bool:
    """A folder keep_failed wrote: empty, or its sidecar says the build failed. Anything else there is left alone."""
    import json

    if not any(folder.iterdir()):
        return True
    try:
        return "failed" in json.loads((folder / f"{asset}.gw.json").read_bytes())
    except (OSError, ValueError, TypeError):
        return False


def _written_by_greenware(folder: Path, asset: str) -> set[str]:
    """What Greenware wrote in a failed build's folder: the files its inventory lists and the inventory itself, and
    the pictures and camera files still identical to the bytes Greenware wrote."""
    import json

    from greenware.ops.picture import verified_pictures

    names: set[str] = {f"{asset}.gw.json"}  # its marked sidecar, even when its inventory is gone
    try:
        listed = json.loads((folder / f"{asset}.files.json").read_bytes())["files"]
        names |= {name for name in listed if isinstance(name, str)} | {f"{asset}.files.json"}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    from greenware.errors import GreenwareError
    try:
        names.update(verified_pictures(folder, asset))
    except GreenwareError:
        pass  # a linked pictures directory is not ours to clear
    return names


def clear_failed(folder: Path, asset: str) -> tuple[list[str], list[str]] | None:
    """Remove what Greenware wrote in a failed build's folder (the caller holds its lock). Returns what else is there,
    left as it was with the folder, and what of Greenware's own could not be removed, each with the reason. Its
    inventory and sidecar go last and only when all the rest went, so a folder it could not clear stays marked failed
    and still lists what is its own. None when the folder is not a failed build's at all, and nothing was touched."""
    from greenware.bundle.storage import relative_file
    from greenware.errors import GreenwareError

    if not folder.is_dir():
        return [], []
    if not _marked_failed(folder, asset):
        return None
    last = [f"{asset}.files.json", f"{asset}.gw.json"]
    ours = _written_by_greenware(folder, asset)
    emptied, stuck = set(), []
    last = sorted(n for n in ours if n.startswith("pictures/.gw-picture-")) + last
    for name in sorted(ours - set(last)) + [n for n in last if n in ours]:
        if stuck and name in last:
            break
        try:
            path = relative_file(folder, name)
        except GreenwareError:  # a name that leaves the folder is not one Greenware wrote there
            continue
        if path.is_file() and not path.is_symlink():
            try:
                path.unlink()
            except OSError as e:
                stuck.append(f"{name} ({e.strerror or type(e).__name__})")
                continue
            emptied |= {parent for parent in path.parents if parent != folder and folder in parent.parents}
    for parent in sorted(emptied, key=lambda d: len(d.parts), reverse=True):
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
    if stuck:
        return [], stuck
    left = sorted(p.relative_to(folder).as_posix() for p in folder.iterdir())
    if not left:
        folder.rmdir()
    return left, []


def _left_note(where: str, cleared: tuple[list[str], list[str]]) -> str:
    """What a clearing left, in words: an earlier miss it could not remove, or files Greenware did not write."""
    left, stuck = cleared

    def few(names: list[str]) -> str:
        return ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")

    if stuck:
        return (f"{where} still holds an earlier miss Greenware could not remove: {few(stuck)}. It stays marked "
                "failed, so nothing takes it for a bundle; close or unlock those files and build again to clear it")
    if left:
        return f"{where} also holds files Greenware did not write, left there as they were: {few(left)}"
    return ""


def drop_failed(folder: Path, asset: str) -> tuple[list[str], list[str]]:
    """After a good build: remove what an earlier build that missed its targets wrote, so nothing stale is left to
    mislead. Returns what clear_failed leaves."""
    from greenware.bundle.storage import bundle_session

    if not folder.exists():  # most builds: no lock taken
        return [], []
    with bundle_session(folder) as held:
        return clear_failed(held, asset) or ([], [])


def missed_message(missed: list[dict], out: str, asset: str) -> str:
    """The refusal's message: every missed target's message, joined, held like the report's targets
    (TARGETS_CHARS). Past that, the first come whole and a last line says how many more and where to read them all."""
    from greenware.measure.report import TARGETS_CHARS
    from greenware.ops.paths import resolve, shown

    messages = [row["message"] for row in missed]
    whole = "; ".join(messages)
    if len(whole) <= TARGETS_CHARS:
        return whole
    kept, used = [], 0
    for message in messages:
        cost = len(message) + (2 if kept else 0)
        if kept and used + cost > TARGETS_CHARS:
            break
        kept.append(message)
        used += cost
    where = shown(resolve(out) / f"{asset}.failed")
    return (f"{'; '.join(kept)}; and {len(messages) - len(kept)} more targets missed: "
            f"measure(bundle='{where}', detail='full') lists every one")


def preview_bundle(made: Authored, record, levels, missed, *, bundle=None, output=None):
    """A range sample or a missed target must prove its parentage without storing a revision."""
    from greenware.bundle import history
    from greenware.bundle.write import make_bundle

    if missed:
        bundle = make_bundle(record, levels, made.ran.text, recipe=made.recipe, inputs=made.inputs,
                             binary=made.reader, binary_bytes=made.ran.binary or None,
                             failed=[{"target": row["name"], "message": row["message"]} for row in missed],
                             parameters=made.ran.parameters)
    history.attach_preview(bundle, made.ran.path, made.ran.text, output)
    return bundle


def keep_failed(made: Authored, levels, scene, out: str, missed: list[dict], *, draw: bool = True) -> str:
    """MS-14: a build that missed a target writes what it drew to out/<asset>.failed/, as
    a good build writes its bundle with its review sheet, and its sidecar says which targets it missed. Nothing
    of out/<asset>/ is touched, and no revision is kept. What an earlier miss wrote there is replaced; anything else
    in the folder is left. Returns the refusal's next step, which names the folder."""
    from greenware.bundle.read import look_step
    from greenware.bundle.storage import bundle_session, publish
    from greenware.bundle.write import add_pictures
    from greenware.errors import GreenwareError
    from greenware.ops.paths import resolve, shown
    from greenware.view.sheets import review

    record = made.record
    folder = resolve(out) / f"{record.asset}.failed"
    where = shown(folder)
    plain = "revise the geometry or ask the owner before changing the targets"
    try:
        bundle = preview_bundle(made, record, levels, missed, output=resolve(out) / record.asset)
        if draw:
            _, _, pictures = review(scene)
            add_pictures(bundle, pictures)
    except Exception:  # what it drew is only for looking: the build's refusal stands without it
        bundle = None
    try:
        with bundle_session(folder) as held:
            cleared = clear_failed(held, record.asset)
            if cleared is None:
                return (f"{plain}. What it drew was not kept: {where} holds files Greenware did not write. Move them, "
                        "and build again to see it there")
            if cleared[1]:  # writing beside an old miss's files would pass them off as this one's
                return f"{plain}. What it drew was not kept: {_left_note(where, cleared)}"
            if bundle is None:
                return f"{plain}. What it drew could not be drawn or kept in {where}"
            publish(held, bundle["files"], {}, record.asset)
    except (OSError, GreenwareError):
        return f"{plain}. What it drew could not be kept in {where}"
    sheet = "its sheet.png, " if draw else ""
    step = (f"look at what it drew in {where}: {sheet}{look_step(where)}. Then {plain}, and build or edit "
            f"again. {where} is only for looking: check and matrix refuse it, and the next build that meets its "
            "targets clears what Greenware wrote there")
    note = _left_note(where, cleared)
    return step + (f". {note}" if note else "")


def _seconds(times: dict, begun: float) -> dict[str, float]:
    """The build's stage times, and its total since `begun`, in seconds to the hundredth."""
    from time import perf_counter

    order = ("program", "functions", "assets", "calibrating", "drawing", "far_levels", "measuring", "pictures",
             "writing")
    return {**{k: round(times[k], 2) for k in order if k in times}, "total": round(perf_counter() - begun, 2)}


def record_warnings(record) -> list[str]:
    """The build's warnings that come from the parts record alone. The measure's summary counts them in its room,
    and cuts them by size, so the build report stays within its size (see greenware.measure.report)."""
    warnings = level_warnings(record) + round_warnings(record) + ring_warnings(record) + material_warnings(record)
    if any(b.name == "level_slide" for b in record.behaviours or ()):
        from greenware.levels.rules import level_count
        if level_count(record) == 1:
            warnings.append("level_slide has no transition. Only level 0 remains. Change the far-level rules "
                            "or leave out behaviour('level_slide').")
    if record.unwrap:
        from greenware.draw.unwrap import shared_texture_warnings

        warnings += shared_texture_warnings(record)
    return warnings


def _round_radius(shape) -> float | None:
    """The radius a shape's round outline is drawn for when its sides follow it; None when it has none."""
    kind, params = shape.kind, shape.params
    if kind == "cylinder" and not params.get("sides"):
        return float(params["radius"])
    if kind == "tube" or (kind == "stem" and params.get("sides") == "round"):
        r = params["radius"]
        return float(max(r)) if isinstance(r, (list, tuple)) else float(r)
    if kind == "sphere" and not params.get("segments"):
        return float(max(params["radii"]))
    if kind == "capsule" and not params.get("sides"):
        return float(params["radius"])
    if kind == "revolve" and not params.get("sides"):
        return float(max(p[0] for p in params["profile"]))
    return None


def helper_warnings(names: list[str]) -> list[str]:
    """Name the author's modules that were imported from outside the program's folder."""
    if not names:
        return []
    one = len(names) == 1
    return [f"{', '.join(names)}: imported from outside the program's folder, so {'it is' if one else 'they are'} not "
            f"in the recipe or the bundle, and a change to {'it' if one else 'them'} goes unnoticed. Keep "
            f"{'a copy' if one else 'copies'} beside the program, or install a fixed version"]


def round_warnings(record) -> list[str]:
    """Each group with a round outline too wide for 256 sides to keep within 0.5 mm of its circle: how far it
    strays."""
    import math

    from greenware.draw.kinds import MAX_SIDES, PROMISE_RADIUS_M, round_stray

    widest: dict[str, float] = {}

    def visit(shape, group: str) -> None:
        r = _round_radius(shape)
        if r is not None and round_stray(r) is not None:
            widest[group] = max(widest.get(group, 0.0), r)
        for o in shape.operands or ():
            visit(o, group)

    for p in record.parts:
        visit(p.shape, p.group)
    def up_to_mm(r: float) -> float:
        """The stray as a bound: rounded up to the micrometre, with room for the 32-bit positions' rounding at
        this radius."""
        return math.ceil((round_stray(r) + r * 2.0 ** -22) * 1e6) / 1000

    return [f"{group}: a round outline of radius {r:.4g} m is drawn with {MAX_SIDES} sides and strays up to "
            f"{up_to_mm(r):.3f} mm from its circle (about {round_stray(r) * 1000:.2g} mm), past the 0.5 mm promise, "
            f"which holds to a radius of {math.floor(PROMISE_RADIUS_M * 100) / 100:.2f} m"
            for group, r in widest.items()]


def ring_warnings(record) -> list[str]:
    """Each group with a revolve that reads as a ring's outline but was closed to the axis: its first and last edges
    run level, straight out from its narrowest radius, so the caps only carry those flat faces on across the hole."""
    found: list[str] = []

    def visit(shape, group: str) -> None:
        points = shape.params.get("profile") if shape.kind == "revolve" else None
        if points and len(points) > 3 and group not in found:
            (r0, z0), (r1, z1), (r2, z2), (r3, z3) = points[0], points[1], points[-2], points[-1]
            inner = min(p[0] for p in points)
            level = abs(z0 - z1) < 1e-9 and abs(z2 - z3) < 1e-9 and r1 > r0 and r2 > r3
            if inner > 1e-9 and abs(r0 - inner) < 1e-9 and abs(r3 - inner) < 1e-9 and abs(z0 - z3) > 1e-9 and level:
                found.append(group)
        for o in shape.operands or ():
            visit(o, group)

    for p in record.parts:
        visit(p.shape, p.group)
    return [f"{group}: this revolve has no hole. Its profile is open, so both ends were capped to the axis. For a ring, "
            "repeat the first point at the end of the profile. For a solid, start and end the profile at r = 0"
            for group in found]


def level_warnings(record) -> list[str]:
    """levels() that gives no far level: nothing is thinned or dropped, so level 1 would draw the same parts.
    Opt in to simplification on hard surfaces. Also report the far
    level that calibration to a cover target left out, with why (M1-13)."""
    from greenware.levels.rules import level_count

    settled = record.levels.calibrated if record.levels is not None else None
    if settled is not None:
        from greenware.author.targets import cover_limit

        notes = [settled.stopped] if settled.stopped else []
        kept = 1 + len(settled.widths)
        for group, r in record.levels.rules.items():  # a stand-in scheduled past where calibration stopped
            start = getattr(r, "show_from", None) or getattr(r, "block", None)
            if start is not None and start >= kept:
                name = "show_from" if hasattr(r, "show_from") else "block"
                ids = [p.id for p in record.parts if p.group == group]
                parts = f"part {ids[0]}" if len(ids) == 1 else f"parts {ids[0]} to {ids[-1]}"
                what = "is never drawn" if name == "show_from" else "never becomes a box"
                notes.append(f"{group} ({parts}) uses {name}({start}), but calibration kept levels 0 to {kept - 1}, so "
                             f"it {what}; give it {name}({kept - 1}) if a stand-in should show at level {kept - 1}, "
                             "or allow a larger cover_by_band" if kept > 1 else
                             f"{group} ({parts}) uses {name}({start}), but calibration kept level 0 only, so it "
                             f"{what}; allow a larger cover_by_band")
        free = [k for k in range(1, 1 + len(settled.widths)) if cover_limit(record.targets, k) is None]
        if free:
            named = (f"far level {free[0]}" if len(free) == 1
                     else f"far levels {', '.join(map(str, free[:-1]))} and {free[-1]}")
            notes.append(f"{named} {'has' if len(free) == 1 else 'have'} no cover target in cover_by_band, so "
                         f"{'it is' if len(free) == 1 else 'they are'} calibrated as near level 0 as the search "
                         "comes but not judged, and never stop the levels; name "
                         f"{'it' if len(free) == 1 else 'them'} in cover_by_band to judge "
                         f"{'it' if len(free) == 1 else 'them'}")
        return notes
    if record.levels is None or level_count(record) > 1:
        return []
    return ["levels(): no group is thinned or dropped, so the asset has one level. Far levels that only draw "
            "kept groups more coarsely come with simplify, which is not built yet into 'keep'. "
            "For full detail alone, omit levels(). For a dense hard surface, give its group simplify(.5)."]


def invalid_record(kind: str, first: dict) -> str:
    """What is wrong with a record, from the first fault its schema found. The place is given only when there is one."""
    # A rule of Greenware's own arrives as "Value error, <its words>": keep its words only.
    own = (first.get("ctx") or {}).get("error")
    said = str(own) if isinstance(own, Exception) else first["msg"]
    where = ".".join(str(x) for x in first["loc"])
    return f"the {kind} record is not valid at {where}: {said}" if where else f"the {kind} record is not valid: {said}"


def _bad_record(first: dict, raw: dict):
    """The refusal of a record that fails its schema, from the first fault found. The next step names a part only when
    the fault is in a part."""
    from greenware.errors import GreenwareError

    loc, message = list(first["loc"]), invalid_record("parts", first)
    step = "change the program as the message says, then build again"
    parts = raw.get("parts")
    if len(loc) > 1 and loc[0] == "parts" and isinstance(loc[1], int) and isinstance(parts, list) and loc[1] < len(parts):
        part = parts[loc[1]] if isinstance(parts[loc[1]], dict) else {}
        named = f"part {part.get('id', loc[1])}" + (f" ({part['group']})" if isinstance(part.get("group"), str) else "")
        step = f"change {named} in the program as the message says, then build again"
    return GreenwareError("BAD_RECORD", message, step)


def material_warnings(record) -> list[str]:
    """Warn when a part uses a material name that is neither a built-in role nor declared with asset.material()."""
    from greenware.bundle.glb import ROLE_LOOK

    authored = set(record.materials or {})
    unknown = [m for m in dict.fromkeys(p.material for p in record.parts) if m not in ROLE_LOOK and m not in authored]
    if not unknown:
        return []
    roles = ", ".join(sorted(ROLE_LOOK))
    return [
        f"material {m!r}: not a built-in role ({roles}) and not declared with asset.material({m!r}, ...); "
        "falling back to default gray"
        for m in unknown
    ]
