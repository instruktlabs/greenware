"""`build(program, extremes=N)`: the program built at the ends of what its declared parameters allow.

The builds, in order: the defaults; then, in PARAMS order, each declared number or whole number alone at its lowest
and its highest, then at the ends of the range it suggests, each other option of a choice, and the other state of a
toggle, with every other value at its default; at most N of them. Colours, seeds and plain values are left out and named; so are the combinations, counted.
Each build runs the program and goes through a normal build's checks (the declaration's refusals, the drawing's
checks, the measures and their targets), and is written as a bundle under `out/<asset>.extremes/<build>/`. A build
that missed a target is written with the failed marker a missed build's folder carries, so check and matrix refuse it.
No revision is kept and no trust is remembered for these builds: they are for looking at, and `out/<asset>/` is never
touched.

The folder holds `extremes.json`, every row in full with the list of files Greenware wrote, and `extremes.png`, one
sheet with a view for each parameter at one scale. The next run verifies the earlier outputs before replacing them.
A folder of that name with no verifiable inventory is refused, untouched. The answer's `ok` is True when every build built and met its targets; when
one did not, `ok` is False and the whole table and sheet still come back (as matrix answers).

The words, the view and the sheet's layout are proposals.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from greenware.ops.sheet import PictureResult

MOST_BUILDS = 32
FOLDER_SUFFIX = ".extremes"
SHEET = "extremes.png"
TABLE = "extremes.json"
TABLE_MARK = "greenware-extremes-2"
SAID_CHARS = 400  # of one message in a row; extremes.json holds each whole
MISSED_SHOWN = 3
CELL_MOST, CELL_LEAST = 320, 96
# A number's builds as the sheet shows them, and the folder name each one ends in.
ENDS = ("lowest", "suggested lowest", "default", "suggested highest", "highest")
LEFT_OUT_KINDS = {"color": "a colour", "seed": "a seed", "plain": "a plain value"}


class ExtremeRow(BaseModel):
    build: str = Field(description="the build's folder name under the answer's folder: default, height-lowest, ...")
    param: str | None = Field(description="the parameter changed from its default; None for the defaults")
    value: Any = Field(default=None, description="the value it was built with")
    at: str = Field(description="default, lowest, highest, suggested lowest, suggested highest, option or other "
                                "state")
    family: str | None = Field(default=None, exclude_if=lambda v: v is None,
                               description="the family the parameter is shared through")
    built: bool = Field(description="whether it drew: a build that missed a target drew, and is marked failed")
    bundle: str | None = Field(description="what it drew, a bundle folder; None if it drew nothing")
    targets_met: int = 0
    targets_missed: list[str] = Field(default_factory=list, description="each missed target's message, with its "
                                                                         "measure")
    triangles: list[int] = Field(default_factory=list, description="by far level")
    draws: list[int] = Field(default_factory=list, description="draw batches by far level")
    warnings: int = 0
    first_warning: str | None = Field(default=None, exclude_if=lambda v: v is None)
    error: dict | None = Field(default=None, exclude_if=lambda v: v is None,
                               description="why it failed or missed a target, naming the parameter and the value: "
                                           "code, message and next")


class ExtremesResult(PictureResult):
    asset: str
    ok: bool = Field(description="True when every build built and met its targets. False otherwise: the rows say "
                                 "which, and the table and sheet still come back")
    builds: list[ExtremeRow]
    not_built: list[str] = Field(default_factory=list, description="builds the cap left out, in the order they "
                                                                     "would have run")
    left_out: list[str] = Field(default_factory=list, description="parameters not varied, and why")
    combinations_left_out: int = Field(0, description="combinations of two or more parameters changed together, "
                                                      "none of which is built")
    folder: str
    table: str = Field(description="every row in full, and the files Greenware wrote in the folder")
    view: str = Field(description="the orthographic scale used in every row of the sheet")
    sheet_size: list[int]
    sheet_cells: list[dict] = Field(description="each cell's build, view and rectangle [x0, y0, x1, y1] on the sheet")
    warnings: list[str] = Field(default_factory=list)
    shown_in_short: list[str] = Field(default_factory=list, exclude_if=lambda v: not v,
                                      description="only when the answer was over its limit: what it shortened. "
                                                  "The table file holds every row and list whole")
    timing_s: dict[str, float] = Field(default_factory=dict)

    def within(self):
        """Keep the answer inside REPORT_CHARS, a build report's limit: first each row's messages and warning to a
        short line, then the lists of builds not made and of what was left out, each to its first few with a count.
        The table file holds everything whole."""
        from greenware.measure.report import REPORT_CHARS, TIMING_CHARS

        def size() -> int:
            return len(self.model_dump_json(exclude={"timing_s"})) + TIMING_CHARS

        if size() <= REPORT_CHARS:
            return self
        short = lambda s: s if len(s) <= 120 else s[:117] + "..."  # noqa: E731
        for row in self.builds:
            row.first_warning = short(row.first_warning) if row.first_warning else None
            row.targets_missed = [short(m) for m in row.targets_missed[:1]] + (
                [f"and {len(row.targets_missed) - 1} more"] if len(row.targets_missed) > 1 else [])
            if row.error:
                row.error = {**row.error, "message": short(row.error["message"]), "next": short(row.error["next"])}
        self.shown_in_short = [f"each row's messages, to 120 characters: {TABLE} holds them whole"]
        for name in ("not_built", "left_out"):
            rows = getattr(self, name)
            if size() > REPORT_CHARS and len(rows) > 5:
                setattr(self, name, rows[:5] + [f"and {len(rows) - 5} more: {TABLE} lists them"])
                self.shown_in_short.append(f"{name}, to its first five")
        return self

    def text(self) -> str:
        made = sum(1 for r in self.builds if r.built and not r.error)
        lines = [f"{self.asset:<10} {len(self.builds)} builds across its parameters, {made} built and met their "
                 f"targets{'' if self.ok else ': NOT ALL'}",
                 f"{'build':<22} {'value':<14} {'built':<6} {'targets':<16} {'triangles':<14} {'draws':<8} warnings"]
        for r in self.builds:
            value = "defaults" if r.param is None else _value_text(r.value)
            targets = (f"{r.targets_met} met" + (f", {len(r.targets_missed)} missed" if r.targets_missed else "")
                       if r.built and (r.targets_met or r.targets_missed) else "none" if r.built else "-")
            lines.append(f"{r.build:<22} {value:<14} {'yes' if r.built else 'NO':<6} {targets:<16} "
                         f"{' / '.join(f'{n:,}' for n in r.triangles) or '-':<14} "
                         f"{' / '.join(map(str, r.draws)) or '-':<8} {r.warnings}"
                         + (f": {r.first_warning}" if r.first_warning else ""))
        for r in self.builds:
            if r.error:
                lines += [f"{'failed':<10} {r.error['message']}", f"{'next':<10} {r.error['next']}"]
        lines += [f"{'not built':<10} {line}" for line in self.not_built]
        lines += [f"{'left out':<10} {line}" for line in self.left_out]
        if self.combinations_left_out:
            lines.append(f"{'left out':<10} {self.combinations_left_out} combinations of two or more parameters "
                         "changed together")
        lines += [f"{'warning':<10} {w}" for w in self.warnings]
        lines += [f"{'view':<10} {self.view}", f"{'sheet':<10} {self.pictures[0] if self.pictures else '-'}",
                  f"{'table':<10} {self.table}", f"{'folder':<10} {self.folder}/"]
        if self.timing_s:
            lines.append(f"{'time':<10} " + "   ".join(f"{k.replace('_', ' ')} {v:.2f} s" for k, v in self.timing_s.items()))
        return "\n".join(lines)


def _value_text(value: Any) -> str:
    from greenware.declare import _shown

    return _shown(value)


def _said(text: str) -> str:
    return text if len(text) <= SAID_CHARS else text[:SAID_CHARS - 3] + "..."


def _refuse(code: str, message: str, next: str):
    from greenware.errors import GreenwareError

    return GreenwareError(code, message, next)


def _check_cap(extremes) -> None:
    if type(extremes) is not int or not 1 <= extremes <= MOST_BUILDS:
        raise _refuse("BAD_ARGUMENT", f"extremes is the most builds to make, a whole number from 1 to {MOST_BUILDS}, "
                      f"not {extremes!r}", f"give extremes a whole number from 1 to {MOST_BUILDS}, such as 12")


def _folder_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)[:40] or "_"


def plan(rows: dict) -> tuple[list[dict], list[str], int]:
    """The builds after the defaults, each with its parameter and value, in PARAMS order; what is left out, in words;
    and how many combinations of two or more changed parameters none of them builds."""
    from greenware.declare import _same, _shown

    builds, left, counts, used = [], [], [], {"default"}

    def add(name: str, at: str, value: Any, suffix: str, row: dict) -> None:
        label = f"{_folder_name(name)}-{suffix}"
        base = label
        count = 1
        while label.casefold() in used:
            count += 1
            label = f"{base}_{count}"
        used.add(label.casefold())
        builds.append({"build": label, "param": name, "value": value, "at": at, "family": row.get("family"),
                       "unit": row.get("unit")})

    for name, row in rows.items():
        kind, default = row.get("kind"), row.get("default")
        before = len(builds)
        if kind in ("number", "whole"):
            for at in ("lowest", "highest"):
                if not _same(row[at], default):
                    add(name, at, row[at], at, row)
            for at, value in zip(("lowest", "highest"), row.get("suggest") or ()):
                if not any(_same(value, other) for other in (default, row["lowest"], row["highest"])):
                    add(name, f"suggested {at}", value, f"suggested-{at}", row)
            if _same(row["lowest"], default) or _same(row["highest"], default):
                left.append(f"{name}: its default, {_shown(default)}, is also its "
                            + ("lowest" if _same(row["lowest"], default) else "highest") + ", built once as the default")
        elif kind == "choice":
            for i, option in enumerate(row["options"], start=1):
                if not _same(option, default):
                    add(name, "option", option, str(i), row)
        elif kind == "toggle":
            add(name, "other state", not default, "on" if not default else "off", row)
        else:
            what = LEFT_OUT_KINDS.get(kind, "a value read as written")
            step = "; declare it to vary it" if kind not in ("color", "seed") else ""
            left.append(f"{name}: {what}, left out{step}")
            continue
        counts.append(len(builds) - before)
    combinations = math.prod(n + 1 for n in counts) - 1 - sum(counts)
    return builds, left, combinations


def _shown_build(b: dict) -> str:
    from greenware.declare import _shown

    unit = f" {b['unit']}" if b.get("unit") else ""
    if b["at"] in ENDS:
        return f"{b['param']} at its {b['at']}, {_shown(b['value'])}{unit}"
    if b["at"] == "option":
        # Valid choices can share their first 60 characters. This is the record of omitted values.
        return f"{b['param']} as {b['value']!r}"
    return f"{b['param']} {_shown(b['value'])}"


def _digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _views(folder: Path, asset: str) -> set[str]:
    """Recognise only the actual images saved by sheet.publish_views, by their content address."""
    from greenware.bundle.storage import relative_file
    from greenware.view.sheets import PICTURES

    prefix = f".greenware-views/{asset}"
    views = relative_file(folder, prefix)
    names = set()
    if views.is_dir():
        for entry in views.iterdir():
            if not re.fullmatch(r"[a-f0-9]{64}", entry.name):
                continue
            sub = relative_file(folder, f"{prefix}/{entry.name}")
            if not sub.is_dir():
                continue
            files = [relative_file(sub, name) for name in PICTURES]
            # A wind-only request and a complete sheet may both be kept here.
            for candidates in (files, files[:2], files[2:]):
                if not all(p.is_file() for p in candidates):
                    continue
                key = hashlib.sha256(b"".join(bytes.fromhex(_digest(p)) for p in candidates)).hexdigest()
                if key == entry.name:
                    names.update(p.relative_to(folder).as_posix() for p in candidates)
                    break
    return names


def _previous(folder: Path, asset: str, files: dict, stack) -> tuple[dict[str, str], list[str]]:
    """No deletion here. Require both an owned path and the content we last published."""
    from greenware.bundle.storage import bundle_session, file_inventory, relative_file
    from greenware.errors import GreenwareError
    from greenware.ops.picture import verified_pictures
    from greenware.ops.paths import shown

    def conflict(why):
        return _refuse("EXTREMES_FOLDER_TAKEN", f"{shown(folder)}: {why}",
                       "keep the old comparison and any edits by giving another out folder, or move them first")

    def lock_rows(roots):
        # Resolve Path first so two spellings of one Windows folder take just one lock.
        paths = {relative_file(folder, r) for r in roots | {n.split("/", 1)[0] for n in files if "/" in n}}
        for path in sorted(paths):
            stack.enter_context(bundle_session(path))

    if not folder.exists() or (folder.is_dir() and not any(folder.iterdir())):
        lock_rows(set())
        return {}, []
    try:
        raw = relative_file(folder, TABLE).read_bytes()
        table = json.loads(raw)
        previous = table["sha256"]
        if (table["greenware"] != TABLE_MARK or table["asset"] != asset or not isinstance(previous, dict)
                or TABLE in previous or table["written"] != sorted([*previous, TABLE])):
            raise ValueError
        roots = {name.partition("/")[0] for name in previous if name != SHEET}
        if not all(re.fullmatch(r"[A-Za-z0-9_-]+", root) for root in roots):
            raise ValueError
        lock_rows(roots)
        for root in roots:
            sub = relative_file(folder, root)
            inventory = f"{asset}.files.json"
            listed, generation = file_inventory(sub, inventory, asset)
            if {n[len(root) + 1:]: sha for n, sha in previous.items() if n.startswith(root + "/")} != {
                    **listed, inventory: generation}:
                raise ValueError
        for name, expected in previous.items():
            member = relative_file(folder, name)
            if not member.is_file() or _digest(member) != expected:
                raise conflict(f"{name} changed since the last comparison")
        previous[TABLE] = hashlib.sha256(raw).hexdigest()
        # Pictures requested between comparisons are outside each bundle's inventory. A copied
        # picture still has a Greenware mark, and an edited camera file can still be valid JSON.
        extra = _views(folder, asset)
        for root in roots:
            sub = relative_file(folder, root)
            for name, digest in verified_pictures(sub, asset).items():
                previous[f"{root}/{name}"] = digest
        for name in extra:
            path = relative_file(folder, name)
            previous[name] = _digest(path)
    except (OSError, KeyError, TypeError, AttributeError, ValueError, GreenwareError) as error:
        if isinstance(error, GreenwareError) and error.code == "EXTREMES_FOLDER_TAKEN":
            raise
        raise conflict("no intact comparison inventory and matching files") from None
    left = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                  if p.is_file() and p.relative_to(folder).as_posix() not in previous)
    return previous, left


def _publish(folder: Path, asset: str, files: dict[str, bytes], table: dict, previous: dict[str, str]) -> None:
    """Commit the comparison as a unit, using the same rollback journal as a normal bundle."""
    from greenware.bundle.storage import publish, relative_file
    from greenware.ops.paths import shown

    table.update(greenware=TABLE_MARK, asset=asset, written=sorted([*files, TABLE]),
                 sha256={name: hashlib.sha256(value).hexdigest() for name, value in files.items()})
    document = (json.dumps(table, indent=1, ensure_ascii=False) + "\n").encode()
    try:
        publish(folder, {**files, TABLE: document}, previous, asset)
    except OSError as e:
        raise _refuse("EXTREMES_FOLDER_LOCKED", f"could not replace {shown(folder)}: {e.strerror or type(e).__name__}",
                      "close files in use or give another out folder, then build again") from None
    # Only prune now-empty generated directories, deepest first.
    old = {p for n in previous.keys() - files.keys() for p in relative_file(folder, n).parents if folder in p.parents}
    for path in sorted(old, key=lambda p: len(p.parts), reverse=True):
        try:
            path.rmdir()
        except OSError:
            pass


def build_extremes(program: str, extremes, *, params: dict | None, out: str, text: str | None, merge: str,
                   trust: bool, begun: float) -> ExtremesResult:
    from time import perf_counter

    from contextlib import ExitStack

    from greenware.bundle.storage import bundle_session, relative_file
    from greenware.errors import GreenwareError
    from greenware.ops.build import run_checked
    from greenware.ops.paths import resolve, shown

    _check_cap(extremes)
    if params is not None:
        raise _refuse("BAD_ARGUMENT", "params and extremes were given together, and these builds start from the "
                      "program's own defaults", "leave params out to build its extremes, or change the defaults in "
                      "the program's PARAMS; params is for a single build")
    first = run_checked(program, None, text, trust=trust, what="build")
    if first.is_scene:
        raise _refuse("BAD_ARGUMENT", f"{first.path.name} is a scene's program, and extremes builds one asset's",
                      "give extremes the program of one asset in the scene")
    rows = (first.parameters or {}).get("params") or {}
    builds, left, combinations = plan(rows)
    if not builds:
        said = "; ".join(left) if left else "its PARAMS declares none"
        raise _refuse("NOTHING_TO_VARY", f"{first.path.name} has no declared number, whole number, choice or toggle "
                      f"to build at its ends: {said}",
                      "declare one in PARAMS, such as \"height\": declare.number(1.78, 1.5, 2.0) after from greenware "
                      "import declare, then build with extremes again")
    asset = first.raw.get("asset")
    from greenware.record.schema import NamePattern

    if not isinstance(asset, str) or not re.fullmatch(NamePattern, asset) or first.path.name != f"{asset}.gw.py":
        raise _refuse("NAME_MISMATCH", f"the asset is named {asset} but the file is {first.path.name}",
                      "give the asset and the program the same name before comparing its parameters")
    folder = relative_file(resolve(out), f"{asset}{FOLDER_SUFFIX}")
    made_now = builds[:extremes - 1]
    skipped = builds[extremes - 1:]
    times = {"program": perf_counter() - begun}
    with bundle_session(folder):
        results, files = [], {}
        for b in [{"build": "default", "param": None, "value": None, "at": "default"}] + made_now:
            results.append(_one(program, b, first, folder, merge, trust, files, times))
        started = perf_counter()
        try:
            sheet, cells, size, view, device = _sheet(asset, results, rows)
        except GreenwareError:
            # On the first run the completed builds are still useful after a drawing failure.
            # Never replace a previous comparison with an incomplete one.
            if not folder.exists() or (folder.is_dir() and not any(folder.iterdir())):
                _publish(folder, asset, files, {"state": "interrupted"}, {})
            raise
        files[SHEET] = sheet
        times["pictures"] = times.get("pictures", 0.0) + perf_counter() - started
        warnings = []
        if skipped:
            advice = (f"Ask for extremes={1 + len(builds)} to make them all" if 1 + len(builds) <= MOST_BUILDS else
                      f"At most {MOST_BUILDS} fit. Build omitted values with params one at a time")
            omitted = "1 build was" if len(skipped) == 1 else f"{len(skipped)} builds were"
            warnings.append(f"{omitted} not made. You requested at most {extremes}. {advice}")
        with ExitStack() as stack:
            # Readers of a row hold its own bundle lock, even if the comparison has a different lock.
            previous, left_there = _previous(folder, asset, files, stack)
            if left_there:
                few = ", ".join(left_there[:5]) + (f" and {len(left_there) - 5} more" if len(left_there) > 5 else "")
                warnings.append(f"{shown(folder)} also holds files Greenware did not write, left there as they were: {few}")
            answer = ExtremesResult(
                device=device, pictures=[shown(folder / SHEET)], asset=asset,
                ok=all(r.built and r.error is None for r, _ in results),
                builds=[r for r, _ in results], not_built=[_shown_build(b) for b in skipped], left_out=left,
                combinations_left_out=combinations, folder=shown(folder), table=shown(folder / TABLE), view=view,
                sheet_size=size, sheet_cells=cells, warnings=warnings)
            whole = {**answer.model_dump(mode="json", exclude={"timing_s"}),
                     "builds": [{k: v for k, v in full.items() if k != "_scene"} for _, full in results]}
            _publish(folder, asset, files, whole, previous)
            answer.within()
    from greenware.ops.build import _seconds

    answer.timing_s = _seconds(times, begun)
    answer._image_bytes = (sheet,)
    return answer


def _one(program: str, b: dict, first, folder: Path, merge: str, trust: bool, files: dict, times: dict):
    """One build of the sweep: its row, and the row in full with what it drew, for the sheet. A refusal is kept in
    the row, naming the parameter and the value, and never stops the rest."""
    from time import perf_counter

    from greenware.declare import family_warnings, suggestion_warnings
    from greenware.errors import GreenwareError
    from greenware.measure.report import build_warnings
    from greenware.ops.build import author_asset, draw_asset, measure_drawn, preview_bundle, run_checked
    from greenware.ops.paths import shown

    where = "with every parameter at its default" if b["param"] is None else f"with {_shown_build(b)}"
    row = {key: b.get(key) for key in ("build", "param", "value", "at", "family")}
    started = perf_counter()
    try:
        ran = first if b["param"] is None else run_checked(
            program, {b["param"]: b["value"]}, None, trust=trust, what="build")
        if ran.text != first.text:
            raise GreenwareError("SOURCE_CHANGED", "the program changed during the comparison", "retry the build")
        made = author_asset(ran, merge)
        record, levels, bundle = draw_asset(made, merge, times)
        scene, measures = measure_drawn(record, bundle)
        targets = [t for t in measures._all_targets if not t["warning"]]
        missed = [t for t in targets if not t["passed"]]
        bundle = preview_bundle(made, record, levels, missed, bundle=bundle)
    except GreenwareError as e:
        times["program"] = times.get("program", 0.0) + perf_counter() - started
        full = ExtremeRow(**row, built=False, bundle=None,
                          error={"code": e.code, "message": f"{where}: {e.message}", "next": e.next})
        short = full.model_copy(update={"error": {**full.error, "message": _said(full.error["message"]),
                                                  "next": _said(full.error["next"])}})
        return short, {**full.model_dump(mode="json"), "_scene": None}
    target = folder / b["build"]
    files.update({f"{b['build']}/{name}": data for name, data in bundle["files"].items()})
    shown_warnings, left = measures._record_warnings
    missed_said = {t["message"] for t in missed}
    warnings = [w for w in build_warnings(measures, shown_warnings, left) + family_warnings(ran.parameters)
                + suggestion_warnings(ran.parameters) if w not in missed_said]
    count = len(warnings) - (1 if left else 0) + left  # the line that counts the record's warnings left out counts them

    error = None
    if missed:
        error = {"code": "TARGET_FAILED",
                 "message": f"{where}: " + "; ".join(t["message"] for t in missed),
                 "next": (f"look at what it drew in {shown(target)}, with picture or measure; then change the program "
                          f"so its targets hold across {b['param'] or 'its parameters'}"
                          + (f"'s range, or narrow that range in its declaration" if b["param"] else "")
                          + ", and build again")}
    full = ExtremeRow(**row, built=True, bundle=shown(target), targets_met=len(targets) - len(missed),
                      targets_missed=[t["message"] for t in missed],
                      triangles=[x["triangles"] for x in bundle["sidecar"]["levels"]],
                      draws=[len(lv.primitives) for lv in levels], warnings=count,
                      first_warning=warnings[0] if warnings else None, error=error)
    short = full.model_copy(update={
        "targets_missed": [_said(m) for m in full.targets_missed[:MISSED_SHOWN]]
        + ([f"and {len(missed) - MISSED_SHOWN} more: {TABLE} lists them"] if len(missed) > MISSED_SHOWN else []),
        "first_warning": _said(full.first_warning) if full.first_warning else None,
        "error": {**error, "message": _said(error["message"]), "next": _said(error["next"])} if error else None})
    return short, {**full.model_dump(mode="json"), "_scene": scene}


# The sheet ---------------------------------------------------------------------------------------------------------

def _cameras(low, high) -> tuple[dict, str]:
    """One centre and one metre scale across all builds. Only the viewing axis changes."""
    import numpy as np

    span = np.maximum(high - low, 1e-4)
    centre = (low + high) / 2
    reach = float(np.linalg.norm(span)) * 2 + 1.0
    tall = float(np.max(span)) * 1.1
    cameras = {}
    for name, back, up in (("front", [0, -1, 0], [0, 0, 1]), ("right", [1, 0, 0], [0, 0, 1]),
                           ("top", [0, 0, 1], [0, 1, 0])):
        cameras[name] = {"eye": (centre + np.array(back) * reach).tolist(),
                         "target": centre.tolist(), "up": up, "ortho_height": tall}
    return cameras, f"orthographic, {tall:.3g} m across each cell, one view per row"


def _most_visible(line, pictures, cameras) -> str:
    """Count silhouette changes regardless of paint. Inside the shape compare the colours.
    Break ties by visible area, then by the fixed front, right, top order."""
    import numpy as np

    base = next((i for i in [0, *line] if i in line and i in pictures), None)
    if base is None:
        return "front"

    def score(name):
        reference = np.asarray(pictures[base][name], dtype=np.int16)
        # These views have a common padded frame, flat background and no ground.
        # Give a newly covered or uncovered pixel the full RGB range. Otherwise
        # a bright canopy can win over a view that shows all the moving supports.
        occupied = np.any(reference != reference[0, 0], axis=2)
        difference = 0
        for i in line:
            if i == base or i not in pictures:
                continue
            sample = np.asarray(pictures[i][name], dtype=np.int16)
            moved = occupied != np.any(sample != sample[0, 0], axis=2)
            delta = np.abs(sample - reference).sum(axis=2)
            difference += int(np.where(moved, 3 * 255, delta).sum())
        return difference, int(occupied.sum())

    return max(cameras, key=score)


def _cells(rows: dict, results) -> list[list[int]]:
    """The sheet's rows of cells, as indices into results: for each varied parameter, its values in order with the
    defaults in their place (a number's from lowest to highest; a choice's options as declared)."""
    by_param: dict[str, list[int]] = {}
    for i, (_, full) in enumerate(results):
        if full["param"] is not None:
            by_param.setdefault(full["param"], []).append(i)
    lines = []
    for name, found in by_param.items():
        row = rows[name]
        kind = row["kind"]
        if kind in ("number", "whole"):
            line = sorted([0, *found], key=lambda i: ENDS.index(results[i][1]["at"]))
        elif kind == "choice":
            from greenware.declare import _same

            ranked = {i: next((n for n, o in enumerate(row["options"]) if _same(o, results[i][1]["value"])), 0)
                      for i in found}
            spot = next((n for n, o in enumerate(row["options"]) if _same(o, row["default"])), 0)
            line = sorted(found + [0], key=lambda i: spot if i == 0 else ranked[i])
        else:  # a toggle: off, then on
            line = [0] + found if row["default"] is False else found + [0]
        lines.append(line)
    return lines


def _label(full: dict, rows: dict) -> str:
    from greenware.declare import _shown

    if full["param"] is None:
        return "defaults"
    row = rows[full["param"]]
    unit = f" {row['unit']}" if row.get("unit") else ""
    text = f"{full['param']} {_shown(full['value'])}{unit}"
    if full["at"] in ENDS:
        text += f", {full['at']}"
    if full.get("error"):
        text += ": missed a target" if full["built"] else ": did not build"
    return text


def _default_label(name: str, rows: dict) -> str:
    from greenware.declare import _shown

    row = rows[name]
    unit = f" {row['unit']}" if row.get("unit") else ""
    return f"{name} {_shown(row['default'])}{unit}, default"


def _words_cell(size, lines: list[str]):
    """A cell that drew nothing: what happened, in words."""
    from PIL import Image, ImageDraw

    from greenware.view import labelled

    image = Image.new("RGB", tuple(size), (58, 46, 46))
    draw = ImageDraw.Draw(image)
    y = 10
    for line in lines:
        for part in labelled.wrapped(line, size[0] - 16):
            draw.text((8, y), part, font=labelled.face_for(part), fill=labelled.TEXT)
            y += labelled.LINE
    return image


def _sheet(asset: str, results, rows: dict):
    """One sheet: a row for each varied parameter, one view per row and one scale. Returns the PNG, each
    cell's build and rectangle, the sheet's size, the view in words and the drawing device."""
    import numpy as np
    from PIL import Image, ImageDraw

    from greenware.view import labelled
    from greenware.view.camera import in_gltf
    from greenware.view.pictures import draw_views

    drawn = [(i, full["_scene"]) for i, (_, full) in enumerate(results) if full["_scene"] is not None]
    if drawn:
        corners = [scene.bounds() for _, scene in drawn]
        low = np.min([c[0] for c in corners], axis=0)
        high = np.max([c[1] for c in corners], axis=0)
    else:
        low, high = np.zeros(3), np.ones(3)
    candidates, said = _cameras(low, high)
    lines = _cells(rows, results) or [[0]]  # only the defaults were built
    columns = max(len(line) for line in lines)
    header = f"{asset}   /   its parameters at their ends   /   look-1   /   {said}"
    labels, order = [], []
    for line in lines:
        name = next((results[i][1]["param"] for i in line if i != 0), None)
        for i in line:
            labels.append(_label(results[i][1], rows) if i != 0 or name is None else _default_label(name, rows))
            order.append(i)
        labels += [""] * (columns - len(line))
        order += [None] * (columns - len(line))
    grid = [len(lines), columns]
    side = CELL_MOST
    while True:
        size = [side, side]
        plan = labelled.layout([size] * len(order), labels, header, grid, decorated=True)
        if plan["size"][0] * plan["size"][1] <= labelled.MAX_SHEET_PIXELS or side <= CELL_LEAST:
            break
        side -= 16
    cameras = {name: {**cam, "size": size} for name, cam in candidates.items()}
    wire = [{"ortho_height": cam["ortho_height"], "size": size, **in_gltf(cam), "ground": False,
             "modern": True} for cam in cameras.values()]
    pictures, device = {}, None
    for i, scene in drawn:
        # One render request per build. Reuse the default's pictures in every row.
        got = draw_views(scene, level=0, views=wire)["views"]
        pictures[i] = {name: Image.frombytes("RGB", tuple(item["size"]), item["rgb"])
                       for name, item in zip(cameras, got)}
        device = device or got[0]["device"]
    axes = [_most_visible(line, pictures, cameras) for line in lines]
    views = [name for name in axes for _ in range(columns)]
    images = []
    for i, view in zip(order, views):
        if i is None:
            images.append(Image.new("RGB", tuple(size), labelled.BACKGROUND))
        elif i in pictures:
            images.append(pictures[i][view])
        else:
            full = results[i][1]
            images.append(_words_cell(size, ["did not build:", full["error"]["code"], full["error"]["message"]]))
    sheet = labelled.compose(images, plan, [cameras[v] for v in views])
    paint = ImageDraw.Draw(sheet)
    cells = []
    for i, view, rectangle, label in zip(order, views, plan["rectangles"], plan["labels"]):
        if i is None:  # no cell here: clear the footer the layout drew under it
            x0, y0, x1, y1 = rectangle
            paint.rectangle([x0, y0, x1, y1 + 6 + len(label) * labelled.LINE + labelled.FOOTER],
                            fill=labelled.BACKGROUND)
        else:
            cells.append({"build": results[i][1]["build"], "rectangle": rectangle, "view": view})
    device = device or {"name": "none", "backend": "nothing drew"}
    return labelled.png(sheet, f"look-1/{asset}/extremes"), cells, plan["size"], said, device
