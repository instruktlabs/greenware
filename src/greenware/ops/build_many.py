"""`build_many`: a list of programs built in one call, where one refusal does not stop the rest.

Experimental: names and results may change between releases.

Each program is built as `build` builds it: the same checks, locks, folders, revision and refusal. The programs run
side by side as a scene's do, in `ops/scene.py`, and everything after that happens here one at a time, in the order
asked. So a run that is stopped leaves every finished bundle whole, and the next run finds those unchanged.

A program is unchanged when building it again would write the files that are already there. That can only be told once
it has run, so an unchanged program still runs. What it saves is the drawing, the measuring, the pictures and the
writing. A scene is always built.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from greenware.ops.table import operation

FOLDER = "programs"
SUFFIX = ".gw.py"
NAMES_CHARS = 6_000  # of each list of names in `not_shown`
# What the report gives up last, first.
KEPT = {"refused": 0, "built": 1, "unchanged": 2}


class ProgramRow(BaseModel):
    program: str
    status: Literal["built", "unchanged", "refused"]
    bundle: str | None = Field(default=None, exclude_if=lambda v: v is None, description="the bundle's folder")
    warnings: int | None = Field(default=None, exclude_if=lambda v: v is None,
                                 description="how many warnings its build gave. Build that program alone to read them. "
                                             "An unchanged program was not drawn, so it has none to count")
    error: dict | None = Field(default=None, exclude_if=lambda v: v is None,
                               description="the refusal a build of it alone gives: code, message and next")


class BuildManyResult(BaseModel):
    ok: bool = Field(description="False when any program was refused. The others are still built")
    built: int
    unchanged: int = Field(description="programs whose bundle already held what a build would write")
    refused: int
    programs: list[ProgramRow] = Field(description="one row for each program, in the order asked")
    not_shown: dict[str, list[str]] = Field(
        default_factory=dict, exclude_if=lambda v: not v,
        description="only when the report was over its limit: the programs whose rows it left out, by status. "
                    "Unchanged rows go first, then built ones")
    timing_s: dict[str, float] = Field(default_factory=dict)

    def _fits(self) -> bool:
        from greenware.measure.report import REPORT_CHARS, TIMING_CHARS

        return len(self.model_dump_json(exclude={"timing_s"})) + TIMING_CHARS <= REPORT_CHARS

    def _show(self, rows: list[ProgramRow], kept: set[int]) -> None:
        from greenware.measure.report import cut_by_size

        self.programs = [row for i, row in enumerate(rows) if i in kept]
        names: dict[str, list[str]] = {}
        for i, row in enumerate(rows):
            if i not in kept:
                names.setdefault(row.status, []).append(Path(row.program).name.removesuffix(SUFFIX))
        self.not_shown = {}
        for status, left in names.items():
            first, more = cut_by_size(left, NAMES_CHARS)
            self.not_shown[status] = first + ([f"and {more} more"] if more else [])

    def within(self) -> BuildManyResult:
        """Keep the answer inside REPORT_CHARS, as a build's is, by leaving out the rows that say least. Each one
        left out is still counted, and named in `not_shown`."""
        if self._fits():
            return self
        rows = self.programs
        order = sorted(range(len(rows)), key=lambda i: (KEPT[rows[i].status], i))
        low, high = 0, len(rows) - 1
        while low < high:
            keep = (low + high + 1) // 2
            self._show(rows, set(order[:keep]))
            low, high = (keep, high) if self._fits() else (low, keep - 1)
        self._show(rows, set(order[:low]))
        return self

    def text(self) -> str:
        lines = [f"{self.built} built, {self.unchanged} unchanged, {self.refused} refused"]
        for row in self.programs:
            line = f"{row.status:<10} {row.program}"
            if row.bundle:
                line += f"   {row.bundle}/"
            if row.warnings:
                line += f"   {row.warnings} warning{'s' if row.warnings > 1 else ''}"
            lines.append(line)
            if row.error:
                lines += [f"{row.error['code']}: {row.error['message']}", f"{'next':<10} {row.error['next']}"]
        lines += [f"{'not shown':<10} {status}: {', '.join(names)}" for status, names in self.not_shown.items()]
        lines += [f"{'time':<10} {name} {seconds:.2f} s" for name, seconds in self.timing_s.items()]
        return "\n".join(lines)


def _in_order(found) -> list[Path]:
    """Programs in one order on every system."""
    return sorted((p for p in found if p.name.endswith(SUFFIX) and p.is_file()), key=lambda p: p.as_posix())


def _matches(item: str) -> list[Path]:
    """The programs one item names: a file, what a folder holds directly, or what a pattern matches. A file that is not
    there is still named, so its own row refuses it as a build does."""
    import glob

    from greenware.errors import GreenwareError
    from greenware.ops.paths import resolve, shown

    path = resolve(item)
    if path.is_dir():
        if found := _in_order(path.iterdir()):
            return found
        raise GreenwareError("NO_PROGRAM", f"no {SUFFIX} program is directly in {shown(path)}",
                             f"give the folder that holds the programs, or a pattern such as {FOLDER}/*/*{SUFFIX}")
    if path.exists() or not glob.has_magic(item):
        return [path]
    if found := _in_order(resolve(p) for p in glob.glob(str(Path(item).expanduser()), recursive=True)):
        return found
    raise GreenwareError("NO_PROGRAM", f"no {SUFFIX} program matches {item!r}",
                         f"check the pattern against the folder you run from. {FOLDER}/*{SUFFIX} names every program "
                         f"directly in {FOLDER}/")


def _asked(programs: list[str] | None, out: str) -> list[Path]:
    """Every program to build, in the order asked. Two that are the same, or that would write one folder, are refused
    before anything runs: the second would replace the first."""
    from greenware.errors import GreenwareError
    from greenware.ops.paths import resolve, shown

    if programs is None and not resolve(FOLDER).is_dir():
        raise GreenwareError("NO_PROGRAM", f"there is no {FOLDER} folder here to build from",
                             f"run it from the workspace's own folder, or name the programs: "
                             f"programs=['{FOLDER}/crate{SUFFIX}'], a folder or a pattern")
    by: dict[Path, str] = {}
    folders: dict[str, Path] = {}
    for item in [FOLDER] if programs is None else programs:
        for path in _matches(item):
            if path in by:
                raise GreenwareError("BAD_ARGUMENT", f"{shown(path)} is asked for twice, by {by[path]!r} and {item!r}",
                                     "name each program once. A folder or a pattern already names every program in it")
            by[path] = item
            # The asset is named as its file is, so the folder it writes is known before it runs.
            name = path.name.removesuffix(SUFFIX).removesuffix(".scene")
            other = folders.setdefault(name.casefold(), path)
            if other != path:
                raise GreenwareError("BAD_ARGUMENT", f"{shown(other)} and {shown(path)} both write "
                                     f"{shown(resolve(out) / name)}",
                                     "build one of them in another call with its own out folder, or rename it and its "
                                     "asset")
    return list(by)


def named(items: list[str] | None) -> bool:
    """Whether every one of these names a program that is there, so that a next step may show them."""
    from greenware.errors import GreenwareError

    try:
        return bool(items) and all(path.is_file() for item in items for path in _matches(item))
    except (GreenwareError, OSError, ValueError):
        return False


def _already_there(made, program: Path, out: str, pictures: bool) -> tuple[Path, list[str]] | None:
    """The folder that already holds what this build would write, and any warning from recording the build; or None, to
    build it. It is judged on the program that has just run and on every byte in the folder, never on file times."""
    import hashlib
    import json

    from greenware.bundle import history
    from greenware.bundle.read import header
    from greenware.bundle.storage import bundle_session, relative_file
    from greenware.errors import GreenwareError
    from greenware.ops import revisions, trust as trusted
    from greenware.ops.paths import resolve
    from greenware.run.remix import origin

    asset, ran = made.record.asset, made.ran
    folder = resolve(out) / asset
    # A received program runs under its own rules, and a module the recipe could not hold may have changed.
    if ran.execution is not None or ran.outside or not folder.is_dir() or folder.with_name(f"{asset}.failed").exists():
        return None
    try:
        with bundle_session(folder) as held:
            found = header(held)
            side, files = found.sidecar, found.inventory
            if side["asset"] != asset or ("sheet.png" in files) != pictures:
                return None
            recipe = json.loads(relative_file(held, side["recipe"]).read_bytes())
            if recipe["id"] != made.recipe["id"]:
                return None
            kept = {}
            for name, digest in files.items():
                data = relative_file(held, name).read_bytes()
                if hashlib.sha256(data).hexdigest() != digest:
                    return None
                if name in made.recipe["files"] or name in (f"{asset}{SUFFIX}", f"{asset}.parts.json",
                                                            f"{asset}.history.json"):
                    kept[name] = data
        # One recipe can still give two records: a program may read the clock, or a file it does not declare.
        stored = json.loads(kept[f"{asset}.parts.json"])
        (stored.get("levels") or {}).pop("calibrated", None)  # only a build writes it, from the rest of the record
        if stored != json.loads(json.dumps(made.record.model_dump(mode="json", exclude_none=True))):
            return None
        text = kept[f"{asset}{SUFFIX}"].decode("utf-8")
        inputs = {name: kept[name] for name in made.recipe["files"]}
        ledger = history.for_program(program, side, folder, origin=origin(text, inputs))
        if ledger != kept.get(f"{asset}.history.json"):
            return None
    except (GreenwareError, OSError, ValueError, KeyError, TypeError, AttributeError):
        return None  # a damaged folder is repaired, or refused, by the build itself
    revisions.store(program, text, made.recipe, inputs, history=ledger)
    return folder, trusted.remember(made.recipe["source"])


@operation("build_many")
def build_many(programs: list[str] | None = None, out: str = "out",
               merge: Literal["material", "group"] = "material", trust: bool = False,
               pictures: bool = True) -> BuildManyResult:
    """Build many programs in one call. One refusal does not stop the rest. Experimental.

    Each program is built as build does it, with its own defaults, in the order asked. Its row says built, unchanged or
    refused, and a refusal has the error and next step that build gives. ok is False when any was refused.

    Args:
        programs: .gw.py files, folders or patterns such as programs/props/*.gw.py. A folder gives the programs directly
                  in it. Every program in programs/ if not given.
        out: the folder the bundles go in, as out/<asset>/.
        merge: material or group, for every program, as build takes it.
        trust: run programs that came with a bundle, once you have read them.
        pictures: draw each review sheet.
    """
    from time import perf_counter

    from greenware.errors import GreenwareError
    from greenware.ops.build import _check_merge, author_asset, build_ran, run_checked
    from greenware.ops.paths import shown
    from greenware.ops.scene import _independent

    begun = perf_counter()
    _check_merge(merge)
    asked = dict(enumerate(_asked(programs, out)))

    def run(_, path):
        started = perf_counter()
        try:
            return started, run_checked(str(path), None, None, trust=trust, what="build")
        except GreenwareError as refused:  # a value, so the programs beside it and after it still run
            return started, refused

    rows = []
    for _, path, (started, ran) in _independent(asked, run, who="build_many", order="one at a time"):
        row = {"program": shown(path)}
        try:
            if isinstance(ran, GreenwareError):
                raise ran
            made = None if ran.is_scene else author_asset(ran, merge)
            if made is not None and (there := _already_there(made, path, out, pictures)):
                row |= {"status": "unchanged", "bundle": shown(there[0]), "warnings": len(there[1]) or None}
            else:
                result = build_ran(ran, str(path), out, merge=merge, trust=trust, pictures=pictures, begun=started,
                                   made=made)
                row |= {"status": "built", "bundle": result.bundle,
                        "warnings": len(result.warnings) + result.warnings_not_shown}
        except GreenwareError as refused:
            row |= {"status": "refused", "error": refused.to_json()["error"]}
        rows.append(ProgramRow(**row))
    count = {status: sum(row.status == status for row in rows) for status in KEPT}
    return BuildManyResult(ok=not count["refused"], **count, programs=rows,
                           timing_s={"total": round(perf_counter() - begun, 2)}).within()
