"""A scene's build: run its program, then each of its assets' programs, and write the scene's record. Nothing is drawn.

It is not an operation: `build` calls it when a program returns a Scene. A scene program only names its assets. Their
programs run here, one process each, by the steps an asset's own build takes: the trust gate, the declared packages,
the record's checks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from greenware.ops.build import Authored, Ran

ASSETS_CHARS = 5000  # of the answer's JSON, for its rows of assets: the rest of them are counted


class SceneAssetReport(BaseModel):
    asset: str
    program: str = Field(description="its program, from the scene's own")
    source: str
    bundle: str = Field(description="its bundle's folder, from the scene's")
    parts: int
    placed: int = Field(description="how many times the scene places it")
    draw_calls: int = Field(default=0, description="one copy's draws, a draw being one material of its full-detail "
                                                   "mesh: the scene draws it `placed` times this")
    triangles: int = Field(default=0, description="one copy's at full detail: stored once in the scene's GLB, and "
                                                  "drawn `placed` times this")


class SceneTotals(BaseModel):
    draw_calls: int = Field(description="every placement's, at full detail")
    triangles: int = Field(description="drawn: every placement's, at full detail")
    triangles_stored: int = Field(description="in the scene's GLB: each distinct asset's once")


def placement_cost(placed: int, draws: int, triangles: int) -> str:
    """Show what a placement adds alongside the totals for this asset variant."""
    return (f"placed {placed:,}   {placed * draws:,} draws   {placed * triangles:,} triangles drawn   "
            f"{triangles:,} stored   {draws:,} draw{'s' if draws != 1 else ''} and "
            f"{triangles:,} triangle{'s' if triangles != 1 else ''} per copy")


class SceneResult(BaseModel):
    scene: str
    bundle_generation: str = Field(default="", exclude_if=lambda value: not value,
                                   description="the scene and every placed asset's exact file inventory")
    fingerprint: str = Field(description="the scene's: its sidecar, which holds each asset's fingerprint and each "
                                         "placement")
    source: str
    recipe_id: str = Field(description="identity of the scene's recorded recipe, its assets' recipes included")
    assets: list[SceneAssetReport] = Field(description="the distinct assets, in the order they are first placed")
    assets_not_shown: int = Field(default=0, exclude_if=lambda v: not v,
                                  description="assets the report left out: every one is in the scene's record")
    placements: int
    totals: SceneTotals
    environment: dict | None = Field(default=None, exclude_if=lambda v: v is None,
                                     description="optional world settings for a game to apply explicitly")
    targets: dict[str, Any] | None = Field(default=None, exclude_if=lambda v: v is None,
                                           description="what the scene may draw, as the program gives it")
    targets_checked: list[dict] = Field(
        default_factory=list, exclude_if=lambda v: not v,
        description="each scene target against the totals: name, found, limit, passed, warning (a miss only warns) "
                    "and message. A target missed and not a warning fails the build instead")
    bundle: str = Field(description="the scene's folder")
    files: list[str] = Field(description="the scene's own files in its folder. The folder also holds every file its "
                                         "program reads, and each asset's bundle under assets/")
    warnings: list[str] = Field(default_factory=list)
    warnings_not_shown: int = Field(default=0, exclude_if=lambda v: not v,
                                    description="warnings the report left out for its size")
    timing_s: dict[str, float] = Field(
        default_factory=dict,
        description="how long this build took, in seconds, by stage: program (the scene's own), assets (running, "
                    "drawing and measuring each asset), writing (the bundles and the revision), and total. Times "
                    "differ from run to run, so they are in no fingerprint, recipe or revision")

    def within(self):
        """Keep the answer within REPORT_CHARS, as a build's is (MS-15): its rows of assets at ASSETS_CHARS and its
        warnings at the build's WARNINGS_CHARS, each with a count of what was left out. The rest is of fixed size."""
        from greenware.measure.report import WARNINGS_CHARS, cut_by_size

        _, left = cut_by_size([row.model_dump() for row in self.assets], ASSETS_CHARS)
        self.assets, self.assets_not_shown = self.assets[:len(self.assets) - left], self.assets_not_shown + left
        self.warnings, left = cut_by_size(self.warnings, WARNINGS_CHARS)
        self.warnings_not_shown += left
        return self

    def text(self) -> str:
        count = len(self.assets) + self.assets_not_shown
        lines = [f"{self.scene:<10} scene   fingerprint {self.fingerprint[:4]}..   source {self.source[:4]}..   "
                 f"{count} asset{'s' if count != 1 else ''} in {self.placements:,} "
                 f"placement{'s' if self.placements != 1 else ''}",
                 f"{'totals':<10} {self.totals.draw_calls:,} draws   {self.totals.triangles:,} triangles drawn   "
                 f"{self.totals.triangles_stored:,} stored"]
        lines += [f"{'asset':<10} {a.asset}   {a.parts} parts   {placement_cost(a.placed, a.draw_calls, a.triangles)}   "
                  f"source {a.source[:4]}..   "
                  f"{a.program}   {a.bundle}/" for a in self.assets]
        if self.assets_not_shown:
            lines.append(f"{'':<10} and {self.assets_not_shown} more, in the scene's record")
        if self.environment:
            lines.append("world      optional sky, sun" + (" and mist" if "fog" in self.environment else ""))
        if self.targets:
            given = ", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in self.targets.items() if k != "warn")
            checked = "; ".join(f"{row['message']}: {'met' if row['passed'] else 'missed, a warning'}"
                                for row in self.targets_checked)
            lines.append(f"{'targets':<10} {given}" + (f": {checked}" if checked else ""))
        lines += [f"{'file':<10} {self.bundle}/{name}" for name in self.files]
        lines += [f"{'warning':<10} {w}" for w in self.warnings]
        if self.warnings_not_shown:
            lines.append(f"{'':<10} and {self.warnings_not_shown} more warnings")
        if self.timing_s:
            lines.append(f"{'time':<10} " + "   ".join(f"{k.replace('_', ' ')} {v:.2f} s" for k, v in self.timing_s.items()))
        return "\n".join(lines)


@dataclass(frozen=True)
class SceneRun:
    """A scene and its assets, run and checked. What drawing it and packing it will need is all here."""

    record: object  # record.scene.SceneRecord
    recipe: dict
    files: dict[str, bytes]  # every file the recipe lists, by its path from the scene's program
    covered: dict[str, bytes]  # those the scene's source id covers
    assets: list[Authored]  # one for each of the record's assets, in its order
    unplaced: list[str]  # the programs the scene names and never places
    origin: dict | None = None
    received: bool = False
    isolated: bool = False


def as_values(value):
    """Parameters as values, for telling a scene's assets apart: a whole number is the same as its float (1 and 1.0),
    and -0.0 the same as 0.0; True and False are not numbers; a tuple is already a list, as JSON holds it. Two
    placements of one program are one asset when their parameters, with its PARAMS applied, are equal so."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return float(value) + 0.0 if float(value) == value else value
    if isinstance(value, float):
        return value + 0.0
    if isinstance(value, dict):
        return {k: as_values(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_values(v) for v in value]
    return value


def _bad_scene(first: dict):
    """The refusal of a scene that fails its schema, from the first fault found."""
    from greenware.errors import GreenwareError
    from greenware.ops.build import invalid_record

    loc, step = first["loc"], "change the scene program as the message says, then build again"
    if len(loc) > 1 and loc[0] == "placements" and isinstance(loc[1], int):
        step = f"change placement {loc[1]}, counted from 0, in the scene program as the message says, then build again"
    return GreenwareError("BAD_RECORD", invalid_record("scene", first), step)


def _asset_path(folder: Path, name: str) -> Path:
    """The file of an asset the scene names, confined as a bundle's member is: no link, and one spelling everywhere."""
    from greenware.bundle.storage import relative_file
    from greenware.errors import GreenwareError
    from greenware.ops.paths import shown

    try:
        path = relative_file(folder, name)
    except GreenwareError as e:
        if "link" in e.message:
            raise GreenwareError("BAD_SCENE_ASSET", f"the scene cannot place {name!r}: its path goes through a link",
                                 "keep the asset's program as a plain file beside or below the scene's own program") from None
        raise GreenwareError("BAD_SCENE_ASSET", f"the scene cannot place {name!r}: a bundle holds no file of that name, "
                             "which Windows refuses or which is in a folder named matrix",
                             "rename that file or folder, and name it so in scene.asset()") from None
    if not path.is_file():
        raise GreenwareError("NO_PROGRAM", f"the scene names {name!r}, and there is no program at {shown(path)}",
                             "correct the path in scene.asset(), which starts from the scene's own folder, or write "
                             "that program")
    # On case-insensitive APFS, resolve() keeps the caller's spelling. Compare each
    # component with the directory entries, including the folders above the file.
    parent = folder
    for part in name.split("/"):
        try:
            names = {entry.name for entry in parent.iterdir()}
        except OSError as exc:
            raise GreenwareError("NO_PROGRAM", f"cannot verify the spelling of {name!r}: {exc}",
                                 "make the scene's program folders readable") from None
        if part not in names:
            matches = [entry for entry in names if entry.casefold() == part.casefold()]
            step = (f"write {matches[0]!r} instead of {part!r} in scene.asset()" if len(matches) == 1 else
                    "use the exact spelling of each folder and file in scene.asset()")
            raise GreenwareError("NO_PROGRAM", f"the scene names {name!r}, but {part!r} is not listed", step)
        parent /= part
    return path


def _in_scene(error, program: str, shared: dict):
    """An asset's own refusal, with the asset named, and a shared value its PARAMS lack told from a placement's."""
    from greenware.errors import GreenwareError

    if error.code != "UNKNOWN_PARAM":
        own = error.message.startswith(program.rpartition("/")[2])  # it names the file already
        return GreenwareError(error.code, error.message if own else f"{program}: {error.message}",
                              error.next or "change that asset's program as the message says, then build again")
    unknown = error.message.removeprefix("unknown parameters: ").split(", ")
    lacking = [name for name in shared if name in unknown]
    if not lacking:
        return GreenwareError("UNKNOWN_PARAM", f"the scene places {program} with parameters its PARAMS does not have: "
                              f"{', '.join(unknown)}", "in place(), give only names that program's PARAMS has")
    from greenware.ops.table import _shown

    values = ", ".join(f"{name}={_shown(shared[name])}" for name in lacking)
    return GreenwareError("UNKNOWN_PARAM", f"the scene shares {values} with every asset, and {program} does not "
                          f"take {'it' if len(lacking) == 1 else 'them'}",
                          f"add {', '.join(lacking)} to the PARAMS of {program}, or take "
                          f"{'it' if len(lacking) == 1 else 'them'} out of scene.shared()")


def _independent(asked, run, *, who="A scene", order="first-placement order"):
    """Run only this batch. Return in placement order and stop before launching more on an error. `build_many` runs
    its programs here too, in the order given."""
    import os

    jobs = os.environ.get("GREENWARE_SCENE_JOBS", "1")
    if jobs not in {"1", "2", "3", "4"}:
        from greenware.errors import GreenwareError

        raise GreenwareError("BAD_ARGUMENT", f"{who} can run one to four asset programs at a time.",
                             f"Unset GREENWARE_SCENE_JOBS to use {order}, or give an integer from 1 to 4.")
    if jobs == "1" or len(asked) == 1:
        for key, values in asked.items():
            yield key, values, run(key, values)
        return
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    from itertools import islice

    # The work runs in independent Python processes. The threads only coordinate those processes.
    # Keep the window bounded on 3.11 too, where executor.map would submit every variant up front.
    entries = iter(asked.items())
    with ThreadPoolExecutor(max_workers=int(jobs)) as workers:
        while batch := list(islice(entries, int(jobs))):
            pending = [workers.submit(copy_context().run, run, key, values) for key, values in batch]
            for (key, values), future in zip(batch, pending):
                yield key, values, future.result()


def run_scene(ran: Ran, *, trust: bool, what: str = "build") -> SceneRun:
    """Check what a scene program returned, then run each asset it places, as far as its validated record."""
    from pydantic import ValidationError

    from greenware.bundle.ids import canonical_json, normalise_text
    from greenware.errors import GreenwareError
    from greenware.ops.build import author_asset, run_checked
    from greenware.ops.trust import require_assets
    from greenware.record.limits import LIMITS
    from greenware.record.scene import ScenePlan, SceneRecord
    from greenware.run.recipe import scene_recipe

    own, inputs = ran.recipe()
    try:
        plan = ScenePlan.model_validate(ran.raw)
    except ValidationError as e:
        raise _bad_scene(e.errors()[0]) from None
    expected = f"{plan.scene}.scene.gw.py"
    if ran.path.name != expected:
        raise GreenwareError("NAME_MISMATCH", f"the scene is named {plan.scene} but the file is {ran.path.name}",
                             f"name the file {expected}, or the scene after the file")

    # Every program placed is found, and let run, before any of them runs. One never placed is left out of it all.
    placed = dict.fromkeys(p.asset for p in plan.placements)
    paths = {i: _asset_path(ran.path.parent, plan.assets[i]) for i in placed}
    if ran.execution is None:
        require_assets(list(paths.values()), trust, what)
    asked: dict[tuple[int, bytes], dict] = {}  # each program, with each set of values given it: the values
    keys = []  # of `asked`, one for each placement
    for p in plan.placements:
        values = {**plan.shared, **p.params}
        keys.append((p.asset, canonical_json(as_values(values))))
        asked.setdefault(keys[-1], values)
    if len(asked) > LIMITS["scene_assets"]:
        raise GreenwareError("BAD_RECORD", f"the scene places {len(asked)} different assets, each program with other "
                             f"parameters being another, and at most {LIMITS['scene_assets']} fit",
                             "place fewer programs, or give them fewer different params")

    runs: dict[tuple[str, str], Authored] = {}  # each program with each source id it gave
    made: dict[str, tuple[str, Authored]] = {}  # by source id, in the order they are first placed, with its program
    sources = {}
    alike: dict[tuple[str, bytes], str] = {}  # each program with its parameters as values, once its PARAMS are applied

    def run(key, values):
        program, path = plan.assets[key[0]], paths[key[0]]
        try:
            return run_checked(str(path), values, None, trust=trust, what=what, execution=ran.execution)
        except GreenwareError as e:
            if e.code == "UNTRUSTED_PROGRAM":
                require_assets(list(paths.values()), trust, what)
            raise _in_scene(e, program, plan.shared) from None

    # Different programs can produce the same source. Their geometry may be
    # shared, but every execution matters for the scene's provenance.
    received = ran.execution is not None
    isolated = received and ran.execution.isolated
    for key, values, result in _independent(asked, run):
        if result.execution is not None:
            received = True
            isolated = isolated or result.execution.isolated
        program = plan.assets[key[0]]
        try:
            one = author_asset(result)
            if one.record.damage_states():
                raise GreenwareError("BAD_RECORD", "a scene would show every damage state at once",
                                     "in the placed program, build only one state's parts and omit damage=. "
                                     "For switching, import the individual asset directly into the game")
        except GreenwareError as e:
            raise _in_scene(e, program, plan.shared) from None
        same = alike.setdefault((program, canonical_json(as_values(one.record.params))), one.record.source)
        sources[key] = same
        if same != one.record.source:  # the asset already made, with values written another way: 1 for 1.0
            continue
        runs.setdefault((program, one.record.source), one)
        made.setdefault(one.record.source, (program, one))

    programs = []
    for (program, _), one in runs.items():
        data = one.ran.path.read_bytes()
        if normalise_text(data.decode("utf-8", errors="replace")) != one.ran.text:
            raise GreenwareError("SOURCE_CHANGED", f"{program} changed during the build", "retry the build")
        programs.append((program, data, one.recipe, one.inputs))
    recipe, files, covered = scene_recipe(own, inputs, ran.text, programs)
    body = {
        "greenware": "scene-1", "scene": plan.scene, "source": recipe["source"], "params": plan.params,
        "frame": {"units": "m", "up": "+z", "front": "-y"}, "shared": plan.shared,
        "assets": [{"asset": one.record.asset, "program": program, "params": one.record.params, "source": source}
                   for source, (program, one) in made.items()],
        "placements": [{"asset": list(made).index(sources[key]), "at": p.at, "turn": p.turn,
                        **({"key": p.key} if p.key is not None else {})}
                       for p, key in zip(plan.placements, keys)],
    }
    if plan.targets is not None:
        body["targets"] = plan.targets.model_dump(exclude_none=True)
    if plan.environment is not None:
        body["environment"] = plan.environment.model_dump(exclude_none=True)
    try:
        record = SceneRecord.model_validate(body)
    except ValidationError as e:
        raise _bad_scene(e.errors()[0]) from None
    from greenware.run.remix import origin
    return SceneRun(record, recipe, files, covered, [one for _, one in made.values()],
                    [name for i, name in enumerate(plan.assets) if i not in placed], origin(ran.text, inputs),
                    received=received, isolated=isolated)


def record_bytes(record) -> bytes:
    """The scene record as its file holds it: what was not given is left out, and a parameter of None is kept."""
    from greenware.bundle.write import _json_bytes

    return _json_bytes(record.model_dump(mode="json", exclude_unset=True))


@dataclass(frozen=True)
class _Drawn:
    """One distinct asset of the scene, drawn and packed as its own bundle, with where that bundle goes."""

    program: str
    folder: str  # from the scene's folder: assets/<asset>
    bundle: dict  # bundle.write.make_bundle's
    draw_calls: int  # of level 0, each copy
    triangles: int
    bounds: dict  # rest bounds in author metres, before placement
    notes: tuple = ()  # this variant's warnings, independent of its placement count


def _draw(run: SceneRun, shared: dict, out_dir: Path) -> list[_Drawn]:
    """Each distinct asset drawn once, packed as its own bundle, and held to its own targets as its build is. No
    sheets are drawn: each asset's own build draws them. A failure names the asset."""
    from greenware.bundle.scene import asset_folders
    from greenware.errors import GreenwareError
    from greenware.measure.report import build_warnings
    from greenware.levels.showing import far_level_notes
    from greenware.ops.build import draw_asset, measure_drawn

    out = []
    folders = asset_folders([row.asset for row in run.record.assets])
    for row, one, folder in zip(run.record.assets, run.assets, folders):
        try:
            record, levels, bundle = draw_asset(one)
            side = bundle["sidecar"]
            _, measures = measure_drawn(record, bundle)
            missed = [r["message"] for r in measures._all_targets if not r["passed"] and not r["warning"]]
            if missed:
                import ast
                import json

                from greenware.ops.paths import shown

                # Include the placement's actual values, including shared inputs and overrides.
                params = json.dumps(row.params, ensure_ascii=False, sort_keys=True)
                try:
                    if ast.literal_eval(params) != row.params:
                        params = repr(row.params)
                except (ValueError, SyntaxError):  # true, false and null are not Python literals
                    params = repr(row.params)
                raise GreenwareError("TARGET_FAILED", "; ".join(missed) + "; the scene's folder is as it was",
                                     "keep the targets, revise that asset's geometry, then build the scene "
                                     f"again. To see the miss, build {row.program} on its own in Python with "
                                     f"greenware.build(program={shown(one.ran.path)!r}, params={params}, out={shown(out_dir)!r}). "
                                     f"Look in {shown(out_dir / f'{row.asset}.failed')}/")
        except GreenwareError as e:
            raise _in_scene(e, row.program, shared) from None
        box = measures.levels[0]["bounds_m"]
        notes = far_level_notes(record, [lv.sizes for lv in levels], side,
                                max(hi - lo for lo, hi in zip(box["min"], box["max"])))
        out.append(_Drawn(row.program, folder, bundle, len(levels[0].primitives), side["levels"][0]["triangles"], box,
                          tuple(build_warnings(measures, *measures._record_warnings) + notes)))
    return out


def scene_sidecar(run: SceneRun, drawn: list[_Drawn], nodes: list[tuple[int, int | None, dict]]) -> dict:
    """The scene's sidecar: each asset with its bundle, source id, fingerprint and what one copy draws; each placement
    with its node in the scene's GLB, the one that places it, and for a skinned asset `mesh_node`, the node at the
    scene's root that holds its mesh and skin, and for a slotted one `slots`, each swap slot's node; and the totals. What differs by machine or hour (a bundle's generation, a recipe,
    a time) is left out. Its fingerprint is filled in last."""
    from collections import Counter

    from greenware.bundle.scene import glb_name, inventory_name, program_name, record_name, scene_fingerprint

    record = run.record
    placed = Counter(p.asset for p in record.placements)
    side = {
        "greenware": "scene-sidecar-1", "scene": record.scene, "fingerprint": "", "source": record.source,
        "frame": record.frame.model_dump(mode="json"), "glb": glb_name(record.scene),
        "record": record_name(record.scene), "files": inventory_name(record.scene),
        "program": program_name(record.scene),
        "assets": [{"asset": row.asset, "program": row.program, "params": row.params, "source": row.source,
                    "fingerprint": d.bundle["sidecar"]["fingerprint"], "bundle": d.folder,
                    "parts": len(one.record.parts), "placed": placed[i], "draw_calls": d.draw_calls,
                    "triangles": d.triangles,
                    # MS-16: the families it took, with the values it was built with, as its own sidecar has them
                    **({"families": one.ran.parameters["families"]}
                       if one.ran.parameters and one.ran.parameters.get("families") else {})}
                   for i, (row, one, d) in enumerate(zip(record.assets, run.assets, drawn))],
        "placements": [{"asset": p.asset, "at": list(p.at), "turn": list(p.turn), "node": node,
                        **({"key": p.key} if p.key is not None else {}),
                        **({"mesh_node": holder} if holder is not None else {}),
                        **({"slots": slots} if slots else {})}  # M1-51, a proposal: each swap slot's node
                       for p, (node, holder, slots) in zip(record.placements, nodes)],
        "totals": {"draw_calls": sum(drawn[p.asset].draw_calls for p in record.placements),
                   "triangles": sum(drawn[p.asset].triangles for p in record.placements),
                   "triangles_stored": sum(d.triangles for d in drawn)},
    }
    if record.targets is not None:
        side["targets"] = record.targets.model_dump(exclude_none=True)
    if record.environment is not None:
        side["environment"] = record.environment.model_dump(mode="json", exclude_none=True)
    if run.origin:
        from greenware.run.remix import parents

        side["remixed_from"] = parents(run.origin, record.scene)
    side["fingerprint"] = scene_fingerprint(side)
    return side


SHARES_SHOWN = 5  # of the assets a missed target names with their share, the largest: the rest are counted


def scene_targets(side: dict) -> list[dict]:
    """Each of the scene's targets against its sidecar's totals, as an asset's targets are rows: name, found, limit,
    passed, warning and message. A draw is one material of one copy's full-detail mesh, every placement counted, as
    the totals count them."""
    given = side.get("targets") or {}
    rows = []
    for name, what in (("draw_calls", "times"), ("triangles", "triangles")):
        if name not in given:
            continue
        found, limit = side["totals"][name], given[name]
        rows.append({"name": name, "found": found, "limit": limit, "passed": found <= limit,
                     "warning": name in given.get("warn", []),
                     "message": f"the scene draws {found:,} {what} at full detail, at most {limit:,}"})
    return rows


def missed_target(row: dict, side: dict) -> str:
    """A missed target in words, with each asset's share of it, largest first."""
    what = "times" if row["name"] == "draw_calls" else "triangles"
    shares = sorted(((a["placed"] * a[row["name"]], a) for a in side["assets"]), key=lambda pair: -pair[0])
    named = [f"{a['asset']} {a['placed']:,} x {a[row['name']]:,} = {n:,}" for n, a in shares[:SHARES_SHOWN]]
    more = f" and {len(shares) - SHARES_SHOWN} more assets" if len(shares) > SHARES_SHOWN else ""
    return (f"{row['name']}: the scene draws {row['found']:,} {what} at full detail, and its target is at most "
            f"{row['limit']:,}" + (" (a warning, as scene.targets marks it)" if row["warning"] else "")
            + f": {', '.join(named)}{more}")


def _held_to_targets(side: dict) -> list[dict]:
    """The scene's targets checked before anything is written: a miss that is not a warning fails the build, with
    each asset's share of it, and the folder is left as it was. Nothing is kept of the miss: what it counts is in
    the refusal, and each asset can be built and looked at on its own."""
    from greenware.errors import GreenwareError

    rows = scene_targets(side)
    missed = [row for row in rows if not row["passed"] and not row["warning"]]
    if missed:
        raised = ", ".join(f"{row['name']}={row['found']}" for row in missed)
        raise GreenwareError(
            "TARGET_FAILED", "; ".join(missed_target(row, side) for row in missed) + "; the scene's folder is as it was",
            "Keep the existing limits. Reduce the cost of repeated assets or report the shortfall to the owner. "
            f"Only with the owner's approval, change the relevant limits to scene.targets({raised}) "
            "or switch to a warning. Preserve other targets.")
    return rows


def scene_files(ran: Ran, run: SceneRun, drawn: list[_Drawn]) -> tuple[dict[str, bytes], dict]:
    """The scene's own files, by name in its folder: its GLB, sidecar, record, program and file inventory, and every
    file its recipe lists at its path from the program, so the folder builds the scene again. Returns them and the
    sidecar."""
    import hashlib

    from greenware.bundle.scene import glb_name, inventory_name, products, program_name, record_name, scene_glb, \
        sidecar_name
    from greenware.bundle.write import _json_bytes
    from greenware.errors import GreenwareError

    record = run.record
    scene = record.scene
    ours = {name.casefold() for name in products(scene)}
    held = {d.folder.casefold() for d in drawn}
    for name in run.files:
        parts = name.casefold().split("/")
        if name.casefold() in ours or "/".join(parts[:2]) in held:
            raise GreenwareError("BUNDLE_FILE_CONFLICT", f"the scene's program reads {name}, and the scene's bundle "
                                 "keeps a file of its own at that path",
                                 "rename that file or folder beside the scene's program, then build again")
    level0 = [d.bundle["files"][d.bundle["sidecar"]["levels"][0]["file"]] for d in drawn]
    names = [p.key or f"{record.assets[p.asset].asset}.{i}" for i, p in enumerate(record.placements)]
    try:
        atlases = [set(d.bundle["sidecar"].get("atlases", {})) for d in drawn]
        nodes, pack = scene_glb(scene, level0, [(p.asset, p.at, p.turn) for p in record.placements], names,
                                atlases=atlases)
    except ValueError as e:
        raise GreenwareError("BAD_GLB", str(e), "build that asset on its own and report the fault") from None
    side = scene_sidecar(run, drawn, nodes)
    side_bytes = _json_bytes(side)
    files = {sidecar_name(scene): side_bytes,
             glb_name(scene): pack({"greenware": {"sidecar": sidecar_name(scene),
                                                  "sha256": hashlib.sha256(side_bytes).hexdigest()}}),
             record_name(scene): record_bytes(record),
             program_name(scene): ran.text.encode("utf-8"),
             **dict(sorted(run.files.items()))}
    files[inventory_name(scene)] = _json_bytes({
        "greenware": "scene-files-1", "scene": scene,
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}})
    return files, side


def _previous(folder: Path, scene: str, keep: set[str]) -> tuple[dict[str, str], list[str]]:
    """What the last build wrote, by name and digest: what this one may replace or take away. The scene's own files are
    in its inventory; each asset's are in its bundle's own, which the last sidecar names. Of an asset's folder this
    build no longer places (`keep` holds the folders it does, casefolded), only a file still as it was written is
    taken away. A record with no inventory beside it is an earlier build's, which wrote only that. Returns them, and
    the folders no longer placed."""
    import hashlib
    import json

    from greenware.bundle.scene import asset_paths, inventory_name, record_name, sidecar_name
    from greenware.bundle.storage import file_inventory, relative_file
    from greenware.errors import GreenwareError

    def digest(path: Path) -> str | None:
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None

    written: dict[str, str] = {}
    try:
        inventory = relative_file(folder, inventory_name(scene))
        doc = json.loads(inventory.read_bytes())
        if doc["greenware"] == "scene-files-1" and doc["scene"] == scene and isinstance(doc["files"], dict):
            written = {**doc["files"], inventory_name(scene): digest(inventory)}
    except (OSError, ValueError, KeyError, TypeError):
        if (found := digest(relative_file(folder, record_name(scene)))) is not None:
            written = {record_name(scene): found}
    gone = []
    try:
        rows = json.loads(relative_file(folder, sidecar_name(scene)).read_bytes())["assets"]
        bundles = [(row["bundle"], row["asset"], path) for row, path in zip(rows, asset_paths(folder, rows))]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        bundles = []
    except GreenwareError as error:
        raise GreenwareError("BAD_BUNDLE", error.message, "give another out folder and build the scene again") from None
    for bundle, asset, path in bundles:
        own = f"{asset}.files.json"
        try:
            listed, generation = file_inventory(path, own, asset)
        except GreenwareError:
            continue
        placed = bundle.casefold() in keep
        if not placed:
            gone.append(bundle)
        for name, sha in {**listed, own: generation}.items():
            if placed or digest(relative_file(path, name)) == sha:
                written[f"{bundle}/{name}"] = sha
    return {name: sha for name, sha in written.items() if sha is not None}, gone


_IN_THE_WAY = "close that file if it is in use, move anything else in its place, or give another out folder, and build again"


def _retained(folder: Path, written: dict[str, bytes]) -> dict[str, list[str]]:
    """Describe what is still there, including on a second build without the asset.

    Only the old inventory can grant permission to remove a file. This scan merely
    lists top-level entries. Never follow a link into someone's other project.
    """
    assets = folder / "assets"
    owned = {"/".join(name.split("/")[:2]).casefold() for name in written}
    kept = {}
    try:
        if not assets.is_dir() or assets.resolve() != assets:
            return kept
        directories = sorted(assets.iterdir())
    except (OSError, RuntimeError):
        return kept
    for path in directories:
        name = path.relative_to(folder).as_posix()
        if name.casefold() in owned:
            continue
        try:
            if not path.is_dir() or path.resolve() != path:
                continue
            entries = sorted(entry.relative_to(folder).as_posix() for entry in path.iterdir())
        except (OSError, RuntimeError):
            # A directory we cannot inspect should never turn a successful publish into a refusal.
            entries = [name + "/"]
        if entries:
            kept[name] = entries
    return kept


def _write(folder: Path, scene: str, files: dict[str, bytes], drawn: list[_Drawn], refresh=None) -> dict[str, list[str]]:
    """The scene's own files and each asset's bundle, under assets/, published as one: the build lands whole, or the
    folder keeps the last build as it was. An asset's folder this build no longer places loses what Greenware wrote
    there, and keeps anything else; left empty, it goes. Returns what was kept in each such folder, by its path from
    the scene's folder."""
    import json

    from greenware.bundle.history import protect_destination
    from greenware.bundle.scene import products, record_name, sidecar_name
    from greenware.bundle.storage import bundle_session, publish
    from greenware.errors import GreenwareError
    from greenware.ops.paths import shown

    whole = dict(files)
    for d in drawn:
        whole.update({f"{d.folder}/{name}": data for name, data in d.bundle["files"].items()})
    with bundle_session(folder) as folder:
        if refresh:
            from greenware.ops.scene_ops import _read
            current = _read(folder, scene)
            if current.changed or current.generation != refresh[1]:
                raise GreenwareError("REVIEW_CHANGED", "The delivered scene changed during the input refresh.",
                                     "Review the current bundle and retry the build.")
        protect_destination(folder, sidecar_name(scene), json.loads(files[sidecar_name(scene)]))
        if (folder / f"{scene}.gw.json").exists():
            raise GreenwareError("BUNDLE_FILE_CONFLICT", f"{shown(folder)} holds the bundle of an asset named {scene}",
                                 "give the scene another name, or another out folder")
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            raise GreenwareError("BUNDLE_WRITE_FAILED", "could not write the scene's record at "
                                 f"{shown(folder / record_name(scene))}", _IN_THE_WAY) from None
        for name in products(scene):
            if (folder / name).exists() and not (folder / name).is_file():
                raise GreenwareError("BUNDLE_WRITE_FAILED", f"could not write the scene's {name} at "
                                     f"{shown(folder / name)}: something else is in its place", _IN_THE_WAY)
        previous, gone = _previous(folder, scene, {d.folder.casefold() for d in drawn})
        try:
            publish(folder, whole, previous, scene)
        except OSError:
            raise GreenwareError("BUNDLE_WRITE_FAILED", f"could not write the scene at {shown(folder)}: a file there "
                                 "could not be replaced, and the scene's last build is as it was", _IN_THE_WAY) from None
        except GreenwareError as e:
            raise _not_ours(e) from None
        for bundle in gone:
            try:
                (folder / bundle).rmdir()  # only when nothing is left in it
            except OSError:
                pass
        return _retained(folder, whole)


def _not_ours(e):
    from greenware.errors import GreenwareError

    return GreenwareError(e.code, f"the scene's folder: {e.message}",
                          "move that file out of the scene's folder, or give another out folder, and build again")


def asset_row(a: dict) -> dict:
    """An asset's row of the answer from its row of the sidecar: one copy's draws and triangles, as the sidecar has
    them, so the scene draws each `placed` times."""
    return {"asset": a["asset"], "program": a["program"], "source": a["source"], "bundle": a["bundle"],
            "parts": a["parts"], "placed": a["placed"], "draw_calls": a["draw_calls"], "triangles": a["triangles"]}


def build_scene(ran: Ran, out: str, *, merge: str, trust: bool, times: dict | None = None) -> SceneResult:
    """`build` of a scene program: each distinct asset built once, as its own bundle, in out/<scene>/assets/; the
    scene's GLB, in which each placement is a node sharing its asset's mesh; its sidecar, record and program. Given
    `times`, it adds the seconds spent running, drawing and measuring its assets (`assets`) and writing (`writing`)."""
    from time import perf_counter

    from greenware.errors import GreenwareError
    from greenware.ops import revisions, trust as trusted
    from greenware.ops.paths import resolve, shown

    if merge != "material":
        raise GreenwareError("BAD_ARGUMENT", "a scene's build takes no merge: its assets merge by material",
                             'leave merge out. To build one of its assets alone by group, build that asset\'s own '
                             'program with merge="group"')
    times = {} if times is None else times
    started = perf_counter()
    run = run_scene(ran, trust=trust)
    drawn = _draw(run, run.record.shared, resolve(out))
    times["assets"], started = perf_counter() - started, perf_counter()
    record, folder = run.record, resolve(out) / run.record.scene
    files, side = scene_files(ran, run, drawn)
    checked = _held_to_targets(side)
    from greenware.ops.scene_collection import prepare

    # A verified native replay executes a private copy, but still carries its original
    # placement histories. The caller's edit base belongs beside the original.
    original = ran.path
    if ran.execution is not None and not ran.execution.isolated:
        original = ran.execution.original or ran.path
    history, generation, refresh = prepare(original, folder, files, side, run, drawn)
    kept = _write(folder, record.scene, files, drawn, refresh)
    if not run.isolated:
        revisions.store(original, ran.text, run.recipe, run.covered, history=history)
    times["writing"] = perf_counter() - started
    rows = [SceneAssetReport(**asset_row(a)) for a in side["assets"]]
    warnings = [missed_target(row, side) for row in checked if not row["passed"]]
    from greenware.ops.picture import preview_warnings
    warnings += preview_warnings(folder, generation)
    from greenware.ops.build import helper_warnings
    warnings += helper_warnings(ran.outside)
    warnings += [f"{one.record.asset}: {w}" for one in run.assets for w in helper_warnings(one.ran.outside)]
    if not run.received:
        warnings += trusted.remember(record.source)  # only the scene was built here
    if ran.execution is not None:
        from greenware.ops.permissions import after_build
        warnings += after_build(ran.execution)
    if run.unplaced:
        more = f" and {len(run.unplaced) - 5} more" if len(run.unplaced) > 5 else ""
        warnings.append(f"named with scene.asset() and never placed, so left out: {', '.join(run.unplaced[:5])}{more}")
    for bundle, names in kept.items():
        more = f" and {len(names) - 5} more" if len(names) > 5 else ""
        warnings.append(f"{bundle} is outside the current scene. Greenware kept {', '.join(names[:5])}{more}")
    from greenware.declare import family_mismatches, family_warnings, suggestion_warnings

    # MS-16: assets that disagree on a family, and each asset that replaced a family's value for itself. Cut and
    # counted with the other warnings, in within().
    import re

    differ = family_mismatches([(one.record.asset, one.ran.parameters) for one in run.assets])
    compared = {m.group(1) for line in differ if (m := re.match(r"family '([^']+)'", line))}
    # A family the scene compares is reported there, once; an asset's own replaced value otherwise.
    warnings += differ + [f"{one.record.asset}: {w}" for one in run.assets
                          for w in (family_warnings(one.ran.parameters, skip=compared)
                                    + suggestion_warnings(one.ran.parameters))]
    from greenware.measure.coherence import issues

    warnings += issues(run, drawn)
    warnings += [f"{one.record.asset}: {note} ({d.folder})" for one, d in zip(run.assets, drawn) for note in d.notes]
    from greenware.bundle.scene import products

    return SceneResult(
        bundle_generation=generation,
        scene=record.scene, fingerprint=side["fingerprint"], source=record.source, recipe_id=run.recipe["id"],
        assets=rows, placements=len(record.placements),
        environment=side.get("environment"),
        totals=side["totals"], targets=record.targets.model_dump(exclude_none=True) if record.targets else None,
        targets_checked=checked, bundle=shown(folder), files=products(record.scene), warnings=warnings).within()
