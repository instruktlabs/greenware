"""Calibration of `thin` by measured cover (M1-13; the method and its numbers are proposals).

A program that sets `targets(cover_by_band=...)` has its thinned groups calibrated by the build, level by level:

1. Which parts survive. Each far level keeps as many parts of a thinned group as `thin` always has (about half the
   level before's), chosen from the level before's survivors: the part dropped next is the one whose loss takes the
   smallest share from any 10 cm band of what the survivors still cover inside the 1.2 m strip, measured on level 0's
   drawing. So no band is left with nothing to widen; leaves the strip never sees go first.
2. How wide each survivor is. Each starts at today's widening, WIDEN^level times its own (at most MOST). Each round
   draws the level, measures its strip cover against level 0's by 10 cm band on the grid at 5 mm (`raster.strip`),
   and moves each survivor's width toward what the bands it covers need, the bands furthest out weighing most. A
   survivor stays between LEAST and MOST times its own width. The search ends when every band is within AIM of the
   target, after ROUNDS rounds, or after PATIENCE rounds without a better worst band, and keeps its best round.
3. Today's measure confirms. The levels that held on the grid are drawn and measured together with
   `projection.views`, as the build's report measures them. A level that fails there is searched again aiming
   tighter, up to RETRIES times; if it still fails, the levels stop before it.
4. The levels stop at the first that cannot hold, and the record says which and why, with the worst band's numbers
   from today's measure (The grid for the search only).

What it settles on is stored in the record's `levels.calibrated`, so everything that draws from the record draws the
same levels. Every number is worked with + - x / only and widths are rounded to DIGITS places, so a second build, and
a build on Linux, give the same bytes. A program without a cover target is not calibrated.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from greenware.record.schema import CalibratedRecord, PartsRecord

CELL = 0.005  # the grid's cell for the search, in metres
ROUNDS = 16  # at most this many rounds of width corrections for each level
PATIENCE = 6  # a level's search ends after this many rounds without a better worst band
AIM = 0.8  # the search aims for every band within this share of the target, so today's measure confirms it
TIGHTER = 0.5  # each retry after a failed confirmation aims this much tighter
RETRIES = 2  # searches again after a failed confirmation, before the level is left out
LEAST, MOST = 0.5, 2.5  # a survivor's width, as a multiple of its own (the lesson's limits)
STEP = 1.0  # how far one round moves a width toward what its bands need
PAD = 0.02  # added to both sides of a band's ratio, so a nearly empty band does not swing the widths
DIGITS = 4  # widths are stored to this many places


def calibrate(record: PartsRecord, binary) -> tuple[PartsRecord, tuple | None]:
    """The record with its far levels calibrated, and today's measure of the levels it kept, (digest, views) with the
    strip cover alone, for the build's summary to use instead of measuring them again. A record without a cover target or a thinned group comes
    back as it was, with None."""
    from greenware.levels.rules import level_count, rule

    if "cover_by_band" not in (record.targets or {}) or record.levels is None:
        return record, None
    if "cover_by_band" in record.targets.get("warn", ()):
        # An advisory measurement must never silently widen leaves, choose a
        # different set of survivors or truncate the author's level chain.
        return record, None
    thin = sorted({p.group for p in record.parts if rule(record, p.group) == "thin"})
    count = level_count(record) - int(record.levels.card is not None)
    if not thin or count < 2:
        return record, None
    return Search(record, binary, thin, record.targets, count).run()


class Search:
    def __init__(self, record, binary, thin, targets, count):
        from greenware.author.targets import cover_limit

        self.record, self.binary, self.thin, self.count = record, binary, thin, count
        self.plain = record.model_copy(update={"parts": [p.model_copy(update={"per_vertex": None}) if p.per_vertex
                                                         else p for p in record.parts]})
        # Each far level's own target; a level a target by level does not name is searched as well as it can be and
        # never stops the levels (math.inf), and the build notes that it is not judged.
        self.limits = {k: cover_limit(targets, k) for k in range(1, count)}
        self.limit = math.inf
        self.grouped = {g: [p.id for p in record.parts if p.group == g] for g in thin}
        self.f0, owner = self.draw(self.plain, 0, with_owner=True)
        self.contributions(owner)
        self.base_strip = {}
        from greenware.record.schema import FoldRecord, SimplifyRecord
        thinned_ids = {pid for ids in self.grouped.values() for pid in ids}
        parent_ids = {p.on for p in self.plain.parts if p.on is not None}
        rules = self.plain.levels.rules if self.plain.levels else {}
        self._can_split = (
            not (thinned_ids & parent_ids)
            and not self.plain.bones
            and not self.plain.unwrap
            and not any(isinstance(r, (SimplifyRecord, FoldRecord)) for r in rules.values())
        )
        self._static_cache: dict[int, tuple] = {}

    # Drawing and measuring.

    def _draw_fast(self, record, level, current):
        """Draw `level` during calibration search by reusing invariant non-thinned parts and transforms."""
        from greenware.draw.merge import part_mesh, world_transforms
        from greenware.levels.rules import block_leads, levels_of_bevels, present

        cached = self._static_cache.get(level)
        if cached is None:
            worlds = world_transforms(self.plain, level)
            hidden_groups = {g for state in self.plain.damage_states()[1:] for g in state.groups}
            shown = present(self.plain, level)
            proxies = set(block_leads(self.plain, level).values())
            bevelled = levels_of_bevels(self.plain)
            thin_set = set(self.thin)
            static_parts = []
            for p, world in zip(self.plain.parts, worlds):
                if not shown[p.id] or p.group in hidden_groups or p.group in thin_set:
                    continue
                local, _ = part_mesh(self.plain, p, level, worlds, binary=self.binary,
                                     proxies=proxies, bevelled=bevelled)
                mesh = local.transformed(world)
                static_parts.append(mesh.positions[mesh.indices.reshape(-1, 3)])
            static_faces = np.concatenate(static_parts) if static_parts else np.zeros((0, 3, 3))
            cached = (worlds, static_faces, hidden_groups, shown, proxies, bevelled)
            self._static_cache[level] = cached
        worlds, static_faces, hidden_groups, shown, proxies, bevelled = cached
        faces = [static_faces] if len(static_faces) else []
        for pid in sorted(current):
            p = record.parts[pid]
            if p.group in hidden_groups or (p.on is not None and not shown[p.on]):
                continue
            local, _ = part_mesh(record, p, level, worlds, binary=self.binary,
                                 proxies=proxies, bevelled=bevelled)
            mesh = local.transformed(worlds[pid])
            faces.append(mesh.positions[mesh.indices.reshape(-1, 3)])
        return np.concatenate(faces) if faces else np.zeros((0, 3, 3))

    def draw(self, record, level, with_owner=False):
        from greenware.draw.merge import draw_level

        drawn = draw_level(record, level, binary=self.binary)
        # Measure only what the default state draws, as the bundle report does.
        hidden = {state.node for state in record.damage_states()[1:]}
        visible = [p for p in drawn.primitives if p.node not in hidden]
        faces = [p.mesh.positions[p.mesh.indices.reshape(-1, 3)] for p in visible]
        faces = np.concatenate(faces) if faces else np.zeros((0, 3, 3))
        if not with_owner:
            return faces
        owner = np.concatenate([p.mesh.values["part"][p.mesh.indices.reshape(-1, 3)[:, 0]] for p in visible])
        return faces, owner.astype(np.int64)

    def at(self, level):
        """A far level's own target, or math.inf for a level the target by level does not name."""
        limit = self.limits.get(level)
        return math.inf if limit is None else limit

    def with_widths(self, widths, stopped=None, changes=None, *, drawn=True):
        """The record with these widths. `drawn` gives the copy the search draws, whose parts carry no functions: a
        function's answers for a calibrated level are made from that level's vertices once it is settled
        (draw/functions.py), and cover reads only where the triangles are."""
        settled = CalibratedRecord(widths=[{str(pid): w for pid, w in sorted(level.items())} for level in widths],
                                   stopped=stopped, changes=changes)
        base = self.plain if drawn else self.record
        return base.model_copy(update={"levels": base.levels.model_copy(update={"calibrated": settled})})

    def grid(self, faces):
        """Level 0's strip cover and a level's, by 10 cm row, on the grid, in the frame the two set together."""
        from greenware.measure import raster

        frame = raster.strip_frame([self.f0, faces])
        key = (*frame[0].tolist(), frame[1], frame[2])
        if key not in self.base_strip:
            self.base_strip[key] = raster.strip(self.f0, frame, CELL)
        return self.base_strip[key], raster.strip(faces, frame, CELL)

    def contributions(self, owner):
        """Each thinned part's projected area inside the 1.2 m strip in each 10 cm band, over the eight side views, as
        a share of the strip (`inside`). It chooses the survivors and weighs the bands a survivor's width answers to.
        Measured on level 0, each triangle counted in the band of its centre. A leaf that the strip never sees counts
        nothing and goes first, so a far level's crown is thinner at its edge (The side
        strip, as built)."""
        from greenware.measure import raster
        from greenware.measure.projection import BAND_HEIGHT, STRIP_WIDTH, YAWS

        centre, bottom, count = raster.strip_frame([self.f0])
        ids = sorted(i for g in self.thin for i in self.grouped[g])
        row = {pid: n for n, pid in enumerate(ids)}
        mine = np.isin(owner, ids)
        tri, who = self.f0[mine], np.array([row[int(i)] for i in owner[mine]], dtype=np.int64)
        band = np.clip(np.floor((tri[:, :, 2].sum(axis=1) / 3 - bottom) / BAND_HEIGHT), 0, count - 1).astype(np.int64)
        inside = np.zeros(len(ids) * count)
        for yaw in YAWS:
            c, s = (round(fn(math.radians(yaw)), 15) for fn in (math.cos, math.sin))
            x = (tri[:, :, 0] - centre[0]) * c + (tri[:, :, 1] - centre[1]) * s
            z = tri[:, :, 2]
            area = np.abs((x[:, 1] - x[:, 0]) * (z[:, 2] - z[:, 0]) - (x[:, 2] - x[:, 0]) * (z[:, 1] - z[:, 0])) / 2
            where = who * count + band
            seen = np.abs(x.sum(axis=1) / 3) <= STRIP_WIDTH / 2
            inside += np.bincount(where[seen], weights=area[seen], minlength=len(ids) * count)
        share = STRIP_WIDTH * BAND_HEIGHT * len(YAWS)
        self.inside = {pid: inside.reshape(len(ids), count)[n] / share for pid, n in row.items()}

    # The three steps.

    def survivors(self, before: list[int], keep: int) -> list[int]:
        """`keep` of `before`, dropping one at a time the part whose loss takes the smallest share from any band of
        what the rest still cover inside the strip; the first in part order among equals."""
        kept = list(before)
        if len(kept) <= keep:
            return kept
        rows = np.array([self.inside[pid] for pid in kept])
        left = rows.sum(axis=0)
        while len(kept) > keep:
            with np.errstate(divide="ignore", invalid="ignore"):
                share = np.where(left > 0, rows / left, 0.0).max(axis=1)
            i = int(np.argmin(share))
            left = left - rows[i]
            rows = np.delete(rows, i, axis=0)
            kept.pop(i)
        return kept

    def worst(self, ref, value):
        """The worst band's change, as the target judges it (measure.report.band_change), and that band."""
        from greenware.measure.report import COVER_FLOOR

        n = max(len(ref), len(value))
        ref, value = np.pad(ref, (0, n - len(ref))), np.pad(value, (0, n - len(value)))
        change = np.abs(value - ref) / np.maximum(ref, COVER_FLOOR)
        band = int(np.argmax(change))
        return float(change[band]), band, ref, value, change

    def search(self, widths, level, start, aim):
        """The best widths for `level`'s survivors, from `start`, and their worst band on the grid."""
        current, best = dict(start), None
        stale = 0
        for _ in range(ROUNDS):
            rec = self.with_widths([*widths, current])
            faces = self._draw_fast(rec, level, current) if self._can_split else self.draw(rec, level)
            worst, _, ref, value, change = self.worst(*self.grid(faces))
            if best is None or worst < best[0]:
                best, stale = (worst, dict(current)), 0
            else:
                stale += 1
            # A level with no target of its own is searched to the end: as near level 0 as the search comes.
            if (math.isfinite(self.limit) and worst <= aim * self.limit) or stale >= PATIENCE:
                break
            need = (ref + PAD) / (value + PAD) - 1.0  # how much more (or less) cover each band needs
            weight = (change + 0.02) * (change + 0.02)  # the bands furthest out weigh most
            for pid in sorted(current):
                c = self.inside[pid]
                c = np.pad(c, (0, max(0, len(need) - len(c))))[:len(need)] * weight
                total = math.fsum(c)  # fsum: exactly rounded, so alike on every machine (a dot product is not)
                if total > 0:
                    w = current[pid] * (1.0 + STEP * math.fsum(c * need) / total)
                    current[pid] = round(min(MOST, max(LEAST, w)), DIGITS)
        return best[1], best[0]

    def exact(self, levels):
        """Today's measure of the given levels' drawings, together, as the report takes them from the stored GLBs:
        each position rounded to the float32 it is stored as."""
        from greenware.measure.projection import views

        stored = [np.asarray(np.asarray(f, np.float32), np.float64) + 0.0 for f in levels]
        return digest(stored), views(stored, strip_only=True)

    def judged(self, measured, index, level):
        """The worst change against level 0 of `measured[index]`, far level `level`, by today's measure, and the words
        that say where."""
        from greenware.measure.projection import BAND_HEIGHT
        from greenware.measure.report import _cover_comparison

        base, far = measured[0][1], measured[index][1]
        change = _cover_comparison(base, far)
        if change is None:
            return math.inf, f"far level {level} was left out: its strip cover could not be measured"
        band = change["band"]
        ref, value = base["fractions"][band], far["fractions"][band]
        low = base["bottom_m"] + band * BAND_HEIGHT
        return change["relative_difference"], (
            f"far level {level} was left out: its cover cannot hold within {self.at(level):.0%} of level 0's in every "
            f"10 cm band. At best, height band {band} ({low:.1f} to {low + BAND_HEIGHT:.1f} m) covers {value:.1%} "
            f"of the 1.2 m strip against {ref:.1%} at level 0, a {change['relative_difference']:.1%} change "
            f"(dividing by at least 5% cover). The asset "
            f"keeps {'level 0 only' if level == 1 else f'levels 0 to {level - 1}'}; for more, allow a larger cover_by_band")

    def run(self):
        from greenware.levels.rules import WIDEN, thin_survivors

        widths, kept, stopped = [], {g: list(ids) for g, ids in self.grouped.items()}, None
        for level in range(1, self.count):
            chosen = {g: self.survivors(kept[g], len(thin_survivors(self.grouped[g], level))) for g in self.thin}
            start = {pid: round(min(MOST, WIDEN ** level), DIGITS) for g in self.thin for pid in chosen[g]}
            self.limit = self.at(level)
            found, worst = self.search(widths, level, start, AIM)
            if worst > self.limit:  # not on the grid: today's measure gives the reason, or finds it holds after all
                faces = self.draw(self.with_widths([*widths, found]), level)
                change, why = self.judged(self.exact([self.f0, faces])[1], 1, level)
                if change > self.limit:
                    stopped = why
                    break
            widths.append(found)
            kept = chosen
        # Today's measure confirms the levels kept, measured together as the report measures them.
        aim, tries = AIM, {}
        while True:
            record = self.with_widths(widths)
            known = self.exact([self.f0, *(self.draw(record, k) for k in range(1, len(widths) + 1))])
            judged = [(k, *self.judged(known[1], k, k)) for k in range(1, len(widths) + 1)]
            failed = next((row for row in judged if row[1] > self.at(row[0])), None)
            if failed is None:
                changes = [round(row[1], 6) for row in judged]
                return self.with_widths(widths, stopped, changes, drawn=False), known
            level, _, why = failed
            tries[level] = tries.get(level, 0) + 1
            if tries[level] > RETRIES:
                widths, stopped = widths[:level - 1], why
                continue
            aim *= TIGHTER
            self.limit = self.at(level)
            found, _ = self.search(widths[:level - 1], level, widths[level - 1], aim)
            widths[level - 1] = found


def digest(levels) -> str:
    """One digest of the levels' triangles as today's measure reads them: each level's distinct triangles, in order."""
    out = hashlib.sha256()
    for f in levels:
        out.update(np.unique(np.asarray(f, np.float64).reshape(-1, 9) + 0.0, axis=0).tobytes())
        out.update(b"|")
    return out.hexdigest()
