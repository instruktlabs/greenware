"""CPU geometry measurements, shared by the build report and all three public entry points."""

from __future__ import annotations

from pydantic import BaseModel, Field, PrivateAttr

from greenware.ops.scene_ops import SceneMeasureResult
from greenware.ops.brief import Brief, measurements
from greenware.ops.table import operation
from greenware.ops.studio_grid import StudioMeasure


class MeasureResult(BaseModel):
    size: dict | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="the full measure only, which has no size limit: `characters`, the "
                    "length of this JSON answer, and `rows`, how many entries its lists hold: the levels, each "
                    "level's parts' closure and flush-face pairs, the targets, the crossing rows, the "
                    "places that show through and what was not checked for it, the groups, the attachment points and "
                    "the warnings")
    asset: str
    source: str
    fingerprint: str
    bundle_generation: str
    levels: list[dict] = Field(default_factory=list)
    targets: list[dict] = Field(default_factory=list,
                                description="target outcomes. A closure target may have an open_parts sample and "
                                            "an open_parts_not_shown count. Ask with detail full for every ID")
    targets_not_shown: int = Field(default=0, exclude_if=lambda v: not v,
                                   description="targets the summary left out, met or not: ask with detail full")
    targets_not_met_not_shown: int = Field(default=0, exclude_if=lambda v: not v,
                                           description="of those, the targets not met: ask with detail full")
    gap: dict | None = None
    contacts: dict | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="sets of drawn parts connected by surface contact at rest. Each part counts once, "
                    "even if its mesh contains separate pieces. Each set lists part IDs and group names.")
    gaps: list[dict] = Field(default_factory=list, exclude_if=lambda v: not v,
                             description="one gap per requested pair, in request order, from a single bundle generation")
    gaps_not_shown: int = Field(default=0, exclude_if=lambda v: not v,
                                description="requested distances left out of the summary. Ask with detail full")
    attachments: list[dict] = Field(
        default_factory=list, exclude_if=lambda v: not v,
        description="each attachment point at rest, in the asset's frame (metres, Z up, front -Y): position_m, the "
                    "directions its front (-Y), up (+Z) and right (+X) point, and turn_deg, a turn= that gives them "
                    "in the asset's frame; under `gltf`, the same place and directions in the GLB's scene (Y up, "
                    "front +Z), at rest, after the node's parents, with the parent node as `under` when it has one. "
                    "The summary leaves out `node` (it is socket_<name>) and `right` (it follows from front and up)")
    attachments_not_shown: int = Field(default=0, exclude_if=lambda v: not v,
                                       description="attachment points the summary left out: ask with detail full")
    groups: list[dict] = Field(default_factory=list, exclude_if=lambda v: not v,
                               description="each group's box at level 0, in the asset's frame: min, max and size in metres")
    groups_not_shown: int = Field(default=0, exclude_if=lambda v: not v,
                                  description="groups the summary left out: ask with detail full")
    self_crossing: list[dict] = Field(
        default_factory=list, exclude_if=lambda v: not v,
        description="mesh() parts whose surface passes through itself: `pairs` of triangles that cross, the first "
                    "pair as `triangles` (rows of indices, from 0), and where: `near_m` in the asset's frame, "
                    "`near_part_m` in the part's own. A part that crosses itself in separate places also has "
                    "`place_count` and `places`, the same four for each of the first 8. Touching does not count. A row with `checked` false is a part "
                    "too large to check: a note, not a fault. Parts that cross come first")
    self_crossing_not_shown: int = Field(default=0, exclude_if=lambda v: not v,
                                         description="parts that cross themselves the summary left out: ask with "
                                                     "detail full")
    not_checked_not_shown: int = Field(default=0, exclude_if=lambda v: not v,
                                       description="parts not checked the summary left out: ask with detail full")
    shows_through: list[dict] = Field(
        default_factory=list, exclude_if=lambda v: not v,
        description="places where a part comes out of the one inside() says it sits in, worst first: `out_m`, how "
                    "far out it stands, below zero while it is inside by less than `margin_m`, null where that was not measured; `near_m`, where on "
                    "the inner part, in the asset's frame at rest. A place that shows only in a pose of the test clip "
                    "names the worst: `pose`, `pose_s` (the clip's second) and `near_posed_m`; one that shows at rest "
                    "and is farther out in a pose gives that in `worst`. A row with `wholly_outside` is of a part with nothing "
                    "inside: `out_m` is how far off it is")
    shows_through_not_shown: int = Field(default=0, exclude_if=lambda v: not v,
                                         description="such rows the summary left out: ask with detail full")
    inside_not_checked: list[str] = Field(
        default_factory=list, exclude_if=lambda v: not v,
        description="what inside() named and did not check, in words: notes, not faults. Absent when all was checked")
    texel_density: list[dict] = Field(default_factory=list, exclude_if=lambda v: not v)
    texel_density_not_shown: int = Field(default=0, exclude_if=lambda v: not v)
    glow: list[dict] = Field(default_factory=list, exclude_if=lambda v: not v,
                             description="Linear RGB glow and its strength for each emitting slot, per level")
    glow_not_shown: int = Field(default=0, exclude_if=lambda v: not v)
    uvs: list[dict] = Field(
        default_factory=list, exclude_if=lambda v: not v,
        description="each unwrap()'s image: its size, the texels_per_metre and within (the share either side) asked, and at each level the "
                    "texels a metre given (lowest, highest, and by group at level 0), the worst stretch (1 is a "
                    "square texel), the share of the image filled, the charts, the texels two charts both cover and "
                    "the UV corners outside 0 to 1. Density uses the actual maps when present. When sizes differ, "
                    "layout gives the intended range and maps gives each map's size, density and stretch. "
                    "past_padding counts far-level texel centres outside each part's padded source charts.")
    uvs_not_shown: int = Field(default=0, exclude_if=lambda v: not v,
                               description="number of UV images omitted from the summary")
    warnings: list[str] = Field(default_factory=list, exclude_if=lambda v: not v,
                                description="the full measure only: every warning the build gives from the parts "
                                            "record, such as a material not declared or a round outline too wide")
    _all_targets: list = PrivateAttr(default_factory=list)  # every target, before the summary's cut
    _record_warnings: tuple = PrivateAttr(default=((), 0))  # the record's warnings the build shows, and those left
    rest: str = Field(default="", exclude_if=lambda v: not v,
                      description="only when the summary left rows out (each list's *_not_shown counts them): how to "
                                  "read them all")
    _whole: bool = PrivateAttr(default=False)  # the summary was given whole, so the build shows every material

    def text(self) -> str:
        if self.contacts is not None:
            graph = self.contacts
            n = graph["component_count"]
            count = "1 connected set" if n == 1 else f"{n} separate sets"
            lines = [f"{self.asset}, level {graph['level']}, {graph['parts']} parts, {count}",
                     f"  At rest, surface contact within {graph['tolerance_m']*1000:g} mm. Each part counts once."]
            for row in graph["components"]:
                members = ", ".join(f"{m['id']} {m['group']}" for m in row["members"])
                suffix = f" ({row['members_not_shown']} more)" if "members_not_shown" in row else ""
                lines.append(f"  {row['count']} {'parts' if row['count'] != 1 else 'part'}  {members}{suffix}")
            if "components_not_shown" in graph:
                lines.append(f"  {graph['components_not_shown']} more sets")
            if self.rest:
                lines.append(self.rest)
            if n > 1:
                lines.append("Check intentional clearances in clay. Use --gap with two part IDs to measure a gap.")
            return self._with_size(lines)
        if self.gaps:
            lines = [f"{self.asset}, level {self.gaps[0]['level']}, {len(self.gaps)} pairs",
                     *(f"  {g['parts'][0]}:{g['parts'][1]}  {g['metres']:.8g} m gap" for g in self.gaps)]
            if self.gaps_not_shown:
                lines.append(f"{self.gaps_not_shown} more pairs. {self.rest}")
            return self._with_size(lines)
        if self.gap:
            base = f"{self.asset}, level {self.gap['level']}, parts {self.gap['parts']}: {self.gap['metres']:.8g} m gap"
            if "point_a" in self.gap and "point_b" in self.gap:
                from greenware.measure.report import place as v

                base += f" (nearest {v(self.gap['point_a'])} to {v(self.gap['point_b'])})"
            return base
        from greenware.measure.report import number, place as v

        lines = [self.asset]
        for level in self.levels:
            cover = level.get("cover")
            bands = f"{cover['count']} cover bands, " if cover else ""
            draws = f"{level['draw_calls']} draws, " if "draw_calls" in level else ""
            lines.append(
                f"level {level['level']}: {level['triangles']:,} triangles, {draws}{bands}{level['joins']['count']} joins"
            )
            if level.get("damage"):
                lines.append("  Totals include every piece. The sheet and cover show the first state.")
                for row in level["damage"]:
                    lines.append(f"  {row['name']} with frame  {row['triangles']:,} triangles, {row['draw_calls']} draws")
            # To the 0.1 mm, as the groups and points print: the JSON keeps six decimals.
            lines.append(f"  bounds (m) {v(level['bounds_m']['min'])} to {v(level['bounds_m']['max'])}")
            if "silhouette" in level:
                areas = level["silhouette"]["mean_area_m2"]
                if areas is None:
                    lines.append("  silhouette: " + level["silhouette"]["note"])
                else:
                    total = level["silhouette"].get("mean_total_area_m2")
                    if total is not None:  # Older saved reports have only the six bands.
                        ratio = level["silhouette"].get("area_ratio_to_level_0")
                        share = f", {ratio:.2%} of level 0" if level["level"] and ratio is not None else ""
                        lines.append(f"  whole silhouette, mean area {total:.5g} m²{share}")
                    lines.append("  mean silhouette (m² by band) " + " ".join(f"{a:.5g}" for a in areas))
            if cover and "not_measured" in cover and "silhouette" not in level:
                lines.append("  cover: " + cover["note"])
            if cover and ("fractions" in cover or "linear_runs" in cover):
                lines.append("  cover by 10 cm " + str(cover.get("fractions", cover.get("linear_runs"))))
            if cover and cover.get("against_level_0") is not None and level["level"] > 0:
                change = cover["against_level_0"]["relative_difference"]
                lines.append("  cover against level 0 " + (f"{change:.2%}" if change is not None else "added"))
            lines.append("  value ranges " + str(level["values"]))
            closure = level["closure"]
            if isinstance(closure.get("parts"), int):  # the summary: counts, and open parts by group
                shown = "; ".join(f"{g} {o['count']} ({', '.join(map(str, o['parts']))}"
                                  f"{', ...' if o['count'] > len(o['parts']) else ''})"
                                  for g, o in closure["open"].items())
                alike = closure.get("open_as_level_0")
                same = (f"; {alike['parts']:,} open part{'s' if alike['parts'] != 1 else ''} in "
                        f"{alike['groups']:,} group{'s' if alike['groups'] != 1 else ''} as at level 0"
                        if alike else "")
                left = closure.get("open_not_shown")
                more = (f"; and {left['parts']:,} more open part{'s' if left['parts'] != 1 else ''} in "
                        f"{left['groups']:,} more group{'s' if left['groups'] != 1 else ''}: ask with detail full"
                        if left else "")
                lines.append(f"  closed {closure['closed']} of {closure['parts']} parts"
                             + (f"; open: {shown}" if shown else "") + same + more)
            else:
                lines.append("  open parts " + str([i for i, v in closure.items() if not v["closed"]]))
            if level["joins"]["count"]:
                lines.append(f"  largest gap {level['joins']['largest_m']:.8g} m, parts {level['joins']['parts']}"
                             " (on= joins only)")
            flush_left = level.get("flush_faces_not_shown", 0)
            for ff in level.get("flush_faces", ()):
                if ff["area_m2"] is None:
                    lines.append(f"  flush faces: parts {ff['parts']} ({ff['groups'][0]}/{ff['groups'][1]}), "
                                 f"{ff['note']}")
                    continue
                lines.append(
                    f"  flush faces: parts {ff['parts']} ({ff['groups'][0]}/{ff['groups'][1]}), "
                    f"{ff['materials'][0]} on {ff['materials'][1]}, area {ff['area_m2']:.6g} m², normal {ff['normal']} — {ff['advice']}"
                )
            if flush_left:
                lines.append(f"  and {flush_left} more flush-face pair{'s' if flush_left != 1 else ''}: ask with "
                             "detail full")
        for row in self.targets:
            status = ("note" if row.get("judged") is False else "pass" if row["passed"]
                      else "warning" if row["warning"] else "fail")
            lines.append(f"{status}: {row['message']}")
        if self.targets_not_shown:
            more, unmet = self.targets_not_shown, self.targets_not_met_not_shown
            lines.append(f"and {more} more target{'s' if more != 1 else ''} ({unmet} not met): ask with detail full")
        if self.self_crossing:
            from greenware.measure.report import crossing_message

            lines += [f"{'warning' if row['checked'] else 'note'}: {crossing_message(row)}"
                      for row in self.self_crossing]
        if self.self_crossing_not_shown:
            from greenware.measure.report import more_crossing

            lines.append(f"warning: {more_crossing(self)}")
        if self.not_checked_not_shown:
            more = self.not_checked_not_shown
            lines.append(f"note: and {more} more mesh() part{'s' if more != 1 else ''} not checked for crossing "
                         "itself: ask with detail full")
        lines += [f"note: {note}" for note in self.inside_not_checked]
        if self.shows_through or self.shows_through_not_shown:
            from greenware.measure.report import more_showing, showing_message

            lines += [f"warning: {showing_message(row)}" for row in self.shows_through]
            if self.shows_through_not_shown:
                lines.append(f"warning: {more_showing(self)}")

        for row in self.glow:
            lines.append(f"level {row['level']} {row['material']} glow {row['glow']} at strength {row['glow_strength']:g}")
        if self.glow_not_shown:
            lines.append(f"{self.glow_not_shown} more glow settings in the full report")
        for row in self.texel_density:
            value = (f"{row['lowest']:.5g} to {row['highest']:.5g} texels per metre"
                     if row['lowest'] is not None else "no measurable area")
            lines.append(f"level {row['level']} part {row['part']} ({row['group']}) "
                         f"{row['material']}.{row['map']} gives {value}")
        if self.texel_density_not_shown:
            lines.append(f"{self.texel_density_not_shown} more part and map densities in the full report")
        for image in self.uvs:
            names = ", ".join(image["groups"]) + (f" and {image['groups_not_shown']} more"
                                                   if image.get("groups_not_shown") else "")
            lines.append(f"unwrapped {names}: a {image['size']} image, {image['texels_per_metre']:g} texels a metre "
                         f"asked, within {image['within']:.0%}")
            for lv in image["levels"]:
                lines.append(f"  level {lv['level']}: {lv['lowest']:g} to {lv['highest']:g} texels a metre, stretch "
                             f"{lv['stretch']:g}, {lv['fill']:.0%} filled, {lv['charts']} charts, "
                             f"{lv['overlapping_texels']} texels overlapping, {lv['outside']} corners outside")
                if lv.get("past_padding"):
                    lines.append(f"    {lv['past_padding']} texel centres beyond the full-detail padding")
                for item in lv.get("maps", []):
                    width, height = item["size"]
                    lines.append(f"    {item['group']} {item['material']}.{item['map']} at {width} by {height}, "
                                 f"{item['lowest']:g} to {item['highest']:g} texels a metre")
                if lv.get("maps_not_shown"):
                    lines.append(f"    {lv['maps_not_shown']} more maps in the full report")
        if self.uvs_not_shown:
            lines.append(f"{self.uvs_not_shown} more unwrapped images in the full report")
        if self.groups or self.groups_not_shown:
            lines.append("group bounds at level 0 (m, the asset's frame: Z up, front -Y)")
            for g in self.groups:
                size = " x ".join(number(x) for x in g["size"])
                lines.append(f"  {g['group']}: {g['parts']} part{'s' if g['parts'] != 1 else ''}, {v(g['min'])} to "
                             f"{v(g['max'])}, size {size}")
            if self.groups_not_shown:
                more = self.groups_not_shown
                lines.append(f"  and {more} more group{'s' if more != 1 else ''}: ask with detail full")
        if self.attachments or self.attachments_not_shown:
            from greenware.record.schema import SOCKET

            lines.append("attachment points at rest (the asset's frame: metres, Z up, front -Y)")
            for a in self.attachments:
                lines.append(f"  {a['name']} on {a['group']} (part {a['part']}): at {v(a['position_m'])}, front faces "
                             f"{v(a['front'])}, up {v(a['up'])}, turn {v(a['turn_deg'])} degrees")
                g = a["gltf"]
                under = f" under {g['under']}" if "under" in g else ""
                lines.append(f"    in the GLB's scene (Y up, front +Z), at rest, node {SOCKET}{a['name']}{under}: at "
                             f"{v(g['position_m'])}, front faces {v(g['front'])}, up {v(g['up'])}")
            if self.attachments_not_shown:
                more = self.attachments_not_shown
                lines.append(f"  and {more} more attachment point{'s' if more != 1 else ''}: ask with detail full")
        lines += [f"warning: {w}" for w in self.warnings]
        return self._with_size(lines)

    def _with_size(self, lines):
        if self.size is None:
            return "\n".join(lines)
        # The full measure has no size limit, so its first line says how large it is: this text's own characters
        # and lines, counting that first line.
        rest = "\n".join(lines[1:])
        chars = len(rest)
        while True:
            first = (f"{lines[0]}, the full measure: {chars:,} characters in {len(lines):,} lines "
                     f"({self.size['characters']:,} characters as JSON, {self.size['rows']:,} rows)")
            text = first + "\n" + rest
            if len(text) == chars:
                return text
            chars = len(text)

    def rows(self) -> int:
        """How many entries the answer's lists hold: what `size` counts as rows."""
        if self.contacts is not None:
            return sum(1 + len(row["members"]) for row in self.contacts["components"])
        return (len(self.levels) + sum(len(lv["closure"]) + len(lv.get("flush_faces", ())) for lv in self.levels)
                + len(self.targets) + len(self.self_crossing) + len(self.shows_through) + len(self.inside_not_checked)
                + len(self.groups) + len(self.attachments) + len(self.uvs) + len(self.texel_density) + len(self.glow)
                + len(self.warnings) + len(self.gaps))

    def sized(self) -> MeasureResult:
        """Say the answer's own size in `size`: the characters of its JSON, which include `size` itself."""
        self.size = {"characters": 0, "rows": self.rows()}
        while True:
            chars = len(self.model_dump_json())
            if chars == self.size["characters"]:
                return self
            self.size["characters"] = chars


@operation("measure")
def measure(bundle: str, gap: list[str] | None = None, level: int = 0,
            detail: str = "summary", gaps: list[str] | None = None,
            contacts: bool = False, brief: bool = False, studs: bool = False,
            grid: dict | None = None) -> MeasureResult | SceneMeasureResult | Brief | StudioMeasure:
    """Measure the stored mesh at rest, or the gap between two parts, in metres.

    Without a gap it answers, beside each level's measures: each group's bounds; each attachment point's place
    and the way it faces, in the asset's frame (Z up, front -Y) with its place in the GLB's scene (Y up) beside
    them; any mesh() part whose surface passes through itself; and each place where a part shows through the one
    inside() says it sits in.

    A scene's folder, `out/<scene>`, gives the scene's totals of draws and triangles, each asset's row, each
    placement's place and box, and the scene's box; the summary cuts the long lists and says how many it left out.

    Args:
        bundle: the bundle's folder, `out/<asset>`, or a scene's, `out/<scene>`.
        gap: two unique group names or part numbers.
        gaps: several pairs in one call, such as 0:2 and base:handle. Give either gap or gaps.
            Both return only the requested distances. For every pair in a long list, give detail full.
        contacts: show separate sets of parts at rest, including unparented parts. One part counts once.
            Surface gaps up to 0.01 mm count as contact. Ask for detail full for every set and part ID.
        level: the level of a gap or contact query, starting at zero.
        studs: give a single asset's Studio XYZ bounds, sockets and colliders in studs.
        grid: optional Studio constraints in studs. Pass footprint with x and z intervals and step,
            or planes and sockets by name with step or at. Tolerance defaults to 0.0001 studs.
        brief: return compact counts and whole samples, with failed targets first.
        detail: summary (the build report's: counts, and open parts by group; the crossing parts, attachment
            points and groups that fit its share of characters, with how many were left out) or full (every
            part's closure, the silhouettes, the 1.2 m strip cover bands, and every row with every field; it has
            no size limit, and leads with its size).
    """
    if studs or grid is not None:
        from greenware.errors import GreenwareError
        from greenware.ops.studio_grid import studio_measure

        if gap is not None or gaps is not None or contacts or brief or detail != "summary":
            raise GreenwareError("BAD_ARGUMENT", "Studio projection is a separate measurement",
                                 "use studs or grid with bundle and optional level only")
        return studio_measure(bundle, level, grid)
    result = _measure(bundle, gap, level, detail, gaps, contacts)
    return measurements(result.model_dump()) if brief else result


def _measure(bundle, gap, level, detail, gaps, contacts) -> MeasureResult | SceneMeasureResult:
    from greenware.bundle.read import open_bundle
    from greenware.bundle.storage import bad_bundle, relative_file
    from greenware.errors import GreenwareError
    from greenware.measure.report import report
    from greenware.ops.paths import resolve
    from greenware.record.schema import PartsRecord

    from greenware.ops.scene_ops import measure_scene, scene_of

    if (scene := scene_of(resolve(bundle))) is not None:
        if contacts:
            raise GreenwareError("BAD_ARGUMENT", "contacts checks the parts of one asset",
                                 "use a bundle inside the scene's assets folder, or omit contacts for scene totals")
        if gaps is not None:
            raise GreenwareError("BAD_ARGUMENT", "gaps compares parts in one asset",
                                 "use a bundle under the scene's assets folder, or omit gaps for scene totals")
        return measure_scene(resolve(bundle), scene, gap, level, detail)
    with open_bundle(resolve(bundle), looking=True) as stored:
        try:
            data = relative_file(stored.path, f"{stored.asset}.parts.json").read_bytes()
            record = PartsRecord.model_validate_json(data)
            return report(stored, record, gap, level, detail, frames=True, gaps=gaps, contacts=contacts)
        except (OSError, ValueError, IndexError, KeyError, TypeError) as exc:
            raise bad_bundle("the geometry, parts or measurement targets are malformed") from exc
