"""One limits table for every stage, so a record that passes here never fails later for size."""
LIMITS = {
    "parts": 100_000,
    "program_bytes": 1_048_576,
    "mass_kg": 1e9,  # a proposal: past a million tonnes is a typing slip, not an asset
    "project_bytes": 65_536,  # a project's own data, as JSON (a proposal)
    "hull_points": 129,  # a convex hull of at most 254 triangles: Unity's convex mesh collider holds 255
    # how far a hull reduced to hull_points may stand out from the group's own hull: this share of the group's longest
    # side, 20 mm for each metre, and always at least this many metres, the thinnest
    # shape taken (a proposal)
    "hull_growth": 0.02,
    "hull_growth_m": 0.001,
    "skin": 64,  # skin() calls in one asset (a proposal)
    "inside": 32,  # inside() calls in one asset: each is a check of its own, some seconds on a figure (a proposal)
    "bones": 255,  # each vertex's bones are stored as bytes (JOINTS_0), 0 to 254, so they fit (a proposal)
    "edit_replacements": 32,  # replacements in one edit (a proposal; Kiln allowed 20)
    "source_lines": 200,  # lines one source answer shows around find or line (a proposal)
    # Maximum characters returned by one source request.
    "source_chars": 64_000,
    "mesh_vertices": 500_000,  # vertices in one mesh() part (a proposal)
    "mesh_triangles": 1_000_000,  # triangles in one mesh() part (a proposal)
    "binary_bytes": 67_108_864,  # 64 MiB cap for <asset>.parts.bin (a proposal)
    "texture_dim": 4096,  # maximum texture width or height in pixels (a proposal)
    "texture_bytes": 16_777_216,  # 16 MiB cap per embedded PNG texture (a proposal)
    "outline_points": 4096,  # points in one outline, sweep path or revolve profile (a proposal)
    "round_sides": 1024,  # sides, rings or segments asked of a round part (a proposal)
    # Maximum characters returned by one source request.
    "part_triangles": 1_000_000,
    # Maximum characters returned by one source request.
    "boolean_shapes": 64,
    "boolean_depth": 16,
    # lists and dicts inside one another in a parameter's value. Pydantic writes no record nested past about 90 (a
    # proposal)
    "param_depth": 64,
    # distinct assets in one scene: each is run, and will be drawn, as a bundle of its own, some seconds apiece, so
    # this many are a few minutes' build (a proposal)
    "scene_assets": 64,
    # placements in one scene: each is a node of the scene's GLB, and at least one draw in an engine that does not
    # draw copies together. This many make a record of about 1.5 MB (a proposal)
    "scene_placements": 10_000,
    "round_end_least_m": 0.0001,  # a sweep's shortest rounded end, as a bevel's least width (M2-05, a proposal)
    "bevel_segments": 3,  # strips across a bevel (M2-03)
    "bevel_least_m": 0.0001,  # the narrowest bevel: ten of a 32-bit float's steps, 100 m from the middle (a proposal)
    "bevel_edges": 20_000,  # edges one bevel may cut: some seconds' work (a proposal)
}

# The limits an author can reach from a program or an operation, in plain words, for the capabilities answer. The
# numbers are read from LIMITS above (and the program's time limit from greenware.run.native), never written twice.
# Left out: param_depth (lists and dicts 64 deep inside one parameter's value; no program's PARAMS comes near it).
# author_limits() adds the operations' own limits that each have one constant elsewhere in the code. Names (64
# characters, 57 for an attachment point) are left out: they live in a pattern and a sum, not one constant.
# hull_growth and hull_growth_m are said in hull_points' row, the rule they belong to.
AUTHOR_LIMITS = {
    "parts": ("parts", "parts per asset"),
    "program_bytes": ("bytes", "program file size"),
    "mesh_vertices": ("vertices", "vertices per mesh()"),
    "mesh_triangles": ("triangles", "triangles per mesh()"),
    "part_triangles": ("triangles", "triangles per drawn round part or sweep"),
    "outline_points": ("points", "points per outline, sweep or revolve"),
    "round_sides": ("sides", "sides/rings/segments per round part"),
    "boolean_shapes": ("shapes", "shapes per part's boolean ops"),
    "boolean_depth": ("nested", "boolean nesting depth"),
    "bevel_segments": ("strips", "strips per bevel"),
    "bevel_least_m": ("m", "narrowest bevel"),
    "bevel_edges": ("edges", "edges per bevel"),
    "bones": ("bones", "bones per skeleton"),
    "skin": ("calls", "skin() calls per asset", "pass a list of groups sharing a rule"),
    "inside": ("calls", "inside() checks per asset", "pass a list of groups for one check"),
    "hull_points": ("corners", "hull collider corners",
                    "larger hulls reduce to this; refused past {growth_mm:g} mm for each metre of longest side "
                    "(min {least_mm:g} mm)"),
    "texture_dim": ("pixels", "embedded texture side"),
    "texture_bytes": ("bytes", "embedded PNG size"),
    "binary_bytes": ("bytes", "<asset>.parts.bin size"),
    "mass_kg": ("kg", "asset mass_kg"),
    "project_bytes": ("bytes", "gameplay project JSON"),
    "scene_assets": ("assets", "distinct assets per scene"),
    "scene_placements": ("placements", "placements per scene"),
    "edit_replacements": ("replacements", "replacements per edit"),
    "source_lines": ("lines", "lines per source find/line"),
    "source_chars": ("characters", "chars per source answer"),
}


def author_limits() -> dict[str, str]:
    """The limits an author can reach, by their name in LIMITS, each in plain words with its number and unit, and
    first the program's time limit, as program_seconds."""
    from greenware.run.native import TIMEOUT_S

    rows = {"program_seconds": f"program run time: at most {TIMEOUT_S} s (PROGRAM_TIMEOUT); per scene asset, including "
                               "colour functions per level"}
    for key, (unit, words, *note) in AUTHOR_LIMITS.items():
        value = LIMITS[key]
        shown = f"{value:g}" if isinstance(value, float) and value < 1 else f"{int(value):,}"
        if unit == "bytes" and value >= 65_536:
            shown += f" bytes ({value / 1_048_576:g} MiB)" if value >= 1_048_576 else f" bytes ({value // 1024} KiB)"
        else:
            shown += f" {unit}"
        said = f"{words}: {'at least' if key == 'bevel_least_m' else 'at most'} {shown}"
        if note:
            said += "; " + note[0].format(growth_mm=LIMITS["hull_growth"] * 1000, least_mm=LIMITS["hull_growth_m"] * 1000)
        rows[key] = said
    rows.update(_operation_limits())
    return rows


def _operation_limits() -> dict[str, str]:
    """Limits of the operations themselves, each read from the one constant the code holds it in."""
    from greenware.bundle.values import SETS
    from greenware.guide.catalog import MAX_DETAIL_IDS
    from greenware.matrix.run import TIMEOUTS
    from greenware.record.schema import LevelsRecord
    from greenware.view.asks import MAX_SIDE, MAX_VIEWS, MIN_SIDE
    from greenware.view.labelled import MAX_SHEET_PIXELS
    from greenware.view.worker import DEFAULT_TIMEOUT_S

    bounds = {type(m).__name__: m for m in LevelsRecord.model_fields["count"].metadata}
    least, most = bounds["Ge"].ge, bounds["Le"].le
    engines = ", ".join(f"{engine} {seconds:,} s" for engine, seconds in TIMEOUTS.items())
    updated = ", ".join(e for e in TIMEOUTS if e in ("blender", "unreal"))
    return {
        "picture_views": f"views per picture: at most {MAX_VIEWS}",
        "picture_size": f"view side: from {MIN_SIDE} to {MAX_SIDE:,} pixels; sheet max {MAX_SHEET_PIXELS:,} px",
        "picture_seconds": f"draw time per view: {DEFAULT_TIMEOUT_S:g} s (override: GREENWARE_VIEW_CELL_TIMEOUT_S)",
        "levels": f"levels(count=...): from {least} to {most} (incl. level 0)",
        "value_slots": f"value slots (TEXCOORD_1..{SETS[-1]}): at most {2 * len(SETS)} (part takes 1, wind 2; "
                       "level_slide adds TEXCOORD_4, 8 total, 3 for motion)",
        "engine_seconds": f"matrix engine timeouts: {engines}; update: {updated}",
        "discover_ids": f"full entries per discover ids call: at most {MAX_DETAIL_IDS} (rest in omitted_ids)",
    }
