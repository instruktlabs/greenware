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
    "box_steps": 16,  # strips across a rounded box edge (a proposal)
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
    "parts": ("parts", "parts in one asset"),
    "program_bytes": ("bytes", "size of one program file"),
    "mesh_vertices": ("vertices", "vertices in one mesh() part"),
    "mesh_triangles": ("triangles", "triangles in one mesh() part"),
    "part_triangles": ("triangles", "triangles one drawn round part or sweep may have, checked before drawing"),
    "outline_points": ("points", "points in one outline, sweep path or revolve profile"),
    "round_sides": ("sides", "sides, rings or segments asked of one round part (cylinder, stem, sphere, ellipsoid, "
                             "capsule, revolve)"),
    "boolean_shapes": ("shapes", "shapes in one part's cut, join and intersect, nested ones counted"),
    "boolean_depth": ("nested", "cut, join and intersect inside one another"),
    "bevel_segments": ("strips", "strips across one bevel"),
    "box_steps": ("strips", "strips across a box's rounded edge, box(..., radius=, steps=)"),
    "bevel_least_m": ("m", "the narrowest bevel"),
    "bevel_edges": ("edges", "edges one bevel may cut"),
    "bones": ("bones", "bones in one skeleton"),
    "skin": ("calls", "skin() calls per asset", "pass a list of groups that share one weighting rule"),
    "inside": ("calls", "inside() checks per asset", "pass a list of groups for a single fit check"),
    "hull_points": ("corners", "corners of a hull collision shape",
                    "a larger one is reduced to this many, and refused if that stands out more than "
                    "{growth_mm:g} mm for each metre of the group's longest side (never less than {least_mm:g} mm)"),
    "texture_dim": ("pixels", "width or height of one embedded texture"),
    "texture_bytes": ("bytes", "size of one embedded PNG texture"),
    "binary_bytes": ("bytes", "size of <asset>.parts.bin, which holds mesh() arrays and textures"),
    "mass_kg": ("kg", "an asset's mass, gameplay(mass_kg=...)"),
    "project_bytes": ("bytes", "a project's own data, gameplay(project=...), as JSON"),
    "scene_assets": ("assets", "distinct assets in one scene"),
    "scene_placements": ("placements", "placements in one scene"),
    "edit_replacements": ("replacements", "replacements in one edit"),
    "source_lines": ("lines", "lines one source answer shows around find or line"),
    "source_chars": ("characters", "characters one source answer shows; a whole program if it fits"),
}


def author_limits() -> dict[str, str]:
    """The limits an author can reach, by their name in LIMITS, each in plain words with its number and unit, and
    first the program's time limit, as program_seconds."""
    from greenware.run.native import TIMEOUT_S

    rows = {"program_seconds": f"time one program may run: at most {TIMEOUT_S} s, then it is stopped and the build refused "
                               "(PROGRAM_TIMEOUT). Each asset a scene places has this time of its own. Drawing parts "
                               "coloured by a function counts, at each level"}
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
        "picture_views": f"views on one picture: at most {MAX_VIEWS}",
        "picture_size": f"one view's side: from {MIN_SIDE} to {MAX_SIDE:,} pixels, and at most "
                        f"{MAX_SHEET_PIXELS:,} pixels on one sheet",
        "picture_seconds": f"time to draw one view: {DEFAULT_TIMEOUT_S:g} s, unless GREENWARE_VIEW_CELL_TIMEOUT_S "
                           "(or else GREENWARE_VIEW_TIMEOUT_S) sets another",
        "levels": f"levels in asset.levels(count=...), level 0 included: from {least} to {most}",
        "value_slots": f"named value slots (TEXCOORD_1 to TEXCOORD_{SETS[-1]}): at most {2 * len(SETS)}, one of them "
                       "taken by part and two more by behaviour('wind'). Only level_slide enables TEXCOORD_4, "
                       "giving eight in total and using three for motion",
        "engine_seconds": f"time one engine process may run in matrix: {engines}; update runs {updated} only",
        "discover_ids": f"entries discover gives in full for one ids request: at most {MAX_DETAIL_IDS}; the rest are "
                        "named in omitted_ids",
    }
