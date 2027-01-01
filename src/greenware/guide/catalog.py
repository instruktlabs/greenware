"""Authoritative live discovery catalog for Greenware's authoring API, part kinds, geom helpers, and techniques.

Kept in pure Python so `discover` answers quickly with zero engine or GPU imports, and reflects the
actual limits, kinds, geom helpers, roles, and registered operations in this build.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from functools import lru_cache
from typing import Any

from greenware.record.limits import LIMITS

ENTRY_KINDS = ("kind", "api", "geom", "technique", "guide", "example")
MAX_SEARCH_LIMIT = 12
MAX_DETAIL_IDS = 20  # entries one ids request gives in full
# characters of the entries one ids request gives, so the twenty largest still come whole (the test holds them to it)
MAX_DETAIL_CHARS = 128_000
MAX_UNKNOWN_ECHO = 80
CLOSED = "boolean-operand"  # the tag of every part kind that draws a closed solid: cut, join and intersect take it

# The entries an author starts from, in the order they are needed: what a program is, then the calls that make an
# asset, build it and look at it. An empty search lists these first (a kind or tag filter keeps their order).
START_HERE = (
    "guide:program-contract",
    "api:asset",
    "api:part",
    "api:material",
    "api:build",
    "guide:frame-and-units",
    "kind:box",
    "api:sheet",
    "api:picture",
    "api:measure",
    "api:source",
    "api:edit",
    "api:check",
    "guide:command-line",
)

STARTER_SNIPPET = """\
from greenware import Asset, box, cylinder

PARAMS = {"width": 0.4, "depth": 0.3, "height": 0.2}

def build(p):
    asset = Asset("sample_prop")
    asset.material("paint", base_color="#2E6B8A", roughness=0.45, metallic=0.1)
    body = asset.part(box(p.width, p.depth, p.height, at=(0, 0, p.height / 2)),
                      group="body", material="paint")
    asset.part(cylinder(0.02, 0.06, axis="-y"), group="knob", material="metal",
               on=body, at=(0, -p.depth / 2, p.height / 2))
    asset.attach("grip", on=body, at=(0, -p.depth / 2 - 0.06, p.height / 2))
    asset.collision(groups=["body"], shape="box")
    asset.gameplay(surface={"body": "wood", "knob": "metal"}, mass_kg=2.5)
    return asset
"""


def _entry(
    eid: str,
    kind: str,
    name: str,
    summary: str,
    *,
    tags: tuple[str, ...] = (),
    aliases: tuple[str, ...] = (),
    signature: str = "",
    contract: dict[str, Any] | None = None,
    example: str = "",
    limitations: tuple[str, ...] = (),
    limits: str = "",
    example_line: str = "",
) -> dict[str, Any]:
    line = {"example_line": example_line} if example_line else {}  # the card's, where the example holds a block
    return {
        "id": eid,
        "kind": kind,
        "name": name,
        "summary": summary,
        "tags": list(tags),
        "aliases": list(aliases),
        "signature": signature,
        "contract": contract or {},
        "limits": limits,
        "example": example,
        **line,
        "limitations": list(limitations),
    }


_ROUND = f"from 3 to {LIMITS['round_sides']:,}"
_DRAWN = f"at most {LIMITS['part_triangles']:,} triangles drawn"
_OUTLINE = (f"an outline is (width, height), both above 0, or 3 to {LIMITS['outline_points']:,} [x, y] points running "
            "counter-clockwise")
_BOOLEAN = (f"closed shapes only; at most {LIMITS['boolean_shapes']} shapes in one part, nested ones counted, nested at "
            f"most {LIMITS['boolean_depth']} deep")
_RADIUS = "radius above 0, or (foot, tip) with the foot above 0 and the tip 0 or more"
_BEND = "bend from -360 to 360 degrees. Positive bends toward local -Y, negative toward local +Y"
_NAME = "a letter, then letters, digits, - and _, at most 64 characters"


# The part kind, api and geom entries below describe functions, and write no signature: all_entries reads each one's
# signature and arguments from the function it names (live_arguments), so neither can drift or outlive it.
def _kind_entries() -> list[dict[str, Any]]:
    from greenware.draw.kinds import MAX_SIDES

    entries = [
        _entry(
            "kind:box",
            "kind",
            "box",
            "Closed box of size (x, y, z) metres, centred on its place, with optional rounded edges and corners.",
            tags=("made", "solid", "primitive", CLOSED),
            aliases=("cube", "cuboid", "panel", "plank", "wall", "rounded box"),
            contract={
                "units": "metres",
                "origin": "centre of the box; use at=(0, 0, z/2) to rest on Z=0",
                "turn": "three angles (rx, ry, rz) in degrees, for example turn=(0, 0, 90). The scalar Z-angle "
                        "shorthand belongs to Asset.part.",
                "radius": "Rounds every edge and corner, with the given radius in metres. From 0 to half "
                           "the shortest side. The outside dimensions stay the same.",
                "triangles": "A radius makes 972 triangles or more. For small or repeated boxes, "
                             "bevel(box(x, y, z), 0.01, segments=1) cuts the edges back in 44 (see kind:bevel).",
                "topology": "closed manifold; 12 triangles and sharp face normals when radius is 0",
                "uv0": "0..1 per face; V runs up (+Z) on sides and +Y on top/bottom, so an upright picture needs "
                       "image[::-1] (see api:material)",
            },
            limits="x, y and z above 0; radius from 0 to half the shortest side",
            example="box(0.6, 0.4, 0.3, radius=0.05, at=(0, 0, 0.15))",
        ),
        _entry(
            "kind:cylinder",
            "kind",
            "cylinder",
            "Closed round bar from its foot to length metres along axis (+x/-x/+y/-y/+z/-z).",
            tags=("made", "solid", "primitive", "round", CLOSED),
            aliases=("rod", "wheel", "barrel", "column", "axle", "pin"),
            contract={
                "units": "metres",
                "origin": "centre of the foot cap; extends +length along axis",
                "sides": "auto-chosen multiple of 4 keeping chord error <= 0.5 mm up to radius ~6.63 m (max 256)",
                "topology": "closed manifold with smooth sides and flat end caps",
                "uv0": "U wraps 0..1 around circumference, V runs 0..1 from foot to tip, so an upright picture needs "
                       "image[::-1] (see api:material)",
            },
            limits=f"radius and length above 0; sides {_ROUND}, or chosen for you (at most {MAX_SIDES})",
            example="cylinder(radius=0.015, length=0.5, axis='-y')",
        ),
        _entry(
            "kind:panel",
            "kind",
            "panel",
            "Single one-sided flat face filling a 2D outline (rectangle or CCW polygon), facing axis.",
            tags=("made", "flat", "profile", "sign", "badge", "sheet"),
            aliases=("polygon", "face", "sign", "badge", "stripe", "decal", "triangulate"),
            contract={
                "outline": "(width, height) rectangle or CCW [[x, y], ...] polygon",
                "axis": "normal direction (+x, -x, +y, -y, +z, -z); default +z",
                "topology": "open one-sided ear-clipped face (n corners -> n - 2 triangles)",
            },
            limits=f"{_OUTLINE}; axis in +x/-x/+y/-y/+z/-z",
            example="panel(geom.profile_circle(0.2, sides=12), axis='-y')",
        ),
        _entry(
            "kind:loft",
            "kind",
            "loft",
            "Closed solid through 2D outlines along a straight axis or a 3D path, with optional smooth normals.",
            tags=("made", "solid", "profile", "taper", CLOSED),
            aliases=("extrude", "prism", "wedge", "taper", "profile"),
            contract={
                "units": "metres",
                "outlines": "list of (width, height) rectangles or CCW [[x, y], ...] polygons with equal corner counts",
                "length": "First outline at 0 and last at length along axis, evenly spaced in between.",
                "path": "One 3D point per outline, with sections carried along the path like a sweep. Use path "
                        "in place of length and omit axis. Give up=(x, y, z) to fix the outline's starting +Y.",
                "crease_deg": "Smooth neighbouring faces across edges within this angle, from 0 to 180. "
                              "Omit it for sharp outline edges.",
                "alignment": "consecutive outlines automatically rotated for least twist",
                "topology": "closed manifold with ear-clipped end caps",
            },
            limits=f"2 or more outlines, all with as many corners; {_OUTLINE}; length above 0, or one path point per "
                   "outline; crease_deg from 0 to 180",
            example="loft([geom.profile_circle(r, sides=16) for r in (0.04, 0.06, 0.04)], "
                    "path=[(0, 0, 0), (0, 0, 0.15), (0.06, 0, 0.3)], crease_deg=45)",
            limitations=("All outlines in one loft must share the same number of corners.",),
        ),
        _entry(
            "kind:sphere",
            "kind",
            "sphere",
            "Closed smooth sphere (or ellipsoid via ellipsoid(rx, ry, rz)) centred on its place.",
            tags=("made", "solid", "primitive", "round", "curved", CLOSED),
            aliases=("ellipsoid", "ball", "dome", "orb", "head", "joint"),
            contract={
                "units": "metres",
                "origin": "centre of the sphere/ellipsoid",
                "tessellation": "auto-sized to <= 0.5 mm chord stray unless rings/segments are given",
                "topology": "closed manifold with smooth outward normals",
            },
            limits=f"radius, or rx, ry and rz, above 0; rings from 2 and segments from 3, to {LIMITS['round_sides']:,}; {_DRAWN}",
            example="sphere(0.12, at=(0, 0, 0.12))  # or ellipsoid(0.15, 0.10, 0.12)",
        ),
        _entry(
            "kind:capsule",
            "kind",
            "capsule",
            "Closed hemispherical-capped cylinder from foot (0) to length (>= 2*radius) along axis.",
            tags=("made", "solid", "primitive", "round", "curved", "limb", CLOSED),
            aliases=("pill", "stadium", "rounded-bar", "limb", "tank"),
            contract={
                "units": "metres",
                "origin": "bottom pole at 0, top pole at +length along axis (length >= 2 * radius)",
                "topology": "closed manifold with smooth continuous normals",
            },
            limits=f"radius above 0; length at least 2 * radius; sides from 3 and rings from 1, to "
                   f"{LIMITS['round_sides']:,}; {_DRAWN}",
            example="capsule(radius=0.05, length=0.35, axis='+z')",
        ),
        _entry(
            "kind:sweep",
            "kind",
            "sweep",
            "Closed solid sweeping an outline along a path.",
            tags=("made", "solid", "profile", "curved", "pipe", "handle", CLOSED),
            aliases=("pipe", "hose", "frame", "handle", "rail", "extrude-along-path", "limb", "arm", "leg", "knee",
                     "elbow", "boot", "figure", "rounded end"),
            contract={
                "outline": "(width, height) rectangle or CCW 2D polygon (use greenware.geom.profile_*), or a list of "
                           "polygons, one per path point, all with as many points. loft(outlines, path=...) takes "
                           "those too, with no mitre, twist, rounded end or crease",
                "path": "3D points (2+ open, 3+ closed). Use geom.rounded_path for a stated bend radius. "
                        "Give up=(x, y, z) to fix the outline's starting +Y without jumping near upright.",
                "twist": "A number spreads total degrees along the path. A list gives the absolute angle at "
                         "each point, with linear interpolation. A closed sweep must turn its outline onto itself. "
                         "The last angle holds on the closing segment unless the first point is repeated with a final angle.",
                "crease_deg": "Smooth faces across edges within this angle (0 to 180); omit it for faceted outline "
                              "edges. Try 45 for a round tube with 16 outline sides.",
                "scale": "positive float or per-station scale list matching len(path). In a list each entry is a "
                         "number, or a (width, depth) pair that sizes the outline's x and y apart. Not with a list of "
                         "outlines",
                "round_ends": "metres each rounded end reaches past the path's end: one number, or (start, end). 0 "
                              "keeps it flat. Its rings thin at far levels as a capsule's do",
                "fold": "True lets a bend tighter than the outline is wide meet in a crease, as behind a knee, in "
                        "place of a refusal. Round the path there with geom.rounded_path and a radius under the "
                        "outline's reach. The path beside the bend must be longer than that reach times tan(half the "
                        "bend's angle). A sweep that creases keeps its full-detail steps, and its crease, at every far level. A crease_deg "
                        "under the bend's angle keeps the crease sharp; it softens toward the crease's ends, where the "
                        "fold is shallower than crease_deg. On a skinned figure, a sweep bends well at one joint: put "
                        "it on the upper bone and give the lower one a part as thick as the sweep at the joint, such "
                        "as a kneecap. Past more joints, end it at each and start another sweep on the next bone. The "
                        "build poses a sweep only where its path runs on past a joint whose next bone has no part as "
                        "thick as it, one bone at a time, and warns where triangles turn over. It does not check poses "
                        "where several bones turn together, a joint whose next bone has a part as thick, or a sweep "
                        "that ends at a joint; past about 130 degrees of bend such joints can turn tens of triangles "
                        "over",
                "topology": "closed manifold (end-capped or round-ended when open, torus-like loop when closed=True)",
            },
            limits=f"path of 2 to {LIMITS['outline_points']:,} points (3 or more when closed); {_OUTLINE}; scale above 0; "
                   f"crease_deg from 0 to 180; round_ends 0 or at least {LIMITS['round_end_least_m']:g} m; {_DRAWN}",
            example="sweep(geom.profile_circle(0.02, sides=16), geom.arc(0.2, 0, 180, plane='xz'), crease_deg=45)",
            limitations=("Path points and outlines are kept at every far level.",),
        ),
        _entry(
            "kind:revolve",
            "kind",
            "revolve",
            "Closed solid of revolution spinning a 2D (r, z) profile around axis. An open profile is capped to the "
            "axis. Repeat the first point for a ring.",
            tags=("made", "solid", "profile", "curved", "lathe", CLOSED),
            aliases=("lathe", "vase", "bottle", "rim", "wheel", "bell", "dish", "annulus"),
            contract={
                "profile": "2+ points [(r, h), ...] with r >= 0 and at least one r > 0. For an open centre keep the "
                           "outline off the axis. For a rounded rim repeat the first point at the end. "
                           "For a flat rim start and finish at the same height, as in "
                           "revolve([(.04,.01),(.04,0),(.05,0),(.05,.01)]). Unequal heights cap to the axis.",
                "angle": "degrees in (0, 360]; < 360 emits capped angular end faces",
                "crease_deg": "Smooth faces across edges within this angle (0 to 180). Omit for round circumferential "
                              "shading; use 0 for flat faceted sides.",
                "topology": "closed manifold with smooth circumferential normals by default",
            },
            limits=f"profile of 2 to {LIMITS['outline_points']:,} (r, z) points, r 0 or more and not all 0; angle above 0 "
                   f"and at most 360 degrees; sides {_ROUND}; crease_deg from 0 to 180; {_DRAWN}",
            example="revolve([(0, 0), (0.12, 0), (0.09, 0.15), (0.11, 0.25), (0, 0.25)])",
        ),
        _entry(
            "kind:cut",
            "kind",
            "cut",
            "Boolean subtraction: carve closed tool shapes out of a closed base solid.",
            tags=("made", "boolean", "csg", "cavity", "opening", "recess", CLOSED),
            aliases=("subtract", "difference", "hole", "opening", "cavity", "carve"),
            contract={
                "operands": "two or more closed shapes, the first one cut by the rest",
                "coplanar_tip": "overshoot cutting tool faces by 1-2 mm to prevent float32 coplanar artifacts",
                "hollow": "a hollow cylinder with a wall thickness w is a cylinder minus a narrower one: "
                          "cut(cylinder(r, h), cylinder(r - w, h + 0.004, at=(0, 0, -0.002))); start the inner one at "
                          "the floor's thickness for a cup, or revolve the wall's outline",
            },
            limits=f"a base and 1 or more tools; {_BOOLEAN}",
            example="cut(box(0.4, 0.4, 0.3), box(0.36, 0.36, 0.28, at=(0, 0, 0.02)))",
            limitations=("A ribbon, or a mesh with a hole in its surface, is open: it is refused.",),
        ),
        _entry(
            "kind:join",
            "kind",
            "join",
            "Boolean union: fuse two or more overlapping closed solids into one watertight manifold.",
            tags=("made", "boolean", "csg", "union", "fuse", "watertight", CLOSED),
            aliases=("union", "merge", "fuse", "combine"),
            contract={
                "operands": "two or more closed shapes",
                "result": "Watertight manifold with internal intersection faces removed. When a grazing tube "
                          "joint still refuses, try turning one tube around its own axis by half a facet "
                          "(5.625 degrees on a 32-sided tube).",
            },
            limits=f"2 or more shapes; {_BOOLEAN}",
            example="join(box(0.4, 0.2, 0.2), cylinder(0.08, 0.3, axis='+x', at=(0.15, 0, 0)))",
        ),
        _entry(
            "kind:intersect",
            "kind",
            "intersect",
            "Boolean intersection: keep only the volume shared by all operand closed solids.",
            tags=("made", "boolean", "csg", "clip", "chamfer", CLOSED),
            aliases=("intersection", "overlap", "clip"),
            contract={
                "operands": "two or more closed shapes that overlap",
                "result": "watertight manifold of the shared interior volume",
            },
            limits=f"2 or more shapes; {_BOOLEAN}",
            example="intersect(box(0.3, 0.3, 0.3), sphere(0.2))",
        ),
        _entry(
            "kind:bevel",
            "kind",
            "bevel",
            "A shape with its outward edges cut back, flat or rounded, to catch the light.",
            tags=("made", "solid", "edges", CLOSED),
            aliases=("bevel", "chamfer", "edge highlight"),
            contract={
                "shape": "a box, cylinder, sweep, loft, closed mesh, or what a cut, join or intersect leaves: the "
                         "edges it made are cut back with the rest. Where its round surfaces cross at a slant it "
                         "takes only a narrow one: bevel the shapes inside instead, join(bevel(a, 0.004), b)",
                "width": "metres cut back along each face. A width too large is refused with the largest that fits. "
                         "It is at most as wide as the triangles beside the edge, so a dense mesh takes only a narrow "
                         "bevel. "
                         "3 to 8 mm suits a prop a hand can hold, 1 to 2 cm a door or a beam",
                "edges": "'top', 'bottom', 'sides' or 'all', as the shape is made, before any turn. A cylinder, "
                         "loft or sweep runs from bottom to top along its axis or path; a mesh's top, or a Boolean's, faces "
                         "up (+Z)",
                "angle": "an edge's faces turn at least this many degrees, from 1 (a box's turn 90). A kind's smooth "
                         "edges, such as a cylinder's sides, never count; a mesh's go by the angle alone. Inward "
                         "corners stay sharp",
                "segments": "1 (flat) to 3. Each far level has one fewer, then no bevel; and over a cut, join or "
                            "intersect it narrows or goes where it is too wide for that level. asset.levels() keeps a "
                            "level for each. A box with every edge takes 44 triangles at 1 and 108 at 2. Flat faces "
                            "keep their normals, so the bevel alone turns from one to the next",
            },
            limits=f"width at least {LIMITS['bevel_least_m']:g} m, and no wider than fits; angle from 1 to below 180 "
                   f"degrees; segments from 1 to {LIMITS['bevel_segments']}; at most {LIMITS['bevel_edges']:,} edges cut",
            example="bevel(box(0.6, 0.4, 0.3), 0.01, edges='top')",
            limitations=("No sphere, capsule, revolve or growing kind: shape those with their own profile.",),
        ),
        _entry(
            "kind:mesh",
            "kind",
            "mesh",
            "Freeform indexed triangle mesh from NumPy arrays, with optional normals, uv0 and colors.",
            tags=("freeform", "numpy", "mesh", "custom", "vertex-color", CLOSED),
            aliases=("trimesh", "triangles", "custom-mesh", "freeform", "procedural"),
            contract={
                "positions": "(N, 3) finite float array in metres, 3 <= N <= 500,000",
                "indices": "(M, 3) uint32/int CCW outward-wound triangles, 1 <= M <= 1,000,000",
                "orient": "Pass 'outward' to repair triangle winding in each closed piece. Touching shells need "
                          "separate mesh calls. Leave it out for an open mesh. Authored normals and other "
                          "vertex data are preserved.",
                "normals": "optional (N, 3) unit vectors; computed automatically (with optional crease_deg) if omitted",
                "uv0": "optional (N, 2) texture coordinates; box-projected automatically if omitted",
                "colors": "optional (N, 3) or (N, 4) linear RGBA in [0, 1] exported as glTF COLOR_0",
                "values": "optional dict[str, (N,) float] per-vertex named channels packed in TEXCOORD_1..3",
                "weights": "Optional bone name to (N,) shares for a mesh on a skeleton. Give each vertex up to four "
                           "nonzero shares totalling one. Keep this group out of skin(). Read joints and weights "
                           "on a built part to check the result.",
                "storage": "packed 4-byte-aligned into <asset>.parts.bin (parts-2)",
            },
            limits=f"3 to {LIMITS['mesh_vertices']:,} vertices and 1 to {LIMITS['mesh_triangles']:,} triangles; colors from 0 to "
                   "1; crease_deg from 0 to 180",
            example="mesh(pos, idx, crease_deg=45.0, colors=rgba, orient='outward')",
        ),
        _entry(
            "kind:stem",
            "kind",
            "stem",
            "Closed tapering stalk growing along +Z, polygonal or round; supports bend and along= children.",
            tags=("growing", "plant", "foliage", "branch", "taper", CLOSED),
            aliases=("trunk", "stalk", "branch", "twig"),
            contract={
                "radius": "single float > 0 or (foot_radius, tip_radius) with foot > 0, tip >= 0",
                "bend": "degrees along the whole arc, like a turn about the stalk's own X axis",
                "along": "child parts may attach with along=0..1 on the surface of a stem",
            },
            limits=f"length above 0; {_RADIUS}; {_BEND}; sides {_ROUND}, or 'round'",
            example="stem(1.2, (0.04, 0.008), bend=12)",
        ),
        _entry(
            "kind:tube",
            "kind",
            "tube",
            "Closed smooth round tapering stalk/hose along +Z; emits wind channels only if behaviour('wind') is declared.",
            tags=("growing", "round", "taper", "limb", "pipe", CLOSED),
            aliases=("hose", "neck", "tail", "tapered-cylinder"),
            contract={
                "radius": "single float > 0 or (foot_radius, tip_radius) with foot > 0, tip >= 0",
                "wind": "no phase/kind wind channels unless asset.behaviour('wind') is explicitly called",
            },
            limits=f"length above 0; {_RADIUS}; {_BEND}",
            example="tube(0.4, (0.06, 0.04), bend=8)",
        ),
        _entry(
            "kind:ribbon",
            "kind",
            "ribbon",
            "Two-sided open blade/sheet along +Z with optional width profile and bend.",
            tags=("growing", "sheet", "two-sided", "foliage", "leaf", "thin"),
            aliases=("leaf", "blade", "petal", "sheet", "banner", "fin"),
            contract={
                "profile": "optional list of 2+ non-negative width multipliers along the length",
                "sidedness": "automatically marks its material doubleSided=True in the GLB",
            },
            limits=f"length and width above 0; profile 2 or more widths, 0 or more and not all 0; {_BEND}",
            example="ribbon(0.14, 0.05, profile=[0.2, 1.0, 0.8, 0.0], bend=25)",
            limitations=("Open sheet: cut, join and intersect refuse it, and give the thin loft to write in its place.",),
        ),
    ]
    closed = ", ".join(e["name"] for e in entries if CLOSED in e["tags"])
    for e in entries:
        if "operands" in e["contract"]:
            e["contract"]["operands"] += f": any {closed}, each with its own at= and turn="
    return entries


@lru_cache(maxsize=1)
def closed_kinds() -> frozenset[str]:
    """The part kinds that draw a closed solid, which cut, join and intersect take: those tagged CLOSED."""
    return frozenset(e["name"] for e in _kind_entries() if CLOSED in e["tags"])


def _api_entries() -> list[dict[str, Any]]:
    from greenware.author.asset import COUNT
    from greenware.levels.showing import SMALLEST_PX
    from greenware.bundle.values import SETS
    from greenware.matrix.placed import headless_runbook
    from greenware.measure._pictures import PICTURE_PIXELS
    from greenware.measure.capture import MOST_VIEWS as MOST_CAPTURES
    from greenware.measure.capture import WORK_PIXELS
    from greenware.measure.report import REPORT_CHARS
    from greenware.measure.vision import MOST_REGIONS
    from greenware.matrix.run import TIMEOUTS
    from greenware.ops.compare_views import MOST_VIEWS
    from greenware.ops.source import AROUND_MAX
    from greenware.readback import MAX_LEVEL
    from greenware.view.asks import MAX_SIDE, MAX_VIEWS, MIN_SIDE
    from greenware.view.labelled import MAX_SHEET_PIXELS
    from greenware.view.worker import DEFAULT_TIMEOUT_S

    view_time = f"each view drawn within {DEFAULT_TIMEOUT_S:g} s, unless GREENWARE_VIEW_CELL_TIMEOUT_S sets another"

    slots = 2 * len(SETS)  # named values: one slot is the part's, and behaviour('wind') takes two more

    return [
        _entry("api:update", "api", "update", "Update a placed Greenware asset in a saved Blender scene or Unreal map and reopen it.",
               aliases=("saved scene", "update placed", "placed copy", "reimport", "update scene", "painted weights",
                        "transfer preview", "Blender rig", "IK"),
               contract={"engine": headless_runbook(), "placement": "Use the exact Blender collection name or Unreal actor label when multiple placements match.",
                         "original": "For a Blender character, give the installed bundle folder. Keep the same bones, "
                                     "authored clip, slots, level count, materials and attachments. Keep a key on repeated parts.",
                         "preview": "Use preview=True to write a weight report and paired pictures at the saved frame. "
                                    "The artist can cancel by stopping here. Keep the original scene and both bundles.",
                         "approval": "Only after the artist approves that exact transfer, pass changes.rig.approval to "
                                     "update with preview omitted and a new out. A changed scene or revision needs a fresh preview.",
                         "bundle": "For Blender, compare the original and revised attachment rows. Position can "
                                   "change. Keep each point's name, parent node, key and local frame. A new part declared "
                                   "before a mount's part in the same group needs key=. Keep the original "
                                   "merge mode so project material slots keep their names.",
                         "scene": "If your tools cannot list the handoff, ask for the exact paths to the editable "
                                  "program, original bundle, saved scene and camera record.",
                         "out": "Write the revised scene or project to a new folder. The result reports whether it reopened and gives the engine log path."},
               limits=f"engine 'blender' ({TIMEOUTS['blender']:,} s) or 'unreal' ({TIMEOUTS['unreal']:,} s)",
               example="update(bundle='out/lamp_shelf', engine='blender', scene='Workshop.blend', out='updated-workshop')"),
        _entry("api:importers", "api", "importers",
               "Write local helpers for Blender, Unreal, Godot, Unity, three.js and Roblox Studio, or static s&box ModelDoc sources.",
               aliases=("importer package", "install addon", "sbox", "s&box", "vmdl"),
               contract={"out": "A new folder for project helpers, or the local s&box project's Assets folder with sbox=.",
                         "all_helpers": "True adds Unreal skin probe source, Godot add-on, Unity and three.js packages and Studio capture scripts to the default Blender and Unreal packages. Existing edits are preserved. Use separately from sbox.",
                         "sbox": "A checked static bundle. Read the returned omissions. Compile and inspect in the s&box editor."},
               example="importers(all_helpers=True, out='engine-addons')\nimporters(sbox='out/bench', out='Scratch/Assets')"),
        _entry(
            "api:asset",
            "api",
            "Asset",
            "What build(p) returns. It holds parts, authored materials, bones, joints, sockets, collision, gameplay, levels, targets, and behaviours.",
            tags=("core", "authoring", "program"),
            aliases=("build", "program"),
            contract={"name": "matches ^[A-Za-z][A-Za-z0-9_-]{0,63}$ and must match filename <name>.gw.py"},
            limits=f"name {_NAME}, the same as the program file's; at most {LIMITS['parts']:,} parts",
            example="asset = Asset('workbench')",
        ),
        _entry(
            "api:scene",
            "api",
            "Scene",
            "Several assets placed together: a .scene.gw.py program names each asset's own program, places it any number "
            "of times, and gives every asset the same shared values.",
            tags=("authoring", "scene"),
            aliases=("scene program",),
            contract={
                "program_file": "the scene's own is <name>.scene.gw.py, matching Scene('<name>'); build it by its path, as any program",
                "environment": "Optional sky, sun_color and fog in linear RGB. sun points toward the light, +Z up. "
                               "Set fog_distance in metres for mist. The game chooses whether to apply these "
                               "settings. Comparison pictures keep their own light.",
                "asset": "the asset's .gw.py program, by its path from the scene's own folder: beside it or below it, "
                         "with forward slashes. Build each asset on its own first. The scene's build runs it again, "
                         "once for each set of params, and asks for trust where that asset's own build would",
                "place": "at=(x, y, z) metres; turn=degrees about +Z, or (rx, ry, rz); params= replaces that asset's "
                         "PARAMS. The same program with other params is another asset. A unique key= gives a "
                         "placement a stable node name when another placement is removed",
                "shared": "each name must be in every placed asset's PARAMS. Placement overrides win. "
                          "Build warns and check fails on different module, palette, pivot_rule or attachment_names. "
                          "Use ground, centre or corner for pivot_rule to check the rest mesh. List exact names in "
                          "attachment_names for interchangeable pieces. All variants of one asset keep its names.",
                "targets": "draw_calls= and triangles= for the whole scene, a draw being one material of one copy: a "
                           "miss fails the build and names each asset's share, unless warn= names that target",
            },
            limitations=(
                "Its build writes out/<scene>/: each asset's bundle once, under assets/, and <scene>.scene.glb, in which "
                "each placement is a node sharing its asset's mesh, with a sidecar of totals. picture, measure and check "
                "take out/<scene>/ whole. matrix checks full-detail placements in three.js and Blender. "
                "For static assets Unreal reopens an instanced map and checks every placement. Godot also "
                "checks scenes with a unique key on every placement, including characters and moving parts at rest. "
                "Give matrix the individual bundle under assets/ for project roles, other engines or far levels.",
                "check of out/<scene>/assets/<asset> runs its own program. Review that asset separately before "
                "granting trust. A scene carries no test clip. Play it in the asset's own GLB.",
            ),
            limits=f"at most {LIMITS['scene_assets']} different assets and {LIMITS['scene_placements']:,} placements",
            example="scene = Scene('street')\nscene.shared(module=0.6)\nlamp = scene.asset('lamp.gw.py')\n"
                    "scene.place(lamp, at=(8, 2, 0), turn=90)\nscene.place(lamp, at=(16, 2, 0), turn=90)\n"
                    "scene.targets(draw_calls=30, triangles=60_000)",
        ),
        _entry(
            "api:part",
            "api",
            "Asset.part",
            "Add one part with shape, group, material, optional parent (on=PartRef|BoneRef), placement, named values and colours (each may be a function of the vertices' positions and normals), motion (moves=), and key= to name it.",
            tags=("core", "authoring", "placement", "hierarchy", "joints"),
            aliases=("add-part", "place", "key", "group a part"),
            contract={
                "placement": "at=(x, y, z) in parent frame (or along=0..1 on a growing parent); turn=deg or (rx, ry, rz) deg",
                "group": "set group= on each part; several parts can share a group name",
                "region": "for an atlas, name the image that this part should use",
                "values": "dict[str, float] carried to every vertex; a "
                          "value may instead be a function f(positions, normals) returning one finite number per vertex. "
                          "It is called in the program's own process with the vertices each level draws: (n, 3) float64 "
                          "arrays in the part's frame, seams counted twice, again at each far level, so a far level "
                          "carries values for its own vertices. No level number is given: write a value as a function "
                          "of place. A wrong shape, a number that is not finite, a colour outside 0 to 1 or a function "
                          "that raises is refused with the part and the value",
                "colors": "a function f(positions, normals) returning (n, 3) or (n, 4) linear colours from 0 to 1, written "
                          "to COLOR_0, called as a value's is; for one colour, give the material a base_color",
                "key": "optional name for the part, whatever the order parts are declared in; also a moving part's glTF node "
                       "name. A placed copy still updates after a new part is added in another group, or declared later, unless its "
                       "key= is the group's own name. "
                       "A new part declared before one that moves or has an attachment point, in the same group, needs key=",
            },
            limits=(f"along from 0 to 1; values at most {slots - 1} by name ({slots - 3} with behaviour('wind')), each "
                    "a finite 32-bit float, or a function giving one for each vertex; colors from 0 to 1; key and "
                    "group names " + _NAME),
            example="door = asset.part(box(0.8, 0.04, 2.0, at=(0.4, 0, 1.0)), group='door', material='wood', on=wall, at=(-0.4, -0.1, 0), moves=hinge('z', (-90, 0)), key='front_door')\n"
                    "# a wet sleeve: wetness rising from the cuff, 0, to the shoulder, 1\n"
                    "def wet(positions, normals):\n    return positions[:, 2] / 0.6\n"
                    "asset.part(sweep(geom.profile_circle(0.06), [(0, 0, 0), (0, 0, 0.6)]), group='sleeve', "
                    "material='cloth', values={'wet': wet})",
            example_line="asset.part(sweep(geom.profile_circle(0.06), [(0, 0, 0), (0, 0, 0.6)]), group='sleeve', "
                         "material='cloth', values={'wet': lambda positions, normals: positions[:, 2] / 0.6})",
        ),
        _entry(
            "api:parts",
            "api",
            "Asset.parts",
            "Batch-add many parts of one shape from NumPy arrays or Python lists in one call. The record is identical to looping part().",
            tags=("batch", "numpy", "arrays", "foliage", "instancing"),
            aliases=("batch", "array-parts", "scatter"),
            contract={"broadcasting": "scalar arguments broadcast; array arguments must agree on length N along axis 0",
                      "region": "one atlas region shared by every copy",
                      "values": "a value or colors= given as a function goes to every copy; copies share one shape, so "
                                   "it is called once for each level and every copy carries its answer. For values that "
                                   "differ between copies, give n numbers"},
            limits=f"the same as part's; at most {LIMITS['parts']:,} parts in the asset",
            example="asset.parts(box(0.05, 0.05, 0.05), group='rivets', material='metal', at=coords)",
        ),
        _entry(
            "api:material",
            "api",
            "Asset.material",
            "Declare an authored PBR material with base_color, metallic, roughness, double_sided, alpha_mode (OPAQUE, MASK or BLEND), and embedded PNG/PIL/NumPy textures.",
            tags=("material", "pbr", "color", "texture", "alpha"),
            aliases=("pbr", "texture", "color", "base_map", "mr_map", "normal_map", "normal map", "occlusion_map", "ambient occlusion"),
            contract={
                "base_color": "linear (r, g, b) / (r, g, b, a) in [0, 1] OR sRGB hex '#RRGGBB' / '#RRGGBBAA'",
                "maps": "PNG bytes, PIL.Image, or NumPy array (H, W[, 3|4]) uint8 or float [0, 1]",
                "upright": "An image's first row is V=0, and built-in shapes put V=0 at the foot. For a sign, label or "
                           "poster on a box or cylinder pass np.asarray(image)[::-1], or it hangs upside down. A mesh "
                           "with its own uv0 can put V=0 at the top instead.",
                "mr_map": "glTF packing: G = roughness, B = metallic; factors default to 1.0 when map is given without explicit scalar",
                "normal_map": "linear RGB or RGBA tangent-space normals, positive Y up (OpenGL): green above 128 where the "
                              "surface faces the picture's first row. A map with green down needs 255 - green. A map "
                              "turned with [::-1] to stand upright on a box or cylinder does too. A grayscale height "
                              "map needs conversion. Through 0.1.7 green was read the other way up in three.js and in "
                              "Greenware's pictures: rebuild, and drop any inversion added to make up for it",
                "normal_scale": "nonnegative scale for the normal's X and Y components, 1 by default",
                "occlusion_map": "red channel of a linear map. Reuse mr_map to pack occlusion, roughness and metallic",
                "occlusion_strength": "0 leaves ambient light unchanged and 1 uses the full map (default)",
                "glow": "linear RGB in [0, 1] or sRGB '#RRGGBB' for a self-lit surface",
                "glow_strength": "brightness of glow, 1 by default. Use 0 to turn off or above 1 for a bright lamp",
                "alpha_mode": "'OPAQUE', 'MASK' (with alpha_cutoff in [0, 1]), or 'BLEND'",
                "warnings": "any part using a material not in built-in roles and not declared here emits a gray-fallback build warning",
            },
            limits=(f"metallic, roughness and alpha_cutoff from 0 to 1; a map at most {LIMITS['texture_dim']:,} pixels a "
                    f"side and {LIMITS['texture_bytes'] // 1_048_576} MiB as PNG; the bundle's maps and mesh() arrays together "
                    f"at most {LIMITS['binary_bytes'] // 1_048_576} MiB"),
            example="asset.material('hull_paint', base_color='#355E3B', metallic=0.15, roughness=0.55)",
        ),
        _entry(
            "api:atlas",
            "api",
            "Asset.atlas",
            "Pack several named images into one material. Define it in a module shared by the family and give "
            "each part its region. Fewer material changes on a mesh. Batching across objects depends on the game.",
            tags=("atlas", "packing", "texture", "family"),
            aliases=("texture sheet", "gutter", "tile"),
            contract={
                "images": "region names to PNG, PIL or NumPy images as for material(). Same keys and sizes "
                          "produce the same upright layout regardless of declaration order",
                "gutter": "positive texels per edge, 4 by default. Each tile repeats into its own margin. "
                          "Check smaller images at distance and increase the gutter if colours leak",
                "replace": "swap base images by region name at the same dimensions, preserving UVs and geometry",
                "mr_maps": "optional roughness (green) and metallic (blue) maps for every tile, same dimensions",
                "normal_maps": "optional +Y tangent normal map for every region at its original size. One normal_scale",
                "occlusion_maps": "optional red-channel maps by region at the same sizes. One occlusion_strength",
                "glow": "all regions share one glow colour as for material()",
                "glow_strength": "brightness of glow, 1 by default",
            },
            limits="UVs in [0, 1] per region. Image and binary limits as for material().",
            example="asset.atlas('shop', {'wall': brick, 'tile': roof})\n"
                    "asset.part(box(1, .2, 1), group='front', material='shop', region='wall')",
            example_line="asset.atlas('shop', {'wall': brick, 'tile': roof})  # part(..., material='shop', region='wall')",
        ),
        _entry(
            "api:palette",
            "api",
            "Asset.palette",
            "Check material colours, visible pixels and finishes against family slots. A miss warns by default. "
            "Use targets(palette=True) to refuse it.",
            tags=("palette", "swatches", "family"),
            aliases=("colour palette", "swatch"),
            contract={"slots": "names to color (hex sRGB or linear RGB or RGBA), roughness and metallic. "
                               "Each colour and finish must match one complete slot. Pass the same dict through "
                               "declare.family() to all assets."},
            limits="One palette. Checks the original maps and material factors before vertex paint or lighting.",
            example="asset.palette({'slate': {'color': '#465568', 'roughness': .7, 'metallic': 0}})",
        ),
        _entry(
            "api:unwrap",
            "api",
            "Asset.unwrap",
            "Lay groups' parts flat into one square image together, so a texture lies on them at the texels a metre "
            "asked. Seams fall where the surface creases; a flat face is laid flat exactly, a curved one by xatlas. "
            "Every level uses the same image. There is one UV set: none is made for baked light.",
            tags=("uv", "unwrap", "texel", "seams", "checker"),
            aliases=("texel-density", "unwrapping"),
            contract={
                "size": "the image's side in texels, a power of two; left out, the smallest that holds the charts",
                "within": "the share either side of texels_per_metre that measure accepts; outside it, a warning",
                "mesh_uvs": "'keep' (mesh() parts keep their own UVs) or 'unwrap'",
                "far_levels": "They use level 0's image, so check past_padding at distance. To preserve a curved rail at "
                              "full detail, draw it once with m = draw(tube(1.2, .05, bend=40)) and use "
                              "mesh(m.positions, m.indices, normals=m.normals) as the part shape. This costs more "
                              "triangles but uses identical geometry at every level.",
            },
            limits=(f"size from 16 to {LIMITS['texture_dim']:,}, and any map the size of the layout; each group in one "
                    "unwrap(), with no block() or show_from() rule and no parent that hides it at level 0. Needs the "
                    "unwrap extra (xatlas), whose wheels in the lock are for Windows and Linux x86_64, none for Linux "
                    "aarch64"),
            example="asset.unwrap(['wall', 'rail'], texels_per_metre=128, size=1024)",
        ),
        _entry(
            "api:moves",
            "api",
            "hinge / slide",
            "Articulate a moving part as its own glTF node (hinge rotates in degrees; slide translates in metres; limits must contain 0).",
            tags=("joints", "kinematics", "articulation", "door", "drawer", "wheel"),
            aliases=("hinge", "slide", "joint", "door", "drawer", "turret"),
            contract={
                "axis": "'x'/'y'/'z' or '+x'/'-x'/... or any non-zero 3D vector (normalized in part frame)",
                "angle, travel": "the limits (low, high): hinge takes angle in degrees, slide takes travel in metres",
                "pivot": "the moving part's own origin (place geometry offset inside the shape if the hinge is on an edge)",
            },
            limits="(low, high) with low below high and low <= 0 <= high, 0 being the place as drawn",
            example="moves=hinge('z', (-95, 0))  # or moves=slide('-y', (0, 0.35))",
            limitations=("Moving parts cannot currently be combined with a skeleton (bones) on the same asset.",
                         "A moving part must be drawn at full detail: build refuses one that appears only at far levels "
                         "(JOINT_NOT_AT_FULL_DETAIL). Hang a far stand-in under a part that is there at every level."),
        ),
        _entry(
            "api:attach",
            "api",
            "Asset.attach",
            "Add a named attachment socket (socket_<name> node) on a part, riding with its moving part or bone.",
            tags=("socket", "attachment", "hardpoint", "grip", "muzzle"),
            aliases=("socket", "mount", "hardpoint", "anchor", "attachment point"),
            contract={
                "node": "emitted as empty node socket_<name> in level 0 GLB",
                "at": "In the owning part's local frame. With part(box(...), at=(0, 0, 1)), a socket at "
                      "(0, 0, 0.2) is at Z=1.2 m in the asset if the part is a root with no turn. Putting the "
                      "1 m offset inside box(..., at=(0, 0, 1)) instead moves the geometry and leaves the "
                      "socket at Z=0.2 m. Check position_m in measure. For the centre of an opening, use the midpoint of "
                      "its opposing inner faces. A grip on the surrounding material occupies a different place.",
                "on": "The socket inherits the owning part's axes, including its joint motion.",
                "turn": "Rotate the socket in that part's local frame, in degrees, like part(turn=). "
                        "Zero rotation gives right +X, front -Y and up +Z.",
                "facing": "Alternatively give a local front vector with facing= and an optional up= reference. "
                          "Up defaults to +Z. Supply a nonparallel up for a vertical front. "
                          "Use measure to check the final asset-space front, up and position_m.",
            },
            limits="name a letter, then letters, digits, - and _, at most 57 characters (its node is socket_<name>)",
            example="asset.attach('lamp', on=post, at=(0, 0, 0.5), facing=(1, 0, 0), up=(0, 0, 1))",
        ),
        _entry(
            "api:bone",
            "api",
            "Asset.bone",
            "Define a hierarchical skeleton bone with optional humanoid role; parts placed on=bone are skinned with blended joint weights.",
            tags=("skeleton", "skin", "rig", "character", "animal", "animation"),
            aliases=("skeleton", "rig", "skin", "armature", "humanoid"),
            contract={
                "frame": "first bone (on=None) is root in asset frame; child at/toward are in parent bone's frame (+Z along parent)",
                "helper": "use greenware.geom.bone_world_frame + bone_toward to aim child bones by world direction",
                "rule": "in a skeletal asset, every part must sit on a bone (or on a part that sits on a bone)",
                "roles": "optional Unity HumanBodyBones snake_case (e.g. 'hips', 'spine', 'head', 'left_hand'); omit for animals/creatures",
            },
            limits=f"at most {LIMITS['bones']} bones; length 0 or more; each humanoid role once",
            example="spine = asset.bone('spine', on=hips, length=0.35, role='spine')",
            limitations=("Rigid moving joints (moves=) cannot be combined with bones yet.",),
        ),
        _entry(
            "api:clip",
            "api",
            "Asset.clip",
            "Add a named skeletal animation to every level and keep the diagnostic test clip separate.",
            tags=("animation", "keyframe", "skeleton", "motion"),
            aliases=("key frame", "animation clip", "timeline", "quaternion"),
            contract={
                "name": "Start with a letter. Use up to 64 letters, digits, underscores or hyphens. "
                        "Names must differ even ignoring case. The names test and reset are reserved.",
                "times": "Give at least two sample times in seconds. Start at zero and increase strictly at float32 precision.",
                "rotations": "Map bone names or handles to one nonzero xyzw quaternion per sample.",
                "translations": "Map bones to xyz shifts in metres. Both kinds of track use asset rest axes "
                                "and pass motion to children. Unkeyed channels stay at rest.",
            },
            limits="At least one rotation or translation track on an existing bone",
            example="asset.clip('Lift', times=[0, 1], translations={'hips': [(0, 0, 0), (0, 0, .1)]})",
        ),
        _entry(
            "api:slot",
            "api",
            "Asset.slot",
            "Name a swap slot: its groups leave as their own skinned mesh on the one skeleton, a node a game shows, hides or swaps by name.",
            tags=("skeleton", "skin", "character", "apparel", "swap"),
            aliases=("swap slot", "apparel", "outfit", "clothing", "wardrobe", "modular character"),
            contract={
                "groups": "several groups may share a slot; a group goes in one slot; groups in no slot stay in the asset's own mesh",
                "name": "names the slot's GLB node and mesh, a root of the scene on the asset's one skin, and its row in the "
                        "sidecar's slots; only on an asset with bones; it must differ, even by case, from the asset's, its "
                        "bones' and the other slots'",
            },
            example="asset.slot('jacket_a', groups=['jacket_a_body', 'jacket_a_sleeve'])",
        ),
        _entry(
            "api:skin",
            "api",
            "Asset.skin",
            "Choose how groups on bones are weighted: smooth=True for one skin that bends across several joints "
            "(libigl's bounded biharmonic weights, solved along the surface), rigid=bone for hard gear that stays on "
            "one bone, over=body_group to make clothes bend with the body. Groups named nowhere keep the joint-planes rule.",
            tags=("skin", "rigid", "smooth", "character", "garment"),
            aliases=("skin weights", "rigid gear", "hard gear", "bbw", "libigl", "clothing", "weight transfer"),
            contract={
                "groups": "a group's name or a list; with smooth=True and no groups, every group not named in another "
                          "skin() call",
                "rigid": "a bone (its handle or name): every vertex of the groups on it, weight 1, wherever the parts "
                         "sit. One bone a group: give each side's gear its own group (boot_L, boot_R)",
                "over": "a body group or list of groups underneath the garment. Copy weights from nearby, similarly "
                        "facing triangles. Fill folds from connected matches. A disconnected piece without a match "
                        "keeps its joint planes with a warning. Use inside() and measure to check the fit.",
                "smooth": "held to each bone where it is nearest, outside the joints' blend bands and clear of every "
                          "other bone (three times as far, or a quarter of the bone's length further), smooth between, "
                          "so a free band lies wherever two bones meet, at a branch (the hips and both thighs) too; a "
                          "piece that holds no bone (a tube with no rings along it) keeps the joint planes, and the "
                          "build warns. Under 2% of a vertex's weight from a bone not next to its leading bone fades "
                          "away; more from a bone over two steps away in the skeleton (the right shin, for the left "
                          "thigh) is kept and the build warns",
            },
            limits=f"at most {LIMITS['skin']} skin() calls per asset. Pass a list of groups that share the same "
                   "bone or weighting rule in one call.",
            example="asset.skin('leg', smooth=True)\nasset.skin(['boot_L', 'sole_L'], rigid=foot_l)\n"
                    "asset.skin('trousers', over='leg')\nasset.inside('leg', 'trousers', fit='worn')",
            limitations=(
                "Smooth and over= need libigl, the optional extra skin. The refusal gives the command for the Python that "
                "runs Greenware, uv pip install --python \"<that Python>\" \"libigl>=2.6\".",
                "Far levels copy weights from the nearest point on each part's own full-detail surface. "
                "Keep a skinned part at level zero, and use drawn kinds or drop a mesh group from level one.",
                "An over= source must be on the body, outside slots, without rigid or transferred weights. "
                "Give each garment its own group. Inspect skeleton.weights.groups for matched, filled and unmatched counts.",
                "A bone of length 0 holds no smooth weight; a part much wider than its bone is long may lean on the "
                "next bones, so weight it rigid or leave it to the joint planes.",
                "Conflicts are refused: a group rigid on two bones, both rigid and smooth, or named twice.",
            ),
        ),
        _entry(
            "api:levels",
            "api",
            "Asset.levels",
            "Declare far levels (2 to 6) with grouped rules for keeping, thinning, folding, dropping and using stand-ins.",
            tags=("far-levels", "performance", "thin", "drop", "stand-in", "fold", "calibration"),
            aliases=("drop", "thin", "far-levels", "stand-in", "show_from", "replaces", "block", "fold", "calibrate",
                     "card", "crossed cards", "simplify", "decimate", "shared_images", "blend", "geomorph"),
            contract={
                "fraction": "With simplify(.5) on a group, each level aims for half the previous triangles. "
                            "Seams and boundaries can stop it early. Set a triangle target for a hard budget.",
                "error": "Relative meshoptimizer limit between 0 and 1, with positions, normals, UVs and paint. "
                         "A lower error keeps more detail. Requires Node and the pinned meshoptimizer archive.",
                "pixels": "Use levels(2, last=card(pixels=256)) for two crossed views of a fixed asset. "
                          "Each view has 32 to 1024 pixels per side. Cover uses opaque texels only on that level.",
                "stopping": "Stops at the first unchanged transition. Every explicit level must be reached, "
                            "and every retained level must draw triangles. With targets(cover_by_band=...), the "
                            "build chooses thin's survivors and widths by measuring each band, and stops at the "
                            "first level that cannot hold, saying why.",
                "fold": "fold(\"leaf\") on a stalk group draws each stalk while a leaf on it (or the leaf it is on) is "
                        "drawn, at its own width, so no leaf floats. Into another group, never round in a loop.",
                "drop": "drop(2) leaves the group out from level 2 onward. 'thin' applies to growing parts only. "
                        "Greenware switches a level in where what it leaves out draws 1.5 px; build warns when the "
                        f"asset is then under {SMALLEST_PX} px, with the step; only build gives that note, not measure.",
                "show_from": "show_from(2) reveals an authored group from level 2 onward. It still follows "
                             "its parent's visibility. On bones it needs mesh(..., weights=...). show_from(1, until=2) "
                             "leaves at level 2. replaces('near', 1) pairs a stand-in with what it replaces so the "
                             "switch distance uses surface difference instead of full width.",
                "shared_images": "shared_images=True embeds textures in level 0 only; far levels keep material names "
                                 "for importers to reuse level 0's maps.",
                "blend": "blend=True stores what each vertex becomes at the next level (_NEXT_POSITION, _NEXT_NORMAL, "
                         "_NEXT_TEXCOORD_0) on every level before the last or before a crossed card, so an engine can "
                         "slide one level into the next before the swap. three.js: blendLevels(). sidecar.blend.gap_m "
                         "says how far each finished blend is from the next level. simplify() then reduces each level "
                         "from the one before.",
                "block": "block(2) replaces a dense, static group by one box from level 2 onward if the closed "
                         "parts together occupy at least 85% of the box. The box follows the first part's axes. "
                         "For sparse or moving parts, author a stand-in with show_from(2).",
            },
            limitations=("One skeleton drives every level. Inspect rest and bent rows on the distance sheet.",
                         "Keep at least one part per slot and a body at every level for Unreal. "
                         "Use the importer's visibility helper to hide clothing at all distances."),
            limits=f"count from {COUNT[0]} to {COUNT[1]}, level 0 included; drop, show_from and block from level 1 to the last; block "
                   "only where the closed parts fill at least 85% of their box",
            example="asset.levels(count=3, leaf=\"thin\", stalk=fold(\"leaf\"), detail=drop(1), standin=show_from(1))",
        ),
        _entry(
            "api:collider",
            "api",
            "Asset.collider",
            "Place a named, invisible collision shape of a chosen size. Use it for blockers, rails and cushioned seats.",
            tags=("physics", "collision", "gameplay"),
            aliases=("collider", "named collider", "blocker", "hitbox"),
            contract={
                "shape": "Pass box(...) or capsule(...). Give each collider its own name.",
                "at, turn, on": "Use at= and turn= to place the shape. With on=part, it uses that part's frame and follows its joint or bone.",
                "shape_geometry": "A collider adds no visible geometry or draw call. Use collision(groups=..., shape=...) to fit a proxy to existing geometry.",
            },
            limits="a box with no radius, or a capsule; each name once",
            example="asset.collider(box(2.0, 0.08, 0.9), name='rail_blocker', on=deck, at=(0, 0.48, 0.45))",
        ),
        _entry(
            "api:collision",
            "api",
            "Asset.collision",
            "Fit native collision proxies ('box', 'capsule', or 'hull') to named groups at level 0.",
            tags=("physics", "collision", "collider", "gameplay"),
            aliases=("fitted collider", "physics"),
            contract={
                "groups": "each group gets at most one collider; rigid assemblies require fixed groups; skinned groups must stay on one bone",
                "shape": "a hull's corners are the group's own vertices. A reduced hull still holds every vertex, its "
                         "corners then stand outside the group, and a warning gives the growth in millimetres",
            },
            limits=(f"a hull at most {LIMITS['hull_points']} corners: a larger one is reduced, and refused if it would "
                    f"stand out more than {LIMITS['hull_growth'] * 1000:g} mm for each metre of the group's longest side "
                    f"(never less than {LIMITS['hull_growth_m'] * 1000:g} mm)"),
            example="asset.collision(groups=['chassis', 'cab'], shape='box')",
        ),
        _entry(
            "api:gameplay",
            "api",
            "Asset.gameplay",
            "Attach surface tags, mass_kg, switchable damage states and custom JSON under project={namespace: data}.",
            tags=("gameplay", "metadata", "surface", "mass"),
            aliases=("surface", "mass_kg", "metadata", "damage", "broken", "destructible"),
            contract={
                "damage": "Named states in initial order, such as {'intact':['lid'], 'broken':['pieces']}. "
                          "Use lower-case names. List each rigid group once. Unlisted groups and collision stay shared. "
                          "Use the asset importer. A raw GLB shows every state. For a scene or Studio, build "
                          "one state's parts without damage=.",
                "surface": "dict[group, lower_snake_name]",
                "mass_kg": "finite positive float, the whole asset's",
                "project": "dict[namespace, plain JSON] carried verbatim for project tools",
            },
            limits=(f"surface names a lower-case letter, then lower-case letters, digits and _, at most 32 characters; "
                    f"mass_kg above 0 and at most {LIMITS['mass_kg']:,.0f}; project at most {LIMITS['project_bytes'] // 1024} KiB "
                    "as JSON"),
            example="asset.gameplay(surface={'body': 'steel'}, mass_kg=12.5, project={'game': {'tier': 2}})",
        ),
        _entry(
            "api:behaviour",
            "api",
            "Asset.behaviour",
            "Opt in to wind, sliding to the next far level or a colour multiplier from root to tip.",
            tags=("wind", "foliage", "plant", "behaviour", "level_slide", "colour_ramp"),
            aliases=("wind", "behavior"),
            contract={
                "opt_in": "omit on non-wind assets so no plant channels (phase/kind) or wind.png are generated",
                "reference_height": "optional positive float metres; defaults to asset height",
                "name": "choose 'wind', 'level_slide' or 'colour_ramp'. For level_slide, declare far levels. "
                        "Multiply slide.x, slide.y and slide.z in metres in the node's author axes by 0 to 1 "
                        "before switching to the next mesh.",
                "root, tip": "for colour_ramp, give #RRGGBB or linear RGB. The ramp multiplies existing colours "
                             "in linear light from root_height (default asset bottom) to root_height + reference_height.",
            },
            limits="once each. Wind and colour_ramp take reference_height. Sliding leaves four authored values, two with wind.",
            example="asset.behaviour('wind', reference_height=6.0)",
        ),
        _entry(
            "api:targets",
            "api",
            "Asset.targets",
            "Declare targets checked on every build: triangles={0: 5000, 1: 2000} by level, closed=[groups], max_gap_m=0.002, warn=[names] for advisory ones.",
            tags=("targets", "budget", "qa", "closure", "gaps"),
            aliases=("budget", "triangles", "closed", "max_gap_m"),
            contract={
                "triangles": "dict[level_int, max_tris] (e.g. {0: 8000, 1: 3000})",
                "max_gap_m": "maximum allowed gap in metres at joined parts",
                "palette": "True to require the declared palette, including image pixels",
                "texels_per_metre": "positive (lowest, highest) band on every mapped part and far level. "
                                    "See texel_density in measure. At least one map is needed.",
                "closed": "group name or list of groups required to be watertight manifolds",
                "cover_by_band": "opt-in 1.2 m strip cover tolerance across far levels (plants/foliage): one share, "
                                 "or a share by far level ({1: 0.10, 2: 0.30}); only the levels named are judged. "
                                 "In each 10 cm band it divides the absolute change in mean cover across eight side "
                                 "views by the larger of 5% and level 0's cover. Check the crown separately. One side "
                                 "or the view from above can change more. Leaves outside the strip thin first. "
                                 "A hard target calibrates thinned groups and stops at the first unattainable level. "
                                 "With warn=['cover_by_band'] it only measures the authored levels.",
                "warn": "tuple/list of target names treated as warnings instead of build errors. A target missed "
                        "and not warned fails the build with TARGET_FAILED and leaves out/<asset> "
                          "as it was; what it drew, with its sheet, goes to out/<asset>.failed to look at with "
                          "picture, measure and read. check, matrix and the importers refuse that folder (FAILED_BUNDLE), "
                          "and the next build that meets its targets clears what Greenware wrote there",
            },
            limits="triangle budgets and their levels whole numbers, 0 or more; max_gap_m 0 or more; warn names targets "
                   "given in the same call",
            example="asset.targets(triangles={0: 6000}, closed=['chassis'], max_gap_m=0.002)",
        ),
        _entry(
            "api:inside",
            "api",
            "Asset.inside",
            "Warn of each place where `inner` shows through `outer`, and say how it fits there: fit='worn' for "
            "clothes over a body, 'set' for a part set into a solid, 'held' for a part held in a hollow. The build and "
            "measure look at rest and in each pose of the test clip. They list the places in shows_through, worst "
            "first, and what they could not check in inside_not_checked.",
            tags=("qa", "clothing", "layers", "fit", "character"),
            aliases=("shows_through", "shows through", "poke through", "clipping", "clothes", "lining"),
            contract={
                "inner": "what stays inside: a group's name, a part's handle, or a list of them. A warning says how far "
                         "out it stands in millimetres, where (in the asset's frame), and in which pose. A part that "
                         "is wholly outside is reported too",
                "outer": "what covers it. Inner may leave by an opening: below a jacket's hem, past a cuff, out of an "
                         "open case. What passes through a side is reported, so give a vest real armholes",
                "fit": "no default: 'worn', clothes over a body, out where the body comes through to the garment's "
                       "outside; 'set', a core, peg or spring in a solid, out wherever it leaves outer's material; "
                       "'held', bottles in a crate, a drawer in a chest, out where it passes through a wall to the "
                       "other side, as through a side or a shelf, while sinking into a wall is no fault. Say 'worn' "
                       "for a ring, a glove or a shoe on the body and a jacket's lining (build a ring with revolve: of "
                       "a cut() one, a finger out is measured to its far end); 'held' for a lid on a jar, with the "
                       "neck its own part, and a lining in a case. A wheel in its arch is no inside() question: its "
                       "clearance is measure's gap",
                "margin": "metres inner must stay inside outer's surface at rest, 0.002 by default. Nearer is reported, "
                          "so a flush fit, such as a drawer's front in its case, needs margin=0",
                "ends": "'open' (default): the flat ends of an outer tube, stem, loft, sweep, cylinder or revolve are "
                        "openings, like a sleeve's. 'closed': they are walls, as on a case. Other shapes are walls all "
                        "round, so leave a mesh() sleeve open at its ends",
            },
            limits=f"fit one of 'worn', 'set', 'held'; margin a finite number, 0 or more; ends 'open' or 'closed'; at "
                   f"most {LIMITS['inside']} calls an asset",
            example_line="asset.inside('trousers', 'jacket', fit='worn')",
            example="asset.inside('trousers', 'jacket', fit='worn')\nasset.inside('core', 'robot', fit='set')\n"
                    "asset.inside('bottles', 'crate', fit='held', margin=0.001, ends='closed')",
            limitations=(
                "It looks at full detail only, and a hinge or slide only where it rests.",
                "The fit is the author's to say. One that plainly does not match, as 'set' "
                "with almost none of inner in outer's material, gets a note in inside_not_checked; the rule is not "
                "changed.",
                "'worn' is for clothes. Said of a tray, crate, cupboard, chest or lid, what sinks into its floor, a "
                "shelf or its top is reported as showing through, and a drawer through a divider may not be: say "
                "'held'. No note says so.",
                "The distance is to outer's nearest side, so a narrow spike is reported a little short, and one in a "
                "steep dent, such as a spring in a cushion's tufted pit, or for a thin-walled hollow inner part much "
                "too short. For a part that leans out it may give the place alone. Build again after the move to see.",
                "A part out of a wall and on past its edge, as a foot out of a shoe's side and above it, is measured to "
                "its far end and placed there: the distance, the place and the move asked for are all too far. One out "
                "through two walls, as a tray too wide for an open cabinet, may give one alone; the other shows on the "
                "next build.",
                "Held: of a part through a wall between two hollows, the side that reaches less far is the one "
                "reported; where that side comes near another wall, as a drawer's rim by the chest's side, it may be "
                "measured only to that other wall, as 10 mm for 20, with a second row placed but not measured.",
                "Of a garment of several cut() pieces, a body part out between them is placed right, but how far may "
                "be short, as 5 mm for 10, or not measured.",
                "Sleeves whose ends sink into the body inside a closed torso give false rows of about 9 mm in a T-pose: "
                "start each sleeve at the body's side.",
                "Worn, a hood or a cup-shaped shoulder pad with the head or shoulder inside gets the note that nothing "
                "of it is inside; with the head 10 mm through, a row with no distance comes beside the 10 mm one.",
                "A bulge that ends just below a thick garment's hem may give a row with no distance, a millimetre or two "
                "above the hem. A bottle leaning through a crate's rim, just past its side, may give no row, or one "
                "measured to its top.",
                "A nearly flat open mesh() sheet needs its front facing out.",
                "Where these leave a question open, read the drawn parts with greenware.read and measure them in "
                "code of your own. The check's time is in a build's timing_s, under measuring.",
            ),
        ),
        _entry(
            "api:streams",
            "api",
            "streams",
            "Deterministic per-feature RNG streams: pick = streams(p.seed), then pick('leaf') is a NumPy Generator, so adding one feature never shifts another.",
            tags=("determinism", "random", "seed", "procedural"),
            aliases=("rng", "random", "seed"),
            contract={"isolation": "each stream name hashes independently from the integer seed"},
            limits="seed a whole number; each stream named by text that is not empty",
            example="pick = streams(p.seed); jitter = pick('bolts').uniform(-0.002, 0.002, 8)",
        ),
        _entry(
            "api:params",
            "api",
            "PARAMS",
            "Declare what a PARAMS value allows with `from greenware import declare`, so a value outside it is refused "
            "at build, never clamped, and the sidecar lists each one; a plain value still works. Compare the ends of "
            "each range with build(program, extremes=12).",
            tags=("authoring", "program", "parameters"),
            aliases=("declared parameters", "slider", "range", "shared values", "palette"),
            contract={
                "default": "what a plain value was: build(p) sees it, and params= at build replaces it",
                "step": "enforced: a value off the steps from lowest is refused, and so is a highest off them. A "
                        "value within a millionth of a step is built as given, not moved",
                "suggest": "(from, to) that usually looks right. Outside it a build warns",
                "options": "text, numbers, True or False, at most 64. 1 and 1.0 are one option; True and 1 are two",
                "family": "SKIER = declare.family('skier', ...) in a module beside the programs; each program writes "
                          "PARAMS = {**SKIER, ...}, and its sidecar records the family's module, digest and values. "
                          "Replacing one builds with a warning, and the sidecar records it under the family's replaced",
                "describe": "one line, at most 200 characters",
            },
            limitations=("One bundle's parameters, with the values it was built with: source(program, params=True), "
                         "or the sidecar's params and families.",
                         "A scene warns when its assets took one family with different values or declarations.",
                         "Changing only a description or a unit changes the fingerprint and the output id, not the "
                         "geometry: both cover the sidecar."),
            example="PARAMS = {'height': declare.number(1.78, 1.5, 2.0, step=0.01, unit='m', describe='standing "
                    "height'), 'skis': declare.choice('race', ['race', 'park']), 'coat': declare.color('#C03020'), "
                    "'seed': declare.seed(7)}\nsource('programs/skier.gw.py', params=True)",
        ),
        _entry(
            "api:edit",
            "api",
            "edit",
            "Apply atomic exact text replacements against a verified source revision id, rebuild, and auto-rollback on error.",
            tags=("workflow", "edit", "revision", "mcp"),
            aliases=("patch", "replace", "revise"),
            contract={
                "base": "current 64-hex source id returned by source() or the last successful build/edit. "
                        "If source(program=...) returns source: null after a failed first build, "
                        "correct the draft with a workspace file tool and build its path. With only MCP, "
                        "preserve the draft and build the corrected text with a fresh filename and matching asset name.",
                "replacements_schema": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": LIMITS["edit_replacements"],
                    "items": {
                        "type": "object",
                        "required": ["old", "new"],
                        "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
                    },
                },
                "rollback": "if syntax, record, geometry, or hard targets fail, the program file is restored unchanged",
            },
            limits=f"1 to {LIMITS['edit_replacements']} replacements; the edited program at most "
                   f"{LIMITS['program_bytes'] // 1_048_576} MiB",
            example="edit('programs/crate.gw.py', base=src_id, replacements=[{'old': '0.4', 'new': '0.5'}])",
        ),
        _entry(
            "api:measure",
            "api",
            "measure",
            "Compact CPU measurements (bounds of the asset and of each group, each attachment point's place and "
            "facing, draw calls, group closure summary, joins, flush_faces z-fighting, a mesh() part that crosses "
            "itself, exact gaps and sets of touching parts).",
            tags=("workflow", "measure", "qa", "gap", "flush-faces", "draw-calls", "frames", "attachments", "studs"),
            aliases=("gap", "closure", "flush_faces", "z-fighting", "bounds", "group bounds", "attachment frame",
                     "self_crossing", "contacts", "floating parts", "disconnected parts", "studs"),
            contract={
                "studs": "studs=True or --studs projects one asset's rest bounds, sockets and colliders into Roblox Studio XYZ studs (0.28 m/stud): Greenware (x, y, z) maps to Studio (x, z, -y), so front -Y maps to Studio +Z and up +Z maps to Studio +Y. Use separately from gap, gaps, contacts, brief or detail='full'.",
                "grid": "optional Studio constraint dict (CLI: --grid '@grid.json' — quote '@...' in PowerShell) with any of footprint ({x: [lo, hi], z: [lo, hi], step}), planes ({left|right|bottom|top|front|back: {at, step}}), sockets ({name: {at: [x, y, z], step}}), and tolerance (default 0.0001 studs). Read grid.ok and signed offsets.",
                "detail": "'summary' (default: the build report's; its lists of targets, crossing parts, groups and attachment points are cut by size and say how many they left out, in targets_not_shown (targets_not_met_not_shown of them not met), self_crossing_not_shown, not_checked_not_shown, groups_not_shown and attachments_not_shown; flush faces and open parts by group likewise, in each level's flush_faces_not_shown and closure.open_not_shown; a far level counts the open parts it shares with level 0 in closure.open_as_level_0. Those groups are the ones level 0 lists, or counts in its own open_not_shown: ask with detail full to see them) or 'full' (every row and field, and the parts record's warnings, with no size limit: it leads with size, its characters and rows; ask for it only for per-part closure, 1.2 m strip cover, or the rows the summary left out)",
                "gap": 'two strings for surface distance in metres. A group name works only when it '
                       'identifies one part in the whole record, and that part must be present at the selected level. '
                       'For a multipart group use the specific part ID, even when only one member is present at that '
                       'level. For example, MCP JSON {"gap": ["0", "2"]} or CLI --gap 0 2. IDs start at '
                       'zero in the program\'s part order; the bundle\'s <asset>.parts.json lists their groups.',
                "flush_faces": "reports coplanar co-oriented overlapping faces across distinct parts (z-fighting risk), with their materials. looks_same marks a pair of one plain material with flat faces, which looks the same whichever is drawn; those come last. Omitted when clean",
                "contacts": "contacts=True or --contacts finds sets of parts touching within 0.01 mm at rest, "
                            "including parts with no on= link. Each part counts once. Inspect separate sets in clay. "
                            "Use detail full for every ID and group. Query gap or gaps separately.",
                "gaps": 'measure several pairs from one build in order. Give gaps=["0:2", "0:3"] or --gaps 0:2 0:3. '
                        'Each side follows the gap rule. For a ribbon, stem or tube on its parent, measure from the '
                        'foot. Zero may mean overlap. Ask for detail full for every pair. Both gap and gaps return '
                        'only the requested distances.',
                "groups": "each group's box at level 0 in the asset's frame (Z up, front -Y): min, max and size in metres",
                "attachments": "each attachment point at rest: position_m, front (its own -Y), up and turn_deg in the asset's "
                               "frame; under gltf, the same place and directions in the GLB's scene at rest, after the "
                               "node's parents (Y up, front +Z), with the parent node as under unless at the root. Full adds "
                               "node (socket_<name>) and right",
                "self_crossing": "mesh() parts whose surface passes through itself, first: pairs of crossing triangles, the "
                                 "first pair as triangles (rows of indices, from 0), near_m in the asset's frame and "
                                 "near_part_m in the part's own; place_count and places, the same for each of the "
                                 "first 8, when it crosses itself in separate places; then parts too large to check, as checked: false with "
                                 "triangle_count and a note (not a fault); omitted when none. A crossing is named when "
                                 "it is deeper than 1e-5 of the part's size and than 1 micrometre (for points given "
                                 "about the mesh's own origin; where the part is placed does not matter). A part "
                                 "folded flat onto itself is not reported",
                "bundle": "also out/<asset>.failed, what a build that missed its targets drew, as any bundle",
            },
            limits=(f"the summary is the build report's: every row when they all fit in {REPORT_CHARS:,} characters, "
                    "else each list cut to its share with a count of the rows left out; detail='full' has no limit"),
            example="measure('out/crate', gap=['lid', 'body'])",
        ),
        _entry(
            "api:sheet",
            "api",
            "sheet",
            "Render look-1 GPU review sheets (sheet.png, values.png, optional wind.png) with optional close-up side/part/distance filtering.",
            tags=("workflow", "render", "visual", "inspect", "look-1"),
            aliases=("render", "preview", "screenshot", "views"),
            contract={
                "device": "auto retries a crashed, timed-out or lost renderer once, then requests a CPU draw. "
                          "The returned device gives its recovery_reason. Use gpu to require hardware, cpu for "
                          "software. Each cell has its own time limit.",
                "sides": "subset of ['front', 'right', 'back', 'left', 'top', 'bottom']",
                "parts": "list of group names or part id strings to isolate",
                "wind": "True renders only wind.png; default build omits wind.png unless behaviour('wind') is declared",
                "clay": "True uses opaque gray and omits the values sheet. Over MCP use picture(kind='sheet', clay=True).",
            },
            limits=view_time,
            example="sheet('out/crate', sides=['front', 'left'], parts=['door', 'frame'])",
            limitations=("Over MCP, call picture with no cameras: it draws the same sheet.",),
        ),
        _entry(
            "api:compare_views",
            "api",
            "compare_views",
            "Compare saved pictures of one view before and after a change, or from two engines: changed pixels, where "
            "they are, colour difference and whether the outline moved.",
            tags=("workflow", "visual", "inspect", "qa", "opencv"),
            aliases=("image diff", "picture comparison", "visual regression", "heatmap", "silhouette comparison"),
            contract={
                "pictures": "before and after, or pairs={'front': {'before': 'a.png', 'after': 'b.png'}, ...}. PNG, JPEG, "
                            "WebP, BMP or TIFF, of one size and camera, best lossless. For Greenware pictures draw both with "
                            "each=True, the second with cameras='<first>.cameras.json', follow=False, and compare their "
                            "<name>.1.png files, which have no title.",
                "settings": "options is for every pair. A pair can carry its own beside before and after, and None there "
                            "switches one off.",
                "regions": f"{{'name': [x, y, width, height]}} in pixels from the top left, up to {MOST_REGIONS} a view, each "
                           "measured and cropped",
                "foreground": "the whole frame, or one of these. alpha=True: what alpha covers by half or more. "
                              "background=[r, g, b]: all but that colour, within tolerance (12) in each channel. "
                              "masks=['a.png', 'b.png']: white is foreground. Outlines are then compared too.",
                "matte": "[r, g, b], the colour a partly transparent picture is shown over. Without it or alpha such a "
                         "picture is refused.",
                "threshold": "a pixel counts as changed when a channel differs by this many of 255 or more (18), or when "
                             "one outline covers it and the other does not",
                "sensor_shift": "[right, down] in whole pixels, for a second picture whose camera window moved by that much. "
                                "Shading that sticks to the screen then shows as change. Compares the whole frame.",
                "answer": "for each view and region changed_px, rms and max_delta; for each view also mean_delta, "
                          "silhouette_iou (1 is the same outline), edge_p95_px, how far apart 95% of the edges are at most, "
                          "and largest_changes, up to five boxes [x, y, width, height]",
                "files": "overview.png, views.json, and in view-00 and on: change.png (brighter is a larger change, pink is "
                         "covered only before and cyan only after), outlines.png, and crops",
            },
            limits=f"{MOST_VIEWS} pairs, {PICTURE_PIXELS:,} pixels a picture; out must be new",
            example="compare_views('review', before='a.png', after='b.png')",
            limitations=("It measures pictures, not the asset. A change can be intended, and an unchanged outline can "
                         "hide a change of depth: compare more than one angle.",),
        ),
        _entry(
            "api:qa_run",
            "api",
            "qa_run",
            "Review a set of matched pictures an engine saved, before and after a change: many views, changed objects, depth "
            "and normals, held-out views, and motion over a sequence.",
            tags=("workflow", "visual", "inspect", "qa", "motion", "engine", "opencv"),
            aliases=("capture review", "qa run", "visual regression set", "motion review", "sparkles", "optical flow"),
            contract={
                "manifest": "JSON beside the pictures: {'schema': 'greenware.capture/1', 'views': [{'name': 'front', 'before': "
                            "'before/front.png', 'after': 'after/front.png'}, ...]}. Files are in its folder or below. "
                            "Optional at the top: asset, scene, metadata, and labels such as {'2': 'door'} for IDs.",
                "view": "optional: regions, threshold, matte, and alpha, background with tolerance, or masks, as compare_views "
                        "has them; camera, light and pose, your own names; split 'holdout' for a view kept out of sight "
                        "while working, else 'train'",
                "data": "optional PNGs. ids: the after picture's objects, grey or R + 256 G + 65536 B, 0 is background. depth: "
                        "two linear grey pictures, with depth_scale and depth_threshold. normals: two RGB pictures in one "
                        "frame, with normal_degrees (5).",
                "sequence": "sequence, a name, and frame, a number, on two or more views with the same camera, light and split, "
                            "evenly spaced. Each side is measured frame by frame: movement in pixels, and repeated frames. "
                            "new_repeats counts frames that stand still only after the change.",
                "sparkles": "finds specks and thin streaks at least this much brighter than their surroundings, and says if the "
                            "other picture has them and if they last more than one frame",
                "flow": "takes movement out between frames and measures the colour change that is left. Needs a sequence.",
                "answer": "warnings to look at first, the most changed views, sequences, and totals for each split. qa.json has "
                          "every measure, and index.html shows every pair with a slider.",
            },
            limits=f"{MOST_CAPTURES} views, {WORK_PIXELS / 1e6:,.0f} million pixels in all; out must be new",
            example="qa_run('captures.json', 'review')",
            limitations=("It draws nothing: your engine saves the pictures. Its warnings are reasons to look, not faults.",),
        ),
        _entry(
            "technique:studio",
            "technique",
            "Compare two GLB files from any program (experimental)",
            "Experimental: draw two GLB files from the same cameras under one light, review what changed with qa_run, and find "
            "the node, material and triangle behind a pixel. One file alone is compared with its own clay.",
            tags=("technique", "experimental", "visual", "inspect", "glb", "external", "opencv"),
            aliases=("studio", "compare glb", "glb diff", "reference model", "external glb", "texel", "triangle picking"),
            contract={
                "status": "experimental: it can change or go in a later version. Python functions and python -m "
                          "greenware.measure.studio, with no greenware command and no MCP tool.",
                "study": "greenware.measure.studio.study('new.glb', 'out', reference='old.glb') writes capture/ with the pictures "
                         "and review/ as qa_run does. views and held_back are as picture takes them, and at can name a node. "
                         "turn=180 lights the backs, and hide names materials to leave out.",
                "pick": "greenware.measure.studio.pick('new.glb', 'out', 1, [[430, 200]]) gives node, mesh, primitive, material, "
                        "triangle, the place on it and its UV, for a pixel [column, row] of view 1.",
                "read": "docs/studio.md",
            },
            limitations=("Files are drawn still, without clips or shape keys, in Greenware's light and not your engine's.",),
            example="study('new.glb', 'studies/radio', reference='old.glb')",
        ),
        _entry(
            "api:picture",
            "api",
            "picture",
            "Draw a bundle from cameras you choose (an eye and a target, or a named part or attachment point seen from "
            "a direction, at a distance or fitted to the frame; perspective or orthographic) on one labelled look-1 "
            "sheet, and save the cameras beside it to draw the same views again.",
            tags=("workflow", "render", "visual", "inspect", "camera", "part", "angle", "look-1"),
            aliases=("camera", "view", "viewpoint", "angle", "closeup", "screenshot", "see", "zoom",
                     "clay", "blockout", "untextured", "gray model", "grey model"),
            contract={
                "clay": "clay=True draws opaque matte gray without maps, paint, glow or transparency. Judge form "
                        "from six asset angles or a scene orbit. Reuse pictures/clay.cameras.json without clay to "
                        "see the paint from those cameras. Use kind='sheet' for far levels and character poses.",
                "device": "auto retries a crashed, timed-out or lost renderer once, then requests a CPU draw. "
                          "The returned device gives its recovery_reason. Use gpu to require hardware, cpu for "
                          "software. Each cell has its own time limit.",
                "kind": "With no cameras and no kind, the review sheet; kind='distances', 'values' or 'wind' gives one "
                        "part of it. camera takes your own views. orbit circles the asset in eight 45-degree steps, 25 degrees "
                        "above level. sides gives six orthographic elevations. parts isolates each selected group.",
                "grid": "[rows, columns], row-major, up to nine cells. With preset kinds, views overrides cells in "
                        "order. Use {} to keep a preset camera.",
                "overlays": "Choose attachments for socket dots, colliders for collision wireframes, or both. "
                            "In a view, {'attachment_labels': ['handle']} names the selected dot. "
                            "{'attachment_facing': 'handle'} shows that socket's measured front. Both can be used "
                            "without a sheet-wide overlay. The cube below each view shows world orientation.",
                "views": "up to 9 dicts. Each is {'eye': [x, y, z], 'target': [x, y, z]}, or {'at': '<group or attachment "
                         "point>', 'from': 'front_right', 'distance': 1.5}, or 'fit': True in place of distance. Optional "
                         "keys: up, fov_deg (40) or ortho_height in metres, projection ('orthographic', with fit), "
                         "size (pixels, or [width, height]), label, attachment_labels, attachment_facing. Set "
                         "ortho_height to fix its vertical span in metres. Read the bar length from its label. For automatic scale use "
                         "the view keys 'projection': 'orthographic' and 'fit': true in place of ortho_height.",
                "views_framing": "Use either eye and target, or at with distance or fit. Fit frames the named group's "
                           "box, so other groups can fall outside the picture. For a whole asset at a chosen angle "
                           "use at='asset:all' with fit and a direction, then inspect the picture. "
                           "An attachment is a point; aim at it with a distance.",
                "distance": "metres from the centre of the part's box (or from the attachment point), not from its "
                            "surface",
                "from": "front_right when not given; or front, back, left (-X), right (+X), top, bottom, front_left, back_left, "
                        "back_right (a corner looks down from 25 degrees above level), or [x, y, z] from the thing "
                        "toward the camera",
                "level": "the far level to draw: 0 for views, and the cameras file's own level for cameras, unless "
                         "given",
                "notes": "the result's notes say when a part aimed at covers no pixels, when the eye is inside a "
                         "part's box, a selected socket is missing, a socket label does not fit, or a label has "
                         "characters no font here draws",
                "frame": "the asset's: metres, Z up, front -Y. The cameras file gives each camera in the GLB's frame "
                         "too (Y up, front +Z), under gltf",
                "files": "<bundle>/pictures/<name>.png and <name>.cameras.json, outside the file inventory: check and "
                         "the fingerprint never see them. A second call with the same name replaces them",
                "cameras": "the cameras file an earlier picture wrote draws the same views again. With follow (the "
                           "default) a view aimed at a named thing looks at it where it is now, so it survives an "
                           "edit; without, every saved camera is drawn exactly",
                "views_pose": "Draws the authored rest pose unless given pose={'jib': 35}: degrees for a hinge, metres for "
                        "a slide, by moving part, inside its limits. Try both ends of each joint for clashes.",
                "result": "the picture's path (and the image over MCP), the cameras file, each view's resolved camera, "
                          "label and rectangle on the sheet, the device, sheet_size and image_tokens_estimate",
                "bundle": "also out/<asset>.failed, what a build that missed its targets drew, as any bundle",
            },
            limits=(f"at most {MAX_VIEWS} views; each side from {MIN_SIDE} to {MAX_SIDE:,} pixels, and at most "
                    f"{MAX_SHEET_PIXELS:,} pixels a sheet: a refusal names the largest size that fits; {view_time}"),
            example="picture('out/crate', views=[{'at': 'lid', 'from': 'front_right', 'fit': True}, "
                    "{'eye': [1.2, -2.0, 0.8], 'target': [0, 0, 0.4]}])",
        ),
        _entry(
            "api:source",
            "api",
            "source",
            "Read a whole .gw.py program, or slices of a longer one by line or substring match, returning its base source id.",
            tags=("workflow", "source", "read"),
            aliases=("read-source", "grep", "revision history", "lineage"),
            contract={
                "budget": "with no find and no line, the whole program; in a longer one, find='symbol' jumps to the region you "
                          "want to edit",
                "program": "Reads .gw.py programs. If the shell cannot open skill Markdown, use "
                         "discover(ids=['guide:program-contract']) or discover(ids=['guide:review-and-measures']) "
                         "for live guidance.",
                "params": "params=True lists each PARAMS entry with what it allows, read without running the program",
                "history": "Read the ledger with source(program='out/bench', history=True). Earlier rows remain in bench.history.json.",
            },
            limits=(f"around from 0 to {AROUND_MAX} lines on each side; all excerpts together can return up to "
                    f"{LIMITS['source_lines']} lines, with line numbers for the first 50 matches; the whole program without "
                    "find or line; "
                    f"{LIMITS['source_chars']:,} characters a read"),
            example="source('programs/crate.gw.py', find='hinge')",
        ),
        _entry(
            "api:check",
            "api",
            "check",
            "Rebuild a bundle and verify its integrity. Compare names with an earlier bundle before updating a placed copy.",
            tags=("workflow", "check", "verify", "determinism"),
            aliases=("verify", "reproduce", "diff"),
            contract={
                "trust": "check runs the program. Start with first_look or greenware trust --bundle FOLDER. "
                         "Received programs need the prepared Docker runner or explicit native approval.",
                "reports": "fingerprint, output_id, exact moved vertices/nodes, MaterialChange "
                           "(including embedded PNG hash diffs), and sidecar changes",
                "against": "an earlier bundle for the same asset. Read name_changes for groups, attachment points, "
                           "joints, material roles and colliders that were added, removed or may have been renamed. "
                           "A removed or possibly renamed name can break a placed copy even when check passes.",
                "bundle": "not out/<asset>.failed, a build that missed its targets: check refuses it with "
                          "FAILED_BUNDLE naming them, as matrix does, for it is only to look at. Build again once the "
                          "program meets them",
            },
            example="check(bundle='out/revised/crate', against='out/crate')",
        ),
        _entry(
            "api:error",
            "api",
            "GreenwareError",
            "The one error every operation raises when it refuses: a closed code, a plain message, and next, the step "
            "to try.",
            tags=("workflow", "error", "refusal"),
            aliases=("error", "refusal", "exception", "refused", "failure"),
            contract={
                "code": "a closed upper-case code, such as BAD_ARGUMENT, BAD_GEOMETRY, MISSING_PACKAGE, NO_BUNDLE or SOURCE_CHANGED",
                "message": "what was refused and why, in plain words, with no absolute paths",
                "next": "the step to try, in words an author can act on: the argument to change, or the choices that exist",
                "routes": "the SDK raises it (catch greenware.GreenwareError); the command line prints the code and next "
                          "step, or with --json {\"error\": {\"code\", \"message\", \"next\"}}, and exits 2; an MCP tool "
                          "returns that JSON as its error",
            },
            example="error = GreenwareError('BAD_ARGUMENT', 'width must be above 0', 'give a width such as 0.4')",
        ),
        _entry(
            "api:draw",
            "api",
            "draw",
            "What one shape draws, as NumPy arrays: inspect it with code of yours before you return it.",
            tags=("readback",),
            aliases=("drawn arrays", "draw back", "own check"),
            contract={
                "shape": "any shape from greenware: every kind, a cut, join or intersect, a bevel, a mesh(); its own "
                         "at= and turn= apply. A stem or ribbon comes back foot at its origin: along= is the part's",
                "level": "0 to 5: the far level to draw it at, as a part whose group keeps it draws it (fewer round "
                         "sides, segments and bevel strips); a group's thin, drop and block rules are the asset's",
                "draw": "a Drawn: positions (n, 3), normals (n, 3), uv0 (n, 2), values {name: (n,)} as a mesh() "
                        "carries them, colors (n, 4) or None, all float64 copies; indices (m, 3) int64, counter-"
                        "clockwise seen from outside; bounds, the lowest and highest corner; triangles. The same "
                        "names mesh() takes",
            },
            limitations=(
                "SDK only, inside or outside a program: no command-line operation and no MCP tool.",
                "The build writes these as 32-bit floats, in the asset's frame once the part is placed.",
                "A refusal is the build's own: a bevel too wide for its shape, a mesh facing against its normals.",
                "draw checks a bevel only at the level it draws, and a build checks every far level that draws the "
                "part, so a width draw takes can still be refused at a far level: draw those levels too.",
            ),
            limits=f"level from 0 to {MAX_LEVEL}; the shape's own limits, as a part's",
            example_line="lo, hi = draw(bevel(box(0.4, 0.3, 0.2, at=(0, 0, 0.1)), 0.02)).bounds",
            example="import numpy as np\nfrom greenware import Asset, bevel, box, draw\n\ndef build(p):\n"
                    "    a = Asset('plinth')\n    body = bevel(box(0.4, 0.3, 0.2, at=(0, 0, 0.1)), 0.02)\n"
                    "    lo, hi = draw(body).bounds\n"
                    "    if not np.allclose([lo, hi], [(-0.2, -0.15, 0), (0.2, 0.15, 0.2)]):\n"
                    "        raise ValueError(f'the bevel moved the bounds: {lo}, {hi}')\n"
                    "    a.part(body, group='plinth', material='stone')\n    return a",
        ),
        _entry(
            "api:read",
            "api",
            "read",
            "A bundle read back as NumPy arrays, part by part, at rest: for questions no measure settles.",
            tags=("readback",),
            aliases=("read back", "read back arrays", "own measure"),
            contract={
                "bundle": "the bundle's folder, out/<asset>, as build wrote it; also out/<asset>.failed, what a "
                          "build that missed its targets drew, as measure reads it",
                "level": "the far level to read, from 0 to the bundle's last",
                "read": "a Built: asset, level, levels (how many the bundle holds), bounds, part(number or group "
                        "of one part), group(name) for all of a group's parts; "
                        "parts, each a Part with id, group, material, node (the moving part it rides in, or None) "
                        "and the arrays draw gives (values holds every named value the bundle stores), and for a "
                        "skinned part joints (n, 4), indexes into bones, and weights (n, 4); bones, each with name, "
                        "parent, length and rest, its 4x4 frame, to pose it; colliders as the bundle stores them "
                        "(center, axes, size, axis, radius, length or points); attachments with the numbers measure "
                        "reports (position, front, up, right, turn)",
            },
            limitations=(
                "SDK only: no command-line operation and no MCP tool.",
                "Metres, +Z up, front -Y, at rest: a moving part is where it rests, not where it moves to.",
                "The GLB merges parts by material; read splits them back by the part number each corner carries.",
                "Copies: changing an array changes no bundle and no later build.",
            ),
            limits="level from 0 to the bundle's last; a bundle as build wrote it",
            example="from greenware import measure, read\n\nrifle = read('out/rifle')\n"
                    "receiver, bumper = rifle.part('receiver'), rifle.part('bumper')\n"
                    "gap = receiver.positions[:, 1].min() - bumper.positions[:, 1].max()\n"
                    "print(round(gap, 6), measure(bundle='out/rifle', gap=['receiver', 'bumper']).gap['metres'])",
        ),
    ]


def _geom_entries() -> list[dict[str, Any]]:
    return [
        _entry(
            "geom:curves",
            "geom",
            "greenware.geom curves",
            "Pure-NumPy curve and frame generators: arc, bezier, catmull_rom, rounded_path, and parallel_frames.",
            tags=("geom", "numpy", "curve", "spline", "sweep", "frames"),
            aliases=("arc", "bezier", "catmull_rom", "parallel_frames", "rounded_path"),
            contract={
                "pure": "pure NumPy arrays, never mutates Asset",
                "samples": "arc, bezier and catmull_rom take samples= for the number of path points",
                "rounded_path": "Replaces corners of a 2D or 3D polyline with tangent arcs of the given radius. "
                                "Choose steps per bend. With closed=True omit the repeated first point. "
                                "If bends overlap, reduce the radius or lengthen the segment.",
                "frames": "parallel_frames returns (T, N, B) with N x B == T and zero-seam holonomy distribution when closed=True",
            },
            limits="samples 2 or more; rounded_path radius above 0 and steps 2 or more; catmull_rom alpha from 0 to 1",
            example="path = geom.rounded_path([(0, 0, 0), (0, 0, 0.3), (0.2, 0, 0.3)], 0.08)",
        ),
        _entry(
            "geom:guides",
            "geom",
            "greenware.geom guides",
            "Strips along your own path, for hair cards, long leaves and trim: ribbon_guide and resample_guide.",
            tags=("geom", "numpy", "guide", "strip", "hair", "foliage"),
            aliases=("ribbon_guide", "resample_guide", "hair card", "hair strand", "leaf along a path"),
            contract={
                "facing": "normal is the way the strip faces at the first point. It follows the bends from there and "
                          "twist, in radians at each point, turns it.",
                "width": "half_width runs from the path to each edge. A strip wider than its bend is refused.",
                "uvs": "U runs across the strip and V from root to tip by distance.",
                "blender": "In a checkout, tools/blender_guides.py turns named paths into curves to edit and samples "
                           "them again. See docs/guides.md.",
                "characters": "example:saltline models hair on two whole characters: saltline/barista.gw.py and "
                              "saltline/afterglow.gw.py.",
            },
            example="p, faces, uv = geom.ribbon_guide(path, (0, -1, 0), half_width=.01)",
        ),
        _entry(
            "geom:profiles",
            "geom",
            "greenware.geom profiles",
            "For exact fillets use the solids extra (technique:exact-edges). For loft or sweep use the NumPy profiles "
            "profile_rect, profile_rounded_rect and profile_circle.",
            tags=("geom", "numpy", "profile", "outline", "loft", "sweep"),
            aliases=("profile_rect", "profile_rounded_rect", "profile_circle", "fillet"),
            contract={"winding": "guaranteed counter-clockwise with positive signed area, centred on (0, 0)"},
            limitations=("For a circular fillet on an existing solid see technique:exact-edges.",),
            limits="width, height and radius above 0; a bevel or radius under half the smaller side; sides 3 or more",
            example="prof = geom.profile_rounded_rect(0.08, 0.05, radius=0.01)",
        ),
        _entry(
            "geom:mesh-ops",
            "geom",
            "greenware.geom mesh & color ops",
            "Pure-NumPy helpers for mesh() and material(): compute_normals, box_project_uv, mirror_mesh, merge_meshes, srgb_hex, fill, surface.",
            tags=("geom", "numpy", "mesh", "mirror", "normals", "uv", "color", "ray", "polygon"),
            aliases=("compute_normals", "box_project_uv", "mirror_mesh", "merge_meshes", "srgb_hex", "fill", "surface"),
            contract={
                "mirror_mesh": "mirrors coordinates, flips triangle winding (0, 2, 1) to keep positive volume, and reflects normals; "
                               "with bones, joints and weights it also returns them, each influence on its _L/_R pair",
                "srgb_hex": "converts sRGB '#RRGGBB' or '#RRGGBBAA' to linear RGBA floats in [0, 1]",
            },
            limits="crease_deg from 0 to 180; axis 'x', 'y' or 'z'; merge_meshes takes meshes with as many arrays each",
            example="mp, mi, mn = geom.mirror_mesh(pos, idx, axis='x', normals=nrm)",
        ),
        _entry(
            "geom:strips",
            "geom",
            "greenware.geom UV strips",
            "Combine repeating textures with pack_strips. Supply a StripPatch per chart and read the resulting "
            "StripLayout, its StripMesh vertex maps and its StripRegion bounds.",
            tags=("geom", "atlas", "texture", "uv", "tiling"),
            aliases=("pack_strips", "StripPatch", "StripLayout", "StripMesh", "StripRegion"),
            contract={
                "patches": "Name each StripPatch and give its source, UVs and triangle indices. "
                           "Gather every vertex channel with source_vertices, then use the returned indices and uv0.",
                "periods": "Map source names to image widths and heights in pixels. Paint each set of uint8 maps "
                           "with layout.paint(images). Regions follow input order.",
                "axis": "Pack along u or v. The other axis repeats at the least common multiple of source periods.",
                "seam": "Use compact, or tangent with positions and the optional SciPy runner.",
                "safe_mip": "Highest isolated bilinear level under aligned 2 by 2 box filtering.",
            },
            limits="Whole pixel padding and power-of-two alignment. The result must fit max_size.",
            example="patch = geom.StripPatch('oak', uv0, indices)\n"
                    "layout = geom.pack_strips({'seat': patch}, {'oak': (128, 128)})",
        ),
        _entry(
            "geom:fairing",
            "geom",
            "greenware.geom closed surface editing",
            "Use smooth_mesh to soften bumps and remesh to change the mean edge length on a closed shell.",
            tags=("geom", "mesh", "smooth", "sculpt", "libigl"),
            aliases=("smooth_mesh", "remesh"),
            contract={
                "amount": "fraction of the move to the neighbours' mean per iteration, from 0 to 1. The surface can shrink.",
                "edge": "target mean in metres within 10%. Individual lengths vary. Recreate paint and UVs afterwards.",
            },
            limits="One outward closed shell with shared indices. Needs libigl from the skin extra.",
            example="p, f = geom.smooth_mesh(pos, idx, amount=.2)\np, f = geom.remesh(p, f, edge=.04)",
        ),
        _entry(
            "geom:transforms",
            "geom",
            "greenware.geom transform_mesh",
            "Move, turn and size a mesh's arrays before mesh(): transform_mesh scales, then turns, then moves them.",
            tags=("geom", "numpy", "mesh", "normals", "turn", "translate", "transform", "resize"),
            aliases=("transform_mesh",),
            contract={
                "order": "scale about the mesh's own origin, then turn (degrees about X, then Y, then Z, as part's turn=), then move to at=",
                "mirror": "a minus sign in scale_by= mirrors that axis; the triangle winding flips so faces still point outwards",
                "carries": "normals take the inverse scale and are made unit again; uv0= and colors= are copied unchanged",
            },
            limits="scale_by one number or three, none of them 0",
            example="tp, ti, tn = geom.transform_mesh(pos, idx, at=(0, 0, 0.5), turn=(0, 0, 90), scale_by=2.0, normals=nrm)",
        ),
        _entry(
            "geom:placements",
            "geom",
            "greenware.geom place_copies & circle_frames",
            "Copies of one mesh in a single mesh: place_copies puts one at each place along a path or around a circle "
            "(circle_frames), so posts on a rail, bolts on a flange or spokes are one call.",
            tags=("geom", "numpy", "mesh", "normals", "posts", "bolts", "spokes", "circle", "radial",
                  "along", "around"),
            aliases=("place_copies", "circle_frames"),
            contract={
                "frames": "with frames=(T, N, B) from parallel_frames(path) or circle_frames, each copy's +X runs "
                          "along T, +Y along N and +Z along B: on a level path B is up, so posts stand upright; on a "
                          "sloped path they lean with it",
                "circle": "circle_frames(radius, count) starts on +X about Z and runs counter-clockwise; each copy's "
                          "front (-Y) faces out from the centre",
                "order": "copy k holds vertices k*V to (k+1)*V-1, in the order of at=; the same input gives the same bytes",
                "or_parts": "for many parts of one built-in shape (box, cylinder) use asset.parts(shape, at=..., turn=...)",
            },
            limits="circle_frames radius above 0 and count 1 or more; frames unit, square to each other and right-handed",
            example="path = geom.catmull_rom([(0, 0, 0.9), (0.5, 0.2, 0.9), (1, 0, 0.9)], samples=5); "
                    "pp, pi = geom.place_copies(pos, idx, at=path, frames=geom.parallel_frames(path)); "
                    "at, frames = geom.circle_frames(0.12, 8, center=(0, 0, 0.03)); "
                    "bp, bi = geom.place_copies(pos, idx, at=at, frames=frames)",
        ),
        _entry(
            "geom:bones",
            "geom",
            "greenware.geom bone helpers",
            "World-space bone aiming helpers: bone_world_frame and bone_toward eliminate parent-local frame math mistakes; "
            "mirror_bones makes the right side of _L bones.",
            tags=("geom", "numpy", "bone", "skeleton", "rig"),
            aliases=("bone_world_frame", "bone_toward", "mirror_bones"),
            contract={"matches": "exact 4x4 bone frame math used by Greenware's skinning solver",
                      "mirror_bones": "the other side of _L/_R bones across the X plane, roles swapped, `on` as a "
                                      "name to look up; a part on a mirrored bone takes mirror_mesh(..., axis='x') "
                                      "and its at with x negated; to pose the mirror, a turn about the bone's own "
                                      "axis (x, y, z) becomes (x, -y, -z), same angle"},
            limits="world_dir not (0, 0, 0); mirror_bones mirrors only across X (axis='x'), names ending _L or _R",
            example_line="right = geom.mirror_bones(sk)  # the _R bone dicts for each _L one in sk",
            example="sk = [{'name': 'hips', 'on': None, 'at': (0, 0, 0.9)}, {'name': 'spine', 'on': 'hips', 'length': 0.4},\n"
                    "      {'name': 'arm_L', 'on': 'spine', 'at': (0.1, 0, 0.35), 'toward': (1, 0, -0.4), 'length': 0.3}]\n"
                    "b = {}\n"
                    "for s in sk + geom.mirror_bones(sk):\n"
                    "    b[s['name']] = asset.bone(s['name'], on=b.get(s['on']), at=s.get('at'), toward=s.get('toward'),\n"
                    "                              length=s.get('length', 0.0))\n"
                    "asset.part(mesh(pos, idx), group='arm', material='skin', on=b['arm_L'], at=(0.01, 0, 0))\n"
                    "mp, mi = geom.mirror_mesh(pos, idx, axis='x')\n"
                    "asset.part(mesh(mp, mi), group='arm', material='skin', on=b['arm_R'], at=(-0.01, 0, 0))",
        ),
    ]


def _signatures(module, *names: str) -> str:
    """The named functions of a module as they are called, for helpers that are not on the grammar card."""
    short = module.__name__.rpartition(".")[2]
    return "; ".join(_shown_signature(getattr(module, name), f"{short}.{name}") for name in names)


def _surface_tools_entry() -> dict[str, Any]:
    from greenware.measure import diffusion, exposure, fairing, patch, picking, sculpt, slivers

    return _entry(
        "technique:surface-tools",
        "technique",
        "Pick, reshape and repair a mesh surface",
        "Find the triangle behind a pixel, pull a surface, carry relief between meshes, mend folds and slivers.",
        tags=("technique", "surface", "repair", "relief", "sliver", "pick"),
        aliases=("surface tools", "pick_surface", "nearest_samples", "edit_surface", "extract_patch", "disk_chart",
                 "sample_chart", "normal_agreement", "soften_folds", "condition_slivers", "fairing_mask",
                 "diffuse_field", "exposure"),
        contract={
            "status": "Experimental: names and results may change between releases.",
            "import": "from greenware.measure import picking (or patch, sculpt, ...). Arrays in and out, as "
                      "greenware.read(bundle) gives them.",
            "pick": _signatures(picking, "pick_surface"),
            "pull": _signatures(sculpt, "nearest_samples", "edit_surface"),
            "carry relief": _signatures(patch, "extract_patch", "disk_chart", "sample_chart"),
            "mend": "; ".join((_signatures(patch, "normal_agreement", "soften_folds"),
                               _signatures(slivers, "condition_slivers"), _signatures(fairing, "fairing_mask"))),
            "values": "; ".join((_signatures(diffusion, "diffuse_field"), _signatures(exposure, "exposure"))),
            "seams": "Weld repeated vertices first, or a pull opens the seam.",
            "bends, volume, girth": "technique:figure-families",
        },
        limitations=("Some need the skin or runner extra. The refusal gives the command.",),
        example="hit = picking.pick_surface(seen, faces, [[320.5, 240.5]])  # seen: x, y in pixels, then depth",
    )


def _deformation_tools_entry() -> dict[str, Any]:
    from greenware.motion import correctives, folds, guides, stability

    return _entry(
        "technique:deformation-correctives",
        "technique",
        "Measure and correct a surface in its poses",
        "Measure how a pose stretches a skin, and fit small offsets that open creases and steady thin triangles.",
        tags=("technique", "deformation", "corrective", "crease"),
        aliases=("deformation correctives", "corrective shapes", "principal_stretches", "area_change",
                 "deformation_error", "regional_residuals", "stabilize_offsets", "fit_fold_limits", "fit_guide_bend"),
        contract={
            "status": "Experimental: names and results may change between releases.",
            "import": "from greenware.motion import correctives (or stability, folds, guides). Positions come from "
                      "motion.deform or greenware.read(bundle).",
            "measure": _signatures(correctives, "principal_stretches", "area_change", "deformation_error",
                                   "regional_residuals"),
            "thin triangles": _signatures(stability, "stabilize_offsets"),
            "creases": _signatures(folds, "fit_fold_limits"),
            "strands": _signatures(guides, "fit_guide_bend"),
            "result": "Offsets per vertex. A bundle does not hold them: add them as shape keys in the engine.",
        },
        limitations=("fit_fold_limits needs the runner extra. The refusal gives the command.",),
        example="stretch = correctives.principal_stretches(rest, posed, faces)  # 1 and 1 where nothing stretched",
    )


def _motion_checks_entry() -> dict[str, Any]:
    return _entry(
        "technique:motion-checks",
        "technique",
        "Slides, catches and floating in a clip",
        "Measure a sampled clip: foot travel in each stance, one-frame catches, jumps that do not fall. Experimental.",
        tags=("technique", "animation", "clip", "walk", "jump"),
        aliases=("foot slide", "foot_travel", "catches", "free_fall"),
        contract={
            "read": "In greenware.motion.review. rig = Skeleton.from_built(asset), poses = [asset.pose('walk', t) for t in "
                    "times]. For a take, rig, times, poses = from_take(take) and up=(0, 1, 0).",
            "feet": "foot_travel(times, carried(rig, poses, {'foot_L': sole_points})) gives mm for each stance. "
                    "Give velocity= for a walk in place.",
            "catches": "catches(times, turns(rig, poses), leave_out=[...]) names joint and time. blip and jump are faults. "
                       "snap is a landing or a hit: leave out the ones you meant.",
            "jumps": "free_fall(times, body_centre(joints), airborne). The pelvis alone misleads.",
            "walk": "beside_walk(walk_measures(...)) is a guide for a neutral walk, never a pass mark.",
            "in a game": "Check the pose as drawn too, with moves broken off. Limit a foot that comes down to metres a "
                         "second, not to a distance per frame.",
            "verify": "Play the clip at full speed too. See docs/motion-checks.md.",
        },
        example="stances = foot_travel(times, carried(rig, poses, soles))\n"
                "print(*catches(times, turns(rig, poses)), sep='\\n')",
    )


def _posed_surface_entry() -> dict[str, Any]:
    from greenware.measure import posed

    return _entry(
        "technique:posed-surface",
        "technique",
        "Check a dressed body in its poses",
        "Find lost volume, new crossings, inside-out cloth, drifting clothes and bones that pull the skin apart.",
        tags=("technique", "deformation", "clothing", "crossing"),
        aliases=("posed_volume", "new_crossings", "inside_out", "cloth_drift", "pulled_apart"),
        contract={
            "status": "Experimental: names and results may change between releases.",
            "import": "from greenware.measure import posed. Positions in metres, at rest and from motion.deform.",
            "surface": _signatures(posed, "posed_volume", "new_crossings"),
            "clothes": _signatures(posed, "inside_out", "cloth_drift"),
            "bones at fault": _signatures(posed, "pulled_apart"),
            "swollen thigh": "Under loose shorts, often a fold in the cloth. docs/pose-correctives.md measures it.",
        },
        limitations=("seen can miss an opening narrower than 18 degrees. Raise views.",
                     "inside_out needs single-sided cloth."),
        example="found = posed.new_crossings(rest, now, faces); print(found.at[found.seen > .1])",
    )


def _lashes_and_hair_entry() -> dict[str, Any]:
    from greenware.motion import attach

    return _entry(
        "technique:lashes-and-hair",
        "technique",
        "Lashes, hair and fine marks",
        "Keep lashes, brow hairs and stitches on a moving lid or cloth, layer hair cards, draw fine marks that stay sharp.",
        tags=("technique", "experimental", "character", "face", "hair"),
        aliases=("eyelash", "eyebrow", "stitches", "hairline", "bald spot", "stitch", "brow hair", "attach_to_surface"),
        contract={
            "status": "Experimental: names and results may change between releases.",
            "attach": "greenware.motion." + _signatures(attach, "attach_to_surface") + ". Then .pose(vertices) gives "
                      "roots and turns, .carry(vertices, points, root) whole lashes.",
            "shape keys": "full - rest at w, and half - (rest + full) / 2 at 4 * w * (1 - w).",
            "hair": "Cap, dark underlayer, volume, edge cards, flyaways. Count bare scalp with picking.pick_surface.",
            "marks": "Split the mesh at a colour border, lay strips for stitches, or cut out a distance picture.",
            "guide": "references/face-and-hair.md in the greenware-humanoid skill",
        },
        limitations=("Lashes that cross are not found.",),
        example="held = attach.attach_to_surface(skin, faces, roots, max_distance=.0005)",
    )


def _normal_map_entry() -> dict[str, Any]:
    from greenware.measure import normal_maps

    return _entry(
        "technique:normal-map-check",
        "technique",
        "Check a baked normal map against the detailed surface",
        "Say whether a normal map leans the way the detailed mesh does, channel by channel, and how deep its relief is.",
        tags=("technique", "normal map", "bake", "check"),
        aliases=("normal_map_agreement", "flipped green", "bake check"),
        contract={
            "status": "Experimental: names and results may change between releases.",
            "import": "from greenware.measure import normal_maps. Meshes as greenware.read(bundle) gives them, the image "
                      "as rows of texels, V = 0 first.",
            "call": _signatures(normal_maps, "normal_map_agreement"),
            "result": "agree, red, green: shares from 0 to 1. Near 0 in one channel is a flip, near a half is the wrong "
                      "picture. NaN: too little leans that way. strength: 1 is the same depth.",
        },
        limitations=("Needs the skin extra. Both meshes in one place and one unit. Compares directions, not pixels.",),
        example="normal_maps.normal_map_agreement(part.positions, part.indices, part.normals, part.uv0, image, detail, "
                "faces, max_distance=.01).green",
    )


def _broken_pieces_entry() -> dict[str, Any]:
    from greenware.geom import breaks

    return _entry(
        "technique:broken-pieces",
        "technique",
        "Break a solid into two pieces that fit",
        "Snap a plank, crack a pillar or split a casting into two closed pieces with matching broken faces.",
        tags=("technique", "broken", "fracture", "boolean", "damage"),
        aliases=("break_apart", "snapped", "splinters", "shatter", "destructible", "broken in two"),
        contract={
            "call": _signatures(breaks, "break_apart"),
            "import": "from greenware.geom.breaks import break_apart",
            "pieces": "behind, ahead: each has solid (closed), or outside and broken as two open parts so the broken "
                      "face takes its own material, and volume in cubic metres.",
            "rough": "metres either side of the break. Add grain=(x, y, z) for splinters. Leave it out for stone.",
            "swap": "One bundle per piece, each with its own collider and mass, swapped in by the game. Damage "
                    "states share one collision. See docs/broken-pieces.md.",
        },
        limitations=("Two pieces only. A break that leaves a third is refused. Experimental: names and results may "
                     "change.",),
        example="stub, tip = break_apart(box(1, .1, .02), at=(0, 0, 0), along=(1, 0, 0), rough=.03, grain=(1, 0, 0))",
    )


def _fit_checks_entry() -> dict[str, Any]:
    from greenware.measure import colliders, fit

    return _entry(
        "technique:fit-checks",
        "technique",
        "Check that things fit, and what they weigh",
        "Compare contact shapes with the drawn surface, clear a door through its whole swing, fit colliders along a bend.",
        tags=("technique", "collider", "clearance", "joint", "mass"),
        aliases=("collider fit", "curved collider", "compound collider"),
        contract={
            "status": "Experimental: names and results may change between releases.",
            "shapes": f"{_signatures(fit, 'collider_fit')}, both ways",
            "travel": f"{_signatures(fit, 'joint_clearance')}: gap, at and a proven bound. fit.travel_clearance takes "
                      "arrays.",
            "pieces": f"{_signatures(colliders, 'fit_capsules', 'fit_boxes', 'fill_outline')}, for "
                      "a.collider(**piece, name=)",
            "mass": f"{_signatures(fit, 'asset_mass')}, from your own kg per cubic metre",
            "guide": "docs/fit-checks.md",
        },
        limitations=("It reports and never fails a build.",),
        example="joint_clearance('out/cabinet', 'door').gap",
    )


def _walk_and_hold_entry() -> dict[str, Any]:
    from greenware.motion import holds

    return _entry(
        "technique:walk-and-hold",
        "technique",
        "Walk, and hold something with both hands",
        "Write a looping walk that rolls from heel to toe, and keep one or two hands fixed to a moving object.",
        tags=("technique", "skeleton", "motion", "character", "clip"),
        aliases=("walk cycle", "gait", "carry a crate", "two-handed grip"),
        contract={
            "status": "Experimental: names and results may change between releases.",
            "walk": "from greenware.motion.walk import Leg, walk. walk(rig, pelvis=, left=Leg(thigh, shin, foot, heel, "
                    "toe, toes), right=, step=, pace=, trunk=) gives times, rotations and translations for asset.clip, "
                    "one loop on the spot. Move the figure by travel a loop.",
            "hold": "from greenware.motion.holds import Arm, Grip, hold, release. hold(rig, path, chest=, arms=, "
                    "grips=, give='object' or 'chest', on=, prop=, held=) solves both arms from the object's path. "
                    "Read moved, lean, elbows and wrists.",
            "one hand": f"{_signatures(holds, 'release')}: a hand's share as it lets go",
            "exported": "greenware.motion.walk.joint_tracks(rig, rotations, translations) gives performance() tracks.",
            "guide": "docs/walking-and-holding.md",
        },
        limitations=("Level ground, steady pace, steps up to 0.8 of hip height. Nothing stops limbs or the object "
                     "passing through the body.",),
        example="steps = walk(rig, pelvis='hips', left=left, right=right, trunk='chest')",
    )


def _technique_entries() -> list[dict[str, Any]]:
    from greenware.guide.texture_examples import examples
    from greenware.measure import bends, proportions

    return [
        _entry(
            "technique:cavities-and-clearances",
            "technique",
            "Cavities, Booleans, and Clearances",
            "Carve real openings with cut(), fuse clean shells with join()/intersect(), avoid flush_faces z-fighting, and verify fit with measure(gap=...).",
            tags=("technique", "boolean", "cut", "join", "clearance", "flush-faces", "z-fighting", "building", "mechanical", "prop"),
            aliases=("cavities", "openings", "clearances", "z-fighting", "booleans"),
            contract={
                "overshoot": "extend cutting tools 1-2 mm past outer walls so float32 never leaves paper-thin coplanar skins",
                "flush_faces": "if measure() reports flush_faces between distinct parts, offset one part >= 2 mm along the normal or fuse with join()",
                "derived_coords": "derive child coordinates from shared dimension constants instead of hand-nudging literals",
                "verify": "use measure(bundle, gap=['door', 'frame']) to check clearance in metres",
            },
            example="wall = a.part(cut(box(4.0, 0.2, 2.6, at=(0, 0, 1.3)), box(0.9, 0.24, 2.1, at=(0, 0, 1.05))), group='wall', material='plaster')",
        ),
        _entry(
            "technique:kinematic-joints",
            "technique",
            "Kinematic Joints and Attachment Sockets",
            "Build articulated assemblies (doors, drawers, wheels, hatches, turrets, levers) with hinge()/slide(), durable key=, and attach() sockets.",
            tags=("technique", "joints", "hinge", "slide", "socket", "vehicle", "furniture", "mechanical", "weapon"),
            aliases=("articulation", "moving-parts", "doors", "wheels", "drawers", "sockets"),
            contract={
                "pivot": "hinge() pivots around the moving part's own origin; offset the shape inside the part so the edge sits on 0",
                "review_pose": "build and sheet draw the rest pose. picture(bundle, pose={'door': 80}) draws a joint moved, "
                               "with everything that rides on it.",
                "durable_key": "pass key='door_left' on moving parts in shared groups so future edits never renumber nodes",
                "riding": "attach handles/trim with on=moving_part so they automatically move in that joint's node",
                "sockets": "attach('grip', on=body, at=...) creates socket_grip in every engine, riding with its parent node",
            },
            example="a.part(box(0.8, 0.04, 2.0, at=(0.4, 0, 1.0)), group='door', material='wood', on=frame, at=(-0.4, 0, 0), moves=hinge('z', (-90, 0)), key='front_door')",
        ),
        _entry(
            "technique:skeletons-and-skinning",
            "technique",
            "Skeletons and Blended Skinning",
            "Rig characters, animals, or deformable creatures with bone() trees, geom.bone_toward(), smooth capsules/lofts/meshes, and optional humanoid roles.",
            tags=("technique", "skeleton", "skinning", "character", "animal", "creature", "humanoid"),
            aliases=("rigging", "characters", "animals", "biped", "quadruped"),
            contract={
                "coverage": "every part in a skeletal asset must sit on a bone (or on a part that sits on a bone)",
                "world_aiming": "track 4x4 frames with geom.bone_world_frame() and compute child toward= via geom.bone_toward()",
                "pose_review": "Sheets and pictures show the rest pose. Play the original GLB's built-in test clip "
                               "in the target engine to inspect deformation. The sidecar's skeleton.clip records "
                               "the name and sample times in seconds. Matrix compares the native skinned vertices "
                               "at the recorded samples.",
                "humanoid_optional": "only assign role= (Unity HumanBodyBones snake_case) on humanoids; omit role= on quadrupeds/creatures",
                "collision": "collision groups on skeletal assets must stay within a single bone per group",
                "weights": "asset.skin('leg', smooth=True) for one mesh over several joints; asset.skin('boot_L', "
                           "rigid=foot_l) for hard gear, asset.skin('trousers', over='leg') for clothing",
            },
            example="f_spine = geom.bone_world_frame(f_hips, parent_length=0.12); spine = a.bone('spine', on=hips, length=0.35, role='spine')",
        ),
        _entry(
            "technique:helper-bones",
            "technique",
            "Helper bones that keep a deep joint full",
            "Stop an elbow, hip or ankle caving in when it bends or twists, and keep clothes and boots on the skin.",
            tags=("technique", "skeleton", "skinning", "joint", "deformation", "clothing"),
            aliases=("helper bones", "twist bones", "hip collapse", "volume loss", "boot clips through ankle"),
            contract={
                "bones": "Mend the weights first. Then add near and far with bone(): children of the parent, with the "
                         "child's own at= and toward=, and no role.",
                "shares": "turn_shares(t) of greenware.motion.shares (experimental), with t the child's old share, gives "
                          "parent, near, far, child. For a forearm twist, t is the distance along it.",
                "layers": "The same shares on skin, clothes, footwear and shadow mesh, by mesh(weights=) or skin(over=). "
                          "Automatic and smooth weights do not work with helpers.",
                "motion": "Near and far turn part_turn(q, 1/3) and part_turn(q, 2/3) of the child's turn q from rest. Key "
                          "them in every clip, and again after a retarget: without tracks they stay at rest, which is "
                          "worse than none. axis= and twist= share a twist apart from the swing, as a hip needs.",
                "in a game": "If the game solves the limb again, as to plant a foot, work near and far out after that.",
                "verify": "Pose the deepest bend with greenware.read(bundle).pose(clip, t), not the test sweep.",
            },
            limitations=("The crease gets tighter and the surface can meet itself.",),
            example="a.clip('bend', times=[0, 1], rotations={'lower': [rest, q], 'near': [rest, q_third], "
                    "'far': [rest, q_two_thirds]})",
        ),
        _entry(
            "technique:figure-families",
            "technique",
            "Many people from one figure",
            "Vary faces and bodies from one base without folds, ridges or patches that the first person never had.",
            tags=("technique", "character", "face", "variation", "humanoid"),
            aliases=("character creator", "many characters", "different faces", "different bodies", "body types",
                     "cast sheet", "lineup", "side by side", "region_bends", "enclosed_volume", "girth"),
            contract={
                "base": "Put each correction in the shared base by vertex, never under one person's name. Keep a good "
                        "feature whole and let others choose it: the average of two can fold.",
                "place": "Put folds, hairlines and detail maps at landmarks of the head they are on. Store colours as a "
                         "ratio to the skin or hair they were painted for.",
                "controls": "build(program, extremes=12) moves each control to its ends. Measure those builds, give the "
                            "few controls that fold a suggest= range, and leave the others free.",
                "check": f"{_signatures(bends, 'region_bends')} on the new person and on one who looks right.",
                "body": f"{_signatures(proportions, 'enclosed_volume')} against the mass, about a litre a kilogram; "
                        f"{_signatures(proportions, 'girth')}, whose tape is a waist or an arm.",
                "cast": "Place everyone in a scene and give picture one view each, with the same ortho_height.",
                "guide": "references/figure-families.md in the greenware-humanoid skill",
            },
            limitations=("region_bends finds folds, not a poor likeness or a pale patch. Look at each head at 900 pixels or "
                         "more.", "The greenware.measure helpers are experimental: names and results may change."),
            example="PARAMS = {'cheek': declare.number(0.0, -0.01, 0.012, unit='m', suggest=(-0.004, 0.004))}",
        ),
        _entry(
            "technique:joint-pose",
            "technique",
            "Check a pose before its skin",
            "Stop a thigh or upper arm twisting against its own knee or elbow, and find hips posed past what a body can do.",
            tags=("technique", "skeleton", "motion", "joint", "deformation", "character"),
            aliases=("twisted thigh", "leg twists in a kick", "joint limits", "range of motion", "impossible pose"),
            contract={
                "import": "from greenware.motion import two_bone, hip_angles, trunk_angles, past_range",
                "hinge": "two_bone(root, joint, tip, target=, pole=, hinge=axis) rolls both links with the bend. axis is where a "
                         "right-handed turn folds the tip link back at rest: [1, 0, 0] for a knee on a figure that faces -Y.",
                "measure": "hip_angles(rig, pose, pelvis=, thigh=, shin=, foot=) gives forward, out, turn and slack in "
                           "degrees, in the order motion labs use, so papers and recordings compare directly. "
                           "slack is the roll of the thigh bone away from its knee and should be near 0. "
                           "trunk_angles(rig, pose, pelvis=, chest=) gives side and trunk_turn.",
                "warn": "past_range(angles, limits=None) lists what is outside SUGGESTED_RANGE. It never changes a pose.",
                "correct": "Open the pelvis into the move with the foot and chest held, and scale the foot's path to the "
                           "leg. Then mend weights, add helper bones, and try older corrections switched off.",
                "in a game": "Turn helper and surface bones after the game's last correction of the limb, or the skin "
                             "keeps the old bend.",
            },
            limitations=("The ranges are suggestions for trained adults.",),
            example="bend = two_bone(hip, knee, ankle, target=goal, pole=ahead, hinge=[1, 0, 0])",
        ),
        _entry(
            "technique:crowds",
            "technique",
            "Crowds and other many-copy scenes",
            "Spread looks over many instances so neighbours differ, and choose each one's level without flicker. "
            "example:bystanders is a whole background crowd to start from.",
            tags=("technique", "crowd", "instance", "population", "variation", "level"),
            aliases=("instancing", "instanced", "audience", "background characters", "background people", "bystanders",
                     "hysteresis", "select_lods"),
            contract={
                "looks": "from greenware.crowd import assign, select_lods. assign(places, faces=ids, outfits=ids, "
                         "repeat_m=1.5, seed=3) gives each place a face, an outfit and a loop phase, with equal faces "
                         "at least repeat_m metres apart. The ids can name anything, such as species and paint.",
                "levels": "select_lods(heights_px, [100, 40], previous=levels) gives each copy's level for this frame.",
                "draw": "The game draws the copies, for example with InstancedMesh in three.js. Offset each copy's "
                        "clip by its phase.",
                "people": "example:bystanders has twelve dressed adults at three levels in one small file, with a label "
                          "on each vertex for its kind and limb, so one material tints and moves them all. Its "
                          "README gives the labels. In a checkout, tools/crowd draws them in three.js.",
                "pictures": "Faces and cloth can come from pictures made with any image tool, or from none. A checkout has two "
                            "sheets to start with, in tools/crowd/pictures. "
                            "The README of example:bystanders has the steps, and its pictures.py checks and fits them.",
                "bake": "In a checkout, tools/bake_instances.py bakes a clip into textures with a separately installed "
                        "three-vat. See docs/instancing.md.",
            },
            example="cast = assign(seats, faces=['a', 'b', 'c'], outfits=['red', 'blue'], repeat_m=1.5)\n"
                    "for seat in cast['instances']:\n"
                    "    print(seat['xyz'], seat['face'], seat['outfit'], seat['phase'])",
        ),
        _entry(
            "technique:portable-motion",
            "technique",
            "A captured or solved motion on an exported rig",
            "Add a clip, contacts and events to a skinned GLB on one fixed clock, then choose and join takes.",
            tags=("technique", "animation", "skeleton", "contact", "event", "take", "glb"),
            aliases=("motion capture", "mocap", "motion matching", "bind_rig", "read_performance"),
            contract={
                "when": "Use asset.clip inside a program. Use greenware.motion.interchange for a GLB that is already "
                        "exported. Retarget the motion to its skeleton first.",
                "bind": "rig = bind_rig(glb_bytes, asset='robot', revision='3', rest_pose='T'). rig.joints lists each "
                        "joint's rest rotation and translation relative to its parent. The rig fits these exact bytes.",
                "tracks": "performance(rig, name, hz=60, rotations=..., translations=..., center=...) maps joint names to "
                          "one value per tick: whole local transforms in the GLB's frame (metres, +Y up, +Z forward, "
                          "xyzw), not turns from rest. The root needs both. Add contacts=, phase=, events=, controls=.",
                "write": "animated_glb(glb_bytes, take) returns a new GLB with the clip and its record in extras. "
                         "read_performance(glb_bytes, name) checks and returns it, and take.at(tick) gives one moment.",
                "choose": "greenware.motion.transitions.match(library, query, allowed=..., groups=..., count=3) finds the "
                          "rows whose features fit best. join(old, new, frames=12, rotations=True) enters the new take "
                          "from the old pose and speed and keeps its length.",
                "verify": "Play the written clip in the target engine. Check planted feet again after a join.",
            },
            example="take = performance(rig, 'wave', rotations=turns, translations=places, center=places['hips'])\n"
                    "open('robot_wave.glb', 'wb').write(animated_glb(source, take))",
        ),
        _entry(
            "technique:shape-keys",
            "technique",
            "Shape keys on an exported mesh",
            "Add named morph targets to a GLB, such as an eyelid, a cloth ripple or a dent, and a clip that drives them.",
            tags=("technique", "animation", "morph", "blend shape", "deformation", "glb"),
            aliases=("morph targets", "blend shapes", "shape key", "morphed_glb", "unit_morphs"),
            contract={
                "when": "Use joints for stiff parts. Finish the mesh first: its vertices must keep their order.",
                "write": "greenware.motion.morphs.morphed_glb(glb_bytes, node=..., targets=...) returns a new GLB. targets "
                         "maps each name to one entry per primitive: None or {'POSITION': (n, 3)} with an optional NORMAL "
                         "and TANGENT. Each is the change from the base, one row per GLB vertex, copies on seams included.",
                "frame": "The GLB's axes (+Y up, +Z front) in the mesh node's own frame, before joints move it.",
                "clip": "Give clip=, times= and tracks= together: a weight for every target at every time. A clip the "
                        "GLB already has gains the weights when its times are the same.",
                "range": "unit_morphs(targets, tracks) gives the same motion with weights from 0 to 1, for tools such as "
                         "Blender whose sliders stop there.",
                "verify": "Look at each target alone at its largest weight, then all together, in the target engine.",
            },
            limitations=("A level built with levels(blend=True) is refused.", "Add them to each far level the game loads."),
            example="open('flag_wave.glb', 'wb').write(morphed_glb(source, node='flag', targets={'ripple': [{'POSITION': "
                    "change}, None]}, clip='Wave', times=[0, .5, 1], tracks={'ripple': [0, 1, 0]}))",
        ),
        _entry(
            "technique:camera-match",
            "technique",
            "Match a photo's camera, or line up two pictures (experimental)",
            "Experimental: find where a photo was taken from, by points of known size marked in it, to draw the asset from "
            "the same place. Or find the move, turn and scale between two flat pictures.",
            tags=("technique", "experimental", "reference", "camera", "photo", "opencv"),
            aliases=("camera matching", "photo match", "pnp", "image alignment", "registration", "landmarks"),
            contract={
                "status": "experimental: both can change or go in a later version. Python functions only, with no command and "
                          "no MCP tool.",
                "fit_pinhole": "greenware.measure.resection.fit_pinhole(points, image, focal=..., principal=...) takes six or "
                               "more (x, y, z) points not all in one plane, where the photo shows them in pixels from the top "
                               "left, and the focal length in pixels. It gives center, rotation, translation and residuals.",
                "view": "eye = center, target = center + rotation[2], up = -rotation[1], fov_deg = 2 * atan(height / 2 / "
                        "focal) in degrees, for picture(views=[...]). Only an uncropped photo can be repeated.",
                "similarity": "greenware.measure.landmarks.similarity(source, target) takes the same points in two pictures. It "
                              "gives matrix, scale and residuals, and warp(image, size) redraws the first over the second.",
                "verify": "Give a point confidence 0 and read its residual: it had no part in the fit.",
            },
            limitations=("You mark the points: nothing finds them. A wrong focal length can still fit closely.",),
            example="camera = fit_pinhole(corners, marks, focal=2239, principal=(800, 600)); print(camera.center)",
        ),
        _entry(
            "technique:exact-edges",
            "technique",
            "Fillets and chamfers on exact solids",
            "Use fillet or chamfer to round or trim chosen edges, including the rims of cuts.",
            tags=("technique", "solid", "fillet", "chamfer", "occt", "machining"),
            aliases=("chamfer", "exact solids", "rounded edges", "exact fillet"),
            contract={
                "shape": "Start with a box without a radius, cylinder, capsule or sphere. Use cut, join or "
                         "intersect with other exact solids. A mesh or mesh bevel cannot be converted.",
                "radius": "fillet(shape, radius) rounds the selected edge with a circular arc in metres.",
                "width": "chamfer(shape, width) trims the same number of metres from both faces.",
                "edges": "Choose top, bottom, sides or all before turning the solid. A cylinder follows its axis. "
                         "For a Boolean the top is +Z. Only outward edges qualify.",
                "angle": "Minimum turn of the two adjacent faces in degrees, 30 by default.",
            },
            limitations=("Run uv sync --all-groups --extra solids in this checkout. Only drawing an exact solid "
                         "loads the optional CAD kernel. Curves use three detail settings.",),
            limits="radius or width at least 0.0001 m. For a larger cut, leave thickness between adjacent edges.",
            example="from greenware import box, cylinder, cut, fillet, chamfer\n"
                    "plate = box(.18, .12, .025)\n"
                    "bore = cylinder(.015, .05, at=(0, 0, -.025))\n"
                    "part = fillet(cut(plate, bore), .004, edges='top')",
        ),
        _entry(
            "technique:terrain",
            "technique",
            "Terrain and grounded placement",
            "Shape a hillside, fit a building or path and scatter plants on the same triangles the game loads.",
            tags=("technique", "terrain", "heightfield", "ground", "water", "trail", "scatter", "grove"),
            aliases=("elevation", "lake", "shore", "footprint", "hillside", "height map", "slope"),
            contract={
                "surface": "Share a Python helper between the asset and scene. terrain.Ground(rows, cell=1.) "
                           "takes Z heights in metres with X along rows and Y between rows. Or use "
                           "Ground.from_function(height, cells=(32, 24), cell=.5).",
                "shape": "pad, trail and pool return new ground. Use ground.mesh() for the bank and "
                         "water_mesh() for a shoreline. at(x, y) returns height, slope and depth.",
                "place": "ground.place(scene, handle, at=(x, y), footprint=(w, d), key='hut', max_gap=.05) "
                         "checks the whole base, including water. Grade a pad if the gap is too large.",
                "scatter": "Use scatter(count, seed=7, prefix='fir', spacing=2., max_slope=30, exclude=[(x,y,r)]). "
                           "Only dry sites qualify by default. Inspect missing and rejected before calling "
                           "plan.place(scene, tree). Stable keys come from candidate IDs. See examples/ridge_lake.",
            },
            example="from greenware import terrain\n"
                    "hill = terrain.Ground([[0., .2], [1., .6]], cell=2.)\n"
                    "print(hill.at(.5, 1.).z)\n"
                    "a.part(hill.mesh(), group='bank', material='grass')",
        ),
        _entry(
            "technique:freeform-numpy-meshes",
            "technique",
            "Freeform Procedural Meshes in NumPy",
            "Generate arbitrary sculpted, parametric, or terrain/hull surfaces in NumPy/SciPy and emit them via mesh() with clean normals, UVs, and vertex colors.",
            tags=("technique", "numpy", "mesh", "freeform", "procedural", "organic", "hull", "symmetry"),
            aliases=("procedural-mesh", "custom-geometry", "symmetry", "sculpt"),
            contract={
                "winding": "counter-clockwise outward triangles; verify positive signed volume on closed meshes",
                "symmetry": "author half a symmetric shell and use geom.mirror_mesh(..., axis='x') + geom.merge_meshes() to preserve outward winding",
                "shading": "use crease_deg=45..60 (in mesh() or geom.compute_normals()) for crisp mechanical edges and smooth curves together",
                "booleans": "closed manifold mesh() parts work inside cut(), join(), and intersect()",
            },
            example="p, n, i = geom.compute_normals(pos, idx, crease_deg=45.0); a.part(mesh(p, i, normals=n, uv0=geom.box_project_uv(p, n)), group='hull', material='paint')",
        ),
        _entry(
            "technique:materials-and-textures",
            "technique",
            "PBR Materials, Embedded Textures, and Draw Calls",
            "Declare distinct surfaces with asset.material(), embed procedural PNG/PIL/NumPy maps, avoid gray-fallback warnings, and keep draw_calls low.",
            tags=("technique", "material", "pbr", "texture", "draw-calls", "color"),
            aliases=("shading", "textures", "albedo", "roughness", "metallic", "draw-calls"),
            contract={
                "group_slots": "Named groups stay measurable in the default build, including groups with multiple material roles. For separately replaceable slots, build(program=..., merge='group') gives each group a slot with its exact name on its existing mesh. That mode requires one material role per group. The sidecar retains the original role and each level reports draw_calls_added.",
                "declare": "declare any custom material name via asset.material(...) so build never falls back to default gray",
                "draw_calls": "in the default build, each unique material per node becomes one glTF primitive draw call; share materials across parts that share appearance (use COLOR_0 for per-part tint variation if needed)",
                "textures": "base_map accepts sRGB PNG/PIL/NumPy; normal_map uses linear tangent RGB with +Y up. Reuse a linear RGBA or RGB image as occlusion_map (R) and mr_map (G roughness, B metallic)",
                "case_safety": "never use two material names differing only by case (e.g. 'Metal' and 'metal') for Unreal compatibility",
            },
            example="a.material('painted_steel', base_color='#3B5323', metallic=0.2, roughness=0.55)",
        ),
        *(_entry(
            f"technique:texture-{key}", "technique", title,
            summary + " Copy this seeded NumPy example into build(p) after creating asset.",
            tags=("technique", "texture", "numpy", "seeded", key), aliases=(key.replace("-", " "),),
            example=source,
        ) for key, title, summary, source in examples()),
        _entry(
            "technique:far-levels-and-wind",
            "technique",
            "Far Levels and Opt-In Wind Foliage",
            "Configure far levels and opt in to reference wind only on wind-animated foliage.",
            tags=("technique", "far-levels", "wind", "foliage", "plant", "tree", "bush"),
            aliases=("foliage", "plants", "trees", "wind", "lod"),
            contract={
                "wind_opt_in": "only call asset.behaviour('wind', ...) on plants/foliage; non-wind assets emit no phase/kind channels or wind.png",
                "dry": "dry is an ordinary user value (set values={'dry': ...} only when desired)",
                "far_levels": "use levels(count=4, trunk='keep', leaf='thin', twigs=drop(from_level=2)); thin applies to growing parts only",
                "strip_cover": "1.2 m strip cover runs only when targets(cover_by_band=...) is set or measure(detail='full') is requested",
            },
            example="a.levels(count=4, trunk='keep', leaves='thin'); a.behaviour('wind', reference_height=5.0)",
        ),
        _surface_tools_entry(),
        _deformation_tools_entry(),
        _posed_surface_entry(),
        _motion_checks_entry(),
        _lashes_and_hair_entry(),
        _normal_map_entry(),
        _broken_pieces_entry(),
        _fit_checks_entry(),
        _walk_and_hold_entry(),
    ]


def _guide_entries() -> list[dict[str, Any]]:
    from greenware.measure.report import REPORT_CHARS
    from greenware.run.native import TIMEOUT_S

    return [
        _entry(
            "guide:frame-and-units",
            "guide",
            "Coordinate Frame and Units",
            "Every Greenware program uses metres, right-handed coordinates, +Z up, -Y front, and angles in degrees.",
            tags=("frame", "units", "axes", "coordinates"),
            aliases=("axes", "units", "coordinates", "orientation"),
            contract={
                "units": "metres (1.0 = 1 m)",
                "axes": "+X right, +Y back, -Y front, +Z up (right-handed)",
                "angles": "degrees throughout (turn=, bend=, twist=, hinge limits)",
                "grounding": "rest grounded assets on Z = 0 so the 1.75 m scale figure and engine floors align",
                "conversion": "Greenware converts automatically to glTF (+Y up, +Z front) and each target engine's native frame",
            },
        ),
        _entry(
            "guide:program-contract",
            "guide",
            "Program File Contract (.gw.py)",
            "A Greenware program is ordinary Python with PARAMS and def build(p) -> Asset, named <asset>.gw.py.",
            tags=("program", "contract", "params", "python", "numpy"),
            aliases=("gw.py", "params", "dependencies"),
            contract={
                "filename": "the basename <asset>.gw.py must match Asset('<asset>')",
                "delivery": "With MCP and no file writer, use build(program='delivery/<asset>.gw.py', "
                            "text=program_text, out='delivery') to place a new program and bundle together. "
                            "Keep out='delivery' on every rebuild and edit. Rebuild with "
                            "build(program='delivery/<asset>.gw.py', out='delivery'), or read the source ID and use "
                            "edit(program='delivery/<asset>.gw.py', base=source_id, replacements=changes, "
                            "out='delivery'). Check the updated bundle at delivery/<asset>.",
                "existing_source": "Build a copied, valid program by path once in this workspace to register its "
                                   "revision before edit. For a failed first build with source: null, use the "
                                   "recovery steps in api:edit.",
                "params": "optional PARAMS = {...}; passed into build(p) as attribute-accessible namespace p",
                "libraries": "full Python stdlib, NumPy, Pillow, greenware.geom, and local helper modules in the same folder",
                "declared_packages": "a package named in the program's inline script metadata dependencies that is not "
                                     "installed is refused with MISSING_PACKAGE before the program runs; its next "
                                     "step gives the command that installs it, or taking the name out of dependencies",
            },
            limits=(f"program file at most {LIMITS['program_bytes'] // 1_048_576} MiB; at most {LIMITS['parts']:,} parts; "
                    f"binary sidecar at most {LIMITS['binary_bytes'] // 1_048_576} MiB; run at most {TIMEOUT_S} s"),
        ),
        _entry(
            "guide:values-and-uvs",
            "guide",
            "UV Channels, Named Values, and Vertex Colors",
            "TEXCOORD_0 holds surface UVs, TEXCOORD_1..3 hold up to 6 float32 named values, and COLOR_0 holds real linear RGBA.",
            tags=("uv", "values", "channels", "color0"),
            aliases=("texcoord", "color_0", "channels"),
            contract={
                "texcoord_0": "texture UV0 (V=0 at top in glTF)",
                "texcoord_1_3": "6 float32 slots: part always occupies 1 slot; behaviour('wind') adds phase + kind (2 slots); remaining slots hold user values",
                "texcoord_4": "level_slide alone extends capacity to eight and occupies three slots. Keep lightmap "
                              "generation off the named value sets.",
                "color_0": "linear RGBA vertex colors from mesh(..., colors=...) or part(..., colors=f); named values never "
                           "go in COLOR_0",
                "by_vertex": "a named value may vary over any part: give part(..., values={'wet': f}) a function of the "
                             "vertices' positions and normals, called for each far level's own vertices",
            },
        ),
        _entry(
            "guide:review-and-measures",
            "guide",
            "Visual Review Sheets and CPU Measures",
            "Every build renders look-1 GPU sheets (sheet.png, values.png) and returns compact CPU measures (a report "
            f"of at most {REPORT_CHARS:,} characters).",
            tags=("review", "sheets", "measures", "look-1", "budget"),
            aliases=("sheets", "look-1", "inspection"),
            contract={
                "look_1": "6 orthographic views + far-level distances + 1.75 m scale figure + each far level close up (Greenware's own drawing: no engine picture checks a far level); wind.png only with behaviour('wind')",
                "measures": "bounds, triangle & draw_calls per level, group closure summary, joins, flush_faces (when non-empty), value ranges, targets",
                "harness_cap": "A harness may cap a tool result below these sizes: if an answer comes back cut short, read the program with source's find or line, and ask measure one question at a time, such as a gap.",
                "second_look": "call measure(..., detail='full') only when you need per-part closure detail or 1.2 m strip cover",
                "contact": "Inspect a clean side or detail view. Call measure(bundle, gap=['0', '1']) for the two "
                           "parts that should touch. Ordinary parts report the closest surface distance. For a ribbon, "
                           "stem or tube on the other part, the distance runs from its base centre to the parent surface.",
                "scale": "ortho_height is the vertical span of the view in metres. The ruler prints its own length.",
            },
        ),
        _entry(
            "guide:command-line",
            "guide",
            "Three Ways In: SDK, Command Line and MCP",
            "Every operation is the same through the SDK, the `greenware` command and an MCP tool; this is how its "
            "arguments are written on the command line.",
            tags=("cli", "command", "terminal", "mcp", "sdk", "lists", "json"),
            aliases=("cli", "command line", "terminal", "shell"),
            contract={
                "same operations": "greenware.build(...) in Python, the MCP tool `build` and `greenware build ...` run "
                                   "the same code and return the same data; use whichever the harness offers",
                "arguments": "an argument `some_name` is the option `--some-name`; `greenware <operation> --help` lists "
                             "an operation's options",
                "lists": "several values after one flag (`--ids kind:cut api:material`), with commas "
                         "(`--ids kind:cut,api:material`) or the flag repeated (`--ids kind:cut --ids api:material`)",
                "no value": "a list option with nothing after it is refused; leave the option out to take its default",
                "JSON arguments": "`--params`, `--views` and `--replacements` take JSON text in single quotes, such as "
                                  "--params '{\"seed\": 2}'. Windows PowerShell 5.1 strips the inner quotes: there, "
                                  "write each one as \\\"",
                "lists of objects": "`--views` and `--replacements` take one JSON object per value, spaced or "
                                    "repeated (--views '{\"at\": \"lid\"}' '{\"at\": \"body\"}'), or one JSON list "
                                    "(--views '[{\"at\": \"lid\"}, {\"at\": \"body\"}]'); the same line works in "
                                    "bash and PowerShell 7",
                "machine output": "`--json` prints the result as one JSON object; a refusal is JSON too, with a `next` "
                                  "step, and the command exits 2",
            },
        ),
        _entry(
            "guide:importers-and-matrix",
            "guide",
            "Target Engines and Matrix Verification",
            "Bundles import natively into Unreal, Unity, Godot, Blender, and three.js (plus Roblox Studio in development).",
            tags=("importers", "matrix", "engines", "unreal", "unity", "godot", "blender", "three"),
            aliases=("engines", "matrix", "unreal", "unity", "godot", "blender", "three", "engine_not_found",
                     "no_importers", "move a placed socket", "update blender colliders"),
            contract={
                "matrix": "matrix(bundle, engines=[...], roles={...}) imports headless, captures native receipt + picture.png, and compares every corner, normal, UV, value, joint, socket, bone, and collider. "
                          "It also compares the names each engine ends up with, asked from inside it (nodes, material slots, attachment points, colliders, each with what it hangs from): missing, extra, renamed, wrong parent or held twice is a mismatch naming the thing and the engine, and a kind an engine does not report is shown as 'not checked ... not reported', never as equal. "
                          "Each engine also draws the review sheet's front, right and top views with the sheet's camera and look-1's own light, its sun and sky (sheet-<view>.png beside its receipt); the matrix compares each with the sheet, part by part (parts as the author names them, masked from the sheet's own camera, the same way in every engine): the outline, each part's cover, a see-through part's coverage level, each part's mean colour and brightness after one bounded light gain, and the hue of a part with a clear one; metal parts' colour is measured, not compared, and the answer says what was left out and why. It does not find a part misplaced inside the silhouette, or missing in front of another, where the colours are alike, nor anything only the back, left or bottom shows. "
                          "The engine fails if Greenware cannot prepare the views or the importer omits them. For an older importer without sheet_views, use the importer packaged with this Greenware version and rerun matrix. "
                          "Slot names: Unreal's and Godot's are the engine's own (Unreal lists a slot kept from an earlier revision and drawn by nothing as a note); where the project's own material is bound, three.js and Unity keep no slot name apart from the material, so theirs is the one the importer recorded at import. "
                          "The allowed differences (greenware.matrix.sheet.PICTURE_ALLOWED) are outline 15%, cover 90%, colour 60 of 255, hue 20 degrees, brightness 0.55 to 1.9, light gain 0.70 to 1.6, see-through level 5%. "
                          "roles= is the list of materials by role the engines' projects were given (a proposal); left out, the GREENWARE_MATRIX_ROLES variable still gives it, and the argument wins where both are given. "
                          "Name roblox explicitly for local Studio. It reads a verified plan and draws native mesh raycasts. See skipped for untested shading and rig playback. GLB readers check their own file hashes.",
                "check": "always run check(bundle) for deterministic rebuild + integrity verification before delivery",
                "blender_update": "For a rig, use update with original and preview to preserve painted weights. For a prop, select the placed object and choose Object → Update placed asset with the revised .gw.json. A moved socket carries its attached project object. Changed or additional colliders update by name.",
            },
        ),
    ]


ASSET_METHODS = ("part", "parts", "material", "palette", "atlas", "unwrap", "attach", "bone", "clip", "slot", "skin", "levels", "collision", "collider",
                 "gameplay", "behaviour", "targets", "inside")
SCENE_METHODS = ("asset", "place", "shared", "targets", "environment")

# The greenware.geom functions each helper entry describes. Every public helper is in exactly one entry.
GEOM_HELPERS = {
    "geom:curves": ("arc", "bezier", "catmull_rom", "rounded_path", "parallel_frames"),
    "geom:guides": ("resample_guide", "ribbon_guide"),
    "geom:profiles": ("profile_rect", "profile_rounded_rect", "profile_circle"),
    "geom:mesh-ops": ("compute_normals", "box_project_uv", "mirror_mesh", "merge_meshes", "srgb_hex", "fill", "surface"),
    "geom:transforms": ("transform_mesh",),
    "geom:strips": ("pack_strips", "StripPatch", "StripMesh", "StripRegion", "StripLayout"),
    "geom:fairing": ("smooth_mesh", "remesh"),
    "geom:placements": ("place_copies", "circle_frames"),
    "geom:bones": ("bone_world_frame", "bone_toward", "mirror_bones"),
}

# The other names `from greenware import ...` gives, each with the entry that describes it.
EXPORTED_NAMES = {
    "declare": "api:params", "simplify": "api:levels", "drop": "api:levels", "Drop": "api:levels",
    "show_from": "api:levels", "block": "api:levels", "card": "api:levels", "replaces": "api:levels",
    "fold": "api:levels", "hinge": "api:moves", "slide": "api:moves", "ellipsoid": "kind:sphere",
    "chamfer": "kind:bevel", "fillet": "kind:bevel", "AssetRef": "api:scene", "BoneRef": "api:bone",
    "PartRef": "api:part", "Shape": "api:part", "geom": "geom:mesh-ops",
}

# What a signature cannot say by itself: the values an argument takes.
SIGNATURE_NOTES = {
    "api:levels": "rule: 'keep' | 'thin' | simplify(.5) | drop(n) | show_from(n) | block(n), last=card() for a whole tree",
    "api:collision": "shape: 'box' | 'capsule' | 'hull'",
    "api:streams": "pick = streams(seed); pick('feature_name') -> numpy.random.Generator",
}


def _shown_signature(fn, shown_as: str) -> str:
    """A function's arguments as the code has them, so an entry's signature cannot drift from the code."""
    import inspect

    sig = inspect.signature(fn)
    parts: list[str] = []
    star_seen = False
    for param in sig.parameters.values():
        if param.name == "self":
            continue
        if param.kind is param.VAR_POSITIONAL:
            star_seen = True
        elif param.kind is param.KEYWORD_ONLY and not star_seen:
            parts.append("*")
            star_seen = True
        text = {param.VAR_POSITIONAL: "*", param.VAR_KEYWORD: "**"}.get(param.kind, "") + param.name
        if param.annotation is not param.empty:
            # Annotations are text in these modules (`from __future__ import annotations`): show them bare.
            text += ": " + (param.annotation if isinstance(param.annotation, str) else getattr(
                param.annotation, "__name__", str(param.annotation)))
        if param.default is not param.empty:
            text += (" = " if param.annotation is not param.empty else "=") + repr(param.default)
        parts.append(text)
    back = sig.return_annotation
    arrow = "" if back is sig.empty or back in (None, "None") else f" -> {back if isinstance(back, str) else back.__name__}"
    return f"{shown_as}({', '.join(parts)}){arrow}"


def _live_callables() -> dict[str, list[tuple[str, Any]]]:
    """Entry id -> what it describes in the code, each with the name an author types."""
    import greenware
    from greenware.author.asset import Asset
    from greenware.author.scene import Scene
    from greenware.errors import GreenwareError
    from greenware.ops.table import load_all

    found: dict[str, list[tuple[str, Any]]] = {}
    for name, op in load_all(collection=True).items():
        found[f"api:{name}"] = [(name, op.fn)]
    for name in ASSET_METHODS:
        found[f"api:{name}"] = [(f"asset.{name}", getattr(Asset, name))]
    found["api:asset"] = [("Asset", Asset.__init__)]
    found["api:scene"] = [(f"scene.{name}", getattr(Scene, name)) for name in SCENE_METHODS]
    from greenware import terrain

    found["technique:exact-edges"] = [("fillet", greenware.fillet), ("chamfer", greenware.chamfer)]
    found["technique:terrain"] = [
        ("terrain.Ground", terrain.Ground.__init__), ("terrain.Ground.from_function", terrain.Ground.from_function),
        ("terrain.noise", terrain.noise),
        *((f"ground.{name}", getattr(terrain.Ground, name)) for name in
          ("pad", "trail", "pool", "at", "points", "route", "support", "place", "scatter", "mesh", "water_mesh", "skirt")),
        ("plan.place", terrain.Planting.place),
    ]
    found["api:error"] = [("GreenwareError", GreenwareError.__init__)]
    found["api:moves"] = [("hinge", greenware.hinge), ("slide", greenware.slide)]
    found["api:levels"].extend([("show_from", greenware.show_from), ("replaces", greenware.replaces),
                                ("block", greenware.block),
                                ("fold", greenware.fold), ("card", greenware.card), ("simplify", greenware.simplify)])
    found["api:streams"] = [("streams", greenware.streams)]
    from greenware.declare import DECLARING

    found["api:params"] = [(f"declare.{name}", fn) for name, fn in DECLARING.items()]
    found["api:draw"] = [("draw", greenware.draw)]
    found["api:read"] = [("read", greenware.read)]
    for entry in _kind_entries():
        name = entry["id"].split(":", 1)[1]
        found[entry["id"]] = [(name, getattr(greenware, name))]
    found["kind:sphere"].append(("ellipsoid", greenware.ellipsoid))
    for eid, helpers in GEOM_HELPERS.items():
        found[eid] = [(f"geom.{name}", getattr(greenware.geom, name)) for name in helpers]
    return found


def live_arguments() -> dict[str, dict[str, Any]]:
    """For every operation, Asset method, part kind, motion and geom helper: its entry id, its arguments and its
    signature, read from the code. Entries take their signature and argument list from here, so neither can drift."""
    import inspect

    out: dict[str, dict[str, Any]] = {}
    for eid, callables in _live_callables().items():
        arguments: list[str] = []
        for _, fn in callables:
            arguments += [a for a in inspect.signature(fn).parameters if a != "self" and a not in arguments]
        signature = " / ".join(_shown_signature(fn, shown_as) for shown_as, fn in callables)
        if eid in SIGNATURE_NOTES:
            signature += "  # " + SIGNATURE_NOTES[eid]
        out[eid] = {"arguments": arguments, "signature": signature, "fn": callables[0][1]}
    return out


def _operation_extras() -> dict[str, dict[str, str]]:
    """The limits and the example of each operation whose entry is made from the operation itself: what its
    docstring cannot give the grammar card."""
    import inspect

    from greenware.matrix.run import TIMEOUTS
    from greenware.measure.report import REPORT_CHARS
    from greenware.ops.extremes import MOST_BUILDS
    from greenware.ops.init import HARNESSES
    from greenware.ops.table import load_all
    from greenware.ops.targets import DECLARED_TARGETS
    from greenware.run.native import TIMEOUT_S

    searched = inspect.signature(load_all()["discover"].fn).parameters["limit"].default  # 12
    return {
        "api:build": {
            "limits": f"program file at most {LIMITS['program_bytes'] // 1_048_576} MiB, run at most {TIMEOUT_S} s; "
                      f"the report shows every row when they all fit in {REPORT_CHARS:,} characters, else counts those left out; "
                      f"extremes makes 1 to {MOST_BUILDS} builds and names any the cap left out",
            "example": "build(program='programs/crate.gw.py', params={'width': 0.5})",
            "aliases": ("extremes", "variants", "each parameter", "parameter range"),
        },
        "api:build_many": {
            "example": "build_many(programs=['programs/props'])",
            "aliases": ("batch build", "build all", "build a folder", "many programs", "rebuild changed"),
        },
        "api:discover": {
            "limits": f"a search gives {searched} matches unless limit (1 to {MAX_SEARCH_LIMIT}) asks for fewer; "
                      f"ids gives the first {MAX_DETAIL_IDS} in full and names the rest in omitted_ids",
            "example": "discover(ids=['kind:sweep', 'api:attach'])",
        },
        "api:init": {
            "limits": f"harness one of {', '.join(HARNESSES)}; targets from {', '.join(DECLARED_TARGETS)}",
            "example": "init(path='crate-shop', harness='claude-code', targets=['blender', 'unreal'])",
        },
        "api:matrix": {
            "limits": "each engine within its own time: " + ", ".join(f"{e} {s:,} s" for e, s in TIMEOUTS.items()),
            "example": "matrix(bundle='out/crate', engines=['blender', 'three'])",
        },
        "api:roblox": {
            "limits": "a preview level from 0; editable=True has all levels; rojo=True (--rojo) is one local Play ServerStorage script with all levels (max 195,000 UTF-8 bytes; rigid or jointed props without bones or base_maps); run needs local Studio",
            "example": "roblox(bundle='out/crate', editable=True, run=True)",
            "aliases": ("rojo", "studio"),
        },
        "api:save": {
            "limits": "requires the exact bundle generation you reviewed: bundle_generation in the result, which "
                      "`greenware build --json` and `greenware measure --bundle <folder> --json` print",
            "example": "saved = save(bundle=result.bundle, generation=result.bundle_generation)",
        },
        "api:fetch": {
            "limits": "use a full saved revision id and an unused destination",
            "example": "fetch(revision=saved.revision, out='copies/crate')",
        },
        "api:export": {
            "limits": "give one bundle or saved revision, runtime copies omit the program",
            "example": "export(bundle='out/crate', out='runtime/crate', runtime=True)",
        },
        "api:first_look": {
            "limits": "needs a parts record, runs no program. Use the game copy with matrix",
            "example": "first_look(bundle='incoming/crate', out='previews/crate', clay=True)",
        },
        "api:remix": {
            "limits": "inspect first, trust permits copying into your programs",
            "example": "remix(revision=saved.revision, name='toolbox')",
        },
        "api:checkout": {
            "limits": "CLI or SDK only. Preview first. Use a fresh workspace to keep the original name",
            "example": "checkout(revision=saved.revision)",
        },
    }


def _operation_entries(have: set[str]) -> list[dict[str, Any]]:
    """An entry for each operation the hand-written catalogue does not describe, made from the operation itself."""
    made = []
    extras = _operation_extras()
    for eid, live in live_arguments().items():
        if eid in have:
            continue
        doc = " ".join((live["fn"].__doc__ or "").split("Args:")[0].split())
        made.append(_entry(eid, "api", eid.split(":", 1)[1], doc.split(". ")[0].rstrip(".") + ".",
                           tags=("workflow", "operation"), contract={"what it does": doc}, **extras.get(eid, {})))
    return made


@lru_cache(maxsize=1)
def all_entries() -> tuple[dict[str, Any], ...]:
    entries = (
        _kind_entries()
        + _api_entries()
        + _geom_entries()
        + _technique_entries()
        + _guide_entries()
    )
    entries += _operation_entries({e["id"] for e in entries})
    live = live_arguments()
    for e in entries:
        e["arguments"] = list(live[e["id"]]["arguments"]) if e["id"] in live else []
        if e["id"] in live:
            e["signature"] = live[e["id"]]["signature"]
    return tuple(entries)


@lru_cache(maxsize=1)
def entries_by_id() -> dict[str, dict[str, Any]]:
    return {e["id"]: e for e in all_entries()}


def _tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9_+-]+", text.lower()) if t]


def _words(text: str) -> set[str]:
    """A text's whole words, each with its singular: a search for `collider` finds "colliders"."""
    from greenware.guide.words import stem

    found = set(re.split(r"[^a-z0-9_+]+", text.lower())) - {""}
    return found | {stem(t) for t in found}


def search_entries(
    query: str = "",
    *,
    kind: str | None = None,
    tag: str | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Deterministic relevance-ranked search. Never returns unrelated filler when nothing matches. See search()."""
    return search(query, kind=kind, tag=tag, limit=limit)[0]


# A word start finds a longer word only from this many letters: "fur" is not "furniture", nor "text" "texture".
MIN_WORD_START = 5


def _example_entry(row: dict[str, Any]) -> dict[str, Any]:
    """An editable project has no callable signature. Keep it separate from API names and aliases."""
    contract = {k: row[k] for k in ("entry", "edit", "requires", "note", "files", "sha256", "purpose") if k in row}
    contract["read"] = f"source(program={row['id']!r}), and source(program='example:PATH') for a helper in files"
    contract["copy"] = f"greenware examples --copy {row['id']} --out programs"
    contract["build"] = f"greenware build --program programs/{row['entry']}"
    return _entry(row["id"], "example", row["title"], row["description"], tags=tuple(row["tags"]),
                  contract=contract, example=f"from greenware import examples\nexamples.copy({row['id']!r}, out='programs')")


def example_row(r: dict[str, Any]) -> dict[str, Any]:
    """A packaged example as a search match."""
    return {"id": r["id"], "kind": "example", "name": r["title"], "summary": r["description"],
            "tags": r["tags"], "entry": r["entry"], "requires": r["requires"], "purpose": r["purpose"],
            **({"match": r["match"]} if "match" in r else {})}


def search(
    query: str = "",
    *,
    kind: str | None = None,
    tag: str | None = None,
    limit: int = 8,
) -> tuple[list[dict[str, Any]], bool]:
    """Deterministic relevance-ranked search, and whether every match is weak.

    Filler words ("of", "the") never score: in a longer search they are dropped, and one alone finds only an
    argument or an entry of exactly that name (`at`, `on`). A word matches a summary or a signature only as a whole
    word, and the start of a longer word only from five letters. Words typed side by side that make a name ("double
    sided") find that name. The words agents are known to use (guide/words.py) lead to the entries that answer them.
    A word every entry is about (`part`, `asset`) weighs less in a search of several words.

    A match is weak when no word of the search is in the word table, or is an entry's name, alias, tag or argument
    as a whole word: it rests on the start of a longer word, or on a word of a summary or a signature."""
    from greenware.guide.words import COMMON, STOPWORDS, joined_names, led_to, only_filler, search_terms, stem, tokens
    from greenware.ops.table import COLLECTION

    # A request for an example is explicit, so program names never displace API answers.
    if kind == "example":
        from greenware.examples import search as examples

        return [example_row(r) for r in examples(query, tag=tag)[:limit]], False
    terms = search_terms(query)
    if query.strip() and not terms:
        return [], False
    lone_filler = only_filler(query)  # more than one filler word has no terms, and returned above
    led = led_to(query)
    joined = [] if lone_filler else joined_names(query)
    q_low = query.strip().lower()
    q_stem = " ".join(stem(t) for t in tokens(q_low))
    tag_low = tag.strip().lower() if tag else None
    # In a search of several words, a common word ("part" in "set the colour of a part") counts for less.
    meant = {stem(t) for t in terms} - COMMON
    strong = bool(led) or lone_filler
    by_form: set[str] = set()      # words that found an argument in another form: `shapes` for `shape`
    scored: list[tuple[float, str, dict[str, Any]]] = []
    for entry in all_entries():
        if kind is not None and entry["kind"] != kind:
            continue
        tags = [t.lower() for t in entry["tags"]]
        if tag_low is not None and tag_low not in tags:
            continue
        if not terms:
            # Nothing asked for: the entries to start from first, in the order an author needs them.
            scored.append((float(len(START_HERE) - START_HERE.index(entry["id"])) if entry["id"] in START_HERE
                           else 0.0, entry["id"], entry))
            continue
        score = 0.0
        # Whether a word that is not a common one, or the entry's own name, found this entry: "exported the asset"
        # is not a question about each Asset method, though every one of them is named Asset.something.
        wanted = entry["id"] in led or not meant
        eid = entry["id"].lower()
        name = entry["name"].lower()
        own_names = {name.split(".")[-1], eid.split(":", 1)[-1]}  # `Asset.parts` is asked for as `parts`
        arguments = {a.lower() for a in entry.get("arguments", ())}
        # A helper entry describes several functions, so one argument's name says less about it than about an
        # entry for one function.
        argument_weight = 6.0 if entry["kind"] == "geom" else 12.0
        if lone_filler:
            score = (40.0 if terms[0] in own_names else 0.0) + (argument_weight if terms[0] in arguments else 0.0)
            if score > 0:
                scored.append((score, entry["id"], entry))
            continue
        aliases = [a.lower() for a in entry["aliases"]]
        summary = entry["summary"].lower()
        # `asset.part(...)`: every Asset method's signature starts with the word "asset", which says nothing.
        sig = re.sub(r"\basset\.", "", entry["signature"].lower())
        if q_low == eid or q_low == name:
            score += 100.0
            strong = True
        elif q_low in aliases or q_stem in {" ".join(stem(t) for t in tokens(a)) for a in aliases}:
            score += 60.0  # `wheel` and `wheels` alike
            strong = True
        score += led.get(entry["id"], 0.0)
        name_words, alias_words, tag_words = _words(name), _words(" ".join(aliases)), _words(" ".join(tags))
        summary_words, sig_words = _words(summary), _words(sig)
        argument_parts = {stem(part) for a in arguments for part in a.split("_")} - STOPWORDS
        argument_stems = {stem(a) for a in arguments}
        # A delivery verb alone does not answer a question about a particular
        # file type or engine. Require the other subject to match too.
        if (name in COLLECTION and name in meant and len(meant) > 1
                and not (meant - {name}) & (alias_words | argument_stems | argument_parts | summary_words | tag_words)
                and not wanted):
            continue
        for raw in terms:
            term = stem(raw)
            # A short word matches whole words only, and a longer one the start of a word: `at` is not part of
            # `material`, `lid` is not part of `solid`, and `fur` is not part of `furniture`.
            long_enough = len(term) >= 3
            word_start = len(term) >= MIN_WORD_START
            common = term in COMMON and bool(meant)
            got = 0.0
            hit = False
            if raw in own_names:
                got += 40.0  # the entry's own name, as typed: `parts` is api:parts before api:part
                hit = True
            elif term in own_names:
                # Give an exact authoring noun priority over a secondary collection verb
                # in another form. An explicitly typed command still ranks first.
                got += 14.0 if name in COLLECTION and len(terms) > 1 else 36.0
                hit = True
            elif term in name_words or term in alias_words:
                got += 24.0
                hit = True
            elif long_enough and any(w.startswith(term + "_") for w in name_words | alias_words):
                got += 10.0  # the first word of a name joined by underscores: "max" of the alias max_gap_m
                hit = True
            elif word_start and any(w.startswith(term) for w in name_words | alias_words):
                got += 10.0
            if term in tag_words:
                got += 14.0
                hit = True
            elif word_start and any(w.startswith(term) for w in tag_words):
                got += 4.0
            if term in summary_words:
                got += 4.0
            if raw in arguments or term in argument_stems:  # `sizes` finds `size`, and `side` finds `sides`
                got += argument_weight
                # The name as typed makes the match a strong one. Another form of it (`shapes`, `side`) does when
                # every word of the search found something: "facial blend shapes" is not a question about the
                # argument `shape`, but "shapes" alone is.
                if raw in arguments:
                    hit = True
                elif not common:
                    by_form.add(raw)
            elif term in sig_words:
                got += 3.0
            elif long_enough and term in argument_parts:
                got += argument_weight / 2  # `sided` is a word of double_sided
                hit = True
            elif word_start and any(a.startswith(term) for a in arguments):
                got += argument_weight / 2  # `crease` is the start of crease_deg
            if common:
                # Still an entry's own name ("parts material" finds api:parts), but no longer above the word that
                # says what is wanted.
                got = 24.0 + (got - 40.0) / 4.0 if raw in own_names else got / 4.0
            elif hit:
                strong = True
            if got > 0:
                # A common word still finds the entry it names: "create a part" is api:part.
                wanted = wanted or not common or raw in own_names
            score += got
        for made in joined:
            # Words typed side by side that make a name: "double sided" for double_sided, "catmull rom".
            if made in arguments:
                score += argument_weight + 8.0
                strong = wanted = True
            elif made in own_names or made in name_words or made in alias_words:
                score += 24.0
                strong = wanted = True
        if score > 0 and wanted:
            scored.append((score, entry["id"], entry))
    if by_form and all(t in by_form or stem(t) in COMMON for t in terms):
        strong = True  # a plural or a singular of an argument's name, beside no word but a common one
    # Matches that score the same come in the order an author needs them, then by id: "asset" lists Asset.part and
    # Asset.material before the others.
    start = {eid: rank for rank, eid in enumerate(START_HERE)}
    scored.sort(key=lambda item: (-item[0], start.get(item[1], len(start)), item[1]))
    found = [
        {"id": e["id"], "kind": e["kind"], "name": e["name"], "summary": e["summary"], "tags": e["tags"]}
        for _, _, e in scored[:limit]
    ]
    return found, bool(found) and bool(terms) and not strong


def _bound_requested(raw: str) -> str:
    text = str(raw)
    if len(text) <= MAX_UNKNOWN_ECHO:
        return text
    return text[: MAX_UNKNOWN_ECHO - 3] + "..."


def _nearest(wanted: str, limit: int = 3) -> list[str]:
    """The entries whose names are spelt most like the one asked for, then those a search for it finds."""
    from difflib import SequenceMatcher

    kind, _, name = wanted.lower().rpartition(":")
    close = []
    for e in all_entries():
        own, slug = e["id"].lower().split(":", 1)
        alike = max(SequenceMatcher(None, name, known).ratio() for known in (slug, e["name"].lower()))
        if alike >= 0.6:
            close.append((own != kind, -alike, e["id"]))
    ids = [eid for _, _, eid in sorted(close)] + [m["id"] for m in search_entries(wanted, limit=limit)]
    return list(dict.fromkeys(ids))[:limit]


def resolve_ids(ids: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Strict detail lookup by canonical ID, unambiguous name, or the exact name of a function an entry describes
    (`geom:remesh`, `remesh`, `declare`). Such an entry says which names opened it, in `opened_for`. Never silently
    typo-corrects, and caps unknown echoes."""
    by_id = entries_by_id()
    described = {**EXPORTED_NAMES, **{f"api:{name}": card for name, card in EXPORTED_NAMES.items()}}
    for card, names in GEOM_HELPERS.items():
        described.update({key: card for name in names for key in (name, f"geom:{name}")})
    opened: dict[str, list[str]] = {}
    projects = {}
    if any(raw.strip().startswith("example:") for raw in ids):
        from greenware.examples import search as examples

        projects = {r["id"]: _example_entry(r) for r in examples()}
    by_name: dict[str, list[dict[str, Any]]] = {}
    for e in all_entries():
        by_name.setdefault(e["name"].lower(), []).append(e)
        slug = e["id"].split(":", 1)[1].lower()
        if slug != e["name"].lower():
            by_name.setdefault(slug, []).append(e)
    found: list[dict[str, Any]] = []
    unknown: list[dict[str, Any]] = []
    omitted: list[str] = []
    used_chars = 0
    seen: set[str] = set()
    for raw in ids:
        key = raw.strip()
        entry = by_id.get(key) or projects.get(key)
        if entry is None:
            matches = by_name.get(key.lower(), [])
            if len(matches) == 1:
                entry = matches[0]
        if entry is None and key in described:
            entry = by_id[described[key]]
            opened.setdefault(entry["id"], []).append(key)
        if entry is None:
            if key.startswith("example:"):
                from difflib import get_close_matches

                suggestions = get_close_matches(key[:MAX_UNKNOWN_ECHO], list(projects), n=3)
            else:
                suggestions = _nearest(key[:MAX_UNKNOWN_ECHO])
            unknown.append({"requested": _bound_requested(raw), "suggestions": suggestions})
            continue
        if entry["id"] in seen:
            continue
        seen.add(entry["id"])
        est = len(str(entry))
        if found and used_chars + est > MAX_DETAIL_CHARS:
            omitted.append(entry["id"])
            continue
        found.append(entry)
        used_chars += est
    found = [{**e, "opened_for": opened[e["id"]]} if e["id"] in opened else e for e in found]
    return found, unknown, omitted


def workspace_report() -> dict[str, Any]:
    """The workspace this Greenware works in: the nearest folder, from the working folder up, that holds
    .greenware/workspace.json. Its root is None outside any workspace, and the note says so."""
    from pathlib import Path

    from greenware.ops.revisions import workspace_of

    folder = Path.cwd().resolve()
    root = workspace_of(folder / "_")
    report: dict[str, Any] = {"root": root.as_posix() if root else None, "folder": folder.as_posix()}
    if root is None:
        report["note"] = ("no Greenware workspace: neither this folder nor any folder above it holds "
                          ".greenware/workspace.json")
    return report


def _targets_report() -> dict[str, Any]:
    from greenware.ops import targets

    found = targets.declared()
    return {"declared": list(found.names), "chosen": found.chosen, "change": targets.CHANGE,
            "note": targets.note(found)}


def capabilities_report() -> dict[str, Any]:
    """Live runtime capabilities observed in this environment (never starts a GPU or engine)."""
    from greenware import __version__, _native, geom
    from greenware.author.bones import ROLES
    from greenware.bundle.glb import ROLE_LOOK
    from greenware.bundle.values import GREENWARE_VALUES, SETS
    from greenware.examples import search as examples
    from greenware.guide import list_skills
    from greenware.ops.table import COLLECTION, load_all
    from greenware.record.limits import LIMITS, author_limits
    from greenware.record.schema import GROWING, KINDS

    operations = load_all(collection=True)
    pkgs = {}
    for mod in ("numpy", "scipy", "shapely", "manifold3d", "wgpu", "PIL", "pydantic", "fastmcp", "cv2"):
        pkgs[mod] = importlib.util.find_spec(mod) is not None
    # Which engines matrix can reach here. Only whether each is found: a path is the machine's own business.
    from greenware.errors import GreenwareError
    from greenware.matrix.engines import ENGINES, engine_path, importer_capabilities

    engines = {}
    for engine in ENGINES:
        try:
            engine_path(engine)
            engines[engine] = True
        except GreenwareError:
            engines[engine] = False
    importers, runnable = importer_capabilities(engines)
    return {
        "greenware": __version__,
        "workspace": workspace_report(),
        "targets": {**_targets_report(), "runnable": runnable},
        "python": ".".join(map(str, sys.version_info[:3])),
        "frame": {"units": "m", "up": "+z", "front": "-y", "angles": "degrees"},
        "operations": sorted(operations),
        "examples": f"{len(examples())} to copy and edit. Try greenware examples lion or "
                    "discover(kind='example', query='lion')",
        "collection": {
            "mcp_command": "greenware mcp --collection",
            "mcp_tools": sorted(k for k, op in COLLECTION.items() if op.mcp),
            "sdk_cli_only": sorted(k for k, op in COLLECTION.items() if not op.mcp),
        },
        "part_kinds": list(KINDS),
        "growing_kinds": list(GROWING),
        "geom_helpers": list(geom.__all__),
        "level_rules": ["keep", "thin", "simplify()", "drop(from_level=n)", "show_from(n)", "show_from(n, until=m)",
                        "replaces(group, from_level=n)", "block(n)",
                        "last=card()"],
        "motion_kinds": ["slide", "hinge"],
        "collision_shapes": ["box", "capsule", "hull"],
        "behaviours": ["wind", "level_slide", "colour_ramp"],
        "humanoid_role_count": len(ROLES),
        "builtin_material_roles": sorted(ROLE_LOOK),
        "value_channels": {
            "uv_sets": list(SETS),
            "max_slots": 2 * len(SETS),
            "computed": list(GREENWARE_VALUES),
            "level_slide": {"uv_sets": [1, 2, 3, 4], "max_slots": 8,
                            "computed": ["slide.x", "slide.y", "slide.z"]},
        },
        "limits": dict(LIMITS),
        # what an author can reach, and the program's time limit, in plain words
        "author_limits": author_limits(),
        "packages_available": pkgs,
        "native": _native.capabilities(),
        "engines": engines,
        "importers": importers,
        "skills": [{"name": s.name, "description": s.description, "files": list(s.files)}
                   for s in list_skills(collection=True)],
    }


def overview_report() -> dict[str, Any]:
    """Compact orientation for an agent starting a session."""
    from greenware.guide import list_skills

    return {
        "frame": {"units": "m", "up": "+z", "front": "-y", "angles": "degrees"},
        "techniques": [
            e["id"].split(":", 1)[1] for e in all_entries() if e["kind"] == "technique"
        ],
        "skills": [{"name": s.name} for s in list_skills()],
        "examples": "discover(kind='example', query='lion') or greenware examples",
        "starter": STARTER_SNIPPET,
    }
