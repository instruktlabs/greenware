"""The words agents search with, and where each should lead.

`discover` searches the catalogue's own names, tags and summaries. Agents do not know those yet: they ask for a
"camera", a "collider", a "cushion". These tables come from what agents typed in recorded sessions. WORDS leads a
word to the entries that answer it. GAPS answers a word Greenware has nothing for, in one plain sentence, so an
agent stops looking instead of reading installed source.

Every feature that adds a capability adds its words here and removes the gap it closes.
Check the resulting matches with discover before adding a search term.
"""
from __future__ import annotations

import re
from functools import lru_cache

# Words that say nothing about what is wanted. A search made only of these matches nothing.
STOPWORDS = frozenset("""
a an and any are as at be by can do does for from have how i in into is it make my need of on or so some that the
this to use using want what when where which with would
its only more them each other if all you me help give please
""".split())

# Words that name what every entry is about. In a search of several words they must not outrank the word that says
# what is wanted: "set the colour of a part" asks about colour.
COMMON = frozenset({"part", "asset", "bundle", "program"})

# Articles. A note's phrase must stand side by side in the search, but an article between its words does not part
# them: "round the edges" is "round edges".
ARTICLES = frozenset({"a", "an", "the"})

# A phrase (every word must be in the search; a phrase that holds a filler word, as typed) and the entries it
# should lead to, best first.
WORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Pictures.
    ("camera", ("api:picture", "api:sheet")),
    ("render", ("api:sheet", "api:picture", "guide:review-and-measures")),
    ("picture", ("api:picture", "api:sheet", "guide:review-and-measures")),
    ("image", ("api:sheet", "api:picture")),
    ("screenshot", ("api:picture", "api:sheet")),
    ("viewpoint", ("api:picture",)),
    ("field of view", ("api:picture",)),
    ("orthographic", ("api:picture",)),
    ("scale reference", ("api:sheet", "api:picture", "guide:review-and-measures")),
    ("scale bar", ("api:picture", "guide:review-and-measures")),
    ("perspective", ("api:picture",)),
    ("render angle", ("api:picture", "api:sheet")),
    ("view", ("api:picture", "api:sheet")),
    ("fov", ("api:picture",)),
    ("camera eye", ("api:picture",)),
    ("eye position", ("api:picture",)),
    ("camera lens", ("api:picture",)),
    ("look at", ("api:picture",)),
    ("renderer timeout", ("api:picture", "api:sheet")),
    ("device lost", ("api:picture", "api:sheet")),
    ("orbit", ("api:picture", "api:sheet")),
    ("turntable", ("api:picture", "api:sheet")),
    ("closeup", ("api:picture", "api:sheet")),
    ("close-up", ("api:picture", "api:sheet")),
    # Two saved pictures of one view.
    ("compare picture", ("api:compare_views",)),
    ("compare render", ("api:compare_views", "api:picture")),
    ("compare view", ("api:compare_views", "api:picture")),
    ("compare screenshot", ("api:compare_views",)),
    ("before and after", ("api:compare_views",)),
    ("image diff", ("api:compare_views",)),
    ("picture difference", ("api:compare_views",)),
    ("visual regression", ("api:compare_views",)),
    ("changed pixel", ("api:compare_views",)),
    ("heatmap", ("api:compare_views",)),
    ("opencv", ("api:compare_views",)),
    ("silhouette comparison", ("api:compare_views", "api:measure")),
    ("screen space noise", ("api:compare_views",)),
    ("capture review", ("api:qa_run",)),
    ("compare glb", ("technique:studio", "api:qa_run")),
    ("external glb", ("technique:studio",)),
    ("reference model", ("technique:studio",)),
    ("triangle behind pixel", ("technique:studio",)),
    ("glb studio", ("technique:studio",)),
    ("review capture", ("api:qa_run",)),
    ("capture set", ("api:qa_run",)),
    ("capture manifest", ("api:qa_run",)),
    ("stuck frame", ("api:qa_run",)),
    ("repeated frame", ("api:qa_run",)),
    ("flicker", ("api:qa_run",)),
    ("firefly", ("api:qa_run",)),
    ("sparkle", ("api:qa_run",)),
    ("optical flow", ("api:qa_run",)),
    ("motion check", ("api:qa_run",)),
    ("match photo", ("technique:camera-match", "api:compare_views")),
    ("camera match", ("technique:camera-match",)),
    ("match camera", ("technique:camera-match", "api:picture")),
    ("align picture", ("technique:camera-match",)),
    ("align image", ("technique:camera-match",)),
    ("image registration", ("technique:camera-match",)),
    ("reference photo", ("technique:camera-match",)),
    # Attachment points.
    ("socket", ("api:attach",)),
    ("attachment", ("api:attach",)),
    ("mount", ("api:attach",)),
    ("socket facing", ("api:attach",)),
    ("attachment facing", ("api:attach",)),
    ("rotate socket", ("api:attach",)),
    ("rotate attachment", ("api:attach",)),
    # Collision.
    ("collider", ("api:collider",)),
    ("curved collider", ("technique:fit-checks", "api:collider")),
    ("compound collider", ("technique:fit-checks", "api:collider")),
    ("collision", ("api:collision",)),
    ("physics", ("api:collision", "api:gameplay")),
    ("walk", ("api:collision",)),
    ("walkable", ("api:collision",)),
    ("blocker", ("api:collider",)),
    ("hull", ("api:collision",)),
    # Many of one part.
    ("repeat", ("api:parts", "geom:placements")),
    ("repeated", ("api:parts", "geom:placements")),
    ("copies", ("api:parts", "geom:placements")),
    ("instance", ("api:parts", "geom:placements")),
    ("duplicate", ("api:parts", "geom:placements")),
    ("row", ("api:parts", "geom:placements")),
    ("pattern", ("api:parts", "geom:placements")),
    ("array", ("api:parts", "geom:placements")),
    # Copies of a mesh along a path or around a circle (M1-05).
    ("posts along", ("geom:placements", "geom:curves")),
    ("along a path", ("geom:placements", "geom:curves")),
    ("along a curve", ("geom:placements", "geom:curves")),
    ("bolts around", ("geom:placements",)),
    ("around a circle", ("geom:placements",)),
    ("bolt circle", ("geom:placements",)),
    ("radial", ("geom:placements",)),
    ("spokes", ("geom:placements",)),
    ("circular pattern", ("geom:placements",)),
    # Moving, turning and sizing a mesh's arrays (M1-05).
    ("move", ("api:part", "geom:transforms")),
    ("translate", ("geom:transforms", "api:part")),
    ("transform", ("geom:transforms",)),
    ("scale", ("kind:sweep", "geom:transforms")),
    ("move mesh", ("geom:transforms",)),
    ("rotate mesh", ("geom:transforms",)),
    ("scale mesh", ("geom:transforms",)),
    # Soft and rounded forms.
    ("soft", ("kind:loft", "geom:profiles")),
    ("cushion", ("kind:loft", "geom:profiles", "kind:box")),
    ("upholstery", ("kind:loft", "geom:profiles")),
    ("fabric", ("kind:loft", "technique:materials-and-textures")),
    ("pillow", ("kind:loft", "geom:profiles", "kind:box")),
    ("rounded box", ("kind:box", "geom:profiles", "kind:loft")),
    ("round the edges", ("kind:box", "geom:profiles", "kind:loft")),
    ("loft along path", ("kind:loft",)),
    ("crease", ("kind:mesh", "kind:sweep", "kind:loft", "geom:mesh-ops")),
    ("organic", ("kind:loft", "technique:freeform-numpy-meshes")),
    ("rounded", ("geom:profiles", "kind:loft", "kind:capsule")),
    ("fillet", ("geom:profiles", "technique:exact-edges", "kind:loft")),
    ("bevel", ("geom:profiles", "kind:intersect", "kind:loft")),
    ("chamfer", ("kind:intersect", "geom:profiles")),
    # Tubes and bends.
    ("tube", ("kind:sweep", "kind:tube", "geom:curves")),
    ("pipe", ("kind:sweep", "kind:tube", "geom:curves")),
    ("bend", ("kind:sweep", "geom:curves")),
    ("bent", ("kind:sweep", "geom:curves")),
    ("twist", ("kind:sweep",)),
    ("sweep normals", ("kind:sweep",)),
    ("smooth tube", ("kind:sweep", "kind:tube")),
    ("extrude", ("kind:sweep", "kind:loft")),
    ("lathe", ("kind:revolve",)),
    # Far levels. Agents say "LOD"; Greenware's word is far levels.
    ("lod", ("api:levels", "technique:far-levels-and-wind")),
    ("lods", ("api:levels", "technique:far-levels-and-wind")),
    ("simplify", ("api:levels", "technique:far-levels-and-wind")),
    ("far stand-in", ("api:levels",)),
    ("show from level", ("api:levels",)),
    ("block far level", ("api:levels",)),
    ("decimate", ("api:levels", "technique:far-levels-and-wind")),
    ("far", ("api:levels", "technique:far-levels-and-wind")),
    # Hand-built meshes.
    ("winding", ("kind:mesh", "geom:mesh-ops")),
    ("orient outward", ("kind:mesh",)),
    ("inside out mesh", ("kind:mesh",)),
    ("flipped", ("kind:mesh", "geom:mesh-ops")),
    ("inside out", ("kind:mesh", "geom:mesh-ops")),
    ("backface", ("kind:mesh", "geom:mesh-ops")),
    ("vertices", ("kind:mesh", "technique:freeform-numpy-meshes")),
    # Engines and placed copies.
    ("engine", ("api:matrix", "guide:importers-and-matrix")),
    ("unreal", ("api:matrix", "guide:importers-and-matrix")),
    ("unity", ("api:matrix", "guide:importers-and-matrix")),
    ("godot", ("api:matrix", "guide:importers-and-matrix")),
    ("blender", ("api:matrix", "guide:importers-and-matrix")),
    ("three js", ("api:matrix", "guide:importers-and-matrix")),
    ("threejs", ("api:matrix", "guide:importers-and-matrix")),
    ("roblox", ("api:roblox",)),
    ("roblox play", ("api:roblox",)),
    ("rojo", ("api:roblox",)),
    ("studs", ("api:measure", "api:roblox")),
    ("stud grid", ("api:measure",)),
    ("roblox grid", ("api:measure",)),
    ("import", ("api:matrix", "guide:importers-and-matrix")),
    ("importer", ("guide:importers-and-matrix", "api:matrix")),
    ("reimport", ("api:update", "guide:importers-and-matrix")),
    ("material slot per group", ("api:build",)),
    ("group slots", ("api:build",)),
    ("merge by group", ("api:build",)),
    ("update placed", ("api:update",)),
    ("saved scene", ("api:update",)),
    ("headless", ("api:update", "api:importers", "api:matrix")),
    ("pythonscript", ("api:update",)),
    ("execcmds", ("api:update",)),
    ("addon", ("guide:importers-and-matrix",)),
    ("add-on", ("guide:importers-and-matrix",)),
    ("engine set up", ("api:discover", "api:matrix")),
    ("engine installed", ("api:discover", "api:matrix")),
    ("engine available", ("api:discover", "api:matrix")),
    # Which workspace this Greenware works in, and whether its server answers (M1-46).
    ("which workspace", ("api:discover", "api:init")),
    ("workspace root", ("api:discover", "api:init")),
    ("server running", ("api:discover",)),
    ("mcp server running", ("api:discover",)),
    ("server answer", ("api:discover",)),
    ("installed version", ("api:discover",)),
    ("greenware version", ("api:discover",)),
    ("workspace", ("api:init", "api:discover")),
    # Parts that move.
    ("lid", ("api:moves", "technique:kinematic-joints")),
    ("door", ("api:moves", "technique:kinematic-joints")),
    ("drawer", ("api:moves", "technique:kinematic-joints")),
    ("wheel", ("api:moves", "technique:kinematic-joints")),
    ("pivot", ("api:moves", "technique:kinematic-joints")),
    ("rotate", ("api:part", "geom:transforms", "api:moves")),
    # The three ways in.
    ("command line", ("guide:command-line",)),
    ("cli", ("guide:command-line",)),
    ("terminal", ("guide:command-line",)),
    ("comma", ("guide:command-line",)),
    ("several values", ("guide:command-line",)),
    ("list option", ("guide:command-line",)),
    ("mcp", ("guide:command-line",)),
    ("sdk", ("guide:command-line",)),
    ("json", ("guide:command-line",)),
    ("space separated", ("guide:command-line",)),
    ("repeat flag", ("guide:command-line",)),
    ("repeated flag", ("guide:command-line",)),
    ("unused tokens", ("guide:command-line",)),
    # Measuring.
    ("coplanar", ("api:measure", "technique:cavities-and-clearances")),
    ("overlap", ("api:measure", "technique:cavities-and-clearances")),
    ("distance", ("api:measure",)),
    ("clearance", ("api:measure", "technique:cavities-and-clearances", "technique:fit-checks")),
    ("bounds", ("api:measure",)),
    ("size", ("api:measure",)),
    ("dimensions", ("api:measure",)),
    ("bounding box", ("api:measure",)),
    ("group bounds", ("api:measure",)),
    ("how big", ("api:measure",)),
    ("which way", ("api:measure", "api:attach")),
    ("faces", ("api:measure", "api:attach")),
    ("attachment frame", ("api:measure", "api:attach")),
    ("socket frame", ("api:measure", "api:attach")),
    ("socket position", ("api:measure", "api:attach")),
    ("y up", ("api:measure",)),
    ("z up", ("api:measure",)),
    ("gltf frame", ("api:measure",)),
    ("crosses itself", ("api:measure", "kind:mesh")),
    ("intersects itself", ("api:measure", "kind:mesh")),
    ("self intersection", ("api:measure", "kind:mesh")),
    ("self intersect", ("api:measure", "kind:mesh")),
    # Typed with a hyphen, these are one word each (M1-25's third review).
    ("self-intersection", ("api:measure", "kind:mesh")),
    ("self-intersecting", ("api:measure", "kind:mesh")),
    ("self-intersect", ("api:measure", "kind:mesh")),
    # Mending and reshaping a surface that is there already.
    ("sliver", ("technique:surface-tools",)),
    ("thin triangle", ("technique:surface-tools",)),
    ("degenerate triangle", ("technique:surface-tools",)),
    ("dent", ("technique:surface-tools",)),
    ("flipped normal", ("technique:surface-tools", "geom:mesh-ops")),
    ("inverted normal", ("technique:surface-tools", "geom:mesh-ops")),
    ("triangle under pixel", ("technique:surface-tools",)),
    ("pixel to surface", ("technique:surface-tools",)),
    ("transfer detail", ("technique:surface-tools",)),
    ("transfer relief", ("technique:surface-tools",)),
    ("repair mesh", ("technique:surface-tools",)),
    ("geodesic", ("technique:surface-tools",)),
    ("twisted thigh", ("technique:joint-pose", "technique:helper-bones")),
    ("twisted leg", ("technique:joint-pose", "technique:helper-bones")),
    ("joint limit", ("technique:joint-pose",)),
    ("range of motion", ("technique:joint-pose",)),
    ("impossible pose", ("technique:joint-pose",)),
    ("helper bone", ("technique:helper-bones", "technique:skeletons-and-skinning")),
    ("twist bone", ("technique:helper-bones", "technique:skeletons-and-skinning")),
    ("hip collapse", ("technique:helper-bones", "technique:deformation-correctives")),
    ("elbow collapse", ("technique:helper-bones", "technique:deformation-correctives")),
    ("joint collapse", ("technique:helper-bones", "technique:deformation-correctives")),
    ("boot ankle", ("technique:helper-bones", "technique:skeletons-and-skinning")),
    ("volume loss", ("technique:helper-bones", "technique:deformation-correctives")),
    ("corrective", ("technique:deformation-correctives", "technique:skeletons-and-skinning")),
    ("candy wrapper", ("technique:helper-bones", "technique:deformation-correctives", "technique:skeletons-and-skinning")),
    ("skin collapses", ("technique:helper-bones", "technique:deformation-correctives", "technique:skeletons-and-skinning")),
    ("skin stretch", ("technique:deformation-correctives", "technique:skeletons-and-skinning")),
    ("elbow crease", ("technique:deformation-correctives", "technique:skeletons-and-skinning")),
    ("ambient occlusion", ("api:material", "technique:surface-tools")),
    ("flipped green", ("technique:normal-map-check",)),
    ("green channel", ("technique:normal-map-check",)),
    ("normal map inverted", ("technique:normal-map-check",)),
    ("relief looks inside out", ("technique:normal-map-check",)),
    ("bake check", ("technique:normal-map-check",)),
    # A body and its clothes in a pose.
    ("twist forearm", ("technique:helper-bones",)),
    ("wrist collapse", ("technique:helper-bones", "technique:posed-surface")),
    ("wrist twist", ("technique:helper-bones",)),
    ("raise arm", ("technique:helper-bones", "technique:joint-pose")),
    ("armpit", ("technique:helper-bones", "technique:posed-surface")),
    ("passes through itself", ("technique:posed-surface",)),
    ("cloth lining", ("technique:posed-surface",)),
    ("sleeve drift", ("technique:posed-surface",)),
    ("clothes leave skin", ("technique:posed-surface",)),
    ("skin apart", ("technique:posed-surface",)),
    ("belly belt", ("technique:posed-surface", "technique:helper-bones")),
    ("shorts bulge", ("technique:posed-surface",)),
    ("swollen", ("technique:posed-surface",)),
    ("thigh bends backwards", ("technique:joint-pose", "technique:helper-bones")),
    ("thigh bent", ("technique:helper-bones", "technique:joint-pose")),
    ("blink", ("technique:shape-keys", "technique:lashes-and-hair")),
    # A clip that looks wrong.
    ("foot slide", ("technique:motion-checks",)),
    ("foot sliding", ("technique:motion-checks", "technique:walk-and-hold")),
    ("foot skating", ("technique:motion-checks",)),
    ("knee pop", ("technique:motion-checks",)),
    ("foot snaps", ("technique:motion-checks",)),
    ("plant foot", ("technique:motion-checks", "technique:joint-pose")),
    ("foot ik", ("technique:joint-pose", "technique:motion-checks", "technique:helper-bones")),
    ("leg ik", ("technique:joint-pose", "technique:helper-bones")),
    ("foot teleports", ("technique:motion-checks",)),
    ("one-frame pop", ("technique:motion-checks",)),
    ("floaty jump", ("technique:motion-checks",)),
    ("jump arc", ("technique:motion-checks",)),
    ("walk cycle", ("technique:walk-and-hold", "technique:motion-checks")),
    # A walk to write, and hands on a thing.
    ("heel strike", ("technique:walk-and-hold",)),
    ("heel to toe", ("technique:walk-and-hold",)),
    ("make walk", ("technique:walk-and-hold",)),
    ("both hands", ("technique:walk-and-hold",)),
    ("two hands", ("technique:walk-and-hold",)),
    ("carry crate", ("technique:walk-and-hold",)),
    ("hands slip", ("technique:walk-and-hold",)),
    ("hand over", ("technique:walk-and-hold",)),
    # A thing that breaks.
    ("break in two", ("technique:broken-pieces",)),
    ("broken", ("technique:broken-pieces",)),
    ("snapped", ("technique:broken-pieces",)),
    ("fracture", ("technique:broken-pieces",)),
    ("splinter", ("technique:broken-pieces",)),
    ("shatter", ("technique:broken-pieces",)),
    ("destructible", ("technique:broken-pieces",)),
    # Many programs.
    ("build many", ("api:build_many",)),
    ("batch build", ("api:build_many",)),
    ("build a folder", ("api:build_many",)),
    ("rebuild all", ("api:build_many",)),
    # Materials.
    ("texture", ("api:material", "technique:materials-and-textures")),
    ("color", ("api:material",)),
    ("colour", ("api:material",)),
    ("transparent", ("api:material",)),
    ("glass", ("api:material",)),
    ("glow", ("api:material",)),
    ("emissive", ("api:material",)),
    ("normal map", ("api:material", "technique:materials-and-textures")),
    ("round edge", ("geom:profiles", "kind:loft")),
    ("fbx", ("api:build", "guide:importers-and-matrix")),
    ("obj", ("api:build", "guide:importers-and-matrix")),
    ("undo", ("api:edit",)),
    ("weight", ("api:gameplay",)),
    ("mass", ("api:gameplay", "technique:fit-checks")),
    ("weigh", ("technique:fit-checks",)),
    ("skin weight", ("api:bone", "technique:skeletons-and-skinning")),
    ("pose", ("technique:skeletons-and-skinning", "api:moves")),
    ("animation preview", ("technique:skeletons-and-skinning", "guide:review-and-measures")),
    ("cone", ("kind:revolve", "kind:loft")),
    ("donut", ("kind:revolve", "kind:sweep")),
    ("doughnut", ("kind:revolve", "kind:sweep")),
    ("torus", ("kind:revolve", "kind:sweep")),
    ("weld", ("kind:join",)),
    ("grazing join", ("kind:join",)),
    ("half facet", ("kind:join",)),
    ("smooth shading", ("kind:mesh", "geom:mesh-ops")),
    ("rope", ("kind:sweep", "kind:tube", "geom:curves")),
    ("hair", ("geom:guides", "api:slot")),
    ("grass", ("kind:ribbon", "geom:guides", "api:parts")),
    ("spectator", ("technique:crowds",)),
    ("face variation", ("technique:figure-families",)),
    ("body type", ("technique:figure-families",)),
    ("character creator", ("technique:figure-families",)),
    ("lineup", ("technique:figure-families",)),
    ("girth", ("technique:figure-families",)),
    ("waist", ("technique:figure-families",)),
    ("bystander", ("technique:crowds",)),
    ("background people", ("technique:crowds",)),
    ("sound", ("api:gameplay",)),
    ("audio", ("api:gameplay",)),
    ("keyframe", ("api:clip", "api:moves", "api:bone")),
    ("motion", ("api:clip",)),
    ("retarget", ("technique:portable-motion",)),
    ("motion capture", ("technique:portable-motion", "api:clip")),
    ("mocap", ("technique:portable-motion", "api:clip")),
    ("motion matching", ("technique:portable-motion",)),
    ("import animation", ("technique:portable-motion", "api:clip")),
    ("blend animation", ("technique:portable-motion",)),
    ("foot contact", ("technique:portable-motion",)),
    ("shape key", ("technique:shape-keys",)),
    ("morph", ("technique:shape-keys",)),
    ("morph target", ("technique:shape-keys",)),
    ("blend shape", ("technique:shape-keys",)),
    ("facial animation", ("technique:shape-keys", "api:bone")),
    ("subdivision", ("kind:mesh",)),
    ("glb", ("api:build", "guide:importers-and-matrix")),
    ("gltf", ("api:build", "guide:importers-and-matrix")),
    ("export engine", ("api:build", "guide:importers-and-matrix")),
    ("validate", ("api:check",)),
    # Compare durable names before replacing a placed copy.
    ("asset name contract", ("api:check",)),
    ("compare bundle names", ("api:check",)),
    ("renamed socket", ("api:check",)),
    ("name_changes", ("api:check",)),
    ("already built", ("api:edit",)),
    ("mirror", ("geom:mesh-ops",)),
    ("overlapping", ("kind:join", "api:measure")),
    ("facing direction", ("api:measure",)),
    ("scale part", ("api:part", "kind:box", "geom:transforms")),
    ("scale object", ("api:part", "kind:box", "geom:transforms")),
    ("paint", ("api:material", "technique:materials-and-textures")),
    ("metal", ("api:material", "technique:materials-and-textures")),
    ("steel", ("api:material", "technique:materials-and-textures")),
    ("iron", ("api:material", "technique:materials-and-textures")),
    ("brass", ("api:material", "technique:materials-and-textures")),
    ("copper", ("api:material", "technique:materials-and-textures")),
    ("chrome", ("api:material", "technique:materials-and-textures")),
    ("aluminium", ("api:material", "technique:materials-and-textures")),
    ("aluminum", ("api:material", "technique:materials-and-textures")),
    ("wood", ("api:material", "technique:materials-and-textures")),
    ("wooden", ("api:material", "technique:materials-and-textures")),
    ("plastic", ("api:material", "technique:materials-and-textures")),
    ("rubber", ("api:material", "technique:materials-and-textures")),
    ("stone", ("api:material", "technique:materials-and-textures")),
    ("concrete", ("api:material", "technique:materials-and-textures")),
    ("leather", ("api:material", "technique:materials-and-textures")),
    ("brushed", ("api:material", "technique:materials-and-textures")),
    ("shiny", ("api:material", "technique:materials-and-textures")),
    ("glossy", ("api:material", "technique:materials-and-textures")),
    ("matte", ("api:material", "technique:materials-and-textures")),
    # How far apart two things are is a measure, not a far level: a phrase outweighs the one word `far`.
    ("far apart", ("api:measure",)),
    ("how far", ("api:measure",)),
    ("apart", ("api:measure",)),
    # A hollow shape is a cut, or a revolved wall.
    ("hollow", ("kind:cut", "kind:revolve")),
    ("wall thickness", ("kind:cut", "kind:revolve")),
)

# Operations the spec's table marks "not built yet", each with what to use today. A search for one, alone or beside
# a word for what it would act on ("save my asset"), brings its note. When one is built it leaves this list, and its
# note goes with it: remove the note when the operation becomes available.
NOT_BUILT: dict[str, str] = {}
# The words that fix an operation's sense: "save my asset" asks for the operation, "save time" does not.
NOT_BUILT_BESIDE = ("asset", "bundle", "program", "model", "revision", "work")

# What Greenware does not offer yet. `words` are phrases; any one of them brings the answer when its words stand
# side by side in the search, in order (an article between them is allowed). A word under `alone` has other senses
# ("soft light", "planet orbit"): it brings the answer only when it is the whole search, or beside one of the
# `beside` words. Each answer says first what it is about, so that one brought by a word in another sense cannot
# mislead, and is at most two sentences.
GAPS: tuple[dict, ...] = (
    {"id": "posed-render",
     "words": ("render open pose", "open pose render", "picture open pose", "view open pose",
               "pose joint values open hinge render"),
     "answer": "Pictures use the authored rest pose unless picture is given one: pose={'door': 80} turns a hinge by "
               "degrees and moves a slide by metres. The review sheet always draws the rest pose."},
    {"id": "soft-forms",
     "words": ("fillet", "chamfer", "selected edges"),
     "alone": ("bevel",),
     "beside": ("edge", "corner", "form", "shape", "box", "seat"),
     "answer": "Greenware has no exact fillet: bevel(shape, width) cuts back chosen edges in one to three flat "
               "strips. For a box with every edge rounded, "
               "use box with radius or loft through rounded outlines with crease_deg in the base install, or add "
               "the solids extension for exact fillet and chamfer (see technique:exact-edges)."},
    {"id": "simplify",
     "words": ("simplify", "decimate", "reduce triangles"),
     "answer": "Greenware reduces hard surfaces with meshoptimizer using asset.levels(3, shell=simplify(0.5)). "
               "Check the measured outline and triangle budget, or use show_from(2) for an authored stand-in."},
    {"id": "glow",
     "words": ("glow", "emissive", "emission", "self lit"),
     "answer": "Greenware supports self-lit surfaces with asset.material('lamp', glow=(1, .34, .06), glow_strength=2.4). "
               "The glow covers the material evenly, so add an emissive map, halo or nearby light in the game."},
    {"id": "normal-map",
     "words": ("normal map", "bump map", "normal texture"),
     "answer": "Greenware takes a linear tangent-space RGB normal map, positive Y up, as normal_map in "
               "asset.material(), with normal_scale for its strength. Green above 128 faces the picture's first row, so "
               "invert green in a DirectX map. Convert a grayscale height map to "
               "normals first and use occlusion_map for ambient occlusion in red."},
    {"id": "mesh-files",
     "words": ("fbx", "obj", "stl"),
     "alone": ("usd", "usdz"),
     "beside": ("file", "export", "import", "format", "load", "convert", "read", "write"),
     "answer": "Greenware reads and writes no FBX, OBJ, STL or USD file: build writes a bundle, a GLB with its sidecar "
               "files, and the importers take it into Unreal, Unity, Godot, Blender and three.js. Shapes are made in "
               "the program, and mesh() takes arrays of points and triangles."},
    {"id": "lights",
     "words": ("lighting", "point light", "spot light", "spotlight", "area light", "directional light", "light source",
               "sunlight"),
     "answer": "Greenware assets carry no lights, and sheet lights its own pictures with one fixed sun and sky. Model "
               "the lamp as parts, mark where the light sits with attach, and add the light in the engine."},
    {"id": "particles",
     "words": ("vfx", "particle system", "particle effect"),
     "alone": ("particle",),
     "beside": ("effect", "system", "emitter", "smoke", "fire", "spark", "spray", "dust"),
     "answer": "Greenware has no particles: no smoke, fire, sparks or spray. Model what holds still as parts, mark "
               "where an effect starts with attach, and add the effect in the engine."},
    {"id": "sound",
     "words": ("sfx", "sound effect"),
     "alone": ("sound", "audio"),
     "beside": ("play", "effect", "clip", "footstep", "impact", "emitter", "music"),
     "answer": "Greenware assets carry no sound. gameplay names a surface for each group (wood, metal, foliage), "
               "which a game can use to choose the sound of a step or an impact."},
    {"id": "keyframes",
     "words": ("keyframe", "key frame", "animation clip", "timeline"),
     "answer": "Greenware stores named skeletal animation with asset.clip() alongside the diagnostic test clip. "
               "Supply sample times and bone rotations or translations, or use hinge and slide for a rigid mechanism."},
    {"id": "subdivision",
     "words": ("subdivision", "subdivide", "subdiv", "subsurf", "catmull clark"),
     "answer": "Greenware has no subdivision surface and does not smooth a coarse mesh for you. For a rounder shape "
               "ask for more sides, rings or segments; for a smooth look on a mesh, pass crease_deg."},
    {"id": "cone-torus",
     "words": ("cone", "torus", "donut", "doughnut"),
     "answer": "Greenware has no cone kind and no torus kind: for a cone, revolve a triangle, "
               "revolve([(0, 0), (r, 0), (0, h)]). For a ring or donut, sweep a round outline along a closed circle "
               "(closed=True), or revolve a closed outline set off the axis, its first point repeated at its end."},
    {"id": "scale",
     "words": ("scale part", "scale object", "scale asset", "scale shape", "resize", "rescale",
               "scale up", "scale down", "uniform scale"),
     "answer": "Greenware parts have no scale: a part's size is its shape's own arguments, such as box(x, y, z) or "
               "cylinder(radius, length), so change those numbers. A mesh's arrays can be scaled with "
               "geom.transform_mesh before mesh(), and sweep's scale only sizes its outline along the path."},
    {"id": "from-prompt",
     "words": ("text prompt", "from a prompt", "text to 3d", "generate a model", "generate model", "image to 3d"),
     "answer": "Greenware does not make a model from a text prompt or a picture: an asset is a Python program that "
               "places its parts. Start from the program contract (discover(ids=['guide:program-contract'])) and "
               "write the parts."},
    {"id": "photoreal",
     "words": ("ray trace", "ray tracing", "raytrace", "raytracing", "path tracing", "global illumination"),
     "alone": ("photorealistic", "photoreal"),
     "beside": ("render", "picture", "image", "sheet", "view", "shot", "lighting"),
     "answer": "Greenware does not offer ray tracing, global illumination or photorealistic renders: sheet and picture "
               "draw look-1 review pictures lit by one fixed sun and sky, so render final images in the engine."},
    # Keep the lookup identifiers from the original author questions. Their answers can
    # point to the working commands once those commands ship.
    {"id": "save-not-built", "words": (), "alone": ("save",), "beside": NOT_BUILT_BESIDE,
     "answer": "Greenware can save a bundle with its reviewed bundle_generation and fetch that exact revision. "
               "Start greenware mcp --collection to offer both tools."},
    {"id": "export-not-built", "words": (), "alone": ("export",), "beside": NOT_BUILT_BESIDE,
     "answer": "Greenware can export a full bundle to a fresh folder or write a game copy with runtime=True. "
               "Pass a saved revision to include its review credit."},
    {"id": "remix-not-built", "words": (), "alone": ("remix",), "beside": NOT_BUILT_BESIDE,
     "answer": "Greenware can remix a saved revision as a new program with its lineage. Inspect it with "
               "greenware remix --revision ID --name NAME before choosing whether to trust the copy."},
    *({"id": f"{name}-not-built", "words": (), "alone": (name,),
       "beside": NOT_BUILT_BESIDE, "answer": answer}
      for name, answer in NOT_BUILT.items()),
)


def tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9_+-]+", text.lower()) if t.strip("-")]


# Plurals that do not follow a rule, and words that only look like plurals.
ODD_PLURALS = {"vertices": "vertex", "indices": "index", "axes": "axis", "leaves": "leaf", "halves": "half",
               "feet": "foot", "teeth": "tooth", "lens": "lens", "lenses": "lens", "uvs": "uv"}


def _singular(word: str) -> str:
    if word in ODD_PLURALS:
        return ODD_PLURALS[word]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("xes", "ches", "shes", "sses")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


# Words that end in "-ing" or "-ed" and are words of their own: `building` is a test program and a noun, `string`
# and `speed` are no form of anything.
NOT_FORMS = frozenset("""
building drawing skinning overlapping string spring ring thing bring bed red shed seed speed feed need embed ceiling
""".split())


@lru_cache(maxsize=1)
def _named() -> frozenset[str]:
    """The words the catalogue names things by, and the words of the tables. A form of a word that is one of these
    stands as it is: `lighting`, `winding`, `rounded`."""
    from greenware.guide.catalog import all_entries

    found: set[str] = set()
    for entry in all_entries():
        text = " ".join([entry["id"], entry["name"], *entry["aliases"], *entry["tags"], *entry["arguments"]])
        found |= set(re.split(r"[^a-z0-9]+", text.lower()))
    for phrase, _ in WORDS:
        found |= set(phrase.split())
    for gap in GAPS:
        for phrase in (*gap["words"], *gap.get("alone", ())):
            found |= set(phrase.split())
    return frozenset(_singular(w) for w in found if w)


@lru_cache(maxsize=1)
def _vocabulary() -> frozenset[str]:
    """Every word of the catalogue, summaries and signatures too, and of the tables: where a form's plain word is
    looked for."""
    from greenware.guide.catalog import all_entries

    found = set(_named())
    for entry in all_entries():
        found |= set(re.split(r"[^a-z0-9]+", " ".join([entry["summary"], entry["signature"]]).lower()))
    return frozenset(_singular(w) for w in found if w)


@lru_cache(maxsize=4096)
def stem(word: str) -> str:
    """A word's forms are one word: colliders and collider, boxes and box, copies and copy; rendering and render,
    cutting and cut, rotating and rotate, mirrored and mirror. The same reduction is made of the search and of the
    tables' and the entries' words, so a form finds what its plain word finds."""
    word = _singular(word)
    if word in NOT_FORMS or word.endswith("eed") or "_" in word:
        return word
    if len(word) > 5 and word.endswith("ied") and word not in _named():
        return word[:-3] + "y"  # simplified, simplify
    for suffix in ("ing", "ed"):
        base = word[:-len(suffix)]
        if not word.endswith(suffix) or len(base) < 3 or not set(base) & set("aeiouy"):
            continue
        if word in _named():
            return word  # `lighting`, `winding`, `rounded`: words the catalogue or a table names as they are
        doubled = base[:-1] if base[-1] == base[-2] and base[-1] not in "aeiouy" else None
        known = _vocabulary()
        for candidate in (base, doubled, base + "e"):
            if candidate and candidate in known:
                return candidate  # render, cut (cutting), rotate (rotating)
        return doubled if doubled and base[-1] not in "lsz" else base
    return word


def search_terms(query: str) -> list[str]:
    """The words of a search that carry meaning, as typed. One word alone is always kept, so `at` finds the
    argument of that name."""
    found = tokens(query)
    if len(found) == 1:
        return found
    return [t for t in found if t not in STOPWORDS]


def only_filler(query: str) -> bool:
    """True when a search holds words, and every one of them is a filler word."""
    found = tokens(query)
    return bool(found) and all(t in STOPWORDS for t in found)


def joined_names(query: str) -> list[str]:
    """What two or three words typed side by side would be as one name: "double sided" is `double_sided`, and so
    is "double-sided". Filler words stay in, so "cover by band" is `cover_by_band`."""
    typed = tokens(query)
    names = [t.replace("-", "_") for t in typed if "-" in t]
    found = [t.replace("-", "_") for t in typed]
    for size in (2, 3):
        names += ["_".join(found[i:i + size]) for i in range(len(found) - size + 1)]
    return list(dict.fromkeys(names))


class _Said:
    """A search, as the word tables read it."""

    def __init__(self, query: str):
        self.typed = [stem(t) for t in tokens(query)]            # every word, in order
        self.terms = {stem(t) for t in search_terms(query)}      # the words that carry meaning
        self.filler = only_filler(query)
        self.unarticled = [stem(t) for t in tokens(query) if t not in ARTICLES]

    @staticmethod
    def _within(words: list[str], seen: list[str]) -> bool:
        return any(seen[i:i + len(words)] == words for i in range(len(seen) - len(words) + 1))

    def has(self, phrase: str, side_by_side: bool = False) -> bool:
        """Every word of the phrase is in the search. A phrase that holds a filler word ("look at", "how big") must
        be typed as it stands, its words side by side: a filler word found anywhere says nothing. With side_by_side
        (a note's phrase), every phrase must: "door key in a frame" is not "key frame"; an article between the
        words does not part them, so "round the edges" is "round edges"."""
        if self.filler:
            return False
        words = phrase.split()
        stems = [stem(w) for w in words]
        if any(w in STOPWORDS for w in words):
            return self._within(stems, self.typed)
        if side_by_side:
            return self._within(stems, self.unarticled)
        return all(w in self.terms for w in stems)

    def has_alone(self, words: tuple[str, ...], beside: tuple[str, ...]) -> bool:
        """A word with other senses counts when it is the whole search, or beside a word that fixes its sense."""
        mine = {stem(w) for w in words} & self.terms
        if not mine:
            return False
        return self.terms <= {stem(w) for w in words} or bool(self.terms & {stem(w) for w in beside})


def led_to(query: str) -> dict[str, float]:
    """Entry ids the search's words lead to, with a weight: the first entry of a phrase weighs most. A phrase of two
    or more words typed side by side says exactly what is wanted, and outweighs any one word: "facing direction of
    a door" asks which way a thing faces, not for a door."""
    said = _Said(query)
    weights: dict[str, float] = {}
    reached: dict[str, int] = {}
    found = []
    phrased: set[str] = set()  # the words of the longer phrases typed side by side
    for phrase, ids in WORDS:
        if said.has(phrase):
            exact = len(phrase.split()) > 1 and said.has(phrase, side_by_side=True)
            found.append((phrase, ids, exact))
            if exact:
                phrased |= {stem(w) for w in phrase.split()}
    for phrase, ids, exact in found:
        if " " not in phrase and stem(phrase) in phrased:
            continue  # a word inside a phrase takes the phrase's sense: the `far` of "far apart" is no far level
        for rank, eid in enumerate(ids):
            weights[eid] = max(weights.get(eid, 0.0), (80.0 if exact else 40.0) - 8.0 * rank)
            reached[eid] = reached.get(eid, 0) + 1
    # Each further phrase that leads to an entry adds a little: "brushed steel" is two words for a material.
    return {eid: weight + 8.0 * (reached[eid] - 1) for eid, weight in weights.items()}


def gap_notes(query: str) -> list[str]:
    """One plain answer for each thing the search asks for that Greenware does not offer yet."""
    said = _Said(query)
    return [gap["answer"] for gap in GAPS
            if any(said.has(phrase, side_by_side=True) for phrase in gap["words"])
            or said.has_alone(gap.get("alone", ()), gap.get("beside", ()))]
