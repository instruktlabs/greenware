---
name: greenware-author-asset
description: Create a new Greenware .gw.py asset or scene from a brief, including props, buildings, machines, characters and plants.
metadata:
  tool: greenware
  stage: author
---

# Author a Greenware Asset

In `programs/<asset>.gw.py`, `build(p)` returns `Asset("<asset>")`.
Report triangles and draw calls. Only set limits the owner gave you.

## Check the workspace first

Check the `workspace` root with `discover(capabilities=True)` or `greenware discover --capabilities`.
If nothing answers or MCP points elsewhere, tell the user and use the command line here.

## What to read

First see how someone else built something similar. Search plain words with
`discover(kind="example", query="ship")` or `greenware examples ship`, or list a tag:
`greenware examples --tag technique` (or `showcase`, `vehicle`, `character`).
Read a program with `source(program="example:dove/kestrel")`. Other agents made these. They show one way
to do it, not a quality bar. Borrow an idea, or copy a program with its helpers to build on:
`greenware examples --copy example:aurelian --out programs`.

- `GRAMMAR.md` beside this skill, or `discover()`, gives the frame, operations, limits and examples.
- Try `discover(ids=["api:attach"])` or `discover(query="attachment point")`. Request `omitted_ids`.
  If the note says "Greenware may not offer this, or may call it by another name", the matches
  are guesses. Rephrase the query or check a named card before using a feature.
- Only read the package itself in an editable install. `source` reads `.gw.py` programs.
  Without Markdown use `discover(ids=["guide:program-contract", "guide:review-and-measures"])`.
- [references/program-contract.md](references/program-contract.md) covers names, parameters, seeds
  and scenes. [references/construction-techniques.md](references/construction-techniques.md) covers
  cavities, bevels, bent tubes, soft forms, meshes and far levels.

## Building and looking

From the workspace root, use `import greenware as gw` and `result = gw.build(program=path, params=values, out=folder)`.
Use `result.bounds`, not dictionary indexing. See `gw.picture.result_fields()` before previewing.
Use `result.model_dump(mode="json")` for a dictionary. CLI JSON flags accept files like `--views '@views.json'`.

Use Python, NumPy, Pillow, `greenware.geom` and local modules.
`build(program="programs/<asset>.gw.py")` gives triangles, `draw_calls`, bounds, warnings, targets,
`timing_s` and group and attachment `measures`. For omitted rows use `measure(..., detail="full")`.
The default merges by material. Use `merge="group"` for a slot per group with one role in each.

- **Check the shape early.** Match the reference camera (`technique:camera-match`) and scale. Use a plain material and
  `picture(bundle="out/<asset>", clay=True)` for the silhouette. Check spacing from above, the side and below.
  Close unintended sightlines behind openings. Clay hides transparency. Check glass and recessed
  lights in color from a low angle so trim cannot hide them.
- **Pictures.** Open the new `sheet.png` after each build. Use `kind="orbit"` for all angles or
  `views` for details. Match `bundle_generation` before delivery.
- **Textures.** A material's `base_map` lies on a part by its UVs. `asset.unwrap(groups, texels_per_metre=...)`
  lays those groups flat into one image at that density, seams at the creases (the unwrap extra, xatlas); `measure`
  reports the density each group gets under `uvs`.
- **Moving surfaces.** Plan the pivot, seams and support loops while blocking out. Keep the detailed
  source. Open `greenware-rig-animate` for weights, joint controls, clothing and contact, and
  `greenware-retopologize` to replace loops or simplify a moving mesh for play. Open `greenware-humanoid`
  for a clothed character. Use a bent test pose before packing a texture sheet.
- **Relief.** Try a linear RGB tangent map with positive Y up as `normal_map`. Test a grazing light on
  the seams. Use one linear image for both `occlusion_map` and `mr_map` when it carries occlusion in
  red, roughness in green and metallic in blue. Keep light and shadow out of the sRGB base color.
- **A missed target.** The build fails with `TARGET_FAILED` and leaves the last good bundle as it was, so a miss
  never passes for a good asset. What it drew goes to `out/<asset>.failed/` with its sheet, so you can see where the
  excess or the gap is, with `picture`, `measure` and `read`, then adjust the shape. Ask before changing targets.
  `check` and `matrix` refuse that folder, and the next build that meets its targets clears what Greenware wrote there.
- **Joints.** Closed parts whose boxes overlap can still have daylight between them, so a joint is seen from a clean
  side and measured, and where a bracket holds two parts apart, the bracket's pieces are what to measure.
- **Selecting parts.** `measure`'s `gap` takes two parts: a group name that names one part in the whole asset, or a
  part id as a string (from 0, in part order; `<asset>.parts.json` maps them), each drawn at the level asked.
  `picture`'s `parts` take group names, drawing every part of each, and refuse a part id; `sheet`'s `parts` take
  group names or part ids.
- **Checking a shape before you return it.** `greenware.draw(shape)` gives what one shape draws as NumPy arrays
  (positions, indices, normals, uv0) in its own frame, through the code the build draws with, so `build(p)` can test
  a cut, a bevel or a fit and raise if it is wrong. `level=k` draws a far level; the build checks a bevel at every
  far level that draws it, so draw those too. SDK only: `discover(ids=["api:draw"])`.
- **A question no measure answers** about the built asset (how far a pin enters its hole, whether one part sits
  inside another) is answered from `greenware.read("out/<asset>")`: each part's arrays at rest in the asset's
  frame, for NumPy of your own. SDK only: `discover(ids=["api:read"])`.
- **Controlling a bend.** Keep the default weights when they work. For a precise seam or hinge, pass
  `mesh(..., weights={"base": 1-t, "flap": t})` with one share per vertex in the NumPy array `t`.
  Define both bones. Set `on=base` for placement and omit this group from `skin()`. Up to four positive
  shares may sum to one per vertex. Inspect both sides of seams with `read(bundle).part("cloth")`,
  including a simplified far level. Compare its `joints` and `weights` and look at the bend in the target.
- **A part that crosses itself** (`crosses itself`) names its first two triangles and the place, in the asset's
  frame and the part's own: move those points. Touching parts, a part folded flat and a face given twice do not
  warn. `checked: false` is a part too large to check, a note; smaller `mesh()` parts let it be checked.
  `discover(ids=["api:measure"])` has the threshold.
- **Only MCP, no file writer.** `build(program="delivery/<asset>.gw.py", text=program_text, out="delivery")` writes
  the program and the bundle, `delivery/<asset>/`, which `check`, `measure` and `picture` then take. Every later call
  keeps `out="delivery"` so the delivered bundle stays current:
  `build(program="delivery/<asset>.gw.py", out="delivery")`, or after `source(program="delivery/<asset>.gw.py")`,
  `edit(program="delivery/<asset>.gw.py", base=source_id, replacements=changes, out="delivery")`.
  A first build from `text` that fails leaves the draft on disk with no revision (`source: null`). With a file tool,
  fix the draft and build it by path. With only MCP, `build(text=...)` at the same path is refused
  (`PROGRAM_EXISTS`: the file holds other text) and there is no revision to `edit`, so build the corrected text under
  a fresh file name with a matching asset name. Files you cannot write go in the handoff, with their contents.
- **A fault in Greenware itself** is not an ordinary refusal (for that, do the `next:` step and run the call again).
  It is a refusal whose step fails or contradicts the card, a picture that does not match the measures, or an
  operation that fails without a `next:`: write what you did and saw to `.greenware/notes.md` in the workspace, tell
  the user, and carry on by another route if there is one. Greenware has no network service.

## The command line

The SDK (`greenware.build(...)`), MCP (`build`) and the `greenware` command are the same operations. A list takes
several values after one flag (`--ids a b`, `--ids a,b` and `--ids a --ids b` are one list), a dict takes JSON,
`--views` one JSON object per value or one list, `--params` names entries of `PARAMS`, and `--json` gives the
full result:

```sh
greenware discover --ids kind:sweep api:attach
greenware build --program programs/<asset>.gw.py --params '{"lid": 0.05}'
greenware sheet --bundle out/<asset> --sides front left --parts lid
```

Windows PowerShell 5.1 strips the quotes inside JSON, so there each is written `\"`; PowerShell 7 and bash take the
lines as shown.

## A complete program

A lidded box: two closed parts, a declared material, a hinge with a durable key, an attachment point and a box
collider. It builds with no warnings.

```python
from greenware import Asset, box, hinge

PARAMS = {"width": 0.6, "depth": 0.4, "height": 0.3, "lid": 0.04}


def build(p):
    a = Asset("lidded_box")
    a.material("oak", base_color=(0.55, 0.38, 0.20), roughness=0.7)
    body = a.part(box(p.width, p.depth, p.height), group="body", material="oak", at=(0, 0, p.height / 2))
    # A hinged part turns about its own origin, so the lid's origin sits on the hinge line at the back edge and
    # its box is offset forward from there.
    lid = a.part(box(p.width, p.depth, p.lid, at=(0, -p.depth / 2, p.lid / 2)), group="lid", material="oak",
                 on=body, at=(0, p.depth / 2, p.height / 2 + 0.002),
                 moves=hinge(axis=(-1, 0, 0), angle=(0, 100)), key="lid_hinge")
    a.attach("handle", on=lid, at=(0, -p.depth, p.lid), facing=(0, 0, 1), up=(0, 1, 0))
    a.collider(box(p.width, p.depth, p.height), name="body_block", on=body)
    return a
```


`part(..., at=...)` moves the part's origin and its sockets; `box(..., at=...)` moves only the geometry inside it.
The lid's box is lifted half its thickness, so its top and the handle are at lid-local Z = `p.lid`; the handle faces
lid-local +Z with +Y up (`turn=` takes Euler angles, `facing=` a direction in the owning part). The `key=` keeps the
hinged lid's node name when later parts are added, so placed scenes still find it. An opening's centre is the
midpoint of its opposing inner faces. `measure` gives each socket's `position_m` in the asset's frame.

A `PARAMS` value a person or a game may slide can say what it allows, after `from greenware import declare`:
`"width": declare.number(0.6, 0.3, 1.2, step=0.05, unit="m")`, or `declare.whole`, `choice`, `toggle`, `color`,
`seed`. A value outside is refused, never clamped; outside `suggest=(0.45, 0.8)` it warns. The sidecar
lists each with the value built with.
`greenware source --program programs/lidded_box.gw.py --params` lists them, from the built bundle when there is one.
Values a family of assets shares are declared once, `SKIER = declare.family("skier", ...)` in a module beside them,
and each program writes `PARAMS = {**SKIER, ...}`; replacing one of them for one asset builds with a warning.
Once a program declares one, `build(program, extremes=12)` (`--extremes 12` on the command line) builds the defaults
and each declared value alone at its lowest and highest and at the ends of its `suggest` range (or each option), into
`out/<name>.extremes/`: one row each,
  naming a build that fails or misses a target, and one sheet at one scale. Each row shows the default and
  alternatives from whichever of front, right or above shows the most change. Look at the sheet
before calling a range done.

`greenware measure --bundle out/lidded_box --gap 0 1` (over MCP `{"bundle": "out/lidded_box", "gap": ["0", "1"]}`,
ids as strings) gives 0.002 m: clearance for a moving lid, a failed contact for a fixed support.
`greenware build --program programs/lidded_box.gw.py --merge group --out studies` tries separate slots for body and lid
without replacing the original pictures. Compare draw calls per level.

Read the branch with `greenware source --program out/lidded_box --history`.
Use `edit` to branch from a source id. After review, use `save(bundle, generation=bundle_generation)`
and `fetch(revision, out)` for a fresh copy. MCP adds these with `--collection`.

## Cameras of your own

```sh
greenware picture --bundle out/lidded_box --clay
greenware picture --bundle out/lidded_box --name lid --views '{"at": "lid", "from": "front_right", "fit": true}' '{"at": "handle", "from": "front", "distance": 0.5}' '{"eye": [1.2, -1.6, 0.9], "target": [0, 0, 0.15]}'
```

`greenware picture --bundle out/lidded_box --name lid --cameras out/lidded_box/pictures/lid.cameras.json` draws the
same views after an edit, following moved parts, and
`greenware picture --bundle out/lidded_box --kind sides --grid 2 3 --overlays colliders --device auto --name bounds`
gives six sides with the collider. A view is `eye` and `target` in the asset's frame, or `at` (a group or
attachment point) with `from` (default `front_right`, 25 degrees above level) and `distance` in metres or
`"fit": true`; `fit` frames that group only, `"at": "asset:all"` the whole asset, and a point takes a distance.
`discover(ids=["api:picture"])` has every key. Look-1 draws the rest pose; `pose={"jib": 35}` moves a joint.

## A refusal

A refused call gives a code, a message and a `next:` line naming the step:

```refusal
$ greenware sheet --bundle out/lidded_box --side front
BAD_ARGUMENT: sheet has no argument 'side'
next: sheet takes bundle, sides, distances, parts, values, device, wind, clay. discover(ids=['api:sheet']) lists them with their types (on the command line, greenware discover --ids api:sheet), and greenware sheet --help says what each is for
$ greenware sheet --bundle out/lidded_box --sides front
```


Read the message and the `next:` line together. The message names the fault, and
a refusal raised inside your own program names it there with the file and line.
For winding errors, check the named triangles and their neighbors before flipping a whole surface.

## Facts that are easy to get wrong

- **Two frames.** The asset's is metres, Z up, front `-Y`; the GLB's is Y up, front `+Z`. `measure` gives both, the
  GLB's under `gltf`. Do not mix them.
  `greenware.read(bundle)` gives each part in the asset's frame. An attachment point takes its
  part's frame moved to `at`, and its front is its own `-Y`.
- **Derived coordinates** from shared dimension variables stay right when a dimension changes; nudged literals do not.
- **Booleans** take any closed shapes and one another's results, never a ribbon. A tool flush with a face leaves a
  float32 skin, so it overshoots by 1-2 mm.
- **Materials.** An undeclared name draws gray and warns. Shared materials keep `draw_calls` low. Names differing only
  by case collide in Unreal.
- **Far levels.** `drop(1)` for near-only detail, `show_from(1)` for an authored stand-in, `block(1)` for dense static
  repeats, `fold("leaf")` for stalks; a cover target calibrates `thin`, by level as `{1: 0.10, 2: 0.30}` to allow
  far levels more; `discover(ids=["api:levels"])`. A part with `moves=` must be there at full detail: hang a far
  stand-in under a part that is there at every level, with no `moves=` of its own.
- **Wind.** `behaviour("wind", ...)` adds value channels and a wind strip, so it belongs on foliage that sways.
- **Values and colours that vary over a part** are functions of place: `values={"wet": f}` or `colors=f`, where
  `f(positions, normals)` gets (n, 3) arrays in the part's own frame and returns n numbers, or (n, 3) linear colours
  from 0 to 1. Greenware calls it again with each far level's own vertices, so a value written from position agrees
  across levels. Values that should differ between the copies of `parts()` are n numbers, not a function.
