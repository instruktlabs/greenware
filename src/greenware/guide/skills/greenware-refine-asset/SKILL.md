---
name: greenware-refine-asset
description: Inspect and revise an existing .gw.py program with exact edits, focused pictures and checks for gaps and closed shapes.
metadata:
  tool: greenware
  stage: refine
---

# Refine a Greenware Asset

You are changing an asset that already exists, perhaps one already placed in someone's scene. It is done when the
revision builds, does what the brief asked (measured, and seen in a picture), and keeps every name a placed copy
relies on, unless the brief changes them: moving-part keys, group names, socket names, material roles and slots.

## First: check that this workspace's Greenware answers

Call `discover(capabilities=True)`, or run `greenware discover --capabilities` here. Its `workspace` gives `root`,
which must be the folder you work in, since revisions are kept in the workspace that holds the program. If it names
another folder, or none, or nothing answers, use the command line from this folder; with no shell either, stop.
Either way, tell the user that Greenware's MCP server is not set up for it. The answer also lists the limits, such
as replacements in one edit and the lines one `source` shows.

## Before editing

Open the current sheet and use `greenware picture --bundle out/<asset> --kind orbit --name before`.
After rebuilding, match the preview's `bundle_generation` to the build and open the new images.
For a close view save `[{"at":"lid","from":"front_right","fit":true}]` in `views.json`, replacing
`lid` with your group. Use `--views '@views.json'` or `gw.picture(bundle=path, views=views)`.

Preserve existing triangle and draw-call limits. Report measured costs when none were set.
If the edit exceeds a limit, ask before relaxing it or changing it to a warning.
Start with `greenware first_look --bundle out/model --out reviews/model` for a received model.
Use `source(program="out/model", params=True)` for the published parameter values and base ID.
When a placed asset changes, rebuild the unchanged scene first, with the delivered parameters
and output. Check the bundle with `source(program="out/model", history=True)` before editing
the layout from its new base. Keep trials in separate outputs. Read text as UTF-8.
For CLI objects or lists use a local UTF-8 JSON file, e.g. `--replacements '@changes.json'`.

## Match a reference

For misaligned decals, fit a 2D similarity to visible anchors with
`greenware.measure.landmarks.Landmarks` and `.warp(image, (width, height))` (vision).
Keep the raw pair. For several cameras fit a shared template with
`python -m greenware.measure.multiview measurements.npz fit.npz` (runner).
For convex outlines use `greenware.measure.silhouette.fit_silhouette` with
calibrated cameras and bounded edits. Check unused anchors, angles and
clearances. Discover `landmarks` or read `docs/landmarks.md`.

Discover `surface pick` for GLB owners and triangles. Check depth and another
view for occlusion. Trace pixels with `greenware.measure.picking.pick_surface`.
Use `greenware.measure.sculpt.edit_surface` on covered samples with a radius
in mesh units and a pinned boundary. See `docs/sculpt-example.md`.

Discover `texture transfer` for local warps. Fit UV and source coordinates
with `greenware.measure.transfer.fit_tps`. In `greenware.measure.projection_support`
check `camera_support`, `projection_weights` and `pin_projection`. Check seams,
foldovers and unsupported paint. Use known light or fit a gain from known matte
swatches and normals with `greenware.measure.irradiance.fit_irradiance`. Check
rank. Use `greenware.measure.delight.fuse_diffuse` on aligned linear RGB and
calibrated responses. Verify under new lights. See `docs/delight.md`.

## Many copies in one scene

Work in this order. Add far levels with `asset.levels()`. Then use fewer materials, for example one material
with vertex colours for plain-coloured parts. Then cut triangles, starting with small rounded parts
(`bevel(box(...), .01, segments=1)`). Report draw calls and triangles for all the copies together.

## What is available

For a shape change, try `picture(bundle="out/<asset>", clay=True)` before adding surface detail.
Compare the front outline, the depth in profile, the top spacing and both three-quarter views.
For example, a flush-looking bracket from the front may float in profile. Automatic gaps cover only
`on=` pairs. Measure the bracket against the part that should support it even if the build reports zero.
Try `measure(bundle="out/<asset>", contacts=True)` to find separate sets, then `gap=["1","6"]`
with the two IDs you want to compare. Check each far level that drops supporting detail.
Replay `pictures/clay.cameras.json` after the edit with `clay=True, follow=False, name="after"`
to hold the camera still. Keep the camera file outside the output folder if you replace that folder.
Omit `clay` to compare the same views in paint. Glass and cutouts draw solid in clay.

- `source(program="programs/<asset>.gw.py")` gives the whole program up to 64,000 characters, with the `source` id
  an edit starts from; `find="<symbol>"` (or `line=...`) reads only the part you mean to change, in a longer one.
- `picture(bundle="out/<asset>", kind="parts", parts=[...])` isolates parts;
  `picture(bundle="out/<asset>", views=[{"at": "<group>", "from": "front_right", "fit": True}])` aims your own camera
  (right views look from +X) and saves it, so after the edit
  `picture(bundle="out/<asset>", cameras="out/<asset>/pictures/picture.cameras.json", name="after")` draws the same
  views, aimed at the part where it now is, beside the first. `follow=False` keeps the old framing, to see how far a
  feature moved.
- `measure(bundle="out/<asset>", gap=["part_a", "part_b"])` gives a clearance in metres. The summary has
  `flush_faces`, `draw_calls`, each group's box under `groups`, and each attachment point's place, front, up and
  `turn_deg` under `attachments`, in the asset's frame (Z up, front `-Y`); `turn_deg` equals a part's `turn=` only
  for a part with no parent. Under `gltf` is the place in the GLB's scene at rest (Y up, front `+Z`) after the node's
  parents. A missing `gltf.under` means the asset root. Otherwise it names the parent node.
  `detail="full"` lists the rows the summary left out and per-part closure.
- A question no measure answers is answered from `greenware.read("out/<asset>", level=k)`, each part's arrays at
  rest in the asset's frame, in a script of your own; `greenware.draw(shape)` inside `build(p)` checks a shape before
  the program returns it. Both are SDK functions, not MCP tools or commands.
- A value or colour that should change along a part is a function of position on that part, `values={"wet": f}`
  or `colors=f`, rather than a reason to split it into pieces with different numbers: one part keeps its joins, its
  far levels and its name, and its function is called again for each level's vertices.
- `check(bundle="out/<asset>")` shows vertex, node or material drift against the last build.
- When several builds share the same code, pin the version the game uses. Try
  `greenware source --program studies/pipit/pipit.gw.py --params --json`.
  The author folder `studies/pipit` selects the same program. Read its
  `source`, each parameter's built `value` and the asset's `merge` mode. Reading the
  working program shows the newest matching revision, which could be another study.
  Pass the values to keep as `params` on the edit. Omitted values come from the
  edited program's defaults. For a shortened list check the chosen bundle's recipe.
- `edit(program=..., base=<source_id>, replacements=[{"old": ..., "new": ...}])` checks the file still matches
  `base`, makes every replacement or none, rebuilds and records the revision under `.greenware/revisions/`; a failed
  rebuild puts the file back byte for byte and returns the failure. When the failure is a missed target, what the
  edit drew is in `out/<asset>.failed/` to look at and measure, so you can see why before the next edit. Its answer
  is a build's. A copied program whose
  id is from another workspace answers `NO_REVISION`: build the original by path into a separate output, with its
  parameters and merge mode, and edit from the id that returns. A sidecar with `"merge": "group"` has project
  materials bound to its slots, so keep the group names and pass `merge="group"`. One change at a time is easiest to
  see and to undo. [references/editing-and-revisions.md](references/editing-and-revisions.md) has the details of
  reads, rollback and placed-scene compatibility.

**A placed asset.** Keep the original bundle and its native project together, take the placement name, camera and
material override from the handoff (or ask for the exact paths of the program, original bundle, saved scene and
camera record), and write the revised bundle to its own folder.
`check(bundle="out/revised/<asset>", against="delivery/original/<asset>")` gives `name_changes` for groups,
attachment points, joints, material roles and colliders; a possible rename is checked against the brief. After
updating the placement with the supplied scene and selection, the reopened placement should still have its project
material, its attached child, and the dimension or motion asked for.

**A fault in Greenware itself** is not an ordinary refusal: for that, do the `next:` step and run the call again. It
is a refusal whose step fails or contradicts the card, a picture that does not match the measures, or an operation
that fails without a `next:`: write what you did and saw to `.greenware/notes.md` in the workspace, tell the user,
and carry on by another route if there is one. Greenware has no network service.

## On the command line

```sh
greenware source --program programs/<asset>.gw.py --find lid
greenware edit --program programs/<asset>.gw.py --base <source_id> --replacements '[{"old": "0.04", "new": "0.05"}]'
greenware sheet --bundle out/<asset> --sides front --parts lid
greenware picture --bundle out/<asset> --cameras out/<asset>/pictures/picture.cameras.json --name after
```

`--replacements`, `--params` and `--views` take JSON. `old` must be text the program holds, exactly and once (or
add `"all": true`). A list takes several values after one flag, `--parts lid body`, and a list of objects one JSON
object per value or one JSON list: `--replacements '{"old": "0.04", "new": "0.05"}' '{"old": "0.3", "new": "0.32"}'`.
Windows PowerShell 5.1 strips the quotes inside JSON, so there each is written `\"`.

## Worked example: read a point's frame and a group's box

A lamp turned a quarter turn on a shelf, with a point for its bulb:

```python
from greenware import Asset, box


def build(p):
    a = Asset("lamp_shelf")
    a.material("wood", base_color=(0.55, 0.4, 0.25))
    shelf = a.part(box(0.8, 0.25, 0.03), group="shelf", material="wood", at=(0, 0, 1.2))
    lamp = a.part(box(0.1, 0.1, 0.02), group="lamp", material="wood", on=shelf, at=(0.3, 0, 0.025),
                  turn=(0, 0, 90))
    a.attach("bulb", on=lamp, at=(0, 0, 0.01))
    return a
```

```sh
greenware build --program programs/lamp_shelf.gw.py
greenware measure --bundle out/lamp_shelf
```

The answer gives, in the asset's frame (metres, Z up, front `-Y`):
- `shelf: 1 part, (-0.4, -0.125, 1.185) to (0.4, 0.125, 1.215), size 0.8 x 0.25 x 0.03`: the shelf's top is at 1.215.
- `bulb on lamp (part 1): at (0.3, 0, 1.235), front faces (1, 0, 0), up (0, 0, 1), turn (0, 0, 90) degrees`: the
  lamp's quarter turn points the bulb's front, its own `-Y`, along `+X`.
- On the next line, the same point in the GLB's scene (Y up, front `+Z`): `at (0.3, 1.235, 0)`, for code that
  reads the GLB.

To raise the bulb on a lamp already placed in Blender, change the socket's last coordinate from `0.01` to `0.03`,
rebuild, select the placed lamp, choose **Object > Update placed asset** and pick the revised `.gw.json`: the socket
and the object attached to it rise 2 cm, as long as the socket keeps its name, parent and facing. The operator also
resizes named colliders and installs new ones. Saving and reopening the scene shows whether the attachment and its
project material held. From a terminal, with the placed scene saved first,
`greenware update --bundle out/lamp_shelf --engine blender --scene workshop.blend --out revised` does the same in a
second Blender process and returns its path and log (`--placement` picks one of several lamps by collection name);
for Unreal it takes the `.uproject`, `--engine unreal` and `--map-path`, with an output outside the project, and
every actor using the asset in the copy gets the revision. `discover(ids=["api:update"])` says which new parts keep
a mount's `key` (one declared before the mount's part in its own group needs `key=`), and compare the slot names as
well as `name_changes`. `greenware importers --out editors` writes the Blender add-on zip and the Unreal package.

## Worked example: compare names before updating a placed copy

Save this as `programs/mounted_lamp.gw.py`. Both revisions have the same geometry and attachment frame; the
revision renames the attachment.

```python
from greenware import Asset, box

PARAMS = {"revised": 0}


def build(p):
    lamp = Asset("mounted_lamp")
    mount = lamp.part(box(0.12, 0.08, 0.04), group="mount", material="metal")
    lamp.attach("light" if p.revised else "bulb", on=mount, at=(0, 0, 0.02))
    return lamp
```

```sh
greenware build --program programs/mounted_lamp.gw.py
greenware build --program programs/mounted_lamp.gw.py --params '{"revised": 1}' --out out/revised
greenware check --bundle out/revised/mounted_lamp --against out/mounted_lamp
# Expected name_changes: [{"kind":"attachment","change":"renamed","name":"bulb","new_name":"light","breaking":true,"inferred":true}]
```

The revised bundle passes its integrity check, and `name_changes` reports that `bulb` may have been renamed to
`light`, with `breaking: true`: a saved child bound to `bulb` still needs that name, so the revision keeps it
unless the brief includes changing the placement's binding.

## Why names and dimensions are kept

- Dimensions derived from shared constants stay consistent when one changes; nudged literals drift apart.
- Placed scenes bind to moving-part `key=` and group node names, `socket_<name>` attachments and material slots, so
  renaming any of them breaks a placed copy unless the scene is updated with it.

## Bounded changes from reference views

For a numeric correction, discover `technique:targeted-refinement`. Use the optional
vision extra with `greenware.measure.refine.refine` and trusted render callbacks.
Map controls to stable nonzero IDs, limit their range and reserve independent
cameras, lighting and motion before searching. With `greenware[vision]` use
`greenware examples --copy example:visual_qa/rotor --out programs` then
`python programs/visual_qa/refine_rotor.py out/fan`. Read `candidate.json` for
the retained GLB, hash and posed surface trace. The workshop README covers
`fit_seat.py` for local sculpting and `irradiance_tin.py` for calibration.
Review `comparison.png`, `change/index.html`, `residual/index.html` and rejected
trials. A proposal requires visual approval. Keep the incumbent if a holdout fails.
Reserve fresh evidence before tuning again.

Trace a groove, stripe or edge with per-view `features` in `greenware.capture/1`.
Freeze guides before comparing. In `qa_run` read support and signed shift beside
centered shape error. A moving highlight can mimic a seam. Verify ID, lighting
and another camera. See the copied `qa_capture.py` dial or `docs/qa.md`.

If the vision extra is installed, compare original and revised renders with
`compare_views` using fixed cameras, including the reverse side. Name a region around
the edited part and another on a neighbour that should stay unchanged. Inspect the
heatmap and both crops. See `discover(ids=['api:compare_views'])`.
