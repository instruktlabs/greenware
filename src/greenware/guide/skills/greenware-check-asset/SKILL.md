---
name: greenware-check-asset
description: Verify a Greenware bundle before delivery with a rebuild, measurements, review pictures, glTF validation and target engine imports.
metadata:
  tool: greenware
  stage: check
---

# Check a Greenware Asset Before Delivery

You are deciding whether a bundle is ready to hand over. It is ready when it rebuilds to the same result, its
measures meet the brief and the project's budgets, you have looked at its sheets and every engine picture you
made, and the engine matrix passes on the workspace's targets. An exit code says a call ran, not that the asset
is right, so the pictures and measures are the evidence. Where something could not be run, such as an engine that
is not set up here, the delivery says so.

## First: check that this workspace's Greenware answers

Call `discover(capabilities=True)` or run `greenware discover --capabilities` here. Check the engines and
make sure the `root` in `workspace` is your working folder. Relative paths start there. If the server points
elsewhere or nothing answers, tell the user and use the command line here. Stop if neither route works.
Copied revisions alone give no permission to run Python. Start received work with
`greenware first_look --bundle out/model --out reviews/model`.

Report actual draw calls and triangles. Keep owner limits unchanged and leave unspecified limits unset.
Review the full sheet before close-ups. Compare the saved camera's `bundle_generation` with the current
`measure` result before delivering custom pictures. Redraw outdated views under fresh names.
SDK reports expose fields. Call `gw.measure.result_fields()` to list them before measuring.
Check the outline's occupied pixels in thin views. Sampling can matter. A failed view still fails.
For geometry, iterate `read(bundle="out/model").parts` directly.

## The evidence

**Rebuild.** `check(bundle="out/<asset>")`, on the folder `build` returned, passes with `ok: true`,
`integrity: "match"`, no `moved` entries and no `materials` mismatches; `require_same_recipe=True` also holds the
toolchain lock. Checking runs Python. For an unfamiliar asset start with `first_look`, which runs no author code.
Use `greenware trust --bundle FOLDER` to list inputs and imports. If you get `UNTRUSTED_PROGRAM`, use a prepared
Docker runner or review every file with the owner. Only give `trust=True` with permission to run it locally.
Even a fresh build can need review if the agent cannot save its local build record.
Check that build and check use the same user and a writable home. Never automate trust on retry.
A folder whose sidecar says `failed` (`out/<asset>.failed/`) is a build that missed its targets, kept to be looked
at: `check` and `matrix` refuse it with `FAILED_BUNDLE`, since only a build that met them is one to hand over.

**Measure.** `measure(bundle="out/<asset>")` gives triangles and `draw_calls` per level for the budgets; closure
(watertight groups `closed: true`); `flush_faces`, which z-fight in engines; each attachment point's place and
`front`; named value ranges, which should not be flat, and no plant channels without wind. A `self_crossing` row with
`checked: true`, or a `self_crossing_not_shown`, is a `mesh()` part through itself; `checked: false` is a part too
large to check, a note. The automatic gap covers only pairs linked with `on=`. A tray can float over
its frame even when the wheels have zero gap. Open the clay side view and measure each critical support.
`measure(bundle="out/<asset>", contacts=True)` or `greenware measure --bundle out/<asset> --contacts`
finds separate sets of parts at rest. Surfaces within 0.01 mm count as touching. A hinge may need
clearance. A kit may have separate pieces. Inspect the listed IDs before changing anything.
`gap=["0", "2"]` takes part ids as strings, or group names that each name one part, drawn at the level
asked. For several contacts in the same asset use `gaps=["0:2", "0:3"]` or `--gaps 0:2 0:3`. The rows
come back in order. Zero distance can also mean overlap. Check a side view before calling it a fit.
A ribbon, stem or tube measures from its base centre to its parent's surface. `shows_through` lists where a part the
program put under `asset.inside(inner, outer)` shows through, worst first; a row with a `pose` shows only in that
pose, and `inside_not_checked` says what it did not look at, such as a drawer pulled out: look at that yourself (see
the worked layers check). `detail="full"` gives its `size`, open parts and all rows beyond the summary's
32,000 characters. Compare `silhouette.area_ratio_to_level_0` with the 1.2 m strip cover. A tree can
hold cover near the trunk and lose its outer crown. Check distant side views and keep the tips that give it shape.

**A question no measure answers** (how far a pin enters its hole, whether a part sits inside another) is answered
from `greenware.read("out/<asset>", level=k)` with NumPy of your own: each part's triangles at rest in the asset's
frame (positions, indices, normals, uv0, named values, with its id, group and material), the bones with their rest
frames, the colliders as engines read them, and the attachment points with `measure`'s numbers. It is an SDK
function, for a script: no MCP tool or command gives it, so a check that needs it and cannot run says so. It is
also the way past what `discover(ids=["api:inside"])` lists as `shows_through`'s limits.

**Look.** `sheet.png`: six orthographic views, each far level at its distance and close up, a 1.75 m figure. `values.png` shows
the named values, each in false colour; a value from a function should vary where the program says, such as wetness
rising up a sleeve, and the far levels too, since each level's vertices are given to the function again; `wind.png` exists only with `behaviour("wind")`. `picture(bundle="out/<asset>")` draws that review,
and `views` what it does not show (a part close up, inside an opening, a socket, a perspective):
`picture(bundle="out/<asset>", views=[{"at": "<group>", "from": "front_right", "fit": True}])`, or `eye` and `target`
in the asset's frame. `discover(ids=["api:picture"])` has `kind="sides"`, overlays, socket arrows and `device`.
Right views look from +X. The review ground is one-sided, so it vanishes from below. A rigged figure
with far levels has rest and test poses on its review sheet. Custom cameras show rest. Check the
clip in the engine too.
Cameras are saved in
`out/<asset>/pictures/<name>.cameras.json`, which lets anyone draw the same views with `cameras=`; pictures are
outside `check` and the fingerprint.

**Separate form from finish.** Try `picture(bundle="out/<asset>", clay=True)` when paint,
glow or a detailed atlas hides an awkward outline. Check front and profile against the brief,
then look across the surfaces from opposite corners for intersections or missing support.
Glass and cutouts become opaque. Replay the cameras in colour to check seams and transparency.
For far levels and poses use `kind="sheet", clay=True` and open the returned file.
Sheets have no saved cameras. Repeat with `kind="sheet"` alone to see the finish.

**Engines.** `matrix(bundle="out/<asset>", engines=[...])`, or no `engines` for the declared targets (of `unreal`,
`unity`, `godot`, `blender`, `three`), imports the bundle into each and reads it back: it passes with `ok: true` and
no mismatches. For one engine, inspect its `picture.png` and `sheet-*.png` under the bundle's
`matrix/<engine>/`. A multi-engine comparison also gives `matrix.png` beside those folders.
A pass means each engine holds the bundle's names (nodes,
material slots, attachment points, colliders) as the sidecar has them, asked from inside the engine, and draws the
sheet's front, right and top views as the sheet shows them: so a game project can find each thing by its name, and
what the sheet showed you is what the engine draws. A line `not checked: ... not reported` was not compared, so it
is not a pass for that kind. Each receipt's `skipped` lists fields that need engine-side hooks, which the consumer
needs to know.
[references/verification-and-importers.md](references/verification-and-importers.md) explains what each engine
compares and the common mismatches.

**Separate targets.** A default matrix run names any declared Studio or s&box target
in `separate_targets`. Test a single uncompressed asset for each.

- For Roblox Studio, run `greenware matrix --bundle out/<asset> --engines roblox`.
  This checks loaded mesh surfaces at rest by raycasting. Inspect shading in the editor.
  Use `greenware roblox --bundle out/<asset> --editable --run` to make a local model.
  After reopening an unpublished place run `require(m.Greenware).restore(m)` on model m.
- For s&box, run `greenware importers --sbox out/<asset> --out scratch/Assets` with
  a closed local scratch project. Check the static model after compiling it in the editor.

Use the CLI for `first_look` and `export` unless MCP was started with `--collection`.
Use the CLI or SDK for `checkout` to keep the original name, or `remix` to start a separate model.

**A placed asset.** A fresh import does not show whether a saved scene still binds to the asset, so saved-scene
reimport is checked too: `greenware discover --ids api:update api:importers` gives the copy-and-reopen workflow,
flags and timeout, `greenware importers --out editors` writes the Blender add-on and Unreal package, and the update
result gives the engine log and the revised scene's path.

**A fault in Greenware itself** is not an ordinary refusal: for that, do the `next:` step and run the call again. It
is a refusal whose step fails or contradicts the card, a picture that does not match the measures, or an operation
that fails without a `next:`: write what you did and saw to `.greenware/notes.md` in the workspace, tell the user,
and carry on by another route if there is one. Greenware has no network service.

## Worked clearance check

Two faces 10 cm apart; measuring the gap between the two groups catches a later edit that narrows the opening.

```python
from greenware import Asset, box

def build(p):
    a = Asset("clearance_check")
    a.material("paint", base_color=(0.2, 0.45, 0.7))
    a.part(box(0.10, 0.20, 0.40), group="left", material="paint", at=(-0.10, 0, 0.20))
    a.part(box(0.10, 0.20, 0.40), group="right", material="paint", at=(0.10, 0, 0.20))
    return a
```

```sh
greenware build --program programs/clearance_check.gw.py
greenware measure --bundle out/clearance_check --gap left right
greenware export --bundle out/clearance_check --out game/clearance_check --runtime
```

Use a fresh folder for each delivery. The game copy keeps the mesh, materials, credit and lineage.
Keep the original for edits. Omit `--runtime` to copy a full bundle for another author. Add `--history`
on an author copy only when you mean to include earlier programs and their inputs.

## Worked layers check

Clothes over a body, a core in a solid, or bottles in a crate: say which part stays inside which, and how it fits
(`fit="worn"`, `"set"` or `"held"`). Every build and `measure` then looks
for places where it shows through, at rest and in each pose of the built-in clip. Hinges and slides are checked only
where they rest. The trousers may leave by the jacket's hem. Where they come through its side, or at rest nearer than
the margin, the warning says how far, where, in which pose, and what to change. Change the `0.16` below to `0.19` to
see one.

```python
from greenware import Asset, tube

def build(p):
    a = Asset("layers_check")
    a.material("cloth", base_color=(0.25, 0.3, 0.4))
    a.part(tube(0.8, 0.16), group="trousers", material="cloth")
    a.part(tube(0.6, 0.18), group="jacket", material="cloth", at=(0, 0, 0.5))
    a.inside("trousers", "jacket", fit="worn", margin=0.003)
    return a
```

```sh
greenware build --program programs/layers_check.gw.py
greenware measure --bundle out/layers_check
```

A part that is meant to show goes in a group of its own, left out of `inside()`. A core set into a solid takes `fit="set"`:
what leaves its material shows. Bottles held in a crate take `fit="held"`: sinking into a wall is no fault, and going
through one is. A case whose flat ends are walls takes `ends="closed"`. `greenware discover --ids api:inside` says what the check cannot find.

## On the command line

```sh
greenware check --bundle out/<asset>
greenware measure --bundle out/<asset>
greenware picture --bundle out/<asset> --views '[{"at": "lid", "from": "front_right", "fit": true}]'
greenware matrix --bundle out/<asset> --engines blender three
```

`matrix` needs each engine's path set on this machine. `ENGINE_NOT_FOUND` names, in its `next:` line, the variable
to set; without an engine, `check` and `measure` still run. Windows PowerShell 5.1 strips the quotes inside JSON,
so there each is written `\"`.

For a character, export a short normal-speed comparison plus the worst frames from a pose
sweep. Include the client fallback. Measure contact drift and elbow or knee continuity
separately. For crowds, include the closest repeated face and actual visible draw count.

## Compare saved renders

When cv2 is available, use `compare_views` for assets, scenes and engine captures.
To diagnose crawling screen-space effects, freeze time and shift only the
sensor origin by a known integer pixel offset. Set `sensor_shift=[dx,dy]` on
the pair. Check `residual.rms` and inspect an interior region crop in frame
mode. Compare against a repeated unshifted frame. See `docs/vision.md`.
For transparent PNGs set `matte` to the actual solid backdrop's RGB bytes in
`options` or on each capture view. Verify against a same-frame screenshot. Keep
geometry masks separate. `background` selects keying by colour after compositing.
Record camera, lights, pose, time and resolution. Save the baseline before editing.
Replay its cameras with `follow=False`. Use a new review folder.

~~~sh
greenware compare_views --before reviews/a.png --after reviews/b.png --out reviews/diff
~~~

For multiple angles pass `pairs` keyed by view name with before and after image paths.
Read `discover(ids=['api:compare_views'])` for the vision extra and settings. Use
`options={"frame": False}` on transparent renders, two object masks for outlines, or
the default whole frame on opaque scenes. Check masks before comparing IoU or outline
distance. Review the largest changed crops and named regions, even on a small overall
difference. Confirm geometry, motion and draw counts independently.

## Review a standalone GLB or engine captures

Install the vision extra. Use `greenware qa run --asset model.glb --out study` with
`--reference prior.glb` for paired views. Choose product, architecture, portrait or
saved cameras. Check bind pose, clay and paint, coverage and omitted materials.
Set `studio={"peaks":3}` for triangle and UV candidates in `surface_hits`.
See `greenware.measure.studio_hits.pick_studio` and `docs/studio.md`.

For `greenware.capture/1` use `greenware qa run --manifest captures.json --out inspection`
or SDK/MCP `qa_run`. Discover `api:qa_run`. Keep sources local. Match poses, cameras
and lights. Reserve views and clips before tuning. Record IDs, linear depth, normals,
landmarks and frame numbers. Inspect holdouts, crops and replays in `index.html`.
Look for duplicates, lost detail and landmark drift. Check contact, identity and
timing in the running client. Measure performance separately.

For a seam or edge add per-view `features` in the manifest. Check supported
sites, signed shift, shape and candidate IDs. Scrub the overlay. See `docs/qa.md`.

Try `--sparkles 40` on lossless frames with matched controls. Check adjacent
frames for deliberate glints or lights. See `docs/sparkles.md`. For static GLBs
trace `tools/geometry_capture.py` triangle IDs to `owners.json` with Mitsuba and
trimesh. See `docs/qa.md` for `dense_flow`, `flip_ppd` and Rerun `recording`.
