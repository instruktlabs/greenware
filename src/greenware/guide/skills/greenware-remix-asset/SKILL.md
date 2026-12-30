---
name: greenware-remix-asset
description: Continue a saved Greenware asset or scene under its own name, or remix it as a new model with its sources and credit.
metadata:
  tool: greenware
  stage: remix
---

# Work from a saved revision

## Check the workspace

Use MCP `discover(capabilities=True)` and compare `workspace` with the intended project.
If another folder or nothing answers, tell the user and use the command line from this
folder with `greenware discover --capabilities`.

## Start from a packaged example

A collection holds revisions someone saved. With no collection or revision id, look in the packaged examples.
Say what you want in plain words, such as `lion` or `something to ride`. A result marked `words` holds your
words. One marked `related` or `meaning` is only close, so check that it fits.

```sh
greenware examples lion
greenware examples --copy example:gallery/lion --out programs
```

Over MCP use `discover(kind="example", query="lion")`. The copy includes its helpers. Read the README and program,
then build it and change one thing. If nothing fits, say so and name the closest example.

## Inspect the exact version

Get the full revision id from the collection owner or a successful save. The example
uses REVISION as a placeholder and chooses orchard as the new name. If the collection
is elsewhere, pass its folder with `--collection` to both fetch and remix.

```sh
greenware fetch --revision REVISION --out inbox/original
greenware remix --revision REVISION --name orchard
```

For a single asset, draw the received parts without running its Python.

```sh
greenware first_look --bundle inbox/original --out reviews/original
```

For a shape study before trusting the source, try
`greenware first_look --bundle inbox/original --clay --out reviews/shape`.
Compare the front, side and top views for gaps. Glass and cutouts draw solid.
The review folders hold game copies for `matrix`. For custom `picture` angles
after inspection use the full `inbox/original` or your own author build.

Inspect the pictures, credit, licence, source and files. A scene has a placement record
and a folder for each asset. Review each placed asset with first_look. Read the scene
program, every placed program and the local code they use. Static import names are a
starting point. Read the actual code, dynamic imports, data and package requirements.
Verify the sender and permissions independently. A matching digest checks file identity.

## Keep the same name for a game update

For a revision of the same asset or scene, use a fresh workspace. Preview with
`greenware checkout --revision REVISION` and supply the original `--collection`
when needed. Check `missing_sources` in the JSON result. A full handoff needs
the earlier programs from an author export with `--history`.

Only after the owner trusts the reviewed inputs to run locally, repeat with
`--trust --json` in the CLI or use the local SDK. No code runs during checkout.
Take `program`, `source`, `params` and `merge` from the reply. Pass them to
`edit` as `program`, `base`, `params` and `merge` with the intended replacements.
The edit runs the working program. For an asset use `check --against`. For a scene,
run `check --bundle` on the new scene alone, then compare placement keys and
the selected asset revisions against the earlier scene.
Keep the previous version for the game's update check. Skip the rename step.

## Make an editable copy with a new name

Only use the following command when the owner trusts this revision and its inputs to run
locally. Otherwise keep the data-only preview and stop before copying code into programs.
The command copies the reviewed files. The next build executes local code.

```sh
greenware remix --revision REVISION --name orchard --trust
```

Work in the new program path it returns. The final lines supply the new name and the
selected parameter defaults. Change the design or those values and keep the adjacent
`remix-*.json` file. A missing file or mismatched digest needs the original matching
copy. If the name already exists, choose a fresh name. Leave the existing work alone.

## Build and preserve the result

If you change the shape, compare both versions from the same angles. Try
`picture(bundle="out/<asset>", clay=True)` to look past differences in paint.
Check proportions in profile and from the front, then inspect the joins from an angle.
Recheck the finished materials separately, especially glass and cutout foliage.
Use `check --against` only for two builds of the same asset. After a rename, compare
shapes with the parent's saved cameras fixed.
Run `greenware picture --bundle inbox/original --clay` on the complete original.
After the build run `greenware picture --bundle out/orchard --clay --cameras inbox/original/pictures/clay.cameras.json --no-follow`.
For a group or attachment that moved, inspect a fresh close-up too.
If the asset has far levels, repeat `greenware measure --bundle out/orchard --contacts --level 1`
for each level including zero. Look for unintended gaps when a part is simplified.

Keep the program and the output inside the same initialized workspace for source history.
Run `greenware source --program programs/orchard/orchard.gw.py --params` to see the defaults.
The generated footer selects the saved values within the declared ranges. Edit the last
`_greenware_variant` selection to change a default, or use `--params` for one build.

For a single asset, compare the ends of an adjustable range with `build --extremes 3`.
For each built row in `extremes.json`, call `measure` with the row's `bundle` and
`contacts=True` at every level in `range(len(row["triangles"]))`. Inspect the joins
in `picture --clay` too. A bright pattern or an edge that blends into the background
can fool the automatic comparison angle.
A missed target also has a preview path in the refusal when drawing succeeded.
Keep the parent credit and build the chosen values normally before saving.

Use the returned program path, ending in `.scene.gw.py` for scenes. Keep `--merge group`
on a build that needs separate material slots if the review reported group merging.

```sh
greenware build --program programs/orchard/orchard.gw.py --json
greenware check --bundle out/orchard
greenware picture --bundle out/orchard
greenware source --program out/orchard --history
```

Inspect the pictures, check the owner's dimensions and attachments, and compare the
parent source id in the history with the revision you fetched. Verify the import on
the intended targets. Use the generation from the reviewed build and supply only known
credit. The example omits new author credit.

```sh
greenware save --bundle out/orchard --generation GENERATION
```

Keep the new revision id with the work. Export that revision with `--runtime` for a
game copy with lineage and without source. An author copy can include earlier programs
with `--history` when every earlier revision is available locally.

Use the **new** revision id below. Name the engines the game uses.

```sh
greenware export --revision NEW_REVISION --out game/orchard --runtime
greenware matrix --bundle game/orchard --engines three godot blender
```

If Greenware itself fails, record the shortest reproducing command and what happened
in `.greenware/notes.md` and tell the user which parts of the delivery are affected.

With the vision extra, use `compare_views` on matched baseline and candidate
pictures before delivery. Inspect changes in the surrounding scene as well as the
intended replacement. Compare existing pictures without executing received programs.
For a level, lock camera transforms, lighting, exposure and simulation seeds across
revisions. Keep unseen viewpoints and at least one independent camera path for final
review. With OpenCV, discover `qa_run` for a capture manifest, owner maps and
per-region diagnostics. Inspect where a replacement hides a sign, changes a reflection
or flickers as the camera moves. Verify traversal separately in the target engine.
