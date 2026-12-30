# Bounded refinement from matched references

Use a known camera setup, an editable asset and stable part IDs to test a narrow correction. Greenware searches only numeric controls that explain a visible difference. The original program stays unchanged. An improved proposal always needs human review.

## Run the rotating fan example

Use a Greenware build with the `vision` extra. The [workshop](../examples/visual_qa/README.md) is bundled in the wheel. Review the copied Python sources before running them. Choose fresh destinations.

```sh
greenware examples "hill climbing"
greenware examples --copy example:visual_qa/rotor --out programs
python programs/visual_qa/refine_rotor.py out/rotor-review
greenware qa run --manifest out/rotor-review/change.json --out out/rotor-replay --sparkles 40
```

A source checkout can run `python tools/refine_rotor.py out/rotor-review` directly. The search runs on the CPU. Add `--studio` to either Python command for an additional WebGPU [bind study](studio.md). That check compares the exported meshes in a neutral pose. Use the animated captures for timing and deformation.

Open `comparison.png`, then scrub both sequences in `change/index.html` and `residual/index.html`. The first compares the incumbent to the proposed edit. The second compares the reference to that edit. Use `result.json` for the order of trials, guards and parameter proposal.

In this workshop, `candidate.json` points to the retained GLB and its SHA-256, settings and frozen decision hash. The driver verifies that the GLB did not change when rendered for validation. It also [traces a moving pixel](surface-hits.md) inside a silhouette gap to the reference, incumbent and selected surfaces. Look for the missing blade on the reference side. The incumbent has only background at this pixel. Preserve the whole bundle and record any subsequent approval separately. For independent inspection of clips and geometry see [GLB receipts](glb-receipts.md). For an edit using local mesh handles see the [seat](sculpt-example.md) in this same workshop.

The [program](../tools/rotor.gw.py) has one undersized replacement blade and a separately adjustable stand. The [driver](../tools/refine_rotor.py) builds portable GLBs, reads the exported skin and clips, verifies rigid weights and draws a CPU diagnostic with a fixed palette and depth-tested part IDs. It uses a known-good target generated from the same design. This is a controlled recovery test. It does not establish material realism or game performance.

- Four front views from a steady turn clip under left lighting localized all defect hits to ID 4. The stand stayed at 22 mm.
- Six bounded renders changed the initial 176 mm blade length. The 240 mm candidate was useful. The 272 mm trial improved the score further but spilled outside the permitted area. The final 256 mm trial matched the reference.
- Only then did the run open five new poses from an accelerating reverse clip, under right lighting with an oblique camera. Mean training loss fell from 0.5951 to zero and held-out loss from 0.5307 to zero in this example. These values are relative to this asset, framing, resolution and lighting.
- Check each blade and its tip stripes throughout the motion. During development, a joint blend distorted a rigid blade in both the candidate and the target. Matched image metrics could not expose that common defect. The example now checks rigid assignments directly on the exported bundle.

## Inspect the run from an agent workspace

Start `greenware mcp --workspace .` in the parent of the output folder. An agent can inspect the bundled workshop and replay the evidence with these tool arguments.

```text
discover(kind="example", query="hill climbing")
discover(ids=["technique:targeted-refinement", "example:visual_qa/rotor"])
source(program="example:visual_qa/README.md")
source(program="example:visual_qa/refine_rotor.py", find="def handoff")
qa_run(manifest="out/rotor-review/residual.json", out="out/rotor-agent", sparkles=40)
```

The first four calls inspect the packaged sources and instructions without running them. Use the local CLI to copy the workshop and the trusted Python driver to create the captures. The last call returns an overview image, split counts and local report paths. In the controlled recovery the residuals are zero in both splits. Replaying `change.json` should still show the edit.

To independently check the selected bundle, install the optional reader as in [GLB receipts](glb-receipts.md). In the source checkout, use the fan run directory in place of `out/rotor-review` if needed, substitute the selection in `candidate.json` if it differs and use a fresh receipt path. On older PowerShell versions use UTF-8 output as described there.

```sh
node tools/glb_bridge.mjs out/external-tools out/rotor-review/train/base/export/rotor/rotor.glb --receipt > out/rotor-review/base.json
node tools/glb_bridge.mjs out/external-tools out/rotor-review/train/trial-006/export/rotor/rotor.glb --compare out/rotor-review/base.json
node tools/glb_bridge.mjs out/external-tools out/rotor-review/train/trial-006/export/rotor/rotor.glb --receipt > out/rotor-review/selected.json
node tools/glb_bridge.mjs out/external-tools out/rotor-review/holdout/trial-006/export/rotor/rotor.glb --compare out/rotor-review/selected.json --strict
```

The installed example changed only the storage, geometry and identity sections relative to the incumbent. Skin, weights, clip and material data stayed unchanged. The independent holdout export matched the selected GLB byte for byte. Treat any unexpected change as a reason to inspect the source and exporter before approval.

## Connect a trusted renderer

```python
from greenware.measure.refine import Control, Frame, View, refine

def reference(views, folder):
    return [load_approved_frame(v) for v in views]

def render(params, views, folder):
    bundle = build_my_program(params, folder)
    for view in views:
        rgb, ids, landmarks = draw_matched_view(bundle, view)
        yield Frame(rgb, ids, landmarks)

record = refine(
    asset="cabinet",
    controls={"overhang": Control(.04, .02, .09, .02, (12, 13))},
    labels={12: "lid", 13: "trim"},
    train=[View("front", "window", "closed")],
    holdout=[View("rear three quarter", "strip", "open")],
    reference=reference, render=render, out="out/cabinet-review",
    rounds=3, budget=12,
)
```

Replace the loader, builder and drawing functions with local trusted Python. A callback receives only the requested views and a new directory for its build. Capture files contain data only. Keep program and renderer selection in code you have reviewed. Pin the approved reference, render configuration, replay ticks, exposure and camera transforms before tuning. Keep all callback output under the supplied directory. A failed callback leaves partial evidence. Only `result.json` indicates completion.

Use matching RGB byte arrays, integer ID planes with zero background and positive codes up to 65535, and optional named XY pixel landmarks. Preserve identity across views and revisions. Use group, material, triangle region or rig control IDs that remain stable after rebuilding. For changing topology prefer semantic groups. Supply verified reference segmentation. For triangle or UV localization, consult [geometry passes](qa.md). Give each part enough pixels to expose the problem. Each split can contain up to 32 megapixels, each frame up to 16,777,216 pixels, with 256 frames total. Several revisions are resident during comparison. Start with modest preview sizes.

A `Control` specifies the incumbent value, inclusive minimum and maximum, first step and IDs it can affect. Work in native program units. Limit to 32 controls and 128 proposed edits. For motion, use `View(camera, light, pose, sequence, frame, fps)` at two or more equally spaced increasing ticks per track. Reserve distinct cameras, lights and clips. Supply independent identity landmarks or extra exporter checks for important anchors, seams, contact or rig constraints.

## How decisions are made

1. Compare training incumbents to references. Count IDs on either side of each part change or visible RGB channel difference of at least 12 byte values. Sort associated controls by hit count. Empty associations stop the search.
2. Try both signs of each bounded step and halve the step each round. Ignore repeated parameter sets. Measure mean RGB error plus half the ID mismatch and half the silhouette mismatch across supported pixels and the full visible object. Include a motion term for differences in frame-to-frame RGB changes. Support is the union of selected owners in the reference and incumbent, dilated by two pixels. A score decrease can advance a trial only after the guards pass.
3. Compare each view against the incumbent. Flag increases in local, overall or motion error above 1% plus 0.0001, more than two additional silhouette errors, newly frozen frames and landmark error increases over half a pixel. Reject spill past the larger of two pixels or 0.3% of baseline/reference coverage. Check total absolute grayscale Laplacian on the whole object and on the selected part interiors separately. The 80–135% band applies to sufficiently textured interiors of at least 25 pixels. It catches many destructive smoothing and sharpening edits. Moving detail can leave the old silhouette, so this measure follows each part.
4. Archive the training choice in `frozen.json` before requesting any held-out frame. Reused training pixels, regression guards or no positive improvement on held-out evidence retain the incumbent. There is no reranking on holdouts. Keep a fresh split for the next round if any held-out evidence guides new edits.
5. Review all evidence, including lower-scoring trials and independent geometry checks. If no candidate improves training, the report compares the untouched incumbent and leaves holdouts sealed. A proposal may describe a vetoed trial. Read the decision and guards first. The workflow never writes an approval or promotes a revision.

The trusted search runs through Python. The resulting [capture manifests](qa.md) also work with the CLI and MCP `qa_run` tool. For example, run `greenware qa run --manifest out/rotor-review/residual.json --out out/rotor-recheck`. Discover `technique:targeted-refinement` for the recipe.
