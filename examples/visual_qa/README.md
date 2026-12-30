# Improve one visible defect and keep the evidence

This workshop is copied by `greenware examples --copy example:visual_qa/rotor --out programs`. Either entry copies both editable designs and the accompanying Python examples. Read the local sources before running them. Use the interpreter where you installed Greenware. The rotor, light probe and moving point exercises need the `vision` extra. The seat also uses `skin` and `runner`. Work from the parent of `programs` and choose fresh output folders.

## 1. Recover a moving part

```sh
python programs/visual_qa/refine_rotor.py out/fan
greenware qa run --manifest out/fan/change.json --sparkles 40 --out out/replay
```

For a hardware check, add `--studio` to the first command. The default example runs on the CPU. The optional additional WebGPU comparison uses the neutral bind pose and surface picks. It cannot validate animation.

1. Inspect `out/fan/comparison.png`. A blade is too short. Training uses four front poses of one clip. The render callback in `refine_rotor.py` reads exported GLBs, applies the animation and draws a color plate and part IDs using the same projection. The target comes from a known specification.
2. Read `result.json`. Under `localization`, ID 4 maps to the replacement group and the blade-length control. Inspect every trial and guard, especially edits spilling outside the intended region. Keep an eye on texture detail, identity, anchors and timing. Do not select a trial solely by its score.
3. Read `candidate.json` for the retained GLB, SHA-256, parameters and one posed pixel traced to a part, local triangle, material, UV and rest coordinates. The reference may have geometry in a gap where the incumbent has none. Coordinates in the trace use Greenware metres, +Z up and front −Y. The portable GLB uses metres, +Y up and front +Z. The traced triangle number belongs to the readback part. The optional `studio/qa.json` uses GLB primitive-local triangle numbers.
4. Open `change/index.html` to compare the incumbent and trial, then `residual/index.html` to compare the design target and trial. Scrub both clips, including the five new views of the reverse sequence under a different light. The search writes `frozen.json` before opening holdouts. A held-out regression keeps the incumbent. If no training improvement survives, no held-out views are opened.
5. Human review decides whether to keep the candidate. Leave `approved` false in the original evidence. Preserve the entire selected bundle including program, parameters and history, and record approval separately. If a reviewed holdout inspires another edit, reserve new views and motion before optimizing again.

The default target recovers a 256 mm blade with a 22 mm stand radius. This verifies the recovery method. It cannot establish material realism, actual client behavior or gameplay performance.

## 2. Choose the right kind of edit

```sh
python programs/visual_qa/fit_seat.py out/seat --geometry-only
python programs/visual_qa/irradiance_tin.py out/light
python programs/visual_qa/qa_sparkles.py out/motion
```

- For shape, `fit_seat.py` uses two cameras, surface picks and `greenware.measure.sculpt.edit_surface` with protected vertices. Inspect `metrics.json` and `edit.json`. The fitted revision stays editable. Omit `--geometry-only` for WebGPU review under an independent camera.
- For color, `irradiance_tin.py` uses known diffuse paint, registered normals, `greenware.measure.irradiance.fit_irradiance` and `greenware.measure.delight.fuse_diffuse`. Compare `review.png` and `report.json`. Check rank and extrapolation before trusting unseen normals. Unknown pigment can be mistaken for shading.
- For moving bright marks, `qa_sparkles.py` checks a point and a narrow streak that appear for one frame on a sliding texture. Compare against two permanent painted marks. Inspect the paired crops and motion evidence in `review/index.html`.

## 3. Measure the path of a stripe or moving edge

Run `python programs/visual_qa/qa_capture.py` with the `vision` extra. Open the printed `inspection/index.html`. In a front view, expand the stripe. The synthetic dial's paint moved down 2 px and bent by another 4 px locally. White dots mark the shared guide. Pink crosses exclude the paint gap. Look for ID 4 near the bend. The paint moved while the depth stayed fixed.

The example projects the needle guide from a known trajectory before inspection. In the independent oblique replay, scrub to tick 8. The trial needle stalls. Only 2 of 24 sites usually agree well enough to measure, so the report withholds an aggregate. Keep this loss of support visible. Do not adjust a guide to recover the expected result on a held-out frame.

The generated `captures.json` shows the optional per-view `features` format. Use a dark line (`valley`), bright stripe (`ridge`), increasing brightness (`rise`) or decreasing brightness (`fall`). Place ordered samples along the expected path at even spacing. By default the probe points along (−dy, dx), or set a common direction such as [0, 1] for down. A feature's median shift is signed. Shape error measures the remaining deviation after subtracting it. Keep enough room in the search radius and check contrast, masks, clip flags and lighting before inferring movement from color.

## 4. Adapt to an asset you own

Use `greenware.measure.refine.refine` with your trusted render and reference callbacks. Define narrow control ranges, a stable ID-to-control mapping and fixed cameras before looking at results. The demo's projection and group names are specific to its fan. Replace both when the renderer or asset changes. Record source hashes, exact poses, exposure, lighting, lens, IDs and timing in each run. Hold back new lighting, camera and animation combinations. Retain masks for transparent or occluded areas. Keep diagnostics for rejected trials too.

CLI and MCP can inspect an exported local manifest using `qa_run` with `manifest` and `out`. They can also compare two GLBs using `asset`, `reference`, `out` and `studio={"bind":true,"peaks":3}` on compatible rigs. Keep the authoring callback in trusted Python. A review manifest supplies data only.

For independent glTF decoding, use a source checkout of the same revision and see `docs/glb-receipts.md` for optional Node dependencies. Run `node tools/glb_bridge.mjs TOOL_ROOT FILE.glb --receipt` against the original and compare the retained GLB with `--compare BASE.json`. Expect geometry changes on the edited fan. Verify skins, clips and materials separately and compare the unchanged train and holdout exports with `--strict`. These checkout tools and their packages are separate from the Python workshop.
