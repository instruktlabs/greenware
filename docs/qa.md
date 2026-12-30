# Review engine captures and held-out views

A Greenware capture set pairs images rendered by a game, a DCC tool or a Greenware program. The inspection runs offline on those images. For client studies the renderer supplies input replay and telemetry. No runtime dependency or browser server is required.

For a local GLB without engine captures, start with `greenware qa run --asset model.glb --scene product --out study`. Supply `--reference approved.glb` for a matched revision comparison. Without it the study compares clay with authored materials. See [studio capture](studio.md) for saved cameras, architecture and neutral bind portraits.

Add [bright point and streak checks](sparkles.md) with `--sparkles 40` when a small flash can disappear in a scene-wide mean. This inspects local contrast on both sides and tracks peaks across sequence frames.

## Run an inspection

Install `greenware[vision]`. From a checkout run `python -m pip install -e ".[vision]"` and `python tools/qa_capture.py`. The [synthetic dial](../tools/qa_capture.py) supplies two cameras and two five-sample replays, object IDs, depth, normals and an independent pointer-tip landmark. It intentionally repeats one frame on the second camera. Open the printed `index.html`, filter to holdouts and scrub to frame 8. Compare the pointer, its reference error and its changed geometry. In `qa.json` the holdout sequence should report `"new_duplicates": [8]`. No external model or project data is involved.

For your own captures, give a fresh output folder. Both CLI spellings use the same operation.

```sh
greenware qa run --manifest captures.json --out inspection
greenware qa_run --manifest captures.json --out another-inspection --json
```

```python
import greenware
from greenware.measure.capture import manifest_schema

contract = manifest_schema()  # JSON Schema for exporter tooling
review = greenware.qa_run(manifest="captures.json", out="review")
print(review.text())
```

The MCP tool `qa_run` accepts the same two arguments. It returns an overview image and the local report and review paths. Discover `api:qa_run` for the operation and `api:compare_views` for single-image checks. A failed inspection leaves any existing output untouched.

For an editable program with numeric controls, use [bounded refinement](refine.md) to locate a defect by ID, render trials and verify a single frozen proposal against independent captures.

## Follow a line across matched images

Use a guide when a ridge, seam or edge can move a few pixels without changing much of the image. The [installed workshop](../examples/visual_qa/README.md) includes a dial with a bent paint stripe and a moving needle. Install the `vision` extra, copy the workshop into a fresh directory and inspect the sources before running.

```sh
greenware examples --copy example:visual_qa/rotor --out programs
python programs/visual_qa/qa_capture.py
```

Open the printed review. Expand **stripe** on a front view. In the controlled example its median shift was +2.00 px down. Its largest remaining bend was +3.97 px near (214, 236) on candidate ID 4. The stripe changed color coverage while the surface depth stayed fixed. Four of 55 sites landed in an intentional gap. Under **Motion**, expand **needle** and scrub the oblique replay to tick 8. The trial stalls. Only 2 of 24 observations survived so the frame has no reliable aggregate. The timeline keeps the frame visible.

To inspect your own captures, add a named `features` map inside a view in `greenware.capture/1`. The following fragment assumes an image at least 96 × 80. Sample an open path at roughly even spacing. Both images use the same guide in original pixel coordinates with (0, 0) at the top left pixel center. Project the guide from the planned camera and pose before inspection. For moving features use the same name with new projected coordinates in each frame. Keep guide direction and feature type consistent. Reserve independent views, lighting and motion before tuning. Do not recenter on held-out results.

```json
{
  "features": {
    "seam": {
      "guide": [[20,38],[24,38],[28,38],[32,39],[36,39],[40,39],[44,40]],
      "feature": "valley", "direction": [0,1],
      "radius": 8, "width": 2, "min_contrast": 0.06, "min_fraction": 0.5
    }
  }
}
```

Run the same CLI, SDK or MCP `qa_run` operation as above. The manifest opts in. To add guides to an existing local studio render, make a sibling copy of its `capture/captures.json` and edit only that copy. Keep all image paths relative and preserve the original receipt.

- `valley` tracks a dark line, `ridge` a bright one. `rise` and `fall` track increasing and decreasing brightness along the supplied direction. Omit `direction` to measure along the local normal (−dy, dx), or supply one vector per site. Greenware uses OpenCV RGB-to-gray on both display images after any matte compositing. Use [trace_feature](surface-hits.md#follow-a-seam-across-a-render) directly for calibrated linear scalar maps.
- `radius` bounds the search to ±1–128 whole pixels. `width` sets the distance from the center to each flank, 0.25–128 px. Defaults are 8 and 2. The optional continuity and guide penalties `smoothness` and `anchor` default to 0.018 and 0.025. Large penalties can conceal genuine kinks.
- A site must survive both traces. Exclude sites at a search or image limit, with contrast at or below `min_contrast` in normalized gray units, or with the tracked center outside its own side's mask. The mask check uses the nearest pixel. Flanks can still cross a boundary. Reason counts can overlap. Pink crosses mark exclusions, white dots the guide, cyan the baseline and amber the trial. The crops preserve original nearest-neighbor samples above the overlays.
- The signed displacement at each site is candidate offset minus baseline offset. `shift_median_px` summarizes these displacements. `shape_mae_px` averages absolute deviations from their median. A uniform shift can leave shape error near zero. On a curve these are local normal offsets. They do not estimate rigid translation. Require at least two sites and the configured `min_fraction` (default half) or both summaries and peaks are null. Review gaps even when the remaining sites agree.
- `qa.json` keeps traces, support flags and paired site shifts under `views[view].features[name]`. `peak_shift` and `peak_shape` point to the candidate pixel with the largest absolute signed shift or centered error. With an `ids` pass, inspect its ID and 3 × 3 neighborhood before attributing a defect. If a recorded studio pick hits exactly the same pixel, `surface_hit_index` indexes `capture.metadata.surface_hits` in that view from zero. Otherwise use the [studio picker](surface-hits.md) and original GLB to recover triangle and UV candidates. A shadow or a moving reflection can produce an edge on unchanged geometry.
- SDK and MCP summaries retain support and the largest magnitudes separately for each split. Inspect `sequences[i].features` for tick-by-tick evidence. The review synchronizes crops for names present in every frame. Crops follow the measured area. Use the full views to judge actual speed and motion.

Allow up to eight features per view, 2–2,048 sites per guide, 256 guides and 32,768 sites per manifest. For bounded path search the sum of `sites × (2 × radius + 1)²` must stay at or below 32 million. Reduce the search radius first if a long sequence exceeds that budget.

### Check repeated marks against the mesh

Two bright stripes can give a confident but wrong match. In a 512 px front studio view of the [fan](refine.md), a 4.5 px probe with a 32 px radius matched the wide stripe to its narrow neighbor. All 21 sites survived, yet the result was −40.93 px. During development, a 5.5 px probe with a 37 px radius followed the wide stripe on both renders and measured −50.30 px. The two candidate peaks even shared the cream material and ID 2. The surface queries resolved different triangles, 133 and 89. Check the crops and reference positions, especially when a probe spans several markings. Freeze the settings before measuring independent frames.

Use a trusted studio manifest with the guide added to a copy. The image coordinate in `peak_shift.pixel` is already a candidate pixel index.

```python
import json
from pathlib import Path
from greenware.measure.studio_hits import pick_studio

report = json.loads(Path("review/qa.json").read_bytes())
peak = report["views"]["front"]["features"]["paint"]["peak_shift"]
if peak:
    hit = pick_studio("trial.glb", "capture/guided.json", "front", [peak["pixel"]])[0]
    print(hit["status"], hit.get("triangle"), hit.get("uv0"))
```

## Export a portable capture set

For partially transparent renders over one solid backdrop, add `"matte": [24,28,36]` to a view. [Display compositing](vision.md#match-displayed-transparency) then applies to matched colour, hashes, detail, optional perceptual error, thumbnails, optical flow and replay analysis. Keep the same matte throughout a sequence unless the background change is part of the test. Original alpha, supplied masks and geometry data remain separate. The default compares stored RGB.

Choose the split **before** tuning an asset. Render each baseline and candidate with identical camera, lens, light, exposure, pose, replay tick and resolution. Save the exact camera transforms, client build, asset revision, capture settings and replay seed in metadata. For a WebGPU renderer, wait for assets, pipelines and any temporal history to settle. Step by simulation ticks and capture after the relevant render completes. Exclude capture overhead from performance claims unless measuring that overhead deliberately.

Place all referenced files under the manifest directory. Use relative paths and no links, URLs or parent traversal. The JSON must fit in 4 MiB. Use 1 to 256 unique named pairs with images up to 16 megapixels each. Use PNG for geometry passes and prefer lossless RGB for visual comparisons. Keep raw captures, rights records and source identifiers private as appropriate.

```json
{
  "schema": "greenware.capture/1",
  "asset": "cabinet",
  "scene": "door clearance",
  "metadata": {"seed": 72, "revision": "hinge-v2"},
  "labels": {"1": "cabinet", "2": "hinge"},
  "views": [
    {
      "name": "front", "split": "train", "camera": "front",
      "light": "diffuse", "pose": "shut",
      "before": "baseline/front.png", "after": "candidate/front.png",
      "regions": {"pin": [45, 30, 60, 48]}
    },
    {
      "name": "side-open", "split": "holdout", "camera": "oblique",
      "light": "raking", "pose": "open",
      "before": "baseline/side.png", "after": "candidate/side.png",
      "masks": ["baseline/mask.png", "candidate/mask.png"],
      "ids": "candidate/objects.png",
      "depth": ["baseline/depth.png", "candidate/depth.png"],
      "depth_scale": 0.001, "depth_threshold": 0.002,
      "normals": ["baseline/normal.png", "candidate/normal.png"],
      "anchors": {"pivot": [[58, 36], [57, 33], [58, 37]]}
    }
  ]
}
```

Required root fields are `schema`, `asset`, `scene` and `views`. Each view needs a short printable `name`, `split` (`train` or `holdout`), `camera`, `light`, `pose`, `before` and `after`. Use stable identifiers for identical conditions. The optional root `telemetry` object is preserved as supplied. Include hardware, renderer, units, warmup, sample counts and whether a profiler or capture tool was active. Keep measured frame timing separate from `inspection_seconds`. Add source-specific fields under `metadata` at root or per view.

| Optional view fields | Interpretation |
|---|---|
| `regions` | Up to 16 named [x, y, width, height] pixel boxes from top left. The name `full` is reserved. |
| `masks`, `alpha` or `background` | Choose a grayscale before/after path pair, true for alpha, or a flat RGB key. Without these, compare the whole frame. See [visual checks](vision.md) for `threshold`, `gain`, `tolerance` and `speckle`. |
| `ids`, `labels` | A candidate object, material, part or triangle ID pass. Use single-channel 8/16-bit PNG or RGB encoded as R + 256G + 65536B. Reserve 0 for background. Disable antialiasing and colour transforms on IDs. View labels override root labels. |
| `depth` | A matched pair of 8/16-bit single-channel linear depth PNGs. Multiply code differences by `depth_scale` (default 1). Report changes strictly over `depth_threshold` in the scaled unit (default 0). Convert perspective depth before exporting. |
| `normals` | Two RGB PNGs in one common coordinate frame. Encode each component from [−1, 1] to [0, 255]. The review decodes and normalizes, skips near-zero vectors and reports angles over `normal_degrees` (default 5). |
| `anchors` | Up to 2048 named triples of pixel coordinates in the order reference, baseline, candidate. Use independently measured points from the same projection. Inspect the overlay for cyan reference rings and yellow measured points. For alignment and withheld measurements see [landmarks](landmarks.md). |
| `sequence`, `frame`, `fps` | For replay samples give a clip ID, original nonnegative integer tick and original tick rate. The root may supply a default fps. Include at least two evenly spaced ticks at one rate per split, camera, light and sequence. |

## Interpret the evidence

- The overview shows up to six representative pairs, including holdouts. The interactive page includes every pair, a baseline/candidate wipe, full-resolution heatmaps and crops. Geometry links open depth and normal diagnostics. The structured report carries the exact settings, decoded RGB hashes, per-view evidence and split summaries. Compare like segmentations and frame sizes. Changed fractions are pooled by coverage and may be dominated by long clips.
- Check the holdout list for new cameras, lighting, poses and sequences. Repeated training pixels, missing splits and limited lighting trigger warnings. Label differences alone cannot prove independence. Keep a disjoint clip, pose or viewpoint unpublished to the optimization loop. If it guides another edit, reserve fresh evidence before accepting that edit.
- A drop below 80% of baseline mean absolute grayscale Laplacian in the common interior or a named region prompts a detail review. A mean anchor error increase above half a pixel also prompts review. Both are heuristics. Lighting, noise, contrast and small crops influence these signals. Inspect the actual features and compare with approved references before deciding.
- Geometry differences use common coverage. The ID overlay locates up to 16 candidate owners with the most affected pixels across colour, coverage, depth and normals. The bounding box is the changed area. Overlapping events count once per owner. Removed geometry can reveal the background or a different owner. Confirm the cause on the mesh. ID projections cannot measure hidden intersections, volume or UV distortion.
- Replay timelines compare frame changes and sparse optical flow. Only fixed regions of at least 8 × 8 pixels are tracked across frames. Original tick numbers survive subsampling. A newly repeated frame is a reason to inspect the replay, including intentional holds. The browser player is a synchronized visual aid and may skip timing under load. Verify contact, latency and performance against simulation traces and the running client. See [temporal analysis](temporal.md).

For an articulated character, reserve camera angles, lights and expressions. Mark the eyelids, nose, mouth and hairline separately. Check shoulders and cloth through an arm sweep. Include an unseen motion clip with the same simulation clock. For a vehicle, apply the same procedure to tire contact, steering, suspension and reflective trim. For terrain, inspect a low approach and streaming transition. Preserve both unregistered evidence and any [transferred detail](transfer.md). Visual approval remains a separate decision.

## Optional inspection passes

The default inspection only adds OpenCV through the vision extra. These additional passes are explicit choices. Use a separate authoring environment. The versions below were tested on Windows with Python 3.13.

| Root setting | Added dependency | Evidence and constraints |
|---|---|---|
| `"dense_flow": true` | OpenCV from vision | DIS optical flow, backward consistency and a motion-compensated RGB error timeline for each sequence. Requires at least 32 × 32 pixels. |
| `"flip_ppd": 60` | `flip-evaluator==1.7` | LDR-FLIP perceptual difference per view and region for matched sRGB images. Set display pixels per degree deliberately. |
| `"recording": true` | `rerun-sdk==0.47.0` | A local `inspection.rrd` with previews, difference maps, metrics and optional labeled 3D points by capture index. |

`greenware.measure.flow.motion_residual(before, after)` accepts equal RGB uint8 frames and returns statistics plus a map with NaN for unsupported matches. It requires backward round trips within one pixel and locally textured support. Compare raw and aligned errors on the same supported pixels. A residual can come from true lighting, occlusion, flow failure or a defect. The heatmap shows the largest mean supported residual and saturates at 64 byte levels. No reliable tracks means no score.

`greenware.measure.perceptual.flip_error(before, after, ppd=60)` also accepts RGB uint8 arrays. Choose PPD from actual display width, resolution and viewing distance. The review computes [NVIDIA FLIP](https://github.com/NVlabs/flip) on the full matched frames, then reports means and percentiles within union coverage and each named region. Spatial filters may see pixels beyond those boundaries. Recheck the physical settings when comparing displays. FLIP measures visible differences. A lower value does not decide whether a design is better.

Provide `world_points` per view as a mapping from landmark names to [x, y, z] in metres, right-handed Z up. Include the camera and replay tick in metadata. Validate the optional local [Rerun](https://rerun.io) stream with `rerun rrd verify inspection/inspection.rrd`. Keep private frames local and check viewer analytics settings before launching. The operation saves a file without opening a viewer or connecting to a server.

## Inspect triangles independently of a game renderer

For a trusted pair of self-contained static GLBs, install `mitsuba==3.10.0` and `trimesh==5.2.6` alongside the vision extra. The [geometry capture script](../tools/geometry_capture.py) uses Mitsuba's scalar CPU renderer. Run `python tools/geometry_capture.py original.glb candidate.glb geometry-review --size 384`. Optional `--flip-ppd 60` also requests FLIP.

Both views use the same bounds for the pair. The oblique view is reserved for inspection. Directional clay shading strips paint. A single ray with a fixed seed and box filter preserves triangle IDs and leaves visible aliasing. Inspect the **candidate** IDs in `owners.json` for the affected primitive, local zero-based triangle, material, transformed XYZ and UV corners where available. The manifest maps one-based IDs to triangle ranges and reports collapsed UVs and UV area density percentiles. These are screening measurements. Recheck suspected distortion on the actual atlas, especially tiled or mirrored surfaces. Linear depths are quantized in scene units. The script uses glTF Y up and metres. Freeze poses and export one LOD before running. Simulated materials, client-side displacements, transparency and animation require a separate client capture.
