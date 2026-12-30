# Compare rendered views with OpenCV

Use the same review operation for a prop, a material atlas, terrain, a complete scene, an animation pose or a client capture. It reads local images and requires no asset program, model weights, GPU or game runtime. It never re-renders a scene or changes a bundle.

Install the optional `vision` extra in your Greenware environment. From this checkout run `uv sync --extra vision` with any other extras you need. A package consumer can request `greenware[vision]` once their installed version includes this operation. Check `greenware discover --capabilities` for cv2 and `greenware discover --ids api:compare_views` for the live contract. Restart the MCP server after installing the extra.

For matched anchors, texture alignment and camera fitting see [landmark registration](landmarks.md).

## Match displayed transparency

An engine can export partial alpha for foliage, glass, decals or hair even when its scene looks opaque. Reading only the colour channels may exaggerate brightness. For a PNG decoded as straight RGBA, set `matte` to the opaque backdrop's three display bytes. This composites the pair before measuring colour, generating crops or resizing previews. Without a matte the comparison uses stored RGB as before.

```sh
greenware compare_views --before layers.png --after screenshot.png --out review --options '{"matte":[24,28,36]}'
```

Use SDK or MCP `options={"matte": [24, 28, 36]}`, or set `matte` on each pair. The helper `greenware.measure.vision.display_rgb(pillow_image, matte)` returns RGB bytes for a custom exporter. Keep stored captures unchanged for provenance. Use an alpha silhouette or separate masks for geometry. `background` means colour keying after compositing and is independent of `matte`.

Check the result against a same-frame screenshot and repeat over black and white to catch double application of alpha. These settings assume matching display transfer functions. For a gradient, stacked layers, CSS filters, HDR or a different blend space, capture the composited screen. Supply straight-alpha PNGs instead of raw premultiplied framebuffer bytes. Avoid resizing before the blend.

## Run the bench study

From the checkout with the vision extra installed, run `python tools/compare_bench.py`. The [bench example](../tools/compare_bench.py) builds a baseline, a paint change and a width change. It draws each from the same two cameras. Use the front silhouette to distinguish a finish change from an outline change and inspect the angled full frame for changes to the shadow. Each run writes a fresh folder below `out/`.

## A matched pair

Save the original camera file and render. Reuse the camera on the candidate with `picture(..., cameras=..., follow=False)` so a shifted part stays shifted. Keep the resolution, frame, lights, renderer and exposure identical. Give each result a new name. Whole sheets include labels and overlays, so use matching labels or review a named region inside each cell.

~~~sh
greenware compare_views --before reviews/crate-a.png --after reviews/crate-b.png --out reviews/crate-diff
~~~

Open the returned overview. MCP also returns the overview as an image. The SDK exposes `result.pictures`, `result.views`, `result.opencv` and `result.report`. The CLI accepts `--json`. The destination must be new. The operation stages the files and publishes them together after every pair succeeds.

## Several viewpoints or engines

~~~python
import greenware

result = greenware.compare_views(
    "reviews/door-test",
    pairs={
        "hinge": {
            "before": "renders/hinge-before.png",
            "after": "renders/hinge-after.png",
            "regions": {"pin": [114, 68, 100, 130]},
        },
        "overhead": {
            "before": "renders/top-before.png",
            "after": "renders/top-after.png",
            "masks": ["renders/id-before.png", "renders/id-after.png"],
        },
    },
    options={"threshold": 16, "gain": 4},
)
print(result.views["hinge"])
~~~

In the CLI the same dictionary of named pairs goes in `--pairs '@pairs.json'` and shared settings in `--options '@settings.json'`. MCP accepts both dictionaries directly. Paths for the operation start at the current working directory. Choose up to 16 pairs and 16 regions per pair. Each image can contain up to 16,777,216 pixels. Use PNG, JPEG, WebP, TIFF or BMP stills. Use lossless images for measurement. Each region is an integer [x, y, width, height] in source pixels from the top left. Per-view settings override shared settings.

## Test whether detail stays on a surface

Screen-space noise can look like real texture in a still. Freeze the simulation, object transforms, camera, lights, exposure, resolution and animation time. Turn off dynamic resolution and temporal jitter. Save an unshifted reference, an unshifted repeat and several **new renders** with the sensor window shifted by known integer pixels. Avoid moving the camera in world space or translating the saved PNG. On a Three.js perspective camera use `camera.setViewOffset(W, H, dx, dy, W, H)` at the framebuffer's actual pixel size. Positive offsets move the sensor origin right and down. Call `camera.clearViewOffset()` when finished.

~~~python
import greenware

pairs = {}
for name, dx, dy in [("repeat", 0, 0), ("right", 1, 0), ("up", -2, -1), ("down", 3, 2)]:
    pairs[name] = dict(before="panel/reference.png", after=f"panel/{name}.png",
                       sensor_shift=[dx, dy])
result = greenware.compare_views("reviews/panel", pairs=pairs, options={
    "threshold": 3, "gain": 12, "regions": {"paint": [48, 52, 100, 40]},
})
for name, view in result.views.items():
    print(name, view["regions"]["paint"]["residual"])
~~~

The same `sensor_shift` option works in CLI and MCP `compare_views` pairs. Use full-frame mode. For the low-level helper set `frame=True` explicitly. Reference pixel (x,y) maps to (x−dx,y−dy) in the second image. Integer slicing avoids resampling and fits no image transform. The report's `box` and white masks show the valid overlap. Named regions use reference coordinates and must fit inside that overlap. The overview shows the original frames and the aligned heatmap. The regional strips show aligned crops.

The residual reports RMS, maximum difference, sum of squared differences, number of RGB channels sampled and count at or above `threshold` in display bytes. With a threshold of 3, channel changes greater than two are counted. For a pooled RMS compute the square root of total `sum_squared` divided by total `channels`. The separate `changed_px` counts each pixel once if any channel crosses the threshold. See [a synthetic panel test](../tests/test_sensor_shift.py) where stable material gives zero residual and an eight-code red-only screen pattern gives RMS 4.618802.

Measure a textured interior and the unshifted repeat first. A blank region can score perfectly. Use identical matte handling, buffer formats and sample histories. Compare the same offsets with the suspected effect enabled and disabled. Changing screen-space shading, stochastic samples, edges, automatic exposure and temporal histories can all create residuals. A residual alone does not identify the cause. Fractional offsets are refused because filtering and sample coverage would add error even on a stable surface. Use a separate reconstruction study for subpixel or perspective motion.

## Read the evidence

- Opaque scenes use the whole frame by default. Silhouette scores are absent in this mode. To use transparency as coverage set `frame` to false. For explicit masks supply two grayscale images matching the source dimensions. Alpha and masks use 128 as the foreground threshold.
- For a flat background, specify `background` as three RGB bytes, with per-channel `tolerance` of 12 by default. For compressed previews, `speckle` fills isolated holes and removes isolated foreground islands up to that many pixels. It defaults to zero. Check the masks against the picture before trusting a score. Fine wires, leaves and hair may disappear. Prefer object ID masks.
- Silhouette IoU divides the overlap by the union. P95 edge distance pools both nearest-boundary directions in pixels. A missing edge yields no distance. Review each angle separately. An unchanged outline can hide a material change or an internal deformation.
- Within common coverage the heatmap uses the largest absolute difference among RGB channels, multiplied by `gain` for display only. Pink marks lost coverage and cyan marks gained coverage. The changed count includes coverage changes and RGB deltas at or above `threshold` (18 by default). These are stored colour bytes. Tone mapping, antialiasing and colour space affect them.
- `views.json` contains all metrics and output folders. Each numbered folder holds full-size masks and heatmap, a report, named crops, and up to five crops for the largest groups of changed pixels. Read each crop left to right as baseline, candidate and heat. A large change may be intentional. A small one can still be a broken latch.

## Choose the check

| Work | Comparisons | Independent check |
|---|---|---|
| Mechanical prop | Front and profile, hinge shut and fully open, pin crops | Travel limits, contact, socket alignment |
| Scene and terrain | Locked overview, ground-level approach and horizon, with the same time of day | Collision, slope, streaming and object counts |
| Material or UV change | Matched textured and clay renders, cropped seams, raw atlas images | UV overlap, colour space and client shader settings |
| Lower detail and impostors | Near and far versions rendered from the same eye, foliage masks | Triangle and draw counts plus transition playback |
| Rig, cloth or wind | Same pose and simulation tick from at least two angles | Skin stretch, penetrations, contacts and actual motion playback |
| Import or engine update | Same engine before and after upgrade, then matched cameras across clients | Imported transforms, material bindings and saved scene state |

For scripted manifest batches, `python -m greenware.measure.vision manifest.json out` takes a document with `views` and optional `defaults`. The low-level helper resolves files beside the manifest and assumes alpha unless given `frame: true`, a key or explicit masks. Give the helper your own trusted inputs and a fresh destination. The operation above adds staging and checks. For movement across consecutive frames see [temporal checks](temporal.md).

For held-out cameras, synchronized replays and geometry buffers, see [capture QA](qa.md).

To trace changed pixels into the visible posed triangle, rest UVs and dense skin weights, see [surface hits and connected field diffusion](surface-hits.md).
