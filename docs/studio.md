# Inspect a standalone GLB under matched cameras

Use the studio for a prop, building, equipment assembly or rig at its neutral bind. It reads local binary glTF geometry and draws paired plates using the same isolated look-1 WebGPU worker and camera math as Greenware pictures. It never runs an asset program. No server, game runtime or file conversion is needed. Install `greenware[vision]` and use a fresh destination.

```sh
greenware qa run --asset cabinet.glb --out review/materials
greenware qa run --asset cabinet-v2.glb --reference cabinet.glb --scene product --out review/fit
greenware qa run --asset hall.glb --reference approved.glb --scene architecture --out review/hall
greenware qa run --asset character.glb --scene portrait --out review/bind
```

With one file, the left input is clay and the right input has the authored materials. Use this to distinguish form from surface treatment. Colour changes are expected. With `reference`, the baseline is the reference file and the candidate is `asset`. Compare two actual revisions in the same coordinate frame. Asset files and their SHA-256 values are recorded by role. The original bytes remain outside the report.

Open `index.html` and drag the reveal control. Inspect masks, residuals, assigned owners and region crops. The candidate ID pass assigns one nonzero integer per placed primitive, in scene traversal order. An owner marks which surface is visible at a changed pixel. It cannot prove which surface caused a shadow, or identify what was removed. Each geometry mask uses a single sample per pixel. Beauty images have antialiasing. Expect some edge differences.

The SDK and MCP operation is `qa_run`. `qa.json` includes the camera, rendering device, source metadata and counts. The `capture/` subfolder contains reusable captures, both ID passes, masks and a [portable manifest](qa.md). Repeat the analysis without drawing by running `greenware qa run --manifest review/fit/capture/captures.json --out replay`. Inspection time covers analysis of the renders only.

## Choose framing before editing

| Scene | Development views | Reserved view |
| --- | --- | --- |
| `product` | Front and raised right and left three-quarter, 38° lens, 512² | Back right |
| `architecture` | Front, front left and top, orthographic, 640 × 480 | Back left |
| `portrait` | Front and raised left and right three-quarter, 24° lens, 448 × 576 | Right |

Presets frame the union of both bounds, keeping their scale and relative offsets intact. The third view rotates the asset and camera together by 90° under a fixed sky and sun. The reserved camera uses −90°. This changes the incident light on the surface. It is a turntable study under one studio environment. Use engine manifests for different environments and actual gameplay lighting. Keep the reserved camera out of fitting. Use `holdout=True` or `--holdout` only after freezing a particular comparison. A camera used to guide corrections is no longer independent.

```python
import greenware

result = greenware.qa_run(
    asset="new.glb", reference="approved.glb", scene="portrait",
    studio={"focus": "housing", "height": .45, "omit_materials": ["proxy"]},
    out="review/assembly",
)
print(result.text())
```

The optional studio settings take the same JSON object in the CLI `--studio` argument. Supply a unique node name as `focus` together with the vertical `height` in metres at the target plane. The focus point is the reference node's origin for both sides, or the asset's node for a one-file study. There is no automatic head detection. The explicit list `omit_materials` hides matching material names in both files. Use it for known shadow proxies or auxiliary geometry. Omitted names must exist and are included in the receipt. No names are hidden by default.

To replay numeric cameras saved by [picture](../README.md), supply `cameras="saved.cameras.json"` or `--cameras` in place of a preset. The file contributes only the resolved camera geometry and resolution. Ignore sheet layout, ground, labels, attachment overlays, file references and part selections. The studio renders the whole scene, at the file's default geometry, with one fixed lighting direction. Keep both assets in the original world frame. Use at most eight cameras and 2048 pixels per side. A saved camera is not marked independent. Framing with a focus node and the reserved-camera option require a preset.

## Neutral rig inspection

`portrait` enables bind inspection. Other presets and saved cameras require `studio={"bind": True}` for a rig. The studio records the number of ignored animations, checks the active scene hierarchy, resolves world transforms, and validates joint indices, four skin weights and inverse bind matrices. Each skin must have up to 1024 distinct joints in the scene. Each vertex must have one four-slot JOINTS_0 / WEIGHTS_0 pair, no extra influence sets and weights summing to one within 0.0001. The joint world transforms multiplied by their inverse bind matrices must agree within 0.00001 per entry. This rejects a default non-bind pose. The common matrix maps the source positions once, including dequantization. Applying the mesh node transform again would double the transform on a skinned asset. Inspect the recorded maximum errors and matrix in `metadata.after.skins`.

**A bind study cannot validate playback.** The manifest records `playback: false` and labels compatible skins `neutral bind`. It applies no time samples, IK, custom shaders, procedural deformation, wind, groom simulation, corrective targets or gameplay controls. Use [capture QA](qa.md) for client animation and [portable motion](portable-motion.md) for joint and weight readback.

## Work two examples

From a checkout, build the [editable two-joint beacon](../tools/studio_beacon.gw.py). It has a flexible rubber stem, a rigid lamp and an authored sway clip. The local bind study inspected 2,784 triangles and skipped both the diagnostic and authored animations.

```sh
greenware build --program tools/studio_beacon.gw.py --out out/studio --no-pictures
greenware qa run --asset out/studio/studio_beacon/studio_beacon.glb --scene portrait --out out/beacon-study
```

For a separate external producer install the optional `runner` extra and run `python tools/studio_radio.py out/radio`. [The example](../tools/studio_radio.py) builds a 34-part radio using Trimesh, including an embedded tuning scale, then deliberately moves the knob and pointer 13 mm. It freezes the two files before rendering the reserved view. The frontal silhouette overlap in the tested build was 1.0, yet 5,338 pixels changed. The tuning knob was the largest affected owner from all three front angles. The reserved rear angle showed no visible change. Coverage from several directions matters even on a manufactured item. Expect slight differences in counts across drivers.

## Find the triangle behind a change

Run the radio example from a source checkout with the vision extra. Use the original GLBs and generated capture file to query other pixels later. No new renderer pass is needed.

```sh
python tools/studio_radio.py out/radio
greenware qa run --asset out/radio/offset.glb --reference out/radio/approved.glb --studio '{"picks":{"front":[[370,211],[392,313]]},"peaks":3}' --out out/radio/check
```

The same `studio` dictionary works with SDK and MCP `qa_run`. Open **Surface candidates** in the HTML review, or inspect `views.front.capture.metadata.surface_hits` in `qa.json`. The explicit pixel locations are zero-based [column, row] in the full camera image, before cropping. Use the active camera name, such as `front_left` or `saved-1`. A value of `peaks` from 0 to 8 adds spatially separated local maxima of absolute RGB channel differences in each requested view. The search ignores empty background on both sides. It can expose small lighting changes below the normal change threshold. No difference means no extra peaks. Up to 24 picks per view, including peaks, are accepted.

In a tested radio pair, the front pixel [411, 335] changed by 186 RGB codes. The paired picks went from socket node 28, material 2, triangle 207 to tuning knob node 29, material 9, triangle 195. Both meshes have no UVs. A manual sample at [370, 211] on the printed dial found material 7, face 1, UV (0.4987, 0.4985). The latter stayed fixed while the knob moved. Revisit the placement transform before changing paint. The rear camera had no residual peaks.

```python
from greenware.measure.studio_hits import pick_studio

folder = "out/radio/study/capture/captures.json"
for role, path in [("before", "approved"), ("after", "offset")]:
    samples = pick_studio(f"out/radio/{path}.glb", folder, "front",
                          [[411, 335], [370, 211]], side=role)
    print(role, samples)
```

Use the same GLB for both roles in a clay comparison. Supply a trusted, studio-generated manifest. The reader checks source SHA-256, primitive order, camera and ID map receipts to catch stale results. Old captures without these receipts need a fresh render. Replaying an existing manifest preserves recorded picks. New queries need the original GLB and the source capture directory.

The GPU owner ID selects a placed primitive. [Surface picking](surface-hits.md) searches that primitive at the center of the requested pixel, following the studio's back-face policy. The camera and asset turn together, so world coordinates are given in the original glTF Y-up frame, in metres. `node`, `mesh`, `primitive`, `material` and `triangle` are zero-based glTF indices. The triangle is local to that primitive. Barycentrics follow source corner order even for mirrored placement or flat normal expansion. `depth_m` is positive axial depth. `uv0` is unwrapped TEXCOORD_0 or null. Different roles can have different IDs, geometry and UVs at the same pixel.

**A candidate still requires inspection.** The owner map verifies which primitive is visible. It cannot independently validate CPU triangle depth within that primitive. Background, unresolved edges, clipping, an eye plane crossing the primitive or too many overlapping faces produce explicit statuses. Near-coplanar geometry and antialiasing can make a result ambiguous. Check another angle, relevant masks and independent depth before editing.

## Input limits

* Use one self-contained GLB 2.0 up to 64 MiB. Default-scene triangle lists, transforms, reflected winding, indexed and unindexed geometry, vertex colour and normal data are supported. Missing normals use flat shading. The limits are 256 placed primitives, one million vertices after flat expansion, one million triangles and 4096 scene nodes. Use a static export for unsupported geometry.
* Materials are opaque metallic-roughness with optional embedded JPEG or PNG base colour, metallic-roughness, normal and occlusion maps on untransformed UV0 with linear repeat and mipmaps. Texture dimensions are capped at 4096 per side and 32 megapixels in total. Normal maps need normals. Emissive factors and `KHR_materials_emissive_strength` are supported.
* `KHR_mesh_quantization` and `EXT_meshopt_compression` are supported within these limits. Meshopt needs Node and Greenware's verified local decoder archive. Only unfiltered and octahedral streams are accepted, with up to 64 MiB of expanded buffers and 8192 views. No installer or download runs on inspection.
* Resolve sparse accessors, morphs, alpha-tested or blended materials, instancing extensions, Draco, unsupported samplers and material extensions before review, or provide renderer captures. A missing or edge-on view with no resolved triangles fails the study. Validate inputs with the Khronos validator as well. Use [external modeling](external-modeling.md) when an editable Greenware conversion is needed.
