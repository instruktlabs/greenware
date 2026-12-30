# Recover an upholstery dent from two views

The [seat program](../tools/seat.gw.py) makes a 430 mm round stool with a
woven cushion, inset stitching, rolled piping, bentwood rim, four splayed
legs and bronze fittings. The [local driver](../tools/fit_seat.py) uses two
calibrated sets of pixel matches to put a depression into the cushion while
protecting the rigid frame. It exports the result as a revisable Greenware
asset. A rear camera checks the result after the fit.

## Run it

With an installed `greenware[runner,skin,vision]` build, copy the [workshop](../examples/visual_qa/README.md) with `greenware examples --copy example:visual_qa/seat --out programs`. Review the sources and run `python programs/visual_qa/fit_seat.py out/seat` in a new workspace. Add `--geometry-only` for a CPU check.

From a checkout containing the local surface editor, use Python 3.11 or later
with the project's `runner`, `skin` and `vision` extras. The complete run uses
the [studio](studio.md), OpenCV and a working WebGPU adapter. The second
command below is an alternative for a geometry-only run. Choose a fresh
output directory each time.

```sh
uv run --extra runner --extra skin --extra vision python tools/fit_seat.py out/seat-proof
uv run --extra runner --extra skin python tools/fit_seat.py out/seat-mesh --geometry-only
```

In an already provisioned checkout, run `python tools/fit_seat.py out/seat-proof`
with the project environment active. All geometry, material maps, annotations
and camera poses are generated locally. No network service or external
model is used by the program. The output folder contains the following.

| Output | What to inspect |
| --- | --- |
| `comparison.png` | Full stool, training handles, reserved view and matched difference crops |
| `qa-start/index.html`, `qa-result/index.html` | Interactive studio review against the same reference |
| `original/seat/seat.glb`, `reference/seat/seat.glb`, `fitted/seat/seat.glb` | Three exported meshes with the original UVs |
| `observations.json` | Two pinhole cameras and the pixel pairs consumed by the solver |
| `edit.json` | Integer micrometre edits for the original top panel in vertex order |
| `metrics.json` | Geometry, camera and validation results with SHA-256 of each GLB |

The geometry-only command skips pictures, studio captures and image metrics.
To repeat just the corrected build in another directory, run this Python
from the checkout with the same author program.

```python
import json
from pathlib import Path

import greenware

params = json.loads(Path("out/seat-proof/edit.json").read_text(encoding="utf8"))
greenware.build(program="tools/seat.gw.py", params=params, out="out/rebuilt-seat", pictures=False)
```

## How the two views constrain the edit

1. Build and reopen a blank and a dented reference. The source and reference
   share topology. For this synthetic example, follow the **same material point**
   from the original to the reference on a 27 px grid in each view. Use
   [pick_surface](../src/greenware/measure/picking.py) on the visible
   triangles, remove misses and near-edge hits, check visibility again on
   the reference and round target pixels to pixel centres. The annotations
   hold no target depths or 3D edits. Real photographs require calibrated
   cameras and reliable point matches from a person or tracker.
2. Reopen those annotations and pick the original triangles again. Each
   handle lands inside a triangle with three nonzero barycentric weights.
   A target pixel constrains the handle to a ray. In a camera with unit
   right, down and forward axes, focal length `f` in pixels and original
   point depth `z` in metres, the two exact linear equations are

   ```text
   (right − u × forward) · displacement = (targetX − sourceX) × z / f
   (down  − v × forward) · displacement = (targetY − sourceY) × z / f
   ```

   Here `u` and `v` are target coordinates relative to the image centre
   divided by `f`. Normalize each row and divide its right-hand side by the
   same length. This leaves the unknowns and residuals in metres.
3. Feed both cameras into [edit_surface](../src/greenware/measure/sculpt.py)
   as one set of measurements with `directions` shaped `(236, 2, 3)` and
   `offsets` shaped `(236, 2)`. A 44 mm regularization radius and strength
   192 let nearby handles constrain one another. Pin the border at 168 mm
   radius, the rolled side and underside. Other parts stay out of the solve.
4. Round the correction to integer micrometres and rebuild the original
   panel so Greenware regenerates normals. Read back the actual GLB through
   `greenware.read`. Check unchanged indices and UVs, rigid positions and
   normals, pinned positions, positive triangle orientation on the top
   chart and clearance over the base. The single-valued top chart avoids
   folds on this example. It does not certify general collision clearance.
5. Evaluate fresh material points on a 6 px grid in a third camera.
   The studio replays the numeric cameras, checks the training pixels
   against primitive IDs, and measures the rendered result. The original
   saved-lens receipt assigns every view to training. Each `split.json`
   preserves that receipt separately and assigns camera three to holdout
   for the corresponding review.

## Observed results

A local run used Python 3.13, NumPy 2.5.5, SciPy 1.18.1, libigl 2.6.3,
OpenCV 5.1 and Vulkan on a GeForce RTX 3070. The training cameras supplied
115 pixels on the left and 121 on the right. Either single view leaves
substantial ambiguity along the viewing ray. Separate fits under the same
parameters gave 4.16 mm and 4.50 mm RMS over the movable vertices before
rounding. The paired fit was materially closer.

| Measurement | Blank | Fitted |
| --- | ---: | ---: |
| 3D RMS over 1,405 free vertices | 7.333 mm | 0.326 mm |
| Largest vertex error | 34.792 mm | 1.756 mm |
| Reprojection RMS over 2,755 reserved samples | 8.418 px | 0.433 px |
| RGB RMS over reference cushion pixels | 4.72 | 1.72 |
| Pixels differing by over 12 of 255 in any channel | 12,710 | 574 |

There were no newly occluded evaluation samples. All 2,029 pinned cushion
vertices and 16,216 rigid vertices stayed fixed. The maximum discrepancy
between the fitted GLB and the floating-point solution was 0.00084 mm or
less. The deepest target displacement was 34.79 mm and the fit reached
33.14 mm, leaving the centre slightly shallow. Across the cushion, the minimum
ratio of fitted triangle area to original triangle area was 83.2%.

Image metrics use 208,698 reference-owned pixels from the 720 × 720 rear
camera in one studio environment. Each pair shares a lens and clipping
planes. The union of the two compared bounds can change the clip range
between pairs, and the two renders of the same reference differed by
0.44 RMS levels across the frame. Hardware and filtering may affect these
counts. The default QA report uses a different threshold and the whole
object union. It reported 5,491 then 63 changed pixels in 242,488. Compare
those figures separately from the cushion-only 12-level test.

The geometry-only repeat produced byte-identical GLBs for all three meshes.
Replaying `edit.json` reproduced the fitted GLB exactly. All three passed
the local Khronos validator without errors or warnings. To run this extra
check from a checkout with the project's Node packages installed, use

```sh
node tools/validate-gltf.mjs out/seat-proof/original/seat/seat.glb out/seat-proof/reference/seat/seat.glb out/seat-proof/fitted/seat/seat.glb
```

The controlled experiment demonstrates local surface editing with
known correspondences. It does not estimate camera poses, recover a
hidden side or simulate cushion physics.
