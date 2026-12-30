# Register references with landmarks

Use shared anchors to align a label to a panel, recover cameras for a prop, or check a character against multiple views. These are offline authoring tools. You can label points by hand or use a detector you trust. No model, weights or network access are necessary for fitting.

## Try a two-camera box

Install `greenware[runner]` for SciPy. From a source checkout use `python -m pip install -e ".[runner]"`. Run this Python snippet in a fresh scratch directory. It projects eight wireframe corners into two images.

```python
from itertools import product
import numpy as np

template = np.array(list(product([-1., 1.], [-.5, .5], [-.25, .25])))
yaw = np.array([0., 45.])
x, y, z = template.T
xy = np.stack([np.column_stack((x*np.cos(a) - z*np.sin(a), -y))
               for a in np.deg2rad(yaw)]) * 90 + [240, 180]
np.savez("measurements.npz", template=template, xy=xy, yaw=yaw,
         sigma=np.ones((2, 8)), vertex=np.arange(8))
```

```sh
python -m greenware.measure.multiview measurements.npz fit.npz
```

Expect errors close to zero and scales of 90 pixels per template unit. The destination must be new. The CLI prints per-view counts and median and 90th percentile errors for included points. It accepts `--sigma-floor 1`, `--iterations 20` and `--regularization 1` by default. Use trusted numeric archives only. Python callers can use `greenware.measure.multiview.fit_archive(source, destination)` or call the solver directly.

```python
from greenware.measure.landmarks import Landmarks
from greenware.measure.multiview import register

views = [Landmarks(points, np.ones(8), np.arange(8)) for points in xy]
visible = np.ones((2, 8), bool)
visible[1, 0] = False  # reserve one measured corner for verification
fit = register(template, None, views, yaw=yaw, visible=visible)
print(fit.project(fit.vertices[0], 1), xy[1, 0])
```

## Prepare real observations

| Input | Shape | Convention |
|---|---|---|
| `template` | V × 3 | Local right, up, toward camera. For a front-facing Greenware asset convert these coordinates to (x, −z, y). |
| `vertex` | N | Unique zero-based integer template indices, same point order in every view. |
| `xy` | M × N × 2 | M views in image pixels, origin top left, x right, y down. |
| `sigma` | M × N | Nonnegative uncertainty in pixels. Larger values reduce influence. |
| `yaw` | M | Initial angles in degrees. Positive yaw reveals the +X side and turns the front toward image left. |
| `visible` | M × N | Optional Boolean mask. Exclude hidden or unreliable points. Use finite placeholders where unmeasured. |
| `basis` | K × V × 3 | Optional one-standard-deviation shape offsets in template units. Omit for a rigid fit. |

Use four or more visible, well-distributed points in each view. Avoid collinear projections. Check point correspondence on the actual topology, especially after remeshing. Keep expression, articulation and dimensions consistent between views. Prefer orthographic renders or a distant camera. This weak-perspective fit shares one shape across views and fits a rotation, uniform scale and translation to each. It cannot establish absolute size, hidden detail or accurate depth from a single view. Increase regularization to discourage large departures from an uncertain template.

The saved fit contains `coefficients`, `vertices`, `rotations`, `scales`, `translations` and `residuals` plus `vertex`, `visible`, `median_px` and `p90_px`. Residuals are projected minus measured pixels, including excluded points. Evaluate held-out measurements separately and ignore placeholders. Inspect a new angle, independent dimensions and [matched render comparisons](vision.md). For motion see [temporal checks](temporal.md).

## Align a texture or mask

Use corresponding points in two images of the same plane. The fit allows translation, in-plane rotation and uniform scale. It does not correct perspective, mirror, deform or generate missing pixels. Fit with NumPy alone. To resample, install `greenware[vision]`.

```python
import numpy as np
from greenware.measure.landmarks import Landmarks, similarity

ids = np.arange(4)
src = Landmarks([[0, 0], [99, 0], [99, 49], [0, 49]], np.ones(4), ids)
dst = Landmarks([[12, 9], [111, 9], [111, 58], [12, 58]], np.ones(4), ids)
alignment = similarity(src, dst)
print(alignment.matrix, alignment.residuals)
mask = np.full((50, 100), 255, np.uint8)
aligned = alignment.warp(mask, (128, 64), nearest=True)
```

The forward 2 × 3 matrix maps source to target pixels. Pass a Boolean `visible` vector retaining at least two distinct shared anchors. The robust fit accounts for uncertainty in both images. Use several spread-out anchors and check unused ones. `warp` takes grayscale, RGB or RGBA arrays, fills outside with zero, and defaults to linear interpolation. Use nearest sampling for IDs. Save an unaligned comparison as well so registration cannot conceal a shifted part.

For nonrigid source detail on a visible UV chart see [texture transfer](transfer.md).

## Optional local detector

For supported GLR v4 exports install `ai-edge-litert` in a compatible authoring environment with the vision extra. Provide a trusted local model and its matching metadata. Check rights, hashes and the template version separately. This adapter never downloads files. Keep private imagery, detector weights and fitted identities out of shared examples.

```python
from greenware.measure.landmarks import local_glr

predict = local_glr(model_path, metadata_path, threads=2)
observation = predict(rgb, (center_x, center_y, side_pixels))
```

Supply RGB uint8 pixels and an explicit square crop including context. Convert OpenCV BGR first. Regions beyond the image use black padding. The adapter expects one square RGB input and a default signature with a single landmark task, coordinates in model pixels and scalar variances. It maps predictions and uncertainty back to original pixels. Check visibility and vertex correspondence yourself before fitting.

## Refine a silhouette after registration

A painted contour often has no clear vertex correspondence. Fit an editable set of 3D displacement fields to the most exposed points along chosen image directions. This example recovers width and depth with two cameras, then checks the unseen diagonal with no further fitting. It requires the runner extra.

```python
from itertools import product
import numpy as np
from greenware.measure.silhouette import SilhouetteView, fit_silhouette

box = np.array(list(product([-1., 1.], [-.5, .5], [-.25, .25])))
width = box * [.2, 0., 0.]
depth = box * [0., 0., .1]
target = box + .3 * width - .5 * depth

def view(degrees):
    a = np.radians(degrees)
    camera = np.array([[90*np.cos(a), 0, -90*np.sin(a), 240],
                       [0, -90, 0, 180],
                       [0, 0, 0, 1]])
    uv = target @ camera[:2, :3].T + camera[:2, 3]
    return SilhouetteView(camera, uv, [[1, 0], [-1, 0]])

fit = fit_silhouette(box, [width, depth], [view(0), view(90)])
assert fit.converged and np.allclose(fit.weights, [.3, -.5])
test = view(45)
xy = fit.points @ test.camera[:2, :3].T + test.camera[:2, 3]
assert np.allclose(xy[:, 0].max(), test.outline[:, 0].max())
print(fit.weights, fit.indices)
```

For a perspective camera supply a 3 × 4 projection with positive depth. The first two rows divided by the third must give the outline's coordinate units, including crop and scale. Use the same convention for pixel centers. `SilhouetteView.vertices` limits support to a patch of vertex indices. Restrict the outline samples to that patch too. Use directions facing the visible side, and `confidence` per direction to omit occluders or reduce unreliable costs. The maximum projected dot product sees the convex extent. To fit a concave rim, isolate the rim first or measure the opening separately.

The objective sums confidence-weighted squared support errors plus `regularization * sum(weights**2)`. Keep bounds tight, check `fit.converged`, inspect the maximizing vertex IDs and compare `fit.before` with `fit.after` per camera. The solution can settle into a local minimum or trade depth for apparent scale. Inspect folds and intersections on the actual object and compare reserved views under new light. [Read individual surface samples](surface-hits.md) to tell an actual contour error from shadow, color or reflections.

## Recover a perspective camera and adjust a shared shape

A narrow object close to the lens can look wider than the same object photographed from farther away. Lock the lens and pose before changing width. Install `greenware[vision,runner]` for OpenCV and SciPy. Use corresponding **visible** marks away from the defect, with a useful spread in all three dimensions. The following two cameras see a frame and a small protruding part. The frame fixes each camera. Only the part can move.

```python
from itertools import product
import numpy as np
from greenware.measure.resection import fit_pinhole
from greenware.measure.projection_fit import fit_projections

frame = np.array(list(product([-1., 1.], [-.7, .7], [-.3, .3])))
part = np.array(list(product([-.23, .23], [-.12, .12], [.35, .47])))
model = np.vstack([frame, part])
basis = np.zeros((2, len(model), 3))
basis[0, 8:, 0] = .1
basis[1, 8:, 2] = .1
truth = model + .3 * basis[0] - .7 * basis[1]
lens = np.array([[962., 0, 516], [0, 962., 380], [0, 0, 1]])
rows, pixels = [], []
for degrees in (-27, 31, 54):
    angle = np.radians(degrees)
    c, s = np.cos(angle), np.sin(angle)
    view = np.array([[c, 0, s], [0, -1, 0], [s, 0, -c]])
    q = (truth @ view.T + [0, 0, 5]) @ lens.T
    uv = q[:, :2] / q[:, 2:]
    pose = fit_pinhole(frame, uv[:8], focal=962., principal=(516, 380))
    rows.extend([pose.matrix] * len(model))
    pixels.extend(uv)

# Hold out the last image for shape evaluation. Its frame still supplies pose.
train = np.repeat([1., 1., 0.], len(model))
fit = fit_projections(np.tile(model, (3, 1)), np.tile(basis, (1, 3, 1)),
                      rows, pixels, limits=1., confidence=train,
                      regularization=.001)
assert fit.converged and np.allclose(fit.coefficients, [.3, -.7], atol=1e-5)
assert np.max(np.abs(fit.residuals[train == 0])) < .001
```

The object must be right-handed. The returned camera axes are right, down and forward. Pass focal lengths in pixels, undistort observations first and subtract the crop origin from the principal point. A camera pose with the wrong focal length can have low residuals on a shallow object. When the lens is uncertain, repeat the fit across plausible focal lengths and compare silhouettes from the side. SQPnP initializes the camera. Robust radial refinement reduces single outliers, but swapped landmarks or a mislabeled side can still give an unusable fit.

The control solver uses the perspective derivative at each step, symmetric per-control limits and a quadratic cost for departing from zero. Each row can come from its own projected triangle. Use [surface hits](surface-hits.md) to carry per-vertex controls to those points. Zero confidence keeps a row for diagnostics. All rows must stay in front of their cameras throughout the allowed box. Recheck visibility, silhouettes, materials and mesh validity after applying a solution. A holdout of landmarks from a camera is weaker evidence than a new camera or an unseen pose.
