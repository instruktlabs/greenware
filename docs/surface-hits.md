# Find the surface under an image defect

A narrow stripe in a render might be a gap, an abrupt normal change or a dark texel. Record the exact posed vertices and triangles alongside the colour, linear eye depth and material ID. Trace the suspect pixels to the rest mesh before changing a texture or fitting a corrective.

For a standalone GLB, use [paired studio picks](studio.md#find-the-triangle-behind-a-change). Supply `studio={"peaks": 3}` to `qa_run` for automatic pixel candidates from each side. Use `pick_studio` with the original GLB and recorded camera to inspect a particular pixel later. For a posed engine capture follow the steps below.

## From review pixels to an editable chart

```python
import numpy as np
from greenware.measure.picking import pick_surface

# camera_points are the posed vertices in a camera looking down -Z.
# The lens projects the top of the image to NDC +1.
ndc = clip[:, :2] / clip[:, 3:4]
screen = np.column_stack((
    (1 + ndc[:, 0]) * width * .5,
    (1 - ndc[:, 1]) * height * .5,
    -camera_points[:, 2],
))
y, x = np.nonzero(review_mask)
hit = pick_surface(screen, triangles, np.column_stack((x, y)) + .5)
# Reject occluded regions and cutouts using an independently rendered ID
# and depth pass with the same raster size and calibration.
use = hit.covered & (material_id[y, x] == target_id)
use &= np.abs(hit.depth - linear_depth[y, x]) < depth_tolerance
faces = hit.triangle[use]
chart = hit.interpolate(uv)[use]
rest_points = hit.interpolate(bind)[use]
bones = hit.interpolate(dense_joint_weights)[use]
```

Choose the depth tolerance in the same units as the eye-space positions. Do not use Euclidean distance to the camera or hardware depth values. For orthographic cameras, pass `perspective=False`. A hit uses the nearest positive surface and perspective-correct barycentrics. If two surfaces have identical depth, the first input face wins. A miss has triangle −1 and infinite depth. Keep a map to authoring face IDs whenever a renderer reorders triangles. Convert sparse per-vertex skin weights to the same ordered columns before interpolation. A joint index is categorical.

The helper assumes opaque, two-sided geometry in front of the camera. Clip first when geometry crosses the eye plane. Include the exact pose, view, transforms and shader deformation when possible. A transparent canopy, a skinned eyelid, an omitted accessory, a smooth normal map and an antialiased edge can each disagree with a CPU hit. Where local captures omit geometry, label the result a candidate. Verify the proposed edit in motion and from a withheld camera.

## Diffuse a field along connected surfaces

Install the optional `runner` extra for SciPy. Diffuse a measured scalar (for example a local wear estimate), a vector residual, or the components of a shading normal on the original connectivity.

```python
from greenware.measure.diffusion import diffuse_field

# For positions in metres, .002 requests a 2 mm nominal smoothing scale.
average = diffuse_field(vertices, faces, unit_normals, sigma=.002, steps=4)
coherence = np.linalg.norm(average, axis=1)
guide = unit_normals.copy()
usable = coherence > .5
guide[usable] = average[usable] / coherence[usable, None]
```

This uses a mass-weighted sparse heat solve with nonnegative conductances. Disconnected layers can occupy exactly the same position without exchanging signal. Duplicated vertices at an unwrap seam are also disconnected. Weld meaningful seams before filtering. Split sharp material barriers, preserve the unfiltered field and inspect places where normals cancel. The diffusion radius is approximate on irregular or folded geometry. This is a field filter with no lighting model.

For a repair pass, preserve material-rich and high-frequency views, [check the silhouette and temporal response](qa.md), then [fit a bounded proposal](refine.md) on development views. Record the affected faces and maximum change in original units, even when the screen-space error drops to zero.

## Turn sparse hits into a reversible edit

Install `greenware[skin,runner]` for libigl and SciPy. Keep a small set of reliable handles from the preceding example. Supply rest-space translations in the units of the mesh. For a model in metres the example below pushes each selected handle 2 mm along the surface normal. Use normalized bind normals and avoid points on a crease.

```python
from greenware.measure.patch import PatchSamples
from greenware.measure.sculpt import edit_surface

handles = PatchSamples(hit.vertices[use], hit.weights[use], hit.covered[use])
n = handles.interpolate(bind_normals)
n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
proposal = edit_surface(
    bind, triangles, handles, .002 * n,
    radius=.016, strength=64, pinned=rigid_vertex_mask,
)
peak = np.linalg.norm(proposal.displacement, axis=1).max()
residual = np.linalg.norm(proposal.residuals, axis=1)
assert np.array_equal(proposal.positions[rigid_vertex_mask], bind[rigid_vertex_mask])
```

For a 3D point selected in another editor, `nearest_samples(bind, triangles, points, max_distance=.002)` returns handles on the nearest triangles up to a 2 mm gap. Restrict the triangle list to the intended shell. The closest sheet may be on the opposite side of thin fabric. A hit from the original pose can transfer directly via vertex indices and weights while topology stays fixed. A screen displacement alone leaves depth ambiguous. Pass calibrated local projection rows as `directions` and offsets in the same units, or combine views as in the [upholstery example](sculpt-example.md).

The solver trades handle error against displacement, slope and curvature using a sparse cotangent operator and lumped area. Radius sets the length scale of the falloff along connected triangles. A larger strength prioritizes hitting the requested targets. Pin a boundary to isolate a patch. Preserve the original mesh, edit controls and measurements. Inspect the deformed normals, contacts, triangle areas and intersections. A low residual can accompany a folded surface. Rebuild derived normals and texture maps, render an unused view and run motion checks on affected poses.

## Measure exposure inside a recess

Install `greenware[skin]` for libigl. Compare a groove with an exposed point using the same radius, offset and direction set. Inputs below are in metres.

```python
import numpy as np
from greenware.measure.exposure import exposure

# A plate covers the first upward-facing sample.
lid = [[-.01, -.01, .002], [.01, -.01, .002],
       [.01, .01, .002], [-.01, .01, .002]]
test = exposure(lid, [[0, 1, 2], [0, 2, 3]],
                sites=[[0., 0., 0.], [.04, 0., 0.]],
                normals=[[0., 0., 1.], [0., 0., 1.]],
                radius=.016, bias=.00003, samples=1024)
assert test.visibility[0] < .15 and test.visibility[1] == 1.
assert np.isinf(test.clearance[1])
```

`visibility` estimates the cosine-weighted open fraction. `bent` points toward the weighted open directions. `clearance` gives the nearest sampled hit within the radius. Light directions are deterministic over the full sphere, with only the outward half contributing. Rays start a small distance along each normal. Repeat at a finer sample count if a thin edge changes the result. The fade extends from half radius to full radius. The estimate depends on the geometry, winding of supplied normals, offset and sampling radius. Transparent cutouts, cloth thickness and moving occluders need explicit treatment. A visibility bake can guide light transport on a stable recess. Check direct and indirect lighting separately to avoid applying occlusion twice.

## Follow a seam across a render

For paired images and replay sequences, [add feature guides to the capture manifest](qa.md#follow-a-line-across-matched-images). The CLI, SDK and MCP return split summaries and save local overlays with support masks, signed motion, centered residuals and candidate ID samples.

A single hit will miss a kink that appears a few pixels to either side. With the `vision` extra, follow an ordered guide across a scalar image. For example, look for a dark seam on a light cushion. Sample both renders at the same resolution and background.

```python
from PIL import Image
import numpy as np
from greenware.measure.trace import trace_feature

# A horizontal guide in the middle of a pair of opaque 512 x 512 renders.
x = np.arange(105., 403., 2.)
guide = np.column_stack((x, 250 + .0006 * (x - 256)**2))

def seam(path):
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"))
    return trace_feature(gray, guide, direction=(0, 1), feature="valley",
                         width=3.5, radius=16)

a, b = seam("approved.png"), seam("trial.png")
ok = (~a.clipped & ~b.clipped & (a.contrast > .06) & (b.contrast > .06))
if np.any(ok):
    shift = b.offset[ok] - a.offset[ok]
    print("visible fraction", ok.mean(), "median shift down", np.median(shift),
          "shape error in pixels", np.abs(shift - np.median(shift)).mean())
```

Substitute `ridge` for a bright line, `rise` for dark to light or `fall` for light to dark. The probes sit `width` pixels on either side of the tracked position. Positive offset follows the given direction. Omit it to measure along the local normal (−dy, dx) of an evenly sampled guide. `contrast` estimates the signed response in normalized luminance units. The display-space threshold above is illustrative. Compare only like encodings. Pass scalar linear floats in [0, 1] for a linear-light test.

The global search charges for large jumps between successive offsets and distance from the guide. The local subpixel fit shares fractional changes across gaps. A plausible path through a low-contrast patch can be entirely interpolated. Report the available fraction and signed shift alongside any centered shape error. Check other views and move the light before attributing a luminance edge to geometry.

Use `b.xy[ok] + 0.5` for a playback projection whose origin is the upper left **corner** of the first pixel, or `b.xy[ok]` if the first pixel's **centre** is already at (0, 0). Resolve visible triangles with `pick_surface` before mapping the offsets back to a mesh.

### Compare the finish on either side of a curved seam

A seam can stay in place but pick up an unwanted dark halo. Use `sample_strip` to compare the cross sections along a curve. This works for scalar data, RGB and RGBA. For instance, continue the paint example above with the two traced lines and the shared confidence mask. Reversing the guide also reverses its default normal. Use an explicit vector to keep the positive direction fixed.

```python
from greenware.measure.trace import sample_strip

def band(path, trace):
    with Image.open(path) as image:
        rgba = np.asarray(image.convert("RGBA"))
    result = sample_strip(rgba[..., :3], trace.xy, np.arange(-8, 9, .5),
                          mask=rgba[..., 3] == 255, direction=(0, 1))
    return result

baseline, trial = band("approved.png", a), band("trial.png", b)
both = ok[:, None] & baseline.valid & trial.valid
counts = both.sum(axis=0)
if np.any(counts):
    error = np.abs(trial.values - baseline.values).mean(axis=-1)
    per_column = np.where(both, error, 0).sum(axis=0) / np.maximum(1, counts)
    print("per-offset RGB error with support", per_column[counts > 0],
          counts[counts > 0])
```

Rows follow the supplied guide points. Columns follow the given signed pixel offsets. `xy` holds image coordinates for every sample. Bytes become floats from 0 to 1, floating depth and other fields retain their units. Invalid samples are NaN. The mask must include the full bilinear footprint. Cross sections can overlap on a tight bend. Work at matched scale and compare both position and profile since aligning each sample to a traced edge removes most of its positional error.
