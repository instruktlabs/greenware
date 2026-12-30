# Transfer measured detail onto an existing UV chart

Use an approved label, textile weave or bark sample to add local detail to a surface. Work offline on copies. Use two maps so the existing material and the source image may have different coordinate systems. The first takes bind UVs to rendered pixels. The second takes rendered pixels to source pixels. Sampling in this direction avoids forward splat holes.

Install `greenware[vision]` for OpenCV sampling. The robust thin plate spline fit itself requires NumPy only. For an offset, rotation and uniform scale alone, try [similarity fitting](landmarks.md).

## Try a synthetic textile patch

```python
import numpy as np
from greenware.measure.transfer import fit_tps, transfer_texture

y, x = np.indices((128, 128))
weave = ((x//5 + y//5) % 2 * 80 + 80).astype(np.uint8)
uv = np.stack(np.meshgrid(*[np.linspace(.1, .9, 6)]*2), axis=-1).reshape(-1, 2)
render = uv*[210, 190]+[35, 16]
source = uv*127
source[:, 0] += 4*np.sin(np.pi*uv[:, 1])
confidence = np.ones(len(uv))
confidence[7] = .3
a = fit_tps(uv, render)
b = fit_tps(render, source, confidence=confidence)
island = (x-64)**2 + (y-64)**2 < 46**2
result = transfer_texture(weave, (128, 128), a, b, uv_mask=island)
base = np.full_like(weave, 128)
blended = base + result.confidence*(result.image.astype(float)-base)
print(result.diagnostics)
```

## Apply to measured input

1. Use one visible, non-overlapping chart at a time. Record **UV → game pixels** from the mesh and matched **game pixels → source pixels** from stable landmarks. Each fit accepts its own N × 2 arrays with 3 to 2048 non-collinear supported pairs and optional N confidences from 0 to 1. Use zero for hidden or rejected pairs. Distribute anchors throughout the patch. Reserve independent anchors for checking `fit.project(points)`.
2. Fit with `smoothing=.001, iterations=4` initially. Coordinates use a shared RMS length within each space, so smoothing is dimensionless. Increase smoothing for a stiffer map. The fit uses a robust affine initialization and leave-one-out reweighting when enough points exist. Three points define only an affine map. `iterations=1` disables robust updates. Check `.residuals` (projected minus measured) and `.weights`. Dense solves scale cubically in anchor count. Subsample dense meshes by area before fitting.
3. Sample at texel centres with size (width, height). By default UV (0, 0) is the top left. Set `v_flip=True` for a bottom-left chart convention. Image coordinates use integer pixel centres. Input arrays can be grayscale, RGB or RGBA in uint8, uint16, float32 or float64. Supply `source_mask` to exclude unapproved regions, highlights or occluders. Alpha is an ordinary data channel. Pass it explicitly as a mask when appropriate. Both masks are H × W Boolean, float [0, 1] or uint8 [0, 255]. Source masking uses normalized interpolation to avoid colour bleeding. The `chunk` setting caps the number of texels per block and reduces automatically for large fits.
4. Check `.diagnostics` for residuals, out-of-frame samples and foldovers at both stages. The default `orientation=(1, 1)` expects positive Jacobian determinants. Use −1 for a known reversed map, independently of `v_flip`. Investigate local sign changes. A sampled determinant test cannot guarantee global injectivity.
5. Composite with `.confidence`, expanded to `[..., None]` for RGB. Output has zero confidence outside either reliable convex hull, beyond either support radius, at detected folds and outside the source. Support fades with distance from each trusted point. Override `uv_radius` in UV units and `screen_radius` in rendered pixels. Both default to three median nearest-neighbour spacings. Convex hulls cannot identify holes or seams. Keep the explicit island mask and feather boundaries where needed.

Confidence is a blending heuristic. Retain the base map where evidence is weak. This process does not remove illumination, infer hidden textures or preserve tangent-space normals under rotation. Use de-lit measurements, work in the appropriate colour space and verify [matched views](vision.md) under another camera and light.

## Remove measured lighting before compositing

With calibrated light sweeps, try [robust diffuse fusion](delight.md). The CPU-only `tools/delight_tin.py` study reprojects a painted label with OpenCV. It tests the recovered albedo and sharpness under a pair of reserved cameras and lamps.

## Combine independent camera views

The runner extra provides SciPy for spatial lookup. Use one bind chart for every view. Each view supplies projected points in pixel XY plus **positive linear camera depth**, and one cosine between the camera direction and outward normal per point. A horizon or grazing sample carries little evidence. Keep samples on the occluding surface in the test, even if that surface will never contribute pigment.

```python
from greenware.measure.projection_support import camera_support, projection_weights

support = []
for uv, projected, facing, sample in views:
    visible = camera_support(uv, projected, facing, (width, height),
                             radius_px=2., depth_slack=.003, uv_radius=.02)
    support.append(sample.confidence * visible)
confidence = np.stack(support)
weights = projection_weights(confidence, sharpness=1.6)
alpha = confidence.max(axis=0)[..., None]
blend = (np.stack(linear_rgb) * weights[..., None]).sum(axis=0)
result = base_rgb * (1-alpha) + blend * alpha
```

The example uses a 3 mm depth allowance on metre data. Calibrate radii to the projected sample spacing, object scale and chart density. V grows down. For separate sheets or overlapping UVs, supply an island mask and resolve hidden layers with rendered IDs or a full depth pass. Point samples can miss a thin occluder. Keep a view with no support at zero. The weights describe the **relative** share of each source. Multiplying by absolute confidence avoids replacing a good base texel with a single poor sample. For high-frequency detail, try a larger sharpness, then inspect grazing angles for doubled edges. Check a fresh camera and alternate lighting before adopting the result.

## Keep a small feature in place

A good overall fit can still put a buttonhole, a paint chip or a freckle in three different places. Record one shared UV position on the surface. Measure the corresponding pixel centre in each view where it is actually visible. Apply the following operation to each camera grid before sampling colour or tuning the sharpness.

```python
import numpy as np
from greenware.measure.projection_support import pin_projection

# Synthetic 64 by 48 projection into a 640 by 480 source image.
j, i = np.mgrid[:48, :64]
field = np.stack(((i + .5) * 10 - .5, (j + .5) * 10 - .5), axis=-1)
pins = np.array([[.54, .63]])       # u, v in a top-left chart
measured = np.array([[350., 299.]]) # x, y in this source
corrected, prior, bound = pin_projection(field, pins, measured, radius_px=65.)
assert bound < 1
assert np.allclose(prior, pins * [640, 480] - .5)
```

The input is an H × W × 2 field of source pixel coordinates at texel centres. Pins can fall between samples within the centre grid. The function jointly solves the bilinearly sampled constraints. It limits the correction to a compact radius in **source pixels** and rejects ill-conditioned pins or a displacement slope bound of 1 or greater. Revisit large offsets or register the surface again when the correction is refused.

Recompute image bounds and the source mask at corrected coordinates. Never use a pin as evidence that an occluded surface became visible. Keep hidden texels at zero confidence. Check the orientation of the resampled cells and the bilinear pin error again after quantization. The slope bound applies to the continuous offset and cannot repair existing chart foldovers. Inspect at least one independent view and a motion sweep with the feature fixed to the surface.
