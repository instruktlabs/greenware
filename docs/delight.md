# Recover diffuse paint from calibrated light sweeps

Use a known lamp and a neutral reference, or render the same surface with white matte paint. Working in a shared [UV chart](transfer.md), represent a measurement as linear RGB = diffuse reflectance × white diffuse response + additive highlight. Keep the image, response, exposure and masks in the same coordinate system. This model works best for an opaque dielectric with a stable appearance. It cannot recover unknown illumination, hidden surfaces, normals or roughness from arbitrary photographs.

The installed [workshop](../examples/visual_qa/README.md) includes both paint demos. With `greenware[vision]`, run `greenware examples --copy example:visual_qa/seat --out programs`, review the copied sources and run `python programs/visual_qa/irradiance_tin.py out/light` from a fresh directory.

## Fit gain from measured patches

When a lamp model or white override is unavailable, `greenware.measure.irradiance.fit_irradiance` estimates the white diffuse response from **known** matte reflectance and normals. The NumPy fit is per lighting condition. Use separate fits when exposure, illumination or the reference frame changes. Convert normal maps out of tangent space before fitting. Normal directions and evaluation texels must share a coordinate frame.

```python
import numpy as np
from greenware.measure.irradiance import fit_irradiance
from greenware.measure.delight import fuse_diffuse

# Each shot has N calibration samples and H x W registered texels.
gains = []
for shot in shots:
    fit = fit_irradiance(shot.patch_normals, shot.patch_rgb, shot.patch_albedo,
                         confidence=shot.patch_visibility)
    h, w, _ = shot.normals.shape
    n = shot.normals.reshape(-1, 3)
    gains.append(fit.predict(n).reshape(h, w, 3))
    print(fit.diagnostics, np.percentile(fit.leverage(n), [50, 95]))
# Inspect fit and coverage first. Retain a mask for unsupported directions.
result = fuse_diffuse(np.stack([s.rgb for s in shots]), np.stack(gains),
                      confidence=np.stack([s.trusted for s in shots]))
```

Supply finite, nonzero N × 3 normals and nonnegative N × 3 linear RGB. The fitter normalizes each normal. Albedo can be an N × 3 array or one shared RGB triple, in [0, 1]. A gray card viewed under one normal gives the level at that direction. For angular variation, distribute patches over a sphere, curved sample or many known orientations. Mask contamination, occlusion and sharp specular reflections with zero `confidence` in the optional N-vector of weights in [0, 1]. Use valid placeholder normals for rejected or empty texels. A channel below `floor=.02` **in the albedo** excludes the row. A radiance channel at or above `clip=1.` does the same. Use `clip=None` only for unclipped HDR radiance.

The output is RGB gain including exposure and Lambertian normalization. Multiply by linear diffuse reflectance to predict outgoing radiance. Avoid multiplying again by a cosine or dividing by π. `fit.predict` accepts M × 3 normals and clamps negative predictions to zero. Directional extrapolation can still produce implausible bright values. Predictions and leverage build a basis for at most 32,768 query normals at a time.

### Understand the fit

- `degree=0` uses a constant. Degrees 1 and 2 use four and nine real spherical harmonic terms per color channel. For normalized coordinates the basis order is 1, x, y, z, xy, yz, 3z²−1, xz, x²−y², each scaled to unit root mean square on the sphere. Coefficients describe the **diffuse response**. Recovering the original environment map is generally impossible.
- Each channel minimizes a confidence-weighted squared error in linear radiance, divided by weighted squared albedo. `regularization=.001` penalizes the first band, four times as strongly for the quadratic band. The constant is free. Duplicating all samples or multiplying every confidence by a common positive factor leaves the penalty scale unchanged. Use `regularization=0` only for a full-rank design.
- The default six iterations apply bisquare weights shared by RGB to the largest absolute channel residual. The cutoff is four times the weighted median residual, with a floor of 1% of typical peak radiance and a numerical guard. Set `iterations=1` for ordinary weighted fitting. A majority of wrong patches or shadowed samples can bias every iteration. Remove known contamination first.
- Inspect `.weights` and `.residuals` (prediction minus measurement) in source order. Reported `rmse` uses the final weights. `eligible_p95` includes absolute channel errors on all initially eligible samples, including later outliers. Check rejection, clipping, effective sample count and the smallest per-channel rank. Rank deficiency or a design condition number above 30 sets `weak_coverage`. Even full rank can hide unobserved directions.
- `fit.leverage(n)` evaluates the largest RGB quadratic form of the inverse regularized, normalized design matrix divided by the number of terms. Uniform spherical sampling is near 1. Large values relative to accepted patches indicate extrapolation. Compare against your own withheld directions to choose support. This score measures the calibration geometry. It cannot validate normals, reveal unknown pigments or prove a confidence level.

Ratios from an assumed base color on an uncalibrated portrait or painted object are exploratory only. Persistent pigmentation correlated with orientation can become part of the estimated lighting. Nearby lights, moving shadows, subsurface scattering, specular glints and baked tone mapping violate the simple model. Check unseen angles and lamps, retain original paint where trust is low, and keep learned corrections separate from authored source.

### Reproduce the known-paint test

From the checkout with the vision extra, run `python tools/irradiance_tin.py out/known-paint` in a fresh destination. The [example](../tools/irradiance_tin.py) uses the same CPU renderer described below at 3× horizontal sampling. It discards the renderer's analytic light and highlight passes. Two narrow cream bands provide known paint under each of nine camera and lamp configurations. The central printed region is excluded during calibration. The two reserved cameras and lamps enter only after estimation. Black denotes excluded samples. New renders reuse authored geometry and roughness to isolate diffuse error.

| Method | Diffuse RMSE | New light 1 RMSE | New light 2 RMSE |
| --- | ---: | ---: | ---: |
| Facing-weighted RGB | .09518 | .05623 | .06998 |
| Fitted constant gain and least squares | .03708 | .02229 | .02820 |
| Fitted directional gain and least squares | .02445 | .01519 | .01898 |
| Fitted directional gain and robust fusion | .00836 | .00448 | .00566 |

The methods shared 99.64% of the reserved print area. All nine fits reported rank 5 of 9 because the cylinder samples have no vertical normal component. This worked on the same curved wall. A vertical normal pointing at the lid had leverage 729–792, so a lid would require separate calibration. These synthetic errors are specific to this surface and mask.

### Primary sources

Ramamoorthi and Hanrahan derive the low-order approximation in [An Efficient Representation for Irradiance Environment Maps](https://graphics.stanford.edu/papers/envmap/) and the limitations of inverse estimation in [On the Relationship Between Radiance and Irradiance](https://graphics.stanford.edu/papers/invlamb/). See also Basri and Jacobs, [Lambertian Reflectance and Linear Subspaces](https://doi.org/10.1109/TPAMI.2003.1177153). The fitting weights, numerical cutoffs and coverage checks above are implementation choices tested here.

## Reproduce a CPU study

From a source checkout with `greenware[vision]`, choose fresh output directories.

```sh
python tools/delight_tin.py out/tin
python tools/delight_tin.py out/tin-dense --density 3
```

Nine orthographic views of a procedurally painted cylindrical label use different directional lamp angles. Each lamp has a pair of gray calibration patches, shaded and face-on, to estimate ambient and key RGB. The analytic renderer uses Lambert diffuse, dielectric GGX, varying roughness, a moving cast shadow, sensor noise and eight-bit sRGB encoding. OpenCV maps the visible sensor footprint back onto a 240 × 144 chart. A coarsely quantized roughness pass approximates the additive highlight. The fit has no shadow mask.

`review.png` shows three sensor images, the authored roughness and the calibrated confidence map, followed by the UV estimates and two unseen camera and lamp combinations. Black cutouts in the estimates and relighting rows indicate excluded measurements. `report.json` gives the angles, valid area, per-method error, edge contrast and rejected observations. Use the linear NumPy maps with `common.png` for direct comparisons. The calibrated map also has a separate `confidence.npy` to use when compositing. Unsupported values in robust estimates are zeros.

One CPU run gave these linear RGB errors. Each row uses the same texels as its peers at that density. The two densities have different masks, with 95.83% and 99.90% shared coverage respectively. The higher-density run repeated the same two validation illuminations after observing low edge contrast in the first study. Neither validation image entered a fit.

| Horizontal samples | Method | Diffuse RMSE | Edge contrast retained | New light 1 RMSE | New light 2 RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| 1× | Facing-weighted RGB | .15375 | 41.7% | .07763 | .09509 |
| 1× | Calibrated least squares | .03354 | 72.1% | .01853 | .02336 |
| 1× | Robust diffuse | .02121 | 74.2% | .01074 | .01341 |
| 1× | Robust with estimated highlight | .01778 | 73.1% | .00741 | .00919 |
| 3× | Facing-weighted RGB | .15473 | 52.6% | .07913 | .09693 |
| 3× | Calibrated least squares | .03023 | 87.8% | .01774 | .02239 |
| 3× | Robust diffuse | .01438 | 91.7% | .00876 | .01096 |
| 3× | Robust with estimated highlight | .00735 | 90.8% | .00325 | .00405 |

The estimated highlight improved mean relighting error but slightly reduced contrast across strong horizontal differences. In the first run diffuse p95 absolute error rose from .0412 to .0499. Oversample across fine printed lines before reprojection. Check contour alignment, color errors and detail separately. This synthetic test uses known geometry and matching light models. Real material acceptance still requires independent images under moving lights.

## Use the SDK

Only NumPy is required for the fit. To prepare measurements use a renderer's visible surface IDs or [OpenCV registration](transfer.md) with explicit chart, source and occlusion masks. Linearize sRGB before filtering. Tone mapping, clipped highlights, auto white balance and unknown exposure can invalidate a calibration.

```python
import numpy as np
from greenware.measure.delight import fuse_diffuse

# A painted stripe, four known lighting levels and one unexpected shadow.
gain = np.broadcast_to(np.array([.35, .6, .8, .9])[:, None, None], (4, 12, 48))
base = np.full((12, 48, 3), .2)
paint = base.copy()
paint[:, 10:13] = [.72, .15, .05]
rgb = gain[..., None]*paint
rgb[0, :, :24] *= .3
coverage = np.ones_like(gain)
coverage[:, :, -2:] = 0
fit = fuse_diffuse(rgb, gain, confidence=coverage)
alpha = fit.confidence[..., None]
candidate = base*(1-alpha) + fit.albedo*alpha
assert np.allclose(candidate[:, -2:], base[:, -2:])
print(fit.diagnostics)
```

- Provide V × H × W × 3 nonnegative float RGB and matching white diffuse `gain` with one scalar per texel (V × H × W) or three channels. Include light color, exposure, cosine, diffuse normalization and any known occlusion in the gain. Provide optional `specular` in matching linear RGB units. Double-counting a highlight in both passes biases the estimate.
- Supply Boolean or float V × H × W `confidence` in [0, 1]. Use zero for hidden, clipped and untrusted samples and fill missing inputs with finite zeros. Reject clipped filter footprints **before** reprojection. Remaining values at or above `clip=1.` in any channel are rejected. Use `clip=None` for unclipped HDR. Responses below `floor=.08` in any channel are too dark for the default calibration.
- A confidence-weighted median seeds each channel. Reject a complete color observation when any channel differs by at least `tolerance=.04` reflectance units. A bisquare weight suppresses smaller deviations. Gain-squared weighting capped at unity favors well-lit observations. Require at least `min_views=3` inliers and a strict majority of eligible confidence. Multiple copies of the same exposure cannot establish independent evidence. Majority shadows, broad highlights or incorrect calibration can bias even a high-confidence estimate.
- Validate `.inliers`, `.residual` (weighted linear RGB RMS), `.diagnostics` and rejected regions before compositing. `.confidence` is a heuristic based on support and agreement. Ignore zero-confidence estimates, including their residuals. `chunk` bounds texels per block, with an automatic reduction for many views. Input arrays and output maps still consume memory. Use memory-mapped inputs or process individual charts for large jobs.
