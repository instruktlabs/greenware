# Edit a surface from a place you picked

Experimental: names and results may change between releases.

Use this when a review picture shows a dent, a dark spot or a gap and you want the exact place on the mesh behind it.
The helpers work on arrays, so take them from `greenware.read(bundle)`, or make them before `mesh()`. A build calls
none of them. Lengths are metres here, and any unit works if you keep to one.

| Helper | Needs |
| --- | --- |
| `measure.picking.pick_surface` | the plain install |
| `measure.sculpt.nearest_samples`, `measure.sculpt.edit_surface`, `measure.exposure.exposure` | the `skin` extra |
| `measure.diffusion.diffuse_field` | the `runner` extra |

Without the extra, a helper stops with `MISSING_PACKAGE` and gives the command that installs it.

## Find the triangle behind a pixel

`pick_surface` takes each vertex as the camera sees it: x and y in pixels, and the depth ahead of the camera.
`greenware.view.camera.project` gives these for a view that `picture` saved in its `.cameras.json` file.

```python
import numpy as np
import greenware
from greenware.measure.picking import pick_surface
from greenware.view.camera import project

pad = greenware.draw(greenware.box(.4, .4, .1, radius=.03))
view = {"eye": [.5, -.9, .6], "target": [0, 0, 0], "up": [0, 0, 1], "fov_deg": 40., "size": [640, 480]}

seen = np.array([project(view, p) for p in pad.positions])
hit = pick_surface(seen, pad.indices, [[320.5, 240.5], [5.5, 5.5]])
print(hit.covered)                         # the second pixel shows the background
print(hit.triangle[0], hit.depth[0])       # the row in pad.indices, and metres ahead of the camera
print(hit.interpolate(pad.positions)[0])   # the place itself
print(hit.interpolate(pad.uv0)[0])         # its texture coordinate
```

Pixel centres are at a half: column 320, row 240 is `(320.5, 240.5)`. For an orthographic view pass
`perspective=False`. In a posed picture, project the posed vertices. The hit then holds for the rest pose too, since
it names vertices and weights. For several parts, stack their arrays and keep each part's first triangle row.

The answer knows only the triangles you pass. A part you left out, a cutout in a texture or an outline moved by a
shader is not in it. Check the hit from a second view before you change anything.

## Pull the surface there

A drawn mesh repeats its vertices along hard edges and UV seams, and those copies are not joined. Weld them first, or
the surface opens where they meet.

```python
from greenware.measure.sculpt import edit_surface, nearest_samples

points, copy_of = np.unique(pad.positions.round(7), axis=0, return_inverse=True)
faces = copy_of.reshape(-1)[pad.indices]
faces = faces[(faces != np.roll(faces, 1, axis=1)).all(axis=1)]     # a triangle the weld closed up

handle = nearest_samples(points, faces, [[.05, .02, .05]], max_distance=.002)
edit = edit_surface(points, faces, handle, [[0, 0, -.006]], radius=.04, strength=2000,
                    pinned=points[:, 2] < 0)
print("still missing", edit.residuals[0], "largest move", np.linalg.norm(edit.displacement, axis=1).max())
assert np.array_equal(edit.positions[points[:, 2] < 0], points[points[:, 2] < 0])

moved = pad.positions + edit.displacement[copy_of.reshape(-1)]      # back on the mesh with its seams and UVs
```

- `radius` is how far the pull reaches along the surface. It fades, so pin what must not move at all.
- `strength` decides how closely the handles are met. `residuals` says what is still missing.
- A handle on a thin sheet can land on its far side. Pass only the triangles of the side you mean.
- Compute the normals again. Then look for folds and for parts that now touch.

`pick_surface` gives handles as well. Keep the covered ones:
`PatchSamples(hit.vertices[hit.covered], hit.weights[hit.covered], hit.covered[hit.covered])`.

### When you only know where it should appear

One picture tells you two of the three directions. With `directions`, give the two you know from each view. For a
camera with unit axes `right`, `down` and `ahead`, a focal length of `f` pixels and a handle at depth `z`, the handle
now at pixel `(x, y)` from the picture's centre appears at `(X, Y)` when

```text
(right - X / f * ahead) . move = (X - x) * z / f
(down  - Y / f * ahead) . move = (Y - y) * z / f
```

Divide each row, and its right side, by the row's length. List the same handle once per view. Two views well apart fix
the depth, which one view leaves open.

## Blur values along the surface

`diffuse_field` smooths one number, or a row of numbers, per vertex. Layers that lie on each other do not mix, which a
blur through space or in the texture would do.

```python
from greenware.measure.diffusion import diffuse_field

wear = (points[:, 0] > .19).astype(float)
soft = diffuse_field(points, faces, wear, sigma=.01)
print(wear.max(), soft.max(), soft.min())
```

`sigma` is the blur's standard deviation as a length. To blur directions, blur their three components and make them
unit length again, and leave out places where the blurred length falls near zero: there they disagree.

## Measure how open a recess is

`exposure` casts rays from places on the surface. Use it to compare the bottom of a groove with the face beside it.

```python
from greenware.measure.exposure import exposure

lid = [[-.01, -.01, .002], [.01, -.01, .002], [.01, .01, .002], [-.01, .01, .002]]
got = exposure(lid, [[0, 1, 2], [0, 2, 3]], sites=[[0, 0, 0], [.04, 0, 0]], normals=[[0, 0, 1], [0, 0, 1]],
               radius=.016, bias=.00003, samples=1024)
print(got.visibility)   # under the lid almost nothing is open, beside it everything is
```

Compare places only at the same `radius`, `bias` and `samples`, and repeat with more samples if a thin edge matters.
For a texture's occlusion, keep in mind that the engine adds its own on top.

To carry a detail between meshes or mend thin and folded triangles, see [Repair a patch of a mesh](surface-patches.md).
