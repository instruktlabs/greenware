# Editable guides for ribbons, leaves and hair

Draw an open centreline, shape it in Blender if useful, then sweep a UV strip in Greenware. Keep the editable source and the sampled paths separate. Geometry generation uses NumPy alone. Blender runs offline as an authoring step.

## Try the potted plant

From a checkout with the runner installed, run `greenware build --program tools/guide_plant.gw.py --out out/plant`. The [plant example](../tools/guide_plant.gw.py) grows 31 leaves from four families of guides and adds a pot. Each leaf gets a positive width profile, a small twist and a two-sided material. Change the guide heights to check the side silhouette, or reduce the number of stations for a distant level.

## Take a curve through Blender

The world origin is the asset origin. One Blender unit is one metre. X points right, Z up and the asset faces −Y. Keep the shelf, ground plane or scalp anchor at a known position. The [bridge](../tools/blender_guides.py) applies the object world matrix, including parent transforms, once. It does not recenter, interpret display units or convert to engine axes. For a part attached to a joint, author relative to that joint or apply its inverse world transform to the sampled points before attaching.

Save this as `controls.json` in a fresh scratch directory. Each key identifies one curve. The first point is the root and the last is the tip.

```json
{
  "blade": [[0, 0, 0], [0.01, 0, 0.10], [0.09, 0, 0.17], [0.19, 0.03, 0.14]],
  "stem": [[0, 0, 0], [0, 0, 0.08]]
}
```

In PowerShell set the executable and checkout locations, then run this in that directory. Blender 5.2 LTS was tested. Only open scenes you trust.

```powershell
$blender = "C:/Program Files/Blender Foundation/Blender 5.2/blender.exe"
$bridge = "C:/path/to/greenware/tools/blender_guides.py"
$background = @("--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1")
& $blender @background --python $bridge -- --controls controls.json --blend guides.blend --out before.json
if ($LASTEXITCODE) { throw "Guide creation failed" }
```

Open `guides.blend` in Blender. Move a knot or its handles in Edit Mode. Adjust the object transform in Object Mode if desired. Keep guide direction, object names and the `greenware_guide` custom property. Save a copy as `edited.blend`. To add a guide, duplicate a tagged object, give it a distinct name and replace its points. Untagged objects can serve as placement references.

```powershell
& $blender @background edited.blend --python $bridge -- --out edited.json
if ($LASTEXITCODE) { throw "Guide export failed" }
```

Use the same `--resolution` on each export. The default is 12 subdivisions per Bézier segment, adjustable from 2 to 128. Each segment contributes that many samples, plus one final point per curve. Knot positions, handles and transforms determine the sampled centreline. Sculpted hair objects, radius, spline tilt, bevel profiles and animation tracks are outside this format. Retain the scene for further edits. Feeding sampled points back as AUTO handles changes the curve.

## Sweep an exported curve

Run this in a local Python preparation script. Keep sampled arrays in the authoring program or supply them through its inputs. A standalone program can also generate the coordinates directly as in the plant example.

```python
import numpy as np
from greenware import geom, mesh
from greenware.geom.guides import read_guides

guides = read_guides("edited.json", samples=32)
blade = guides["blade"]
t = np.linspace(0, 1, len(blade))
p, faces, uv = geom.ribbon_guide(
    blade, (0, -1, 0), half_width=.001 + .018*np.sin(t*np.pi), twist=.4*t)
leaf = mesh(p, faces, uv0=uv, two_sided=True)
```

`read_guides` resamples each polyline by distance, skipping duplicate knots and preserving endpoints. To do the same for an array call `geom.resample_guide(points, count)`. Increase Blender resolution first if curvature is missing. Increasing station count alone cannot recover it.

The root normal defines the facing direction after projection across the tangent. Parallel transport carries that frame along the path. Widths are half widths in metres. Twist is an absolute offset in radians at each station. Both accept scalars or a value per station. Each station adds two vertices at U = 0 and 1. V goes from root to tip by distance. An N-station ribbon has 2(N−1) triangles. Inspect each bend from both sides for intersections, inverted edges and shading changes.

- **Hair cards.** Trace the part and outer silhouette first. Start each card at the scalp and keep its root normal pointing away from the head. Check the temples, ears and crown during head turns. Assign material, transparency, attachment and skin weights separately.
- **Leaves and cloth.** Use tapered width and gentle twist. Keep a small positive tip width. Check silhouettes at viewing distance and in motion.
- **Trim and rails.** For a flat stripe check its facing direction and clearance. For a solid tube, sweep a closed profile around the same sampled path.

## Failure and repeatability checks

The bridge refuses an existing destination scene, colliding names, empty or collapsed paths and tagged objects without one open Bézier spline. Bake or remove modifiers and shape keys first. Choose distinct input and output paths in existing directories. A successful export replaces the specified JSON. A failed validation leaves any previous output in place, so always check the exit code. In Greenware, smooth a reversing path, remove coincident stations or choose another normal if the initial direction is parallel to it.

To repeat the artist round trip on Windows, set `$env:GREENWARE_BLENDER = $blender` and run `python -m pytest tests/test_guides.py tests/test_blender_guides.py` from the checkout. The integration test saves, edits and reopens synthetic curves. It compares JSON bytes across unchanged exports, tests world transforms and confirms refusal paths preserve previous files. Pin Blender version and resolution for reproducible samples. For render comparisons see [visual checks](vision.md).
