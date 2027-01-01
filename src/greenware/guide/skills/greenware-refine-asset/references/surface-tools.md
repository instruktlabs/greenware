# Fix a surface from a place in a picture

Experimental: names and results may change between releases.

These helpers in `greenware.measure` change arrays, not bundles. Take the arrays from `greenware.read(bundle)` or from
your program before it calls `mesh()`, and put the change in the program. `discover("surface tools")` gives the
signatures, and `discover("figure families")` those of `region_bends`, `enclosed_volume` and `girth`. One that needs an
optional package says so and gives the install command.

| What you see | Use |
| --- | --- |
| A dent, a bump or a gap at a pixel | `picking.pick_surface`, then `sculpt.edit_surface` |
| A dark speck on a smooth area | `patch.normal_agreement`, which lists normals that point into the surface |
| A crease that should not be there | `patch.soften_folds` |
| A variant that may fold where the original does not | `bends.region_bends`, on both |
| A body that should weigh, or measure round the waist, what its numbers say | `proportions.enclosed_volume`, `proportions.girth` |
| Triangles that are nearly a line | `slivers.condition_slivers` |
| A detail that another mesh has | `patch.extract_patch`, `disk_chart`, `sample_chart` |
| A mask or offset with a hard border | `diffusion.diffuse_field` |
| Whether a groove is as open as the face beside it | `exposure.exposure` |

## From a pixel to the surface

Run this as a script of its own, not as an asset program. A view in `pictures/<name>.cameras.json` is what `project`
takes.

```
import json
from pathlib import Path

import numpy as np

import greenware
from greenware.measure.picking import pick_surface
from greenware.view.camera import project

view = json.loads(Path("out/lamp/pictures/before.cameras.json").read_text(encoding="utf-8"))["views"][0]
part = greenware.read("out/lamp").parts[0]
seen = np.array([project(view, p) for p in part.positions])
hit = pick_surface(seen, part.indices, [[320.5, 240.5]], perspective="fov_deg" in view)
print(hit.covered, hit.triangle, hit.interpolate(part.positions))
```

Give the pixel inside that view, not on the sheet: take the view's `rectangle` corner away first. `project` answers
None for a vertex behind the camera, so leave out the triangles that use one.

## Steps that save a second try

1. Look from a second view before you change anything. A shadow or a texture can look like a dent.
2. Weld vertices that are repeated along seams and hard edges, edit the welded mesh, and copy the moves back.
3. Pin what must not move: other parts' contact areas, sockets, open edges.
4. Read what is left. `edit_surface` gives `residuals`, `condition_slivers` gives `after` beside `requested`, and
   `sample_chart` marks a miss with `covered` False and NaN. A miss is not a zero.
5. Compute the normals again, rebuild, call `measure` on the bundle, and draw the same cameras to compare.
