# Ribbons, leaves and hair cards along a path

`ribbon()` grows one straight or evenly bent blade. For a strip that follows a path of your own, such as a hair card, a long
leaf or a stripe of trim, give the path to `geom.ribbon_guide`. Paths can come from NumPy or from curves shaped in Blender.

## Sweep a strip

```python
import numpy as np
from greenware import geom, mesh

t = np.linspace(0, 1, 60)
path = np.column_stack((.2 * t**2, 0 * t, .2 * t * (1.8 - t)))  # up, then over to the right
path = geom.resample_guide(path, 24)
s = np.linspace(0, 1, len(path))
points, faces, uv = geom.ribbon_guide(path, (0, -1, 0), half_width=.002 + .012 * np.sin(np.pi * s), twist=.4 * s)
leaf = mesh(points, faces, uv0=uv, two_sided=True)
```

- **Path.** Points in metres, root first. `resample_guide` spaces them evenly by distance and drops repeated ones.
- **Normal.** The way the strip faces at the root. It follows the path's bends from there without turning about it.
- **Width.** `half_width` is the distance from the path to each edge. Keep the tip a little above 0.
- **Twist.** Radians away from that facing, right-handed about the path. It is each point's own angle, not a running sum.
- **UVs.** U runs across the strip and V from root to tip by distance.

N points make 2(N − 1) triangles, so use fewer for a far level. A strip wider than its bend folds over itself. That is
refused with the two points it lies between.

The [potted plant](../tools/guide_plant.gw.py) grows 31 leaves this way. Build it from a checkout:

```sh
greenware build --program tools/guide_plant.gw.py
```

For hair, start each card just inside the scalp and point its normal away from the head. Then turn the head and look at the
temples, ears and crown.

[Lashes, brows, hair and fine marks](lashes-and-hair.md) covers layers of cards, bare scalp, long hair on a turning head
and lashes that stay on a moving lid.

## Shape the paths in Blender

The [bridge](../tools/blender_guides.py) turns named paths into Bézier curves and samples them again after you edit them. It
was tested with Blender 5.2. One Blender unit is one metre, +Z is up and the asset faces −Y, as in a program.

Save the paths as `controls.json`:

```json
{
  "blade": [[0, 0, 0], [0.01, 0, 0.10], [0.09, 0, 0.17], [0.19, 0.03, 0.14]],
  "stem": [[0, 0, 0], [0, 0, 0.08]]
}
```

Make the scene. `blender` is your Blender program, and the paths are relative to the checkout:

```sh
blender --background --factory-startup --python-exit-code 1 --python tools/blender_guides.py -- --controls controls.json --blend guides.blend --out before.json
```

Open `guides.blend`, move knots, handles or whole objects, and save it as `edited.blend`. For another guide, duplicate one and
rename it. Objects without the custom property `greenware_guide` are ignored, so a head or a pot can stay in the scene. Then
export:

```sh
blender --background edited.blend --python-exit-code 1 --python tools/blender_guides.py -- --out edited.json
```

Open only scenes you trust, since a `.blend` can hold scripts. A failed export leaves the last JSON as it was. Give the same
`--resolution` each time (12 samples between knots unless you say otherwise). Only the curve's shape is exported: bevels,
tilt, radius, animation and hair objects are not.

Read the paths in a script and paste the points you need into the program, or declare the JSON among its
[inputs](../src/greenware/guide/skills/greenware-author-asset/references/program-contract.md):

```py
guides = json.loads(Path("edited.json").read_text(encoding="utf-8"))
path = geom.resample_guide(guides["blade"], 32)
```

The samples are world positions. For a part placed on a bone, subtract the bone's place first.
