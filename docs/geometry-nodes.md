# Editable curve families and local deformation

Use Blender 5.2 LTS as an optional offline authoring step. The [graph builder](../tools/blender_fields.py)
makes three reusable Geometry Nodes assets. From the checkout, with Blender on PATH, give it a new output path.

```sh
blender -b --factory-startup --python-exit-code 1 --python tools/blender_fields.py -- fields.blend
blender -b --factory-startup --python-exit-code 1 --python tools/check_blender_fields.py
python -m pytest tests/test_fairing_mask.py
```

Append the node groups from the library or register the containing folder as a Blender asset library.
Save a working .blend before realizing geometry. Keep units in metres and apply object scale.

## Curves

Start with [editable guides](guides.md). On an open 3D curve, stack **Greenware guide family**
and **Greenware tapered sweep**. Use the family alone to produce child guides for another groom.
Each spline gets a deterministic disk of children. Strands includes the center spline. The root
remains fixed and spread grows toward the free end. Rotation winds the distribution along the spline.
Check tight bends for frame flips, penetrations and silhouette changes. The sweep resamples the path,
twists an elliptical profile and scales it by a quadratic taper. Tip ratio 1 makes a cable of
constant width. A flat profile suits petals or clumps. Ends remain open. For thin geometry, check
both sides in the target material. No UV atlas or collision solver is generated.

Estimate quads as parent count × Strands × (Stations − 1) × Sides. Decimate or bake large families
before playback. The modifier controls are independent per object. From a Blender Python script
with the tools folder on sys.path, a cable bundle can be built with

```python
import blender_fields as gn
gn.attach(curve_obj, gn.guide_family(), Strands=5, Spread=.02)
gn.attach(curve_obj, gn.tapered_sweep(), Stations=32, Radius=.002, **{"Tip ratio": 1.})
```

## Local edits with fixed contacts

In regular Python run the [mask helper](../src/greenware/measure/fairing.py) on indexed triangles.
All poses must use the same topology, index order and coordinate frame. Use a separate validation set.

```python
import numpy as np
from greenware.measure.fairing import fairing_mask
protection = np.minimum.reduce([fairing_mask(v, faces, rings=3) for v in training_poses])
influence = np.clip(artist_weights, 0, 1).astype("f") * protection
np.save("influence.npy", influence)
```

The mask excludes non-manifold edges, open boundaries and triangles crossing in sampled poses.
It softens the transition over one additional ring. In Blender use an isolated mesh with posed
coordinates already applied and no existing modifiers. Unwelded seams can reduce the usable area.

```python
import numpy as np
import blender_fields as gn
mask = np.load("influence.npy", allow_pickle=False)
assert mask.shape == (len(obj.data.vertices),)
obj.data.attributes.new("influence", "FLOAT", "POINT").data.foreach_set("value", mask)
gn.attach(obj, gn.masked_fairing(), Strength=.55, Compensation=.76, Iterations=2)
delta = gn.bake_offset(obj)
assert np.all(delta[mask == 0] == 0)
np.save("local-delta.npy", delta)
```

The graph moves toward a local average and partially reverses shrinkage in a second pass.
The bake returns evaluated minus original local positions for the entire stack. It checks face order
and vertex count. Maintain vertex identity yourself. Never use a remesher in this stack.

Recheck crossing **pairs**, displacement, protected landmarks, stretch, enclosed volume and temporal
stability after editing. Existing intersections can persist. A lower surface angle alone cannot
qualify a shape. Transform offsets from the posed frame into the intended joint or rest basis before
using [pose correctives](pose-correctives.md). Keep the original rig, weights and expression controls.
A surface adjustment does not simulate muscles or guarantee volume conservation.
