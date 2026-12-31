# Many copies of a few models

A crowd, a forest or a hall of machines can share a few meshes and materials. Each copy then needs only its place, its look, its
phase in a loop and the level it shows. Greenware works out the looks and the levels. Your game draws the copies, for example
with `InstancedMesh` in three.js.

## Give each place a look

```python
from greenware.crowd import assign, select_lods

seats = [(i % 40, i // 40, 0.) for i in range(2000)]
cast = assign(seats, faces=range(24), outfits=range(10), repeat_m=1.5, seed=20)
print(cast["combinations"], cast["closest_repeat_m"], cast["instances"][0])
```

`faces` and `outfits` are any two lists of identifiers, such as species and paint. Each place takes the face used least so far,
at least `repeat_m` metres from the same face, and then the outfit used least with it. Places choose in the order given, so
list the ones nearest the camera first. Offset each copy's loop by its `phase`, or the whole crowd moves as one.

Keep a list for each group that can share clothing. `assign` pairs every face with every outfit in the call.

## Choose the level each copy shows

```python
levels = select_lods([115, 87, 33], thresholds=[100, 40])                    # 0, 1, 2
levels = select_lods([97, 103, 41], thresholds=[100, 40], previous=levels)   # 0, 1, 2 again
```

The sizes are heights on screen in pixels. For a copy `height` metres tall and `depth` metres in front of the camera, that is
`image_height * height / (2 * depth * tan(vertical_fov / 2))`, with the angle in radians.

A copy changes level 10% past a threshold unless you set `hysteresis`: with 100, it drops to level 1 below 90 pixels and
returns to level 0 above 110. That stops flicker for a copy that hovers at the threshold. Keep the copies in one order from frame
to frame. How visible one change is depends on the [levels themselves](runtime-optimization.md), so watch it in both directions.

## Bake a clip for thousands of moving copies

An instanced mesh has no skeleton of its own. One answer is to bake the clip into a texture that the vertex shader reads. The
separate, MIT-licensed [three-vat](https://github.com/MikeFernandez-Pro/three-vat) does this for three.js. Greenware does not
include it. From a checkout, with Node installed:

```sh
npm install --prefix out/vat-tools --no-save --ignore-scripts three@0.188.0 three-vat@5.0.2
greenware build --program tools/wind_vane.gw.py
python tools/bake_instances.py out/wind_vane/wind_vane.glb out/vane_rig.glb --clip turn --cli out/vat-tools/node_modules/three-vat/dist/bin.js
```

The [script](../tools/bake_instances.py) checks the clip names and the size limits, and never writes over a file. `--encoding rig`
stores the joints' transforms and `--encoding delta` every vertex. For the [wind vane](../tools/wind_vane.gw.py), one second at 30
frames a second took 1,984 bytes as `rig` and 67,200 as `delta`. `auto` chooses.

The new GLB is for three-vat's own loader, whose [guide](https://github.com/MikeFernandez-Pro/three-vat#readme) shows the calls.
Keep the original: it is the one to edit, build and check. In your game, look at the loop's join, at the light on moving parts
and at copies at the edge of the view, which can disappear too early if only their rest pose is measured.

## Measure it

Count draws, triangles and frame time in the real scene, with the camera still and moving. Copies outside the view still cost
vertex work unless the game leaves them out.
