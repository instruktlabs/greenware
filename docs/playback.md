# Check an imported bend

A weighted lining can cross its outer panel when a reader rounds bone shares.
A smooth animation and a correct bind pose can hide the problem. Compare
the same corner after bending in the game.

## Repeat the check

[The playback fixture](../tests/test_imported_playback.py) builds two
panels 0.9 mm apart. At the measured edge, 600 mm from the hinge, they
follow the moving bone by 49.98% and 50.02%. The build changes only the
[weight precision](weight-precision.md). The authored tracks rotate the
hinge 90 degrees in `bend` and move it 200 mm in `lift`. Both return to rest.

In a checkout with the [chosen reader](engines.md) installed, run one at a time.

~~~sh
python scripts/one_at_a_time.py python -m pytest -s -q tests/test_imported_playback.py -m three
~~~

Replace `three` with `godot`, `blender`, `unity` or `unreal`. Use the project
Python. The test opens scratch projects and prints a report for each reader.

- `error_mm` is the largest distance between any sampled vertex and its
  corresponding point deformed from the decoded GLB. Both actions are sampled
  at 0.25 seconds, between keys, and 0.5 seconds, at maximum travel.
- `decoded_gap_mm` and `engine_gap_mm` measure separation along the normal
  to the reference bend at the far corner. A negative value means reversed
  layers there. This is a signed clearance at one pair of vertices. It does
  not test continuous collisions across the surface.

Three.js uses AnimationMixer and SkinnedMesh.getVertexPosition. Godot seeks
an AnimationPlayer and bakes the posed mesh. Godot needs a rendering device
for this check, so the probe opens a window offscreen. Blender evaluates named Actions
and the armature modifier. Unity samples the clip and calls BakeMesh. Unreal
reads evaluated component vertices with GreenwareSkinProbe. This exercises
the actual importers independently of the diagnostic `test` sweep in matrix.
Use your own project to check retargeting, game-specific bone limits, scale
changes, compression settings and motion blending.

## What to expect

A right-angle bend leaves +0.297 mm signed clearance with exact shares.
Rounding before export changes the predicted gap to −2.691 mm at 8 bits
and +0.287 mm at 16 bits. The test computes this prediction independently
of animation playback and checks both builds against their decoded values.

On Windows, the three.js, Godot, Blender, Unity and Unreal probes retained those
signs with both formats. The earlier Unreal 5.9 helper lost the extra
precision and gave −2.691 mm even for a 16-bit build. With the updated
[Unreal importer](../importers/greenware-unreal/README.md#inspect-a-placed-skeletal-mesh)
the same pose measures +0.287 mm. Reimport to a new destination before
comparing against an older project. A previously saved sequence may have
different compression settings.

Roblox Studio's editable mesh route uses byte weights. Fit the layers with
the [Studio helper](../importers/greenware-roblox/README.md) before relying on a
gap this small. The s&box exporter supports static meshes only. Neither is
part of this GLB playback test.

## Keep a moving figure from vanishing in three.js

A figure that disappears while part of it is still in view is often culled, not broken. three.js skips a mesh whose
bounding sphere is outside the camera's view. For a skinned mesh it works that sphere out once, from the pose at that
moment, and uses it from then on. A clip that carries the figure away from there leaves the sphere behind. Its shadow is
skipped in the same way, and picking with a `Raycaster` misses it.

This was read in the source of three.js 0.188, the version this repository uses, whose notes on
[`SkinnedMesh`](https://github.com/mrdoob/three.js/blob/r188/src/objects/SkinnedMesh.js) say to work the sphere out
again in each frame if the mesh is animated. A box whose bone moved 5 m, with the camera following it, was culled.
After `computeBoundingSphere()` it was not.

```js
scene.traverse(object => { if (object.isSkinnedMesh) object.frustumCulled = false })
```

That is the simplest cure for a few figures that are nearly always in view. They are then drawn even when nobody can see
them. Each of the others has a price too:

- **Work the sphere out again.** Call `mesh.computeBoundingSphere()` after the pose has changed. It poses every vertex
  on the CPU, so measure it on a dense figure before doing it in each frame.
- **Give it one sphere that holds every clip.** Set `mesh.boundingSphere` once, in the mesh's own space. This costs
  nothing per frame, but a new clip can leave it. If the clip carries the figure along, move the object and not the
  root joint.

To check, play each clip to where it reaches furthest, and point the camera so that only a hand or a foot is in view.
The playback test above reads vertices, not pictures, so it does not catch this.
