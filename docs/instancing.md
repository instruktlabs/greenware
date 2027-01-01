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

## A crowd in a few draws

The [bystanders example](../examples/bystanders/README.md) is a whole background crowd to start from: twelve dressed adults, standing and seated, each at three levels. Its README has the commands that build it, pack it and open the page.

The [page](../tools/crowd/page.js) draws them with [crowd.js](../tools/crowd/crowd.js), which you can copy into a three.js game:

- **One draw for each kind of person and level.** Twelve people at three levels are at most 36 draws, however many copies there are.
- **Twelve numbers for each copy.** They hold its place and turn, a seed, what it does, its size, its pictures and four colours. There is no skeleton.
- **Motion in the vertex shader.** Each vertex says which limb it belongs to. People sway, look around, clap and raise their arms, and the seed gives each one a different rhythm. A cheer starts near the point you give and reaches people further away later.
- **Shade in the vertex colours.** It is baked from each person's shape, so no extra shadow pass is needed for the crowd.
- **Levels by size on screen.** They follow the same rule as `select_lods`. People outside the view are left out, and a list that has not changed is not sent to the graphics card again.
- **Optional pictures.** Two small sheets add faces and cloth. [Two are ready to use](../tools/crowd/pictures/README.md), and [Generated pictures for a crowd](generated-crowd-pictures.md) shows how to make your own.

`crowd.js` needs three.js r188 and `WebGPURenderer`, which uses WebGL 2 where WebGPU is missing. The older `WebGLRenderer` cannot run its shader. For a game on that renderer, keep the packed file and `choose.js`, and write the same motion as a GLSL shader. In another engine, read the labels from the packed file.

### What it costs

Measured on 31 December 2026 on a laptop in Chrome 158, at 1920 x 1080 with 4 samples. Each value is the middle one of 24 sets of ten frames, in milliseconds for one frame, and the first row is the same scene without the crowd. The page's own `Measure` button repeats it. To judge by eye, drag the page's `People` slider, switch the pictures off and on, or press `Tour`.

| People placed | Camera | In view | Draws | Triangles | GTX 1660 Ti | With pictures | Radeon Vega 10 | With pictures |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | still | 0 | 0 | 0 | 1.70 | 1.84 | 3.40 | 3.37 |
| 0 | moving | 0 | 0 | 0 | 1.59 | 1.58 | 3.52 | 3.54 |
| 200 | still | 129 | 10 | 75,054 | 1.75 | 1.82 | 3.82 | 3.81 |
| 200 | moving | 109 | 7 | 80,553 | 1.83 | 1.88 | 4.24 | 4.27 |
| 600 | still | 384 | 16 | 227,080 | 1.98 | 2.06 | 4.45 | 4.51 |
| 600 | moving | 319 | 8 | 235,624 | 1.76 | 2.00 | 5.31 | 5.54 |
| 1,400 | still | 899 | 20 | 536,688 | 2.13 | 1.96 | 5.48 | 5.65 |
| 1,400 | moving | 722 | 9 | 535,501 | 1.96 | 2.08 | 7.06 | 7.08 |

Draws and triangles count the crowd only. On the GTX, the differences are close to the noise between runs. Choosing who is drawn took 0.1 to 0.3 ms of each frame for 1,400 people.

The packed people are 1,007,528 bytes, or 521,018 with gzip. The two sheets of pictures in this test were 70,542 and 213,672 bytes. On the graphics card each takes about 5.6 MB.

## Bake a clip for thousands of moving copies

An instanced mesh has no skeleton of its own. The crowd above moves by rule. To play a clip you made instead, bake it into a texture that the vertex shader reads. The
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
