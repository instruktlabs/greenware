# Bake light into a texture

For a room whose lights and furniture never move, the light can be worked out once and stored in a picture. The game
then reads it instead of drawing shadows, and light that bounces off a red wall comes with it. Greenware does not bake
light. This page is for your own baking script: the order of the steps, and what goes wrong.

## Give the light UVs of its own

A base map can repeat and put two parts on the same pixels. Baked light cannot: each place in the room needs its own
texels. So the mesh needs a second set of UVs, with every chart in a place of its own and a gutter around it, or light
leaks in from its neighbour. Three or four texels is a common gutter. Each smaller copy of the picture halves it, so
use more if the picture has mipmaps.

Greenware makes no such set. `unwrap` makes the first one, and the sets after it may hold
[named values](behaviours.md). Work on a copy of the GLB, and keep the bundle as it was:

- To light a viewer copy, make it with
  [`--omit-unused-uvs`](runtime-optimization.md#leave-out-uv-sets-that-no-map-reads). The sets after those its maps
  read are then free for the light. Add the light's set **after** that, because the option would take it out again: no
  glTF material names it.
- three.js reads sets 0 to 3 from a GLB, as `uv`, `uv1`, `uv2` and `uv3`. `texture.channel` picks one.

## The steps

This is a whole bake for a grey floor and a red wall. It needs only NumPy and takes a moment:

```python
import numpy as np

SIDE, RANGE = 32, 4.0                  # texels along one edge of each square, and the brightest value the map can hold
LAMP, POWER = np.array([.6, .5, .9]), np.array([1.2, 1.0, .8])
middle = (np.arange(SIDE) + .5) / SIDE
u, v = (k.ravel() for k in np.meshgrid(middle, middle))
zero, one = np.zeros_like(u), np.ones_like(u)
floor, wall = np.column_stack((u, v, zero)), np.column_stack((zero, u, v))      # two squares that meet at x = 0
places = np.vstack((floor, wall))
normals = np.repeat([[0, 0, 1.], [1, 0, 0]], SIDE * SIDE, axis=0)
colour = np.repeat([[.6, .6, .6], [.8, .1, .1]], SIDE * SIDE, axis=0)           # a grey floor and a red wall

# 1. Direct light at every texel. A real room also asks, for each ray, whether something is in the way.
ray = LAMP - places
far = np.linalg.norm(ray, axis=1, keepdims=True)
direct = POWER * np.maximum((ray * normals).sum(axis=1, keepdims=True), 0) / far**3

# 2. One bounce: each texel gathers what the other square sends back, from a few random texels of it.
rng = np.random.default_rng(7)
other = rng.integers(SIDE * SIDE, size=(len(places), 64))
other[:SIDE * SIDE] += SIDE * SIDE      # the floor looks at the wall, and the wall at the floor
way = places[other] - places[:, None]
square = np.maximum((way**2).sum(axis=2), 1 / SIDE**2)
facing = np.maximum((way * normals[:, None]).sum(axis=2), 0) * np.maximum(-(way * normals[other]).sum(axis=2), 0)
bounce = (direct * colour)[other] * (facing / (np.pi * square**2))[..., None]
bounce = bounce.mean(axis=1)

# 3. Blur the bounce alone, one square at a time so that neither leaks into the other.
def blurred(values):
    image = np.pad(values.reshape(SIDE, SIDE, 3), ((1, 1), (1, 1), (0, 0)), mode="edge")
    return sum(image[1 + a:SIDE + 1 + a, 1 + b:SIDE + 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)).reshape(-1, 3) / 9

light = direct + np.vstack([blurred(part) for part in np.split(bounce, 2)])
assert light.max() <= RANGE, "raise RANGE, or the brightest places are cut off"

# 4. Put each square in its own place, with a gutter of repeated edge texels.
GUTTER = 4
atlas = np.hstack([np.pad(part.reshape(SIDE, SIDE, 3), ((GUTTER, GUTTER), (GUTTER, GUTTER), (0, 0)), mode="edge")
                   for part in np.split(light, 2)])

# 5. Store the square root, and read it back as the game would.
atlas = np.rint(255 * np.sqrt(np.clip(atlas / RANGE, 0, 1))).astype(np.uint8)
read = (atlas[GUTTER:-GUTTER, GUTTER:GUTTER + SIDE] / 255.) ** 2 * RANGE
error = abs(read.reshape(-1, 3) - light[:SIDE * SIDE]).max()
print(atlas.shape, "brightest", light.max().round(2), "largest error on the floor", error.round(4))
```

It prints `(40, 80, 3) brightest 3.39 largest error on the floor 0.0101`.

1. **Direct light**, at every texel. Start each ray a millimetre or two off the surface, or the surface shades itself.
   For a lamp with a size, send rays to several places on it, which gives soft edges.
2. **One bounce.** Each texel gathers light from what it can see, lit by step 1 and coloured by its surface. That one
   bounce already carries the wall's red onto the floor. Later bounces add less each time. Leaving them out makes a
   closed room too dark.
3. **Blur only the bounce.** It is noisy, because it comes from a few rays, and it changes slowly across a surface. In
   this example the blur takes its noise from 0.036 to 0.016, against a bounce worked out from every texel. Direct
   light has the sharp shadows that hold furniture to the floor. Blurring those makes things seem to float.
4. **Fill the gutter** with the nearest lit texel, after the blur.
5. **Store the square root.** Eight bits give 256 steps. At 1% of the brightest value, one step changes stored light
   by 39%, and a stored square root by 8%. Dark corners then have fewer visible bands. At the bright end the square
   root is twice as coarse, at 0.8% a step.

## Read it in the game

Square the value, multiply by `RANGE`, and multiply once by the surface's colour. Load the picture as plain data: a
texture marked as sRGB is decoded by a different curve. three.js adds a `lightMap` as it reads it, so undo the square
root in the material's shader, or keep that map in half floats. Turn off the live lights you baked, or they count
twice.

## Keep those UVs exact

Many packers round UVs to save space. gltfpack keeps 12 bits unless told otherwise, which has this cost:

| Bits | One step on a 1024 map | On a 4096 map |
| ---: | ---: | ---: |
| 10 | 1.0 texel | 4.0 texels |
| 12 | 0.25 texel | 1.0 texel |
| 14 | 0.06 texel | 0.25 texel |

A base map hides a shift of half a texel. Baked light does not where a chart is a few texels wide, or where many
narrow charts meet on one smooth surface.

There is a second trap. gltfpack undoes its rounding with a `KHR_texture_transform` on each texture the material
names. A light map that you attach yourself has no such transform, so it reads the wrong place.

In a fighting game's room, rounded UVs put stripes across the cushions. Keeping them as floats, with gltfpack's `-vtf`,
removed the stripes. Its notes do not say which of the two was at work. `greenware.optimize` and `--compress meshopt`
keep UVs bit for bit.

## Check it, and know its limits

- Draw the baked light alone, on white surfaces, and go round the room. Look for stripes, bright or dark seams, and
  light under a wall.
- Compare one view with the live lights it replaces, [from the same camera](vision.md).
- It is right for one arrangement. Move a chair or a lamp and it has to be baked again. Moving figures take no light
  from it and cast no shadow into it, so they need a live light or a simple shadow of their own.
- It holds light that leaves evenly in all directions. Highlights and reflections still need a light or a reflection
  map.
- The example leaves out the test for things in the way, lamps with a size and real charts. A real bake needs all three.
