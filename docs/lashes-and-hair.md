# Lashes, brows, hair and fine marks

Experimental: names and results may change between releases.

Small things on a face go wrong in small ways. A lash floats off a closing lid, a lock of hair gets longer as the head
turns, a bald spot shows from one side only, and a painted seam turns to blocks up close. Each one has a number you can
read before you look at a picture. The code here is plain NumPy. Run the blocks in order.

## Hold each lash to the lid

Shape keys move a lid, and copied bone weights know nothing about them. Copying the nearest skin's movement to every
point of a lash does not work either: its tip hangs over skin that moves another way. In the example below that makes
the lashes 24% longer.

`attach_to_surface` stores each root as a place on one triangle, with its height over it. It then follows where that
triangle goes and how it turns. The whole lash moves as one stiff piece.

```python
import numpy as np
from greenware.motion.attach import attach_to_surface


def lids(shut):
    """Two lids on an eye of 12 mm, in a GLB's axes. Each is 9 rows of 25 points that begin at its margin."""
    rows = np.radians([np.linspace(22 - 30 * shut, 55, 9), np.linspace(-14 + 5 * shut, -45, 9)])
    up, side = (a.ravel() for a in np.broadcast_arrays(rows.reshape(-1, 1), np.linspace(-.9, .9, 25)))
    return .0125 * np.column_stack((np.cos(up) * np.sin(side), np.sin(up), np.cos(up) * np.cos(side)))


k = (np.arange(8)[:, None] * 25 + np.arange(24)).ravel()
upper = np.vstack((np.column_stack((k, k + 1, k + 26)), np.column_stack((k, k + 26, k + 25))))
faces = np.vstack((upper, upper[:, ::-1] + 225))
lid = np.repeat(["upper", "lower"], len(upper))

# 30 lashes of five points, each growing out of the upper lid just above its margin and curling up
side, t = np.linspace(-.7, .7, 30), np.linspace(0, 1, 5)[None, :, None]
way = np.column_stack((.924 * np.sin(side), np.full(30, .383), .924 * np.cos(side)))[:, None]
lashes = (.0125 * way + .007 * t * way + .004 * t**2 * np.array([0, 1, 0])).reshape(-1, 3)
number = np.arange(30).repeat(5)                                    # the lash that each point belongs to

held = attach_to_surface(lids(0), faces, lashes[::5], max_distance=.0005,
                         triangle_region=lid, root_region=["upper"] * 30)
closed = held.carry(lids(1), lashes, number)
```

- **Name the regions.** Near the corners of an eye, and in a nearly shut pose, the other lid can be nearer. With
  `triangle_region` and `root_region` an upper lash only ever finds the upper lid.
- **Leave out the lining.** The inner side of a lid is a fraction of a millimetre away. Pass only the outer triangles.
- **Bind last.** Make every edit to the lid first. A binding to an older lid puts the lash where the skin used to be.
- **Sink the roots a little.** A root slightly under the skin hides its cut end. `held.height` is below 0 there.
- `held.pose(vertices)` gives the roots and each one's turn as a matrix, for a hair, a stitch or a bead that your game
  draws itself. The turn carries the direction and the roll.

It works the same for brow hairs, stubble, stitches and sequins. For a named point such as a grip, use `Asset.attach`.

### Make it a shape key

A [shape key](shape-keys.md) moves every point along a straight line, and a lash that turns has to go round. In this
example the lid turns by 28 degrees, so a straight blend makes each lash 3% shorter half way. A second key for the
middle mends it:

```python
def two_keys(rest, half, full):
    """The whole change, and what a straight blend of it misses half way."""
    return full - rest, half - (rest + full) / 2


def length(points):
    return np.linalg.norm(np.diff(points.reshape(30, 5, 3), axis=1), axis=2).sum(axis=1)


change, middle = two_keys(lashes, held.carry(lids(.5), lashes, number), closed)
for weight in (.25, .5, .75, 1):
    straight = lashes + weight * change
    curved = straight + 4 * weight * (1 - weight) * middle
    print(weight, length(straight).min() / length(lashes).min(), length(curved).min() / length(lashes).min())
```

Play the first key with the weight `w` and the second with `4 * w * (1 - w)`. The largest error in length falls from 3%
to 0.011%. Give the lid the same two keys. Here a straight blend pulls its margin 0.43 mm towards the eye half way,
which is most of the 0.5 mm between them.

Both meshes need their points in the order of the finished GLB. Save each point's lash number with
`mesh(values={"lash": number})`. The sidecar's `values` table then says which UV set and channel holds it.

### Give a lash the bones of its root

Use one row of weights for the whole lash. `skin(over=)` looks up each point on its own, which bends the lash.

```python
def root_weights(weights):
    """`weights` holds a row for each vertex of the lids and a column for each bone. Keeps the four largest."""
    row = held.samples.interpolate(weights)
    np.put_along_axis(row, np.argsort(-row, axis=1, kind="stable")[:, 4:], 0, axis=1)
    return (row / row.sum(axis=1, keepdims=True))[number]
```

### Check it

```python
for shut in (.25, .5, .75, 1):
    roots, _ = held.pose(lids(shut))
    again = attach_to_surface(lids(shut), faces, roots, max_distance=.001)
    print(shut, "height changed by", abs(again.height - held.height).max(), "on", np.unique(lid[again.triangle]))
```

Binding the posed roots again, without regions, finds skin that has come to lie over a root. What it does not find:

- A coarse lid turns one triangle at a time, so two lashes side by side can spread. Look at the fan half closed.
- Two lashes can cross, and a lash can pass through the other lid or the brow. Nothing here looks for that.

## Lids, sockets and brows

- **Drive everything at the margin together.** The lid, its wet lining and the lashes need the same change. Where the
  lining meets the lid at the same place, both copies of the point need the same weights and the same shape keys, or
  pinholes open half way through a blink.
- **Test a blink between its ends.** Look at a quarter, a half and three quarters, with the eye looking up and down.
  Most faults are gone again when the eye is shut.
- **Tell three faults apart.** A pale line along a lid can be a rim that turns outwards, a lining that crosses the lid,
  or a flat strip that cuts through the curve of the eye. Give the eye one bright colour and the lining another. Then
  hide the eye. What still shows is not the eye.
- **Hide the lashes** when you judge the line of a lid, because they cover its faults. Then look at the eye's corners
  from the side, where a socket that is too shallow shows first.
- **Brows have a direction, a density and an outline.** Judge them one at a time. Hairs near the nose stand up, and
  they lie down along the brow towards the temple. Start with few hairs there and let the edges thin out. Even spacing
  reads as a comb and strong clumps read as stripes.
- **Take away the painted brow** before you add hairs over it. Two brows that disagree look like a smudge.

## Build hair in layers

One layer of cards cannot be full, soft at the edge and cheap at once. From the scalp out:

1. **A cap** in the hair's colour on the scalp itself. Let it fade into the skin over an uneven band.
2. **An underlayer** of a few wide, darker strips just inside the cards, along the same paths. It closes the gaps.
3. **The volume.** These cards give the shape. Most of the triangles go here.
4. **Edge cards** at the forehead, temples, ears and neck, short and narrow.
5. **Flyaways**, few and thin.

Give each layer its own random seed. A change to one layer then leaves the others as they were.

- **Comb a few paths, then fill in.** Shape three or four paths for each area, by hand or [in Blender](guides.md), and
  blend neighbouring ones for the cards between. Pull the cards of one lock together towards the tip, not at the root.
- **Vary the ends.** Cards of one length end in a straight hem, and so does an underlayer.
- **Keep the hairline uneven.** Move the roots a few millimetres in and out and put short hairs in front. A row of
  equal wisps at equal distances looks like a fringe of thread.
- **Mirror the twist too.** When you mirror a path for the other side, change the sign of `twist` in `ribbon_guide`.
- **Light the volume.** A card's own normal makes each card flash as it turns. Take the direction outwards from the
  head instead, remove the part along the strand, and pass it as `normals`.
- **Find a fault by hiding layers**, one at a time. Draw the hair on a light and on a dark background as well. A dark
  underlayer and a hole look the same on one of them.

### Count the bare scalp

Look from every side a player can. This counts the scalp that still shows, without drawing anything:

```python
from greenware.measure.picking import pick_surface


def bare(head, head_faces, grows, hair, hair_faces, toward, step=.002):
    """The share of the scalp seen from the direction `toward` that no hair covers. `grows` marks the scalp."""
    ahead = -np.array(toward, float) / np.linalg.norm(toward)
    right = np.cross(ahead, (0, 0, 1) if abs(ahead[2]) < .9 else (0, 1, 0))
    right /= np.linalg.norm(right)
    seen = np.vstack((head, hair)) @ np.column_stack((right, np.cross(ahead, right), ahead))
    seen[:, 2] += 1 - seen[:, 2].min()
    low, high = seen[:len(head), :2].min(axis=0), seen[:len(head), :2].max(axis=0)
    spots = np.stack(np.meshgrid(*(np.arange(a, b, step) for a, b in zip(low, high))), axis=-1).reshape(-1, 2)
    skin = pick_surface(seen[:len(head)], head_faces, spots, perspective=False)
    spots = spots[skin.covered & grows[skin.triangle]]
    both = np.vstack((head_faces, hair_faces + len(head)))
    return (pick_surface(seen, both, spots, perspective=False).triangle < len(head_faces)).mean()
```

Try it on a ball with 40 strips from the crown down. They overlap at the top and part lower down:

```python
from greenware import geom

turn, down = np.meshgrid(np.linspace(0, 2 * np.pi, 49), np.linspace(.01, 3.13, 25), indexing="ij")
turn, down = turn.ravel(), down.ravel()
head = .1 * np.column_stack((np.sin(down) * np.cos(turn), np.sin(down) * np.sin(turn), np.cos(down)))
k = (np.arange(48)[:, None] * 25 + np.arange(24)).ravel()
head_faces = np.vstack((np.column_stack((k, k + 1, k + 26)), np.column_stack((k, k + 26, k + 25))))
grows = head[head_faces].mean(axis=1)[:, 2] > .01

strips, strip_faces = [], []
for a in np.arange(40) * np.pi / 20:
    fall = np.linspace(.1, 1.5, 12)[:, None]
    path = .102 * (np.sin(fall) * [np.cos(a), np.sin(a), 0] + np.cos(fall) * [0, 0, 1])
    points, triangles, _ = geom.ribbon_guide(path, path[0], half_width=.005)
    strips.append(points)
    strip_faces.append(triangles + 24 * len(strip_faces))
for name, toward in {"front": (0, -1, 0), "above": (0, 0, 1), "behind, high": (.4, .8, .6)}.items():
    print(name, bare(head, head_faces, grows, np.vstack(strips), np.vstack(strip_faces), toward))
```

Compare versions of one hairstyle with the same views. The share counts a card as solid, so a cutout texture leaves
more scalp bare than it says. It sees no colour either: a cap in the hair's colour makes a small share harmless.

### Spend less at a distance

Drop the flyaways first. Then halve the cards and double their width. Counted as above on one plain head from five
directions, 509 cards of 6 mm left 4 to 20% of the scalp bare. Half as many at 12 mm left 3 to 18%, and half as many at
6 mm left 25 to 42%. Give the far cards fewer points along the path as well. Keep the outline until last, because it is
what a player sees at a distance.

Thin cards also flicker as the camera moves. Draw the far level, move the camera by an eighth of a pixel at a time, and
watch a single pixel: it should fade from one value to the next, not jump back and forth.

### Keep its length when the head turns

Long hair that takes its weights partly from the head and partly from the chest stretches when the head turns:

```python
from greenware.motion import Skeleton, deform, rotate

rig = Skeleton(("chest", "head"), (None, "chest"), [[0, 0, 1.3], [0, 0, 1.5]])
drop = np.linspace(1.58, 1.28, 25)
lock = np.column_stack((0 * drop, np.full(25, .085), drop))               # 30 cm straight down the back of the head
on_head = np.clip((drop - 1.35) / .17, 0, 1)                              # from the head to the chest over 17 cm
turned = deform(lock, np.tile([0, 1], (25, 1)), np.column_stack((1 - on_head, on_head)),
                rig.pose({"head": rotate([0, 0, 1], 80)}))


def keep_length(posed, rest):
    """Walk from the root to the tip with each piece at its own length and in its posed direction."""
    step = np.diff(posed, axis=0)
    step *= (np.linalg.norm(np.diff(rest, axis=0), axis=1) / np.linalg.norm(step, axis=1))[:, None]
    return np.vstack((posed[:1], posed[:1] + np.cumsum(step, axis=0)))


pieces = [np.linalg.norm(np.diff(x, axis=0), axis=1) for x in (lock, turned, keep_length(turned, lock))]
print("whole lock", pieces[1].sum() / pieces[0].sum(), "worst piece", (pieces[1] / pieces[0]).max())
```

This lock grows 10% longer at 80 degrees, and its worst piece 19%. Spreading the weights over more of the lock lowers
the worst piece. `keep_length` restores the whole. Use it on the paths before you draw the strips of a fixed pose, or
run the same walk in the game after its own hair motion. Short hair needs none of this: give it to the head alone.

Then check that the hair stays out of the skin. Bind the free points of the posed paths to the posed skin with
`attach_to_surface`, and read `height`. Push out any that are below 0 or too close, along the skin's normal. Let the
push fade to nothing at the root, which belongs under the skin, and walk the lengths again. Pass only the skin that the
hair can touch: `height` is measured from the nearest triangle, so a point deep in the neck can read the far side.

## Seams, borders and threads that stay sharp

A line in a texture is as sharp as its pixels. A 1,024-pixel picture over 50 cm of cloth has a pixel every 0.49 mm, so a
0.5 mm stitch is one pixel wide and turns to blocks up close. Painted vertex colours are worse, because they blend over
a whole triangle. Each of these is sharper up close and needs no special shader:

- **Put an edge on the border.** Run a loop of edges along it and split the mesh there, so that each side has its own
  colour or its own material. Give both copies of a point the same place, normal and weights. This is the best answer
  for a colour panel.
- **Lay a narrow strip on top.** Piping, tape and stitches are strips from `geom.ribbon_guide`, a fraction of a
  millimetre over the cloth. Give a stitch the cloth's weights at its root, as for a lash, and a long strip the weights
  at each point of its path. A flat stitch is two triangles. Leave them out of the far levels.
- **Give the strip a texture of its own.** A strip 1 cm wide needs few pixels for a weave or a zip. To keep several in
  one material, [pack repeating strips](atlas-strips.md).
- **Cut out a distance picture.** For a logo or a curved border, store how far each pixel is from the outline in the
  alpha channel, not whether it is inside. Put it on a thin piece over the cloth and let the material cut it at a half.

```python
from greenware import Asset

pixels, width = 64, .1                                                    # a 64-pixel picture, 10 cm wide
x, y = np.meshgrid(*2 * [(np.arange(pixels) + .5) * width / pixels - width / 2])
inside = .03 - np.hypot(x, y)                                             # metres inside the outline, here a disc
alpha = np.clip(.5 + inside / (8 * width / pixels), 0, 1)                 # from 0 to 1 over eight pixels
picture = np.full((pixels, pixels, 4), 255, np.uint8)
picture[..., 3] = np.round(255 * alpha)
jacket = Asset("jacket")
jacket.material("badge", base_color="#b3202a", base_map=picture, alpha_mode="MASK", alpha_cutoff=.5)
```

Read smoothly and cut at a half, this disc is within 0.02 mm of a true circle, where a picture of the filled disc is
0.58 mm off. Sharp corners become round: a square's were 0.35 mm off. Those figures come from the arrays, before any
texture compression. The cut itself has no soft edge, so look at it in your engine, from a distance too.

### Draw the line in your own shader

Greenware has one set of texture coordinates for pictures and no detail map, and its importers bring no shader for
lines. You can still draw them in a material you write. Store where each point lies in the pattern, in millimetres, as
a named value: `mesh(values={"seam_mm": distance})`. In the pixel shader, work out how much of the pixel is covered:

```glsl
float line(float d, float width) {  // d: millimetres from the middle of the line
  float pixel = max(fwidth(d), 1e-6);
  return max(0., min(d + .5 * pixel, .5 * width) - max(d - .5 * pixel, -.5 * width)) / pixel;
}
```

- **The line never gets thinner than a pixel.** It gets fainter, so it does not flicker. With a 40-degree lens and
  1,080 rows, a 0.5 mm line is one pixel wide at 0.74 m.
- **Take `fwidth` before you repeat the pattern.** After `fract` or `mod` it jumps at every repeat and draws a dotted
  line there.
- **Fade a fine weave** to its average colour once a thread is narrower than about two pixels.
- **Store the distance at rest.** The pattern then stretches with the cloth and does not swim.
- **For two colours,** give every point near the border both of them, and one value that runs from 0 on one side to 1
  on the other and is a half on the border. Mix them over one `fwidth` of that value.

The shader lines above were checked as arithmetic in NumPy, not in an engine. Named values do not
[blend between levels](level-blends.md), and [s&box](sbox.md) drops them.
