# Finish the face and the hair

Experimental: `greenware.motion.attach` may change between releases.

Use this once the shape of the head is done. Each step ends in something to measure or to look at.

## Lashes, brow hairs and stitches

A lash, a brow hair or a stitch follows one triangle under its root. Copying the nearest skin's movement to each of its
points stretches it instead.

```python
from greenware.motion.attach import attach_to_surface

held = attach_to_surface(skin, triangles, roots, max_distance=.0005,        # metres
                         triangle_region=lid_of_triangle, root_region=lid_of_root)
half, full = (held.carry(pose, lash_points, lash_number) for pose in (skin_half_shut, skin_shut))
change, middle = full - lash_points, half - (lash_points + full) / 2         # two shape keys
bones = held.samples.interpolate(skin_weights)[lash_number]                  # one row for each point
```

1. Finish the lid first. Bind after its last edit, with the vertices in the order of the finished GLB.
2. Pass the outer skin without its lining. Name a region for each triangle and each root, such as `"upper"` and
   `"lower"`, so an upper lash cannot take the lower lid.
3. Play the two keys with the weights `w` and `4 * w * (1 - w)`. One key alone makes a turning lash shorter half way.
   `discover(ids=["technique:shape-keys"])` has the call that writes them.
4. Give the lid and its lining the same pair of keys, made the same way. Otherwise the margin cuts towards the eye.
5. Keep the four largest bone weights in each row and make them sum to 1.
6. Bind the posed roots again, without regions. Where the height or the lid is another one, skin has come to lie over
   the root.

## What to look at on the face

| You see | Look for |
| --- | --- |
| Pinholes along a lid, half way through a blink | A lid and a lining with different weights or keys at one place |
| A pale line along a lid | A rim that turns out, or the lining. Colour the eye brightly, then hide it |
| A lid that looks right only with lashes | The line of the lid. Hide the lashes and judge it alone |
| Eyes that look stuck on | A shallow socket. Look at both corners of the eye from the side |
| A brow like a comb, or striped | Even gaps or strong clumps. Vary the gap, length and direction along the brow |
| A smudge around a brow | A painted brow under the hairs |

Look at a quarter, a half and three quarters of a blink, with the eye looking up and down. An open and a shut eye can
both be right while every pose between is wrong.

## Hair

1. Build it in layers, each with its own random seed: a cap on the scalp, a darker underlayer, the volume, edge cards at
   the forehead, temples, ears and neck, and a few flyaways.
2. Comb three or four paths for each area and blend them for the cards between. `discover(ids=["geom:guides"])` has
   the strip. Mirror a side by mirroring its paths and changing the sign of `twist`.
3. Vary the roots, the lengths and the gaps. Equal ones show as a hem, a fringe or a comb.
4. Count the bare scalp from the front, both sides, behind and above: cast a grid of points with
   `greenware.measure.picking.pick_surface` and see how many reach the scalp. Then find the layer at fault by hiding
   one at a time, on a light and on a dark background.
5. Turn the head as far as it goes and measure each lock. If it grows, spread its weights over more of its length, or
   restore each piece from the root to the tip.
6. For a far level, drop the flyaways, halve the cards and double their width. Count the bare scalp again.

## Sharp seams, borders and threads

A line in a texture is only as sharp as its pixels. Use the first of these that fits:

- A border between two colours: run an edge loop along it and split the mesh there.
- Piping, tape or stitches: lay narrow strips a fraction of a millimetre over the cloth, with the cloth's weights.
- A logo or a curved patch: store the distance to its outline in the alpha channel of a thin overlay, with
  `alpha_mode="MASK"` and `alpha_cutoff=.5`.
- Anything finer: store the distance to the seam with `mesh(values=)` and draw the line in the game's own shader. No
  importer does this for you, and Greenware has no detail map.
