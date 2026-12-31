# Correct a surface in its poses

Experimental: names and results may change between releases.

Use this when a skinned part looks right at rest and wrong when it bends: an elbow that goes flat, a sleeve with a
sharp crease, a thin triangle that flickers. The helpers measure the pose and fit small offsets to add to it. They
work on arrays, before you build or on `greenware.read(bundle)`. Greenware does not put the offsets in the bundle:
add them as shape keys in your engine or in your own tool.

`fit_fold_limits` needs the `runner` extra, and says so with the command that installs it. The rest work in a plain
install.

## Measure the stretch in a pose

A sleeve on two bones, bent at the elbow:

```python
import numpy as np
from greenware.motion import Skeleton, deform, rotate
from greenware.motion.correctives import area_change, principal_stretches

rings, sides = 31, 24
z, turn = np.meshgrid(np.linspace(0, .6, rings), np.arange(sides) * 2 * np.pi / sides, indexing="ij")
rest = np.column_stack((.05 * np.cos(turn.ravel()), .05 * np.sin(turn.ravel()), z.ravel()))
k = np.arange((rings - 1) * sides)
side = k // sides * sides + (k + 1) % sides
faces = np.vstack((np.column_stack((k, side, side + sides)), np.column_stack((k, side + sides, k + sides))))

lower = np.clip((rest[:, 2] - .25) / .1, 0, 1)
weights = np.column_stack((1 - lower, lower))
rig = Skeleton(("upper", "lower"), (None, "upper"), [[0, 0, 0], [0, 0, .3]])

def bend(degrees):
    return deform(rest, np.tile([0, 1], (len(rest), 1)), weights, rig.pose({"lower": rotate([1, 0, 0], degrees)}))

bent = bend(80)
stretch = principal_stretches(rest, bent, faces)
print("most squeezed", stretch[:, 0].min(), "most stretched", stretch[:, 1].max())
print("least area", area_change(rest, bent, faces).min())
```

The two numbers are the smallest and largest change of length in each triangle. 1 and 1 is no stretch, however far the
part has moved or turned. Their product is the change of area, so an area that looks right can hide both. Neither
number sees a triangle turned over or a surface that passes through itself: `greenware.retopology.audit_motion`
checks a built bundle for the first.

## Compare a correction with the shape you want

Give both the same vertices in the same order, in one frame that moves with the body. `target` can come from a
sculpt, a cloth solver or another mesh evaluated at the same vertices.

```python
from greenware.motion.correctives import deformation_error, regional_residuals

target = bent + .004 * np.exp(-((rest[:, 2:] - .3) / .05) ** 2) * [0, 1, 0]
error = deformation_error([target], [bent])
print("worst", error["maximum"], "at vertex", error["vertex"], "in frame", error["frame"])

move, count = regional_residuals(rest, bent, target, [[0, .05, .3], [0, .05, .1]], radius=.03)
print("each region should move by", move, "from", count, "vertices")
```

A region is chosen on the mesh at rest, so it keeps its vertices in every pose. Look at the count: a median of three
vertices says little. Check poses you did not tune on.

## Keep thin triangles from flickering

The tip of a long thin triangle can move by a hair and turn its normal over. `stabilize_offsets` limits that and
changes the offsets as little as it can.

```python
from greenware.motion.stability import stabilize_offsets

strip = np.array([[0, 0, 0], [.1, 0, 0], [.05, .0004, 0], [.05, .1, 0], [.05, -.1, 0]])
strip_faces = np.array([[0, 1, 2], [0, 2, 3], [2, 1, 3], [1, 0, 4]])
offsets = np.zeros_like(strip)
offsets[2, 2] = .002
fit = stabilize_offsets(strip, offsets, strip_faces)
print("tip moved", offsets[2, 2], "->", fit.offsets[2, 2], "still over the limit", fit.remaining)
```

Take the bones' motion out of the offsets first. Leave out triangles that fold on purpose. To widen the triangle
itself, see [Widen triangles that are nearly a line](surface-patches.md#widen-triangles-that-are-nearly-a-line).

## Open a fold through a whole motion

`fit_fold_limits` fits the same keys to several poses at once. Each row of `weights` says how much of each key a pose
gets, as your engine will drive it. Here one key grows with the bend and the elbow's crease is opened.

```python
from greenware.motion.folds import fit_fold_limits

angles = np.array([0, 20, 40, 60, 80])
poses = np.stack([bend(a) for a in angles])
amount = (angles / 80)[:, None]
near = abs(rest[:, 2] - .3) < .08
fit = fit_fold_limits(poses, faces, amount, near, angle_deg=30, distance=.02)
print("sharpest fold", fit.before.max(axis=1), "->", fit.after.max(axis=1))
print("largest move", fit.max_edit, "least area kept", fit.minimum_area_ratio)

between = bend(70) + 70 / 80 * fit.offsets[0]      # a pose the fit has not seen
```

Here the sharpest fold goes from 125 to 30 degrees, and at a bend of 70, between two of the poses, from 84 to 33. The
same key does not save this elbow at 100 degrees, where the skin has already folded through itself: change the
weights or add [helper bones](rigging.md#keep-a-deep-bend-full-with-helper-bones) first.

The angle is a goal, so read `after`. Pass only the region around the fold, since time and memory grow with it. Hold
contacts, seams and creases that belong there. Then look at the poses in between, and for surfaces that now touch.

## Bend a strand without making it shorter

Blending a straight strand into a bent one makes it look shorter half way. `fit_guide_bend` gives a second shape that
puts the length back.

```python
from greenware.motion.guides import fit_guide_bend

strand = np.array([[0, 0, 0], [0, .018, .046], [.01, .049, .084], [.022, .092, .111]])
shapes = fit_guide_bend(strand, [0, -.027, -.056, -.109], direction=[0, 1, 0], forward=[0, 0, 1])
half = strand + .5 * shapes.travel + 4 * .5 * (1 - .5) * shapes.arc
assert np.allclose(half, shapes.pose(.5))
```

At a bend of t, give `travel` the weight t and `arc` the weight 4 t (1 - t). An engine that blends keys in straight
lines needs several keys on the second weight to follow its curve. A strand that doubles back along `forward` must be
split there.

## Check the result

Compute the normals again for the corrected poses, and play the motion in the engine at the speed it will be seen.
Look at the start, the reversals and the deepest bend, with and without the correction from the same camera. A
correction that opens a crease can push the surface through clothing next to it.
