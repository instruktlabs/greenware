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
number sees a triangle turned over or a surface that passes through itself: `greenware.retopology.audit_motion` checks
a built bundle for the first, and `new_crossings` below finds the second.

## Find lost volume and new crossings

The same elbow, bent further:

```python
from greenware.measure.posed import new_crossings, posed_volume

joint = abs(rest[:, 2] - .3) < .16                 # all the way round, and well past the bend on both sides
for degrees in (80, 100, 130):
    deep = bend(degrees)
    volume = posed_volume(rest, deep, faces, region=joint)
    through = new_crossings(rest, deep, faces)
    print(degrees, "keeps", round(volume.kept, 2), "crossings", len(through.pairs),
          "in plain view", np.count_nonzero(through.seen >= .1))
```

| Bend | Volume kept | New crossings | Seen from a tenth of all sides or more |
| --- | --- | --- | --- |
| 80 | 0.95 | 0 | 0 |
| 100 | 0.93 | 26 | 18 |
| 130 | 0.90 | 44 | 42 |

- **Volume.** The open ends of the region are closed with flat fans, the same way at rest and in the pose. `cuts`
  should be 2 round a joint, and 1 for a hand or a head. `cut_change` says how much those ends bent: above a few
  hundredths, the region is too short or goes only part of the way round. Space that the surface fills twice counts
  twice, so a crossing hides a loss. Read a gain as well as a loss. One number does not say where:
  `greenware.measure.proportions.girth` does, at one height after another.
- **Crossings.** Pairs of triangles that already cross at rest are left out. `seen` says from how much of the sphere
  the middle of each crossing is in plain view. 0 is buried and can stay, and a crease that shows is the one to mend.
  Openings narrower than about 18 degrees can be missed with the 128 views it takes, so raise `views` for a tight
  crease, or give the directions of your own cameras. Pass the clothes in the same mesh, since a sleeve hides a fold.
- **Smoothing does not mend it.** Five rounds of averaging with the neighbours took this elbow's longest stretch at
  110 degrees from 1.71 to 1.41. They left 28 of its 34 crossings and cost another 12% of the volume.

**Hold each wall on its own side.** The two walls of a crease meet at the plane that halves the bend. Push back
whatever has gone through it:

```python
across = rotate([1, 0, 0], 100)[:, 2] + [0, 0, 1]  # from the upper arm's direction halfway to the lower arm's
across /= np.linalg.norm(across)
above = rest[:, 2] - .3
short = .1 * abs(above) - np.sign(above) * ((bend(100) - [0, 0, .3]) @ across)
held = bend(100) + (np.sign(above) * np.maximum(0, short))[:, None] * across
print("crossings", len(new_crossings(rest, held, faces, views=0).pairs))
print("furthest move", np.linalg.norm(held - bend(100), axis=1).max())
```

No crossing is left, at 100 degrees or at 130. The furthest vertex moves 9 mm and 26 mm. The `.1` keeps the layers in
their order: a vertex twice as far from the joint stays twice as far from the plane. It works on the posed surface, so
both walls move together. An engine that adds keys before skinning needs the offsets turned back by each vertex's
bones.

## Watch the clothes, and find the bones at fault

The sleeve here lies 5 mm off the skin and bends over twice the length:

```python
from greenware.measure.posed import cloth_drift, inside_out, pulled_apart

sleeve = rest * [1.1, 1.1, 1]
share = np.clip((rest[:, 2] - .2) / .2, 0, 1)
worn = deform(sleeve, np.tile([0, 1], (len(rest), 1)), np.column_stack((1 - share, share)),
              rig.pose({"lower": rotate([1, 0, 0], 80)}))
drift = cloth_drift(sleeve, worn, rest, bent, faces)
print("drift p95", round(drift.p95, 3), "worst", round(drift.worst, 3), "m at", sleeve[drift.vertex].round(2))

layers, drawn = np.vstack((faces, faces + len(rest))), np.vstack((bent, worn))
shows = inside_out(drawn, layers, np.arange(len(drawn)) >= len(rest), views=[[1, 0, 0], [0, 1, 0], [0, -1, 0]])
print("inside-out cloth in each view", shows.cm2, "cm2")

for pull in pulled_apart(rest, bent, faces, np.tile([0, 1], (len(rest), 1)), weights, names=rig.names, over=1.5):
    print(pull.bones, pull.edges, "edges, worst", round(pull.worst, 2), "near", pull.at.round(2))
```

- **Drift.** Each sleeve vertex is compared with where it would be if it were pinned to the skin that was nearest at
  rest. Here 95% are within 17 mm, and the worst is 21 mm off, in the crease. With the skin's own shares that is 2 and
  5 mm. Sliding counts as much as lifting off, so look at the place. A wide skirt is not made to follow: leave it out.
- **Inside-out cloth.** The last view reads 9.5 cm², and that is no fault: it looks into the open cuff. Leave such
  ends out of `cloth`. Cloth that shows its inside anywhere else has turned over. A strip narrower than `cell`, 3 mm,
  is caught or missed by chance. Cloth with a modelled inside never shows up here.
- **Bones at fault.** `pulled_apart` lists the edges that grew too long by the two bones whose shares differ most
  between their ends, with the place of the worst at rest. Run it on every pose. A pair that belongs together, such as
  these two, needs a longer hand-over or helper bones. A pair that does not, such as a hand and a thigh, is a stray
  share to remove.
- **Bones that do nothing.** `np.bincount(joints.ravel(), weights.ravel(), minlength=len(names))` adds up what each
  bone carries. One with less than a whole vertex's worth moves nothing you can see, or pulls at a few strays.

## Tell a fold in the cloth from the body

The front of loose shorts hangs well ahead of the hip joint. Cloth that turns evenly with the thigh folds in under the
belt and stands out below it, which reads as a swollen thigh. Before you slim the leg, hide the shorts and look at the
skin alone in the same pose. If the swelling has gone, measure the cloth. Take its side outline from belt to hem, lay a
straight edge along it and read the deepest hollow:

```python
from itertools import combinations
from greenware.motion.shares import turn_shares

def notch(outline):
    """The deepest hollow behind a straight edge, in metres. Rows of (forward, up), from the top down."""
    p, deepest = np.asarray(outline, float), 0.
    for a, c in combinations(range(len(p)), 2):
        (forward, up), rows = p[c] - p[a], p[a:c] - p[a]
        deepest = max(deepest, (up * rows[:, 0] - forward * rows[:, 1]).max() / np.hypot(forward, up))
    return deepest

HIP = [0, 0, .92]
hips = Skeleton(("hips", "near", "far", "thigh"), (None, "hips", "hips", "hips"), [[0, 0, 1], HIP, HIP, HIP])
front = np.column_stack((np.zeros(32), np.full(32, -.12), np.linspace(.99, .68, 32)))  # 12 cm ahead of the joint
even = np.clip((.99 - front[:, 2]) / .25, 0, 1)                                        # the thigh's share, belt to hem

def worn(degrees, sooner):
    turns = {"near": degrees / 3, "far": degrees * 2 / 3, "thigh": degrees}
    pose = hips.pose({name: rotate([1, 0, 0], -angle) for name, angle in turns.items()})
    shares = turn_shares(1 - (1 - even) ** (1 + sooner), 3)
    return deform(front, np.tile(range(4), (len(front), 1)), shares, pose)[:, 1:] * [-1, 1]

for degrees in (30, 60, 90):
    print(degrees, [round(1000 * notch(worn(degrees, sooner))) for sooner in (0, 1, 2.5)])
```

| Thigh lifted by | Even | `sooner` = 1 | `sooner` = 2.5 |
| --- | --- | --- | --- |
| 30 degrees | 31 mm | 23 mm | 20 mm |
| 60 degrees | 45 mm | 22 mm | 32 mm |
| 90 degrees | 27 mm | 0 mm | 3 mm |

- **Hand the front of the cloth to the thigh sooner.** A higher `sooner` does that and leaves both ends where they
  were. Some hollow is right, because a lifted thigh makes a corner with the belly.
- **Tune it at several bends.** The strongest setting is best at 30 degrees here, and worse than the middle one at 60.
  The right amount depends on the garment, so do not copy a number.
- **Leave the seam and the belt alone.** Fade the change out at the centre seam, or its stitches zigzag, and in the
  strip under the belt, or a belly comes through when the knee is high.
- **Check the heaviest bodies too.** In one fighting game the hollow on nine men went from 19 to 32 mm down to 9 to 16
  in a fighting stance, and from 42 to 64 mm down to 14 to 29 in a duck. On the two heaviest, skin and shorts then
  crossed in more frames. Those are the game's own measurements, with its own cloth and its own amount.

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

- **Look at the worst frame.** Pictures at even times miss it. Count `new_crossings` in every frame of a move, then draw
  the frame with the most from each camera the game uses. More crossings that nobody can see may be a fair price.
- **Drive it by every angle that matters.** A shoulder corrected by the lift of the arm alone is wrong whenever the
  collarbone is somewhere else at that lift, and that differs between the way up and the way down. Measure both ways.
- **Pick its region by place, not by bone.** Where a garment's panels meet, vertices of two bones can share one place.
  Move only the one bone's, and the seam opens. `posed_volume(...).seam` is the widest such opening.
