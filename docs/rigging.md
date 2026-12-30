# Rigging and animation in Python

The geometry, the rig and the performance can live in three small modules. Build the rig on the same
landmarks as the mesh. Keep named actions and pose tests separate from the material pass. A rigid
hinge on a door usually needs just a moving part. A sleeve spanning an elbow needs weighted vertices.

The [rigging skill](../src/greenware/guide/skills/greenware-rig-animate/SKILL.md) has an executable
ribbon program. Start from its exported bundle or your own. These functions run in Python without
starting a renderer, Blender or an animation service. NumPy is already part of Greenware.

## Which frame is this in?

| Argument | Units and space |
| --- | --- |
| `a.bone(at=..., toward=...)` | Pivot and direction relative to the parent’s **bone** frame. Local +Z follows the segment. |
| `a.part(mesh(...), on=bone)` | Positions relative to the bind frame of that bone. Supply **bone names** for the weight columns. |
| `Skeleton(names, parents, pivots)` | Joint centres in the asset's bind frame, in metres. Parent before child. |
| `rig.pose(rotations, shifts)` | A turn about each pivot and a displacement in the realigned axes of the resting asset. Both inherit the parent. |
| Result of `pose` | One bind-to-posed 4 by 4 matrix for each name in order. A point is a column vector. |
| `greenware.read(...).parts` | Delivered bind positions in the asset's frame and influences in the delivered bone order. |

### Aim and inspect a two-link chain

```python
import numpy as np
from greenware import read
from greenware.motion import Skeleton, two_bone, deform

asset = read("out/ribbon")
rig = Skeleton.from_built(asset)
# Stem and tip pivots are at 0 and .30 metres. The end of the strip is at .60.
bend = two_bone(*rig.pivots, [0, 0, .60], target=[0, 0, .48], pole=[0, -1, .30])
assert not bend.fallback and bend.error_m < 1e-6
m = rig.pose({"stem": bend.upper, "tip": bend.lower})
print(rig.joints(m))
for part in asset.parts:
    if part.joints is not None:
        moved = deform(part.positions, part.joints, part.weights, m)
        print(moved.min(0), moved.max(0))
```

The pole is a **point** on the intended side of the bend. For a knee, mark a point in front of
the knee, then inspect the side view. Solve in the rest frame of the chain. With a moving parent,
first apply its inverse bind-to-posed matrix to the target and pole. For example, for a rigid parent
matrix `m`, use `m[:3, :3].T @ (point - m[:3, 3])`. This keeps a foot still as the pelvis moves.
The resulting turns go directly on the upper and lower bones. Do not apply the upper rotation twice.

The solver preserves segment lengths. It projects impossible targets to the reachable range and
reports the distance in `error_m`. The deterministic fallback resolves a collinear pole or missing
direction. When the chain is straight, give it a small bend and a stable pole before interpolation.
Test for abrupt changes of side. Limits, body balance, joint twist and contact timing are author
choices. A human knee, a bird's leg and a folding cab do not share them.

### Fit and flex

Use automatic weighting first. For hardware, give `a.skin("buckle", rigid=clasp)`. For a fitted layer,
try `a.skin("sleeve", over="arm")`. Keep the body independent and use a slot for a replaceable outfit.
For an exact strip of skin or a crease, use named columns in `mesh(weights=...)` and omit other skin
rules on that group. Give a copied edge the same bone names, values and physical position. Rounding can
break a clearance that worked in float64. Repeat the checks using the exported influences.

For a fold that caves in, inspect a section perpendicular to the bone. Restore supporting rings,
ease the influence across them, or add a helper at the pivot turned through part of the angle. Compare
the actual section area, outline and gap in the bind, an intermediate pose and the deepest bend.
A stable joint centre does not rule out collapse of the surrounding surface.

### Swing a loose end

A fitted jacket follows the body. A loose tab may lag because the buckle accelerates. Give the tab
its own child at the attachment and fade its influence away from the sewn edge. `swing` integrates a
small-angle damped hinge offline, including gravity and acceleration at the tip.

```python
from greenware.motion import rotate, swing

times = np.arange(121) / 60
parent = np.tile(np.eye(4), (len(times), 1, 1))
parent[:, 1, 3] = .045 * (1 - np.cos(np.pi * np.clip(times / .28, 0, 1)))
angles = swing(times, parent, pivot=[0, 0, .25], tip=[0, 0, .12],
               axis=[1, 0, 0], frequency=3., damping=.6, limits=(-8., 14.))
turns = np.stack([rotate([1, 0, 0], angle) for angle in angles])
```

Use increasing times in seconds. Supply the parent's rigid bind-to-posed matrices. The output is in
degrees. Choose limits from measured free space, inspect the attachment and sample the fastest part
of the movement. The solver does not simulate collisions, stretch or folds. For a loop, include lead-in
cycles and check the join. Bake the resulting tracks once. The game can play the sampled motion
without this solver.

## Export a named action

To add 15 mm of travel to the ribbon example, replace its `nod` action with this version.
Greenware stores the keys with the geometry and writes a glTF animation for each action.

```python
# 45 degrees about the resting X axis, then back to rest.
q = np.deg2rad(45) / 2
rest = (0, 0, 0, 1)
a.clip("nod", times=[0., .35, .8],
       rotations={"tip": [rest, (np.sin(q), 0, 0, np.cos(q)), rest]},
       translations={"stem": [(0, 0, 0), (0, 0, .015), (0, 0, 0)]})
```

Use one shared clock per action. Begin at zero and supply at least two times. Times must still
increase after conversion to 32-bit seconds. Each mapped bone name or handle needs one value per
key. Supply active xyzw quaternions about the bind pivot and shifts in metres along the resting
asset axes. Parent motion is inherited. Omitted channels hold the rest transform. Greenware
normalizes nonzero rotations and interpolates turns along the short arc. Add intermediate poses
for turns at or near 180 degrees, and for longer arcs.

Use a unique name starting with an ASCII letter, then letters, digits, underscores or hyphens,
up to 64 characters. Case-only duplicates, `test` and `RESET` are reserved. Select the take by
name in the game. The first animation in a single-asset file is the diagnostic `test` sweep.
Every far level carries the same actions. A combined scene omits the sweep and gives each action
the name `placement.action` so two placements can play separately. Slot meshes follow their owner's
bones. Choose looping and root travel in the game.

Check a time between keys after rebuilding.

```python
from greenware import read
from greenware.motion import Skeleton

delivery = read("out/ribbon")
print(delivery.clips)  # Authored names and lengths in seconds
matrices = delivery.pose("nod", .175)
print(Skeleton.from_built(delivery).joints(matrices))
```

The sampler holds the first and last poses outside the clip. It returns the same matrix layout as
`Skeleton.pose`. Validate the received animation in the target engine separately. A geometry picture
shows the bind pose. The matrix diagnostic checks the bone sweep.

## Delivery

Check a continuous movement with a fixed camera as well as presentation angles. Report planted foot
drift, changing clearance, turning seams, the worst section loss, missing tracks and layers. Check
the actual game import and the saved project after a revision. Keep a copy of the underlying
high-detail mesh and repeat the hard bends after [surface reduction](retopology.md). An offline
pose preview and the diagnostic sweep are separate from an authored game clip.

For an engine-by-engine regression with named actions, see [Check an imported bend](playback.md).

## Imported movement and pose corrections

For a standard T-pose SOMA source install the runner extra. The
[human motion reference](../src/greenware/guide/skills/greenware-humanoid/references/motion.md)
covers both readers, the coordinate conversion, rest assumptions and grip review.
Use [the synthetic import test](../tests/test_soma.py) to follow a rotated reference
from a numeric archive through an axis change into a built clip and back out.

For a dense bend, select a patch of triangles and retain its bind positions. Pass
the same vertex order at each pose to greenware.motion.correctives.area_change.
Use square metres for the minimum rest area. Degenerate rest faces return NaN.
Report how many faces were excluded. Inspect low percentiles and outliers on
the mesh, since folding cloth can compress on purpose. Use separate tests
for winding, intersections and lighting.

To prototype a local correction, express each example and the current upper-arm
direction in chest coordinates. Use a consistent feature scale. Add a twist
descriptor if directions alone make distinct poses coincide. Store an artist's
vertex displacements in that same frame. Include a neutral key with zero
displacement. Evaluate corrective_weights(direction, examples, radius=1.0)
and sum the weighted displacements over examples. Exact keys reproduce
their examples. Outside all supports the residual vanishes. Between keys it
also blends with the uncorrected surface. Compare held-out poses before
baking. Recompute normals or transform their tangent planes. Check sleeves
and seams separately. This is an offline helper. A client needs its own
playback implementation for live pose-dependent deformation.

For background casts see [crowd placement and portrait UVs](../src/greenware/guide/skills/greenware-humanoid/references/crowd.md).
