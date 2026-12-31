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

For a fold that caves in, inspect a section perpendicular to the bone. Restore supporting rings, ease the
influence across them, or add [two helper bones](#keep-a-deep-bend-full-with-helper-bones) at the pivot, each
turned through part of the angle. Compare the actual section area, outline and gap in the bind, an
intermediate pose and the deepest bend. A stable joint centre does not rule out collapse of the surrounding
surface.

### Keep a deep bend full with helper bones

A vertex shared by two bones goes to the average of two places, and the average of two turns lies nearer the
joint than either. Two helper bones give the surface shorter steps. Put both at the joint's own pivot, as children of
the parent bone, and turn them 1/3 and 2/3 of the way. The surface then passes from parent to near, far and child.

Here `t` is the child's share under the old weights, on a sleeve that hands over across 20 cm:

```python
import numpy as np
from greenware.motion import Skeleton, deform, rotate

NAMES = ("upper", "near", "far", "lower")
ELBOW = np.array([0, 0, .3])

def four_shares(t):
    """Shares for parent, near, far and child from the child's old share."""
    s = 3 * np.clip(t, 0, 1)
    k = np.clip(np.rint(s), 1, 2).astype(int)
    d, row, w = s - k, np.arange(len(s)), np.zeros((len(s), 4))
    w[row, k - 1], w[row, k], w[row, k + 1] = (.5 - d) ** 2 / 2, .75 - d ** 2, (.5 + d) ** 2 / 2
    start, end = s <= .5, s >= 2.5
    w[start] = np.column_stack((1 - s, s, 0 * s, 0 * s))[start]
    w[end] = np.column_stack((0 * s, 0 * s, 3 - s, s - 2))[end]
    return w

z, around = np.meshgrid(np.linspace(0, .6, 61), np.arange(48) * 2 * np.pi / 48, indexing="ij")
sleeve = np.column_stack((.05 * np.cos(around.ravel()), .05 * np.sin(around.ravel()), z.ravel()))
t = np.clip((sleeve[:, 2] - .2) / .2, 0, 1)
arm = Skeleton(NAMES, (None, "upper", "upper", "upper"), [[0, 0, 0], ELBOW, ELBOW, ELBOW])

def kept(weights, degrees, axis=(1, 0, 0)):
    """The least distance from the elbow that any point keeps, as a share of its distance at rest."""
    turns = {"near": degrees / 3, "far": degrees * 2 / 3, "lower": degrees}
    pose = arm.pose({name: rotate(axis, angle) for name, angle in turns.items()})
    posed = deform(sleeve, np.tile(range(4), (len(sleeve), 1)), weights, pose)
    return (np.linalg.norm(posed - ELBOW, axis=1) / np.linalg.norm(sleeve - ELBOW, axis=1)).min()

two_bones = np.column_stack((1 - t, 0 * t, 0 * t, t))
for degrees in (90, 130, 160):
    print(degrees, kept(two_bones, degrees).round(2), "->", kept(four_shares(t), degrees).round(2))
```

| Turn of the elbow | Two bones keep | With helpers |
| --- | --- | --- |
| 90 degrees | 0.71 | 0.97 |
| 130 degrees | 0.42 | 0.93 |
| 160 degrees | 0.17 | 0.89 |

A twist about the length of the arm gives the same numbers. The four shares sum to one, keep the mean turn at `t` and use
at most three bones, so a vertex has room for one more.

**Give the shares to every layer.** Use named columns in `mesh(weights=...)` on each part that touches the joint: skin,
fitted clothes, piping, shadow mesh and footwear. The automatic rules do not know what a helper is for. `smooth=True`
gives it no weight, and the default rule gives some to the parent's part alone, which opens the seam at the joint without a
warning. `a.skin("cuff", over="arm")` does copy the shares from the skin below. On this sleeve at 90 degrees, a cuff 5 mm
outside it and left on two bones sinks up to 10 mm into it. With the same shares no point does.

**Make seams turn together.** Points in the same place need the same shares. Where panels overlap, average the shares of
all the layers within a short reach, such as 14 mm on a person. A coarse shadow mesh takes that average and adds
nothing to it.

**Give the helpers their motion.** Nothing turns a helper for you. A joint without a track stays at rest. Helpers left
at rest keep no more distance than two bones do, and turn more triangles over. In a program, bake their tracks into
each clip. `asset.clip` takes turns from rest, so a helper's key is part of the child's key at the same time. Save the
block above and this one as `programs/elbow.gw.py`:

```python
from greenware import Asset, mesh

def part_turn(turns, share):
    """A share of each xyzw turn, the short way round."""
    q = np.asarray(turns, float)
    q = np.where(q[:, 3:] < 0, -q, q)
    size = np.linalg.norm(q[:, :3], axis=1, keepdims=True)
    half = share * np.arctan2(size, q[:, 3:])
    return np.hstack((q[:, :3] / np.maximum(size, 1e-12) * np.sin(half), np.cos(half)))

def build(p):
    a = Asset("elbow")
    upper = a.bone("upper", length=.3)
    for name in ("near", "far"):
        a.bone(name, on=upper)
    a.bone("lower", on=upper, length=.3)
    k = np.arange(60 * 48)
    side = k // 48 * 48 + (k + 1) % 48
    faces = np.vstack((np.column_stack((k, side, side + 48)), np.column_stack((k, side + 48, k + 48))))
    skin = mesh(sleeve, faces, two_sided=True, weights=dict(zip(NAMES, four_shares(t).T)))
    a.part(skin, on=upper, key="skin", group="arm", material="cloth")
    half = np.radians([0, 65, 130, 0]) / 2
    turns = np.column_stack((np.sin(half), 0 * half, 0 * half, np.cos(half)))
    a.clip("bend", times=[0, .3, .6, 1], rotations={
        "near": part_turn(turns, 1 / 3), "far": part_turn(turns, 2 / 3), "lower": turns})
    return a
```

- Give a helper the child's own `at` and `toward`, and no humanoid `role`. If the child also shifts, give the helper the same
  share of the shift.
- With that same rest pose, a game can set the helpers after each animation update in place of baked tracks. A helper's
  local rotation is the slerp from the child's rest rotation to its present one, by 1/3 or 2/3.
- Retargeting fills only the bones it knows, so work out the helper tracks afterwards. A take for an exported GLB holds whole
  local rotations, so use that slerp from the child's rest rotation there, not `part_turn`. If you add helpers to a rig that
  already has takes, [bind it again and write each take again](portable-motion.md). After a retarget inside an engine, check
  that the helpers move.
- The built-in `test` sweep turns each bone alone, helpers included, and then all of them by one angle. Judge the joint on a
  clip of your own.

**Split swing from twist at a ball joint.** Swing is the shortest turn that takes the bone's rest direction to its new one.
Twist is what is left, about the bone's length. Take a share of each and apply the twist first. They need not be equal: on
two dressed characters the hips used 1/3 and 2/3 of the swing, with .12 and .45 of the twist, because the seat barely
follows a twisting thigh. In a front kick the worst 5% of the seat went from 43% of its distance from the hip joint to 92%
on one, and from 47% to 93% on the other.

**Know what it costs.** A fuller joint has less room, so its surface can now meet itself and its crease is tighter. In
a spinning kick, with the leg swung back and twisted, visible inside-out cloth rose from 0.98 to 1.66 cm² on one
character and from 0.84 to 2.08 cm² on another. Strongly compressed triangles in the crease went from about 2% to 6%
in high kicks. A narrow hand-over gains less: over 10 cm, on 31 rings of 24 points, this sleeve at 130 degrees has
3.8% of its triangles squeezed below half their length with helpers and 3.2% without.

- Plan a contact where the surface now meets, such as the midline between the thighs, and a small press where the thigh meets
  the belly.
- A crease that runs out to the outline looks like a sharp point. Give the sides of the joint part of the wide fold at its
  back, so that the crease ends inside the outline. Rescaling the ring at the fold barely helps.
- Helpers change only the surface. If a joint folds further than a real one, correct the pose.
- Bones and weights look the same on every renderer. A correction that only runs in GPU compute is missing on the fallback.

**Measure more than one thing**, because one can improve while another gets worse: the distance kept from the joint,
the inside-out surface a camera can see, strongly compressed triangles, the width of the outline from many views and
the distance from each clothing point to the skin point it was nearest at rest. Sorting points by angle around the
limb gives false alarms. Use the deepest poses and every kind of move, and keep one check that fails on the old rig.
`audit_motion` from `greenware.retopology` reports a clip whose helper tracks were left out when the bend is deep
enough to turn triangles over.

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

For a crease or a squeezed joint that better weights and helper bones do not mend, see
[Correct a surface in its poses](pose-correctives.md), which is experimental.
For an engine-by-engine regression with named actions, see [Check an imported bend](playback.md).
To add a captured or solved motion to a GLB you have already exported, see
[Put a motion on a rig you already exported](portable-motion.md).
