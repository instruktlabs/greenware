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
Test for abrupt changes of side. Limits, body balance and contact timing are author choices. A human
knee, a bird's leg and a folding cab do not share them. For a knee or an elbow, also give the solver
its [hinge](#let-the-thigh-turn-with-the-knee).

### Let the thigh turn with the knee

A solver can put the knee in the right place and still leave the thigh bone rolled. Each link takes the shortest
turn to its new direction, which ignores the way the knee bends. With the pole off to one side the knee then bends
sideways, and the skin between the hip and the knee is wrung like a cloth. It looks like bad weights, and no weights
mend it. Give `two_bone` the axis that the knee bends about at rest:

```python
from greenware.motion import Skeleton, hip_angles, past_range, two_bone

leg = Skeleton(("hips", "thigh", "shin", "foot"), (None, "hips", "thigh", "shin"),
               [[0, 0, 1], [.1, 0, .9], [.1, -.01, .5], [.1, 0, .08]])  # a left leg that faces -Y
MOVES = {"step ahead": ([.1, -.3, .25], [.1, -1, .55]),
         "knee out": ([.15, -.3, .3], [.45, -.8, .6]),
         "round kick": ([.72, -.3, .85], [.5, -.3, 1.6])}

def hip(move, hinge):
    target, pole = MOVES[move]
    bend = two_bone(*leg.pivots[1:], target=target, pole=pole, hinge=hinge)
    pose = leg.pose({"thigh": bend.upper, "shin": bend.lower})
    return hip_angles(leg, pose, pelvis="hips", thigh="thigh", shin="shin", foot="foot")

for move in MOVES:
    plain, hinged = hip(move, None), hip(move, [1, 0, 0])
    print(move, round(abs(plain.slack)), "->", round(abs(hinged.slack)), past_range(hinged))
```

| Move | Thigh bone off its own knee | With `hinge` |
| --- | --- | --- |
| step ahead | 0 degrees | 0 degrees |
| knee out | 31 degrees | 0 degrees |
| round kick | 49 degrees | 0 degrees |

- The hinge is the axis about which a right-handed turn folds the lower link back. For a knee on a figure that faces
  -Y it is +X on both legs. An elbow that hangs down folds the other way, so its hinge is -X.
- The joint positions are the same with and without it. Give the foot its own turn afterwards, because the shin now
  rolls too.
- On a rig you cannot solve again, such as a game's own animation, put a surface bone at the hip as a child of the
  thigh. Turn it about the thigh's length until it lines up with the knee, and move the thigh's weights to it. Keep
  trusting the knee until it is within about 5 to 15 degrees of straight, then ease to the foot's direction. Work it
  out [after the last correction](#turn-the-added-bones-last) the game makes to the leg.
- The hip takes the turn, so share it there with [helper bones](#keep-a-deep-bend-full-with-helper-bones). A limp leg
  can roll right round. Turn the surface by 0.9 times the sine of the angle there, so that it never jumps at half a turn.

On dressed fighters this was the cause of most of what looked like poor skinning. In a high kick the thigh bones of
all 18, women and men, sat 97 to 117 degrees off the knee. The skin between the top of the thigh and the knee wound
round by 69 to 89 degrees. With the surface turned to the knee it winds by 11 to 13 there, and by 2 to 4 in a low or
spinning kick.

### Check the pose before the skin

No skin makes an impossible angle look natural. Before you change weights, padding or a garment, measure the pose.
`hip_angles` and `trunk_angles` read one pose of a rig, and `past_range` lists what lies outside `SUGGESTED_RANGE`.
It warns and changes nothing.

| Angle | Look twice past | Resting adults reach about |
| --- | --- | --- |
| Thigh behind the body | 25 degrees | [17](https://pmc.ncbi.nlm.nih.gov/articles/PMC8167346/) |
| Thigh in front | 115 degrees | 128, measured with the knee bent |
| Thigh out to the side | 50 degrees | 33 |
| Thigh across the midline | 25 degrees | 14 |
| Turn of the thigh, either way | 40 degrees | 42 to 44, or [inward 38 for women and 29 for men](https://pmc.ncbi.nlm.nih.gov/articles/PMC6089031/) in college athletes |
| Side bend and turn of the whole trunk | 30 and 40 degrees | varies with the person |

The limits are suggestions for trained people. Pass your own with `limits=` for a dancer, a stylised figure or an
animal. The hip is read in the order motion labs use, forward, then out, then turn, so you can set a pose beside a
paper or a recording. In that order `out` stops at 90 degrees. Raise the thigh past level to the side and `out` comes
back down while `forward` jumps towards 180, so a warning about a `forward` that large means the leg is too high to
the side. Read the turn of a thigh from the bent knee, as `hip_angles` does. The thigh bone's own roll can be far off.

1. **Move the pelvis, not only the leg.** A level pelvis forces the whole kick into one hip. In one
   [recorded head-height kick](https://doi.org/10.6084/m9.figshare.12925757.v1) the hip opened 53 degrees to the side
   while the pelvis banked 62. Hold the foot and the chest where they are, and search the tilt, turn and bank of the
   pelvis for the least total excess over the limits at each key. Let the spine take about half of what is left. Turn
   the pelvis about the hip of the moving leg, so that the leg keeps its reach.
2. **Scale the path to the leg.** A foot path drawn for one body opens a shorter leg further. Scale its height by leg
   length, then check the shortest and the longest legs, and check that the strike still lands where it should on a
   taller opponent.
3. **Ease the knee with the foot.** When a planted foot is handed from one solver to another, blend the direction of
   the knee over the same time. A knee that switches at the end jumps in one frame. A foot that is still high needs
   [time to come down](motion-checks.md#bring-a-raised-foot-down) as well.
4. **Then mend the surface**, in the order weights, helper bones, corrective offsets.
5. **Test every correction again, switched off, after the pose or the roll changes.** On the same fighters a tuck
   under the seat and flesh that lagged behind the outer hip both looked necessary while the thigh was wrung. Once it
   turned with the knee, both made the shape worse and were removed.
6. **Judge it beside the same body standing**, in the same view and light with the camera fixed to the bone. Use a
   light, a short and a heavy body. A groove between two muscles belongs there if it is also there at rest and stays
   straight.

A muscle can have a bone of its own, at its belly, that swells a little with effort. For a glute, 8% at full drive
back and out was enough. Keep it inside the outline of the muscle. Used to fill a gap, it pushes out a ridge on a
fuller body.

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
from greenware.motion.shares import turn_shares

NAMES = ("upper", "near", "far", "lower")
ELBOW = np.array([0, 0, .3])

def four_shares(t):
    """Shares for parent, near, far and child from the child's old share."""
    return turn_shares(t, 3)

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

The four shares sum to one, keep the mean turn at `t` and use at most three bones, so a vertex has room for one more.
Bones a step of d degrees apart keep the cosine of d / 2: steps of 30 degrees keep 0.97, 45 keep 0.92 and 60 keep
0.87. For a tighter joint ask `turn_shares` for more steps. `greenware.motion.shares` is experimental, so its names
may change.

A twist about the length of the arm gives the same numbers, but it still wrings the skin over those 20 cm. Spread it
[along the limb](#spread-a-twist-along-the-limb) instead.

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
from greenware.motion.shares import part_turn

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

**Split swing from twist at a ball joint.** Swing is the shortest turn that takes the bone's rest direction to its new
one. Twist is what is left, about the bone's length. Take a share of each and apply the twist first. They need not be
equal: on two dressed characters the hips used 1/3 and 2/3 of the swing, with .12 and .45 of the twist, because the
seat barely follows a twisting thigh. That is `part_turn(turns, 1 / 3, axis=down, twist=.12)` for the near one, where
`down` is the way the thigh runs at rest. In a front kick the worst 5% of the seat went from 43% of its distance from
the hip joint to 92% on one, and from 47% to 93% on the other.

**Fold a waist over its whole height.** When the trunk bends forward, the belly gets shorter by its distance from the
joint times the turn in radians. With the joint 16 cm behind the belly, 50 degrees take away 14 cm. Hand over within 8
cm and there is not enough skin to take it from: on a plain oval trunk the belly dropped 37 mm below the top of the
belt and through itself. Begin at the belt's upper edge instead, with everything under the belt on the pelvis alone,
and end at the lower ribs. Over those 20 cm the same bend kept the belly above the belt, with no crossing, though it
squeezed the front to a quarter of its length at the worst place. At 60 degrees even that was too short. Then turn
more at the hips, or add a [correction](pose-correctives.md) that is driven by the bend and eases in before that.

**Know what it costs.** A fuller joint has less room, so its surface can now meet itself and its crease is tighter.
In a spinning kick, with the leg swung back and twisted, visible inside-out cloth rose from 0.98 to 1.66 cm² on one
character and from 0.84 to 2.08 cm² on another. Strongly compressed triangles in the crease went from about 2% to
6% in high kicks. Most of that came from the pose. With the thigh [turned with the
knee](#let-the-thigh-turn-with-the-knee) and the pelvis opened into the kick, the cloth showed 0.31 and 0.33 cm². A
narrow hand-over gains less: over 10 cm, on 31 rings of 24 points, this sleeve at 130 degrees has 3.8% of its
triangles squeezed below half their length with helpers and 3.2% without.

- Plan a contact where the surface now meets, such as the midline between the thighs, and a small press where the thigh meets
  the belly.
- A crease that runs out to the outline looks like a sharp point. Give the sides of the joint part of the wide fold at its
  back, so that the crease ends inside the outline. Rescaling the ring at the fold barely helps.
- Helpers change only the surface. If a joint folds further than a real one,
  [correct the pose](#check-the-pose-before-the-skin) first.
- Bones and weights look the same on every renderer. A correction that only runs in GPU compute is missing on the fallback.

**Measure more than one thing**, because one can improve while another gets worse: the distance kept from the joint,
the inside-out cloth a camera can see, [new crossings](pose-correctives.md#find-lost-volume-and-new-crossings),
strongly compressed triangles, the width of the outline from many views and the distance from each clothing point to
the skin point it was nearest at rest. Sorting points by angle around the limb gives false alarms. Use the deepest
poses and every kind of move, and keep one check that fails on the old rig. `audit_motion` from `greenware.retopology`
reports a clip whose helper tracks were left out when the bend is deep enough to turn triangles over.

### Spread a twist along the limb

A forearm turns over along its whole length. A rig often puts that turn into the hand alone, so the skin is wrung at
the wrist, or into the lower arm, so it is wrung at the elbow. Helper bones at that one joint keep the limb round and
leave the wringing where it is. Give it the length of the limb:

```python
import numpy as np
from greenware.motion import Skeleton, deform, rotate
from greenware.motion.correctives import principal_stretches
from greenware.motion.shares import part_turn, turn_shares

ALONG, WRIST = [0, 0, 1], .25                            # the forearm runs up from an elbow at 0
ROLLS = ("roll_1", "roll_2", "roll_3")
arm = Skeleton(("forearm", *ROLLS), (None,) + ("forearm",) * 3, [[0, 0, WRIST * k / 3] for k in range(4)])

z, around = np.meshgrid(np.linspace(0, WRIST, 51), np.arange(32) * 2 * np.pi / 32, indexing="ij")
skin = np.column_stack((.04 * np.cos(around.ravel()), .04 * np.sin(around.ravel()), z.ravel()))
k = np.arange(50 * 32)
side = k // 32 * 32 + (k + 1) % 32
faces = np.vstack((np.column_stack((k, side, side + 32)), np.column_stack((k, side + 32, k + 32))))

hand = rotate([1, 0, 0], 40) @ rotate(ALONG, 80)         # the wrist bends 40 degrees and the hand turns over by 80
rolls = {name: part_turn(hand, 0, axis=ALONG, twist=step / 3) for step, name in enumerate(ROLLS, 1)}

def taken(start, end, steps):
    """The least radius kept and the longest stretch when the skin turns between two heights."""
    weights = turn_shares((skin[:, 2] - start) / (end - start), steps)
    bones = np.tile([0, 3] if steps == 1 else range(4), (len(skin), 1))
    posed = deform(skin, bones, weights, arm.pose(rolls))
    return np.linalg.norm(posed[:, :2], axis=1).min() / .04, principal_stretches(skin, posed, faces)[:, 1].max()

for place in ((.20, .25, 1), (.20, .25, 3), (.05, .23, 3)):
    print(place, np.round(taken(*place), 2))
```

| Where the skin turns | Radius kept | Longest stretch |
| --- | --- | --- |
| The last 5 cm, two bones | 0.77 | 1.58 |
| The last 5 cm, with roll bones | 0.97 | 1.69 |
| 18 cm of forearm, with roll bones | 0.97 | 1.16 |

- **Split the turn first.** `part_turn` with `axis` takes the twist and the swing apart. Here `share=0` leaves the
  bend out. The last roll bone has all of the twist and none of the bend, so the wrist that follows it only has to
  bend.
- **Weight by distance along the bone.** That is the first argument of `turn_shares`. Start where the elbow's own
  hand-over ends and stop where the wrist's begins. Where a roll bone stands does not matter, since a turn about the
  bone's length is the same from any point on it. Space them out anyway: they are easier to find in an engine.
- **An upper arm goes the other way.** Its bone carries the twist already, and the shoulder should have none. Add
  children of the upper arm that take it back: `share=0` with `twist=-1` at the shoulder, then `-2/3` and `-1/3`. The
  elbow end stays on the arm itself. Give `two_bone` its [hinge](#let-the-thigh-turn-with-the-knee) first, so that the
  twist is real.
- **Mind the ends.** A twist past half a turn takes the other way round and jumps. So does one on a limb that swings
  to point back along its rest direction, and close to that it changes fast. An arm bound hanging comes near it
  overhead, and one bound straight out to the side does not.
- The skin of a thin limb stretches less: the shear is the turn in radians times the radius, over the length it has.

Bake the tracks as for [helper bones](#keep-a-deep-bend-full-with-helper-bones): `part_turn` takes the `xyzw` rows of
a clip as well. Give clothing over the limb the same shares.

### Turn the added bones last

Helper, roll and surface bones follow another bone. Their tracks in a clip fit the clip's own pose. A game often solves
the limb again after that, to plant a foot, soften a landing or reach a handle. The joint then has a new angle and the
added bones still have the old one. Here a clip bends a knee, and the game changes the bend:

```python
import numpy as np
from greenware.motion import Skeleton, deform, rotate
from greenware.motion.shares import turn_shares

KNEE = np.array([0, 0, .3])
z, around = np.meshgrid(np.linspace(0, .6, 61), np.arange(48) * 2 * np.pi / 48, indexing="ij")
leg = np.column_stack((.05 * np.cos(around.ravel()), .05 * np.sin(around.ravel()), z.ravel()))
shares = turn_shares((leg[:, 2] - .2) / .2, 3)
rig = Skeleton(("upper", "near", "far", "lower"), (None, "upper", "upper", "upper"), [[0, 0, 0], KNEE, KNEE, KNEE])

def skin(knee, added):
    """The surface with the knee at one bend and the helpers worked out from another."""
    turns = {"near": added / 3, "far": added * 2 / 3, "lower": knee}
    pose = rig.pose({name: rotate([1, 0, 0], angle) for name, angle in turns.items()})
    return deform(leg, np.tile(range(4), (len(leg), 1)), shares, pose)

for clip, solved in ((70, 60), (20, 110), (130, 20)):
    off = np.linalg.norm(skin(solved, clip) - skin(solved, solved), axis=1).max()
    print(clip, solved, round(1000 * off), "mm")
```

| Bend in the clip | Bend after the game's correction | Skin out of place by |
| --- | --- | --- |
| 70 degrees | 60 degrees | 6 mm |
| 20 degrees | 110 degrees | 50 mm |
| 130 degrees | 20 degrees | 60 mm |

- **Keep one order in every frame.** Play and blend the clips, make every correction to the limb, then turn the added
  bones, once. Cloth, and anything else that reads the skin, comes after that.
- **The more skin a bone carries, the worse it gets.** One fighting game gave each thigh a surface bone and turned it
  before the step that puts the feet down. After a kick that was blocked from too close, the middle of the thigh stood
  24 to 48 cm away from its own bone, on all 18 fighters. Turned last, it stayed within 1 cm. Those are the game's own
  measurements.
- **Test the frames with a correction in them.** A clip played alone cannot show this. Compare the added bones as the
  game drew them with ones worked out again from the same pose. The difference should be nothing.

### Raise an arm with its collarbone

**Share the lift.** In [adults measured on bone pins](https://pmc.ncbi.nlm.nih.gov/articles/PMC2657311/) the arm
turned 2.1 to 2.4 degrees in its socket for each degree that the shoulder blade turned. So the blade takes about 30%
of a lift, and the near helper at 1/3 does that for the skin. The collarbone itself rose only about 6 degrees and
swung back about 16. If a rig has a collarbone bone and no shoulder blade, give that bone less than the third: a third
of a 120 degree lift is 40 degrees, and on a collarbone of 16 cm that raises the joint 10 cm.

Solve the arm once for its direction, turn the collarbone a little of the way there, and solve again from where the
joint is now. The hand stays on its mark:

```python
import numpy as np
from greenware.motion import Skeleton, rotate, two_bone

NAMES = ("chest", "collar", "upper", "fore", "hand")
LEFT = Skeleton(NAMES, (None, *NAMES[:-1]),              # a left arm held out to the side, on a figure that faces -Y
                [[0, 0, 1.2], [.02, 0, 1.42], [.18, 0, 1.42], [.46, .01, 1.42], [.71, 0, 1.42]])
ROOT, JOINT, ELBOW, WRIST = LEFT.pivots[1:]

def reach(goal, pole, share=.2):
    """Turns that put the hand on goal. Once the arm is raised, the collarbone goes share of the way to it."""
    goal, pole = np.asarray(goal, float), np.asarray(pole, float)
    chain = dict(hinge=[0, 0, -1])                       # the forearm folds forward
    arm = two_bone(JOINT, ELBOW, WRIST, target=goal, pole=pole, **chain).joint - JOINT
    lift = np.degrees(np.arccos(-arm[2] / np.linalg.norm(arm)))              # 0 hangs and 90 is level
    ease = np.clip((lift - 30) / 60, 0, 1)
    out = JOINT - ROOT
    way = np.degrees(np.arccos(out @ arm / np.linalg.norm(out) / np.linalg.norm(arm)))
    collar = rotate(np.cross(out, arm), share * ease ** 2 * (3 - 2 * ease) * way)
    goal, pole = (ROOT + collar.T @ (p - ROOT) for p in (goal, pole))        # as the turned collarbone sees them
    bend = two_bone(JOINT, ELBOW, WRIST, target=goal, pole=pole, **chain)
    return {"collar": collar, "upper": bend.upper, "fore": bend.lower}

MOVES = {"overhead": ([.25, -.05, 1.9], [.6, .3, 1.7]), "ahead": ([.15, -.5, 1.4], [.4, 0, 1.1]),
         "hanging": ([.22, -.05, .92], [.3, .5, 1.1])}
for name, (goal, pole) in MOVES.items():
    moved = LEFT.joints(LEFT.pose(reach(goal, pole)))
    print(name, "moves the joint", (1000 * (moved[2] - JOINT)).round(), "mm")
    assert np.allclose(moved[4], goal)
```

Overhead the joint rises 36 mm, in a reach ahead it comes 35 mm forward, and a hanging arm leaves it where it was. The
start at 30 degrees, the full effect at 90 and the share of .2 are choices, not measurements. Set them by eye, with
the arm down, in a guard and overhead.

**Use one rule for both walls of the armpit.** The skin passes from the trunk to the arm in front, behind, over the
top and down in the pit. If the front and the back were weighted apart, they disagree where they meet. Two points in
one place whose shares differ by d come apart by 2 d sin(turn / 2) times their distance from the axis of the turn. At
90 degrees and 8 cm out, a difference of .1 opens 11 mm. That tears a seam, and on one surface it pinches or stretches
the strip between.

So work out the share from the place alone, with one formula that runs on without a step all the way round:
`turn_shares((points - joint) @ along / width + .5)`, where `along` is the way the arm runs at rest. Let `width`
change smoothly with the height if the cap needs a longer hand-over than the pit, but never by which wall a point is
on. Bind the arm well away from the side. Beside a hanging arm the chest lies just as far along it, and the formula
takes it for arm. `posed_volume(...).seam` gives [the widest
opening](pose-correctives.md#find-lost-volume-and-new-crossings) in a pose.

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
