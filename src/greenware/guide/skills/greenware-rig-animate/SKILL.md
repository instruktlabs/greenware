---
name: greenware-rig-animate
description: Rig and animate any Greenware asset, characters included. Import motion or pose it by hand, and check joints, skin weights, foot slip and loose clothing.
metadata:
  tool: greenware
  stage: deformation
---

# Rig a model and verify its motion

## Confirm the workspace

Call `discover(capabilities=True)` or run `greenware discover --capabilities` in the project. Match
`workspace` and its root to the project folder. If a different project or nothing answers over MCP,
tell the user and use the command line in the intended folder. With neither route, stop before writing.
If Greenware gives a wrong result or no usable next step, record the command, expected and actual
results in `.greenware/notes.md`, tell the user and try another route if possible.

## Learn from a working rig

Read `discover(ids=["example:surveyor"])` or run
`greenware examples --copy example:surveyor --out programs` in a fresh workspace.
This is a small rigging study. Read the workshop README and `verify.py`. Build
once with the vest, then set `vest` to false and leave height and stride alone.
Compare the planted boots, joint names and motion on both versions. Judge the
character's anatomy and materials separately against the visual brief.

For your own character, match the reference camera for a relaxed pose and
raised arms. Rotate each forearm. If the rig has finger controls, curl the fingers.
Inspect both sides of shoulder straps for a pinched armpit or floating fastener.
During a step, follow the line of sight and transfer of weight above the planted
foot. A joint can hit its key while the surface or gesture still looks wrong.

## Set up the bind

1. Save a baseline build and identify what should bend, pivot, detach or stay still. Use a hinge for a
   rigid door. Use bones where the surface crosses a moving joint. Keep the rig and motion scripts beside
   the program, independent of its material recipes. Keep the authored rest pose and the game's animation
   overrides separate.
2. Mark the pivot centres in metres. Inspect clay from front, side, back and both three-quarters.
   Leave several ordered rings across each bend, one at the pivot and support on both sides. If a bend
   is already crushed, use `greenware-retopologize` before pruning triangles.
3. Add the parent first. A bone's `at` and `toward` are in its parent's frame. Its own +Z follows the
   segment. When placing a mesh on it, transform positions and normals into that bone's bind frame.
   Keep names stable and assign humanoid roles only where anatomically correct.
4. Start with automatic weights. Use `a.skin("clasp", rigid=bone)` for fixed hardware,
   `a.skin("jacket", over="body")` for fitted clothing or explicit columns for a controlled fold.
   Keep the body independent. `a.slot("outerwear", groups=["jacket"])` lets the wardrobe change.
   For explicit weights use up to four nonzero names per row, summing to one. Omit that group from
   skin rules. At a locked seam, copy the same coordinates, bone names and shares to both sides.
   Use the same precision across the join. For close layers, try `mesh(..., weights=shares,
   weight_bits=16)` and check the clearance again after import. The default is eight bits.

## Try one bend

Save as `programs/ribbon.gw.py`. The program builds a strip at rest and checks whether
the pole puts the bend on the negative Y side. The separate `nod` clip animates the tip.

```python
import numpy as np
from greenware import Asset, mesh
from greenware.motion import Skeleton, two_bone


def build(p):
    a = Asset("ribbon")
    root = a.bone("stem", length=.30)
    a.bone("tip", on=root, length=.30)
    # One strip with shared rows across the bend.
    z = np.repeat(np.linspace(0., .60, 13), 2)
    points = np.column_stack((np.tile([-.04, .04], 13), np.zeros_like(z), z))
    faces = [(i, i + 1, i + 2) for i in range(0, 24, 2)]
    faces += [(i + 2, i + 1, i + 3) for i in range(0, 24, 2)]
    w = np.clip((z - .22) / .16, 0., 1.)
    strip = mesh(points, faces, two_sided=True, weights={"stem": 1 - w, "tip": w})
    a.part(strip, on=root, key="strip", group="ribbon", material="cloth")
    rig = Skeleton(["stem", "tip"], [None, "stem"], [[0, 0, 0], [0, 0, .30]])
    bend = two_bone(*rig.pivots, [0, 0, .60], target=[0, 0, .48], pole=[0, -1, .30])
    pose = rig.pose({"stem": bend.upper, "tip": bend.lower})
    assert bend.error_m < 1e-6 and rig.joints(pose)[1, 1] < 0
    q = np.deg2rad(45)/2
    rest = (0, 0, 0, 1)
    a.clip("nod", times=[0., .35, .8],
           rotations={"tip": [rest, (np.sin(q), 0, 0, np.cos(q)), rest]})
    return a
```

```sh
greenware build --program programs/ribbon.gw.py
greenware picture --bundle out/ribbon --clay
```

## Author and inspect a performance

- Load the **exported** skeleton with `Skeleton.from_built(greenware.read("out/ribbon"))`.
  Use `rig.pose(rotations, shifts)` for each sample. Turns use rest-aligned 3 by 3 rotations about
  named pivots. `greenware.motion.rotate(axis, degrees)` makes one. Shifts use metres. Children
  inherit the parent's transform. `rig.joints(pose)` gives the resulting joint centres.
- For a planted hand or foot, inverse-transform the target and pole by the moving parent first.
  Pass the root, joint, tip and these two points in one rest frame to `two_bone`. Its two turns are
  relative. Plot the knee from the side. A pole is a point on the desired side, not a direction.
  For a knee or an elbow also pass `hinge`, the axis it bends about at rest. Without it the thigh can
  be rolled far from its own knee, and the skin between them is wrung however good the weights are.
  Inspect `error_m` for overreach and `fallback` for an ambiguous bend. Adjust the pelvis or contact
  if needed. Check heel and toe separately through the stance interval.
- Use `greenware.motion.deform(positions, joints, weights, pose)` on world bind positions. Joint IDs
  index the same matrix order. Decode packed weights before use. Test a straight limb, the deepest
  bend, midpoints and moving contact, then recheck after delivery. Measure cross-section loss,
  winding, seam gap, clothing crossings and drift in metres. Preserve a comparison in side view.
- Check the pose before the skin. `hip_angles` and `trunk_angles` measure it and `past_range` warns.
  `slack` should be near zero. If a hip is past its range, tilt and turn the pelvis into the move and
  scale the foot's path to the leg. `discover(ids=["technique:joint-pose"])` gives the calls and limits.
- Mend a joint in this order: pose, weights, helper bones, corrective offsets. After any change of pose,
  try each later correction switched off, because it may now do harm. If good weights still cave in
  at a deep bend or twist, add two helper bones at the joint's pivot, as children of the parent bone,
  turned 1/3 and 2/3 of the way. `discover(ids=["technique:helper-bones"])` gives the shares. Put them
  as explicit columns on every layer that crosses the joint, footwear and shadow mesh included. The
  automatic rules ignore helpers or open the seam. Give the helpers tracks in every clip, also after a
  retarget: left at rest, they bend worse than no helpers. If the game solves the limb again, as when it plants a
  foot, work them out after that. At a hip or shoulder, share swing and twist
  separately. The fuller surface can meet itself, so check the crease and add a contact if needed.
- Spread a forearm's or upper arm's twist along the limb, not at the wrist or elbow. `part_turn(turns, 0, axis=along,
  twist=1/3)` from `greenware.motion.shares` is a roll bone's part, and `turn_shares` weights the skin by distance.
- After each change, run `greenware.measure.posed` on the deepest poses: volume kept, new crossings and whether they
  show, inside-out cloth, drift of the clothes, and which two bones pull the skin apart.
  `discover(ids=["technique:posed-surface"])` has the calls.
- If a crease or a squeezed joint is still there, the experimental functions in
  [references/pose-correctives.md](references/pose-correctives.md) measure it and fit offsets.
- Fitted clothing follows its weights. For a loose tab use a separate child pivot and
  `greenware.motion.swing(times, parent, pivot=anchor, tip=end, axis=axis)`. Times are seconds.
  Parent matrices are bind-to-posed transforms. Apply the returned angles with `rotate`. Keep the
  attachment fixed, bound the swing and inspect collisions. This hinge model has no cloth solver.
- Bake named actions with `asset.clip(name, times=..., rotations=..., translations=...)`.
  Start at zero, share one increasing clock in seconds and use one xyzw quaternion or shift in
  metres per key per bone. Both use rest-aligned asset axes. Include intermediate keys on big
  turns. Play by name. `test` is the diagnostic. Check `greenware.read("out/ribbon").clips` and
  sample `.pose("nod", .175)` between keys.
- A motion made elsewhere goes onto the exported GLB instead, with its contacts and events on one
  clock. Follow [references/imported-motion.md](references/imported-motion.md) to retarget it, review
  it or pose a short set by hand. `discover(ids=["technique:portable-motion"])` gives the calls.
- For a looping walk, or hands fixed to a pole, crate or bat, `discover(ids=["technique:walk-and-hold"])` gives
  the calls (experimental). Look at the result from the side and the front before you keep it.
- Measure a clip before you call it done. `discover(ids=["technique:motion-checks"])` gives foot travel in each stance,
  one-frame catches with their joint and time, and whether a jump falls. Name the landings you meant.
- When an added layer of motion ends, fade it to exactly zero before the base motion takes over, or the joint jumps.
- Run `from greenware.retopology import audit_motion` and `audit_motion(built, substeps=4)` on
  each level with clips. Check `problems` by clip, part and `peak_s`. Fix collapsed and reversed
  triangles. This samples quarter intervals and cannot rule out other folds or clothing contact.
- Check actual playback after import. Report exactly which authored clips, tracks, attachments,
  layers and changes survived save, reopen and replacement. A test sweep alone proves no authored
  action. Use `greenware-check-asset` for the delivery checks. Give the user a full-body clip and
  close views of the hardest-moving regions, plus any limits.
