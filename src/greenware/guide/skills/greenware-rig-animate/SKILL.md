---
name: greenware-rig-animate
description: Rig and animate a Greenware asset. Check joints, skin weights, foot slip, loose clothing and imported motion.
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
  Inspect `error_m` for overreach and `fallback` for an ambiguous bend. Adjust the pelvis or contact
  if needed. Check heel and toe separately through the stance interval.
- Use `greenware.motion.deform(positions, joints, weights, pose)` on world bind positions. Joint IDs
  index the same matrix order. Decode packed weights before use. Test a straight limb, the deepest
  bend, midpoints and moving contact, then recheck after delivery. Measure cross-section loss,
  winding, seam gap, clothing crossings and drift in metres. Preserve a comparison in side view.
- Fitted clothing follows its weights. For a loose tab use a separate child pivot and
  `greenware.motion.swing(times, parent, pivot=anchor, tip=end, axis=axis)`. Times are seconds.
  Parent matrices are bind-to-posed transforms. Apply the returned angles with `rotate`. Keep the
  attachment fixed, bound the swing and inspect collisions. This hinge model has no cloth solver.
- Bake named actions with `asset.clip(name, times=..., rotations=..., translations=...)`.
  Start at zero, share one increasing clock in seconds and use one xyzw quaternion or shift in
  metres per key per bone. Both use rest-aligned asset axes. Include intermediate keys on big
  turns. Play by name. `test` is the diagnostic. Check `greenware.read("out/ribbon").clips` and
  sample `.pose("nod", .175)` between keys.
- Run `from greenware.retopology import audit_motion` and `audit_motion(built, substeps=4)` on
  each level with clips. Check `problems` by clip, part and `peak_s`. Fix collapsed and reversed
  triangles. This samples quarter intervals and cannot rule out other folds or clothing contact.
- Check actual playback after import. Report exactly which authored clips, tracks, attachments,
  layers and changes survived save, reopen and replacement. A test sweep alone proves no authored
  action. Use `greenware-check-asset` for the delivery checks. Give the user a full-body clip and
  close views of the hardest-moving regions, plus any limits.

For a two-hand carry or an externally generated human take, see the greenware-humanoid
motion reference. Check both the authored sockets and the path of the free joints between
keys. Import a known asymmetric turn before accepting a source coordinate conversion.

Use `compare_views` with the vision extra on synchronized poses, including the
frame before and after contact. Replay the camera exactly, then compare another angle.
A heatmap can locate a change. Check actual joint paths and anchor drift independently.

For held-out replay clips export a `greenware.capture/1` set, run `qa_run` and
compare duplicate frames and regional motion against the baseline. Check world-space
contact and gameplay timing in the source traces. See `docs/qa.md`.

For a fixed-clock handoff, use `greenware.motion.interchange.bind_rig`,
`performance`, `animated_glb` and `read_performance` on an exported copy.
Record the actual rest pose, semantic roles, source revision, contacts and events.
Pass absolute glTF local transforms here. In an author program, `asset.clip` takes
program-frame deltas. Validate a full playback in the target client, including the
first and last samples. For selecting and blending compatible takes, see
`greenware.motion.transitions` and `docs/portable-motion.md`.
For relative shape changes on that clock, declare matching controls,
append named deltas with `greenware.motion.morphs.morphed_glb`, then
verify the real weights with `read_performance` and a second player.
Check `docs/morph-targets.md` for order, units and compression.

For a twisting face on a narrow triangle, check the raw angle alongside
the area-weighted tail. Try `greenware.motion.stability.stabilize_offsets`
on relative offsets in the moving frame before normal generation. Check
the displacement budget, pins and all mixed weights in the decoded asset.
See `docs/pose-correctives.md` for limits.
