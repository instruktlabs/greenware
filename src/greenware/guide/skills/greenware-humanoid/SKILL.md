---
name: greenware-humanoid
description: Author a clothed humanoid game character with a skeleton, swappable outfits and motion.
metadata:
  tool: greenware
  stage: deformation
---

# Author a Greenware humanoid

## Confirm the workspace

Call `discover(capabilities=True)` or run `greenware discover --capabilities` in the project. Match
`workspace` and its root to the project folder. If a different project or nothing answers over MCP,
tell the user and use the command line in the intended folder. With neither route, stop before writing.
If Greenware gives a wrong result or no usable next step, record the command, expected and actual
results in `.greenware/notes.md`, tell the user and try another route if possible.

## Build the character around its rig

- Start with a neutral T-pose and a table of joint centres. Check body height, shoulder and hip width, limb lengths and stance against the character brief before adding surface detail. Use the same table for the body, garment fit and collision shapes.
- Keep one editable figure program that emits the body, head, hands, hair and outfit groups. Keep proportions, materials and slot choices editable independently. Use a clothed default build for gallery renders and downloadable models.
- Work in metres at the Greenware API boundary. When porting a Z-up model to Three.js, check a known landmark and the facing direction after import. For a Greenware model facing −Y, `(x, y, z)` maps to `(x, z, -y)`. A built GLB already has the basis conversion, so load it in its exported frame.
- Keep the joint hierarchy and humanoid roles stable across variants. Convert geometry into the bind space of the bone it is attached to. Preserve ordered loops on both sides of the shoulder, elbow, hip, knee and wrist. Use a smooth weight ramp around each pivot, with up to four normalized influences per vertex. Keep the left and right limb weights local to their respective chains.

## Fit the visible joins and outfit

- Check jaw, neck and hands under the same exposure and lighting. Trace apparent colour steps through material base colour, vertex colour and normals. Match the neck and hand transition on the underlying meshes before judging any fade over the seam. Use front, profile and three-quarter views.
- Skin fitted garments over the body or bind them with explicit adjacent-joint weights. Keep hard pieces such as buckles on their intended bone. Put each interchangeable group in a slot. When an outfit covers part of the body, hide covered triangles for that outfit and keep the skin exposed by alternate outfits. Check cuffs, hems and collars during a turn and a deep bend.
- Attach small rigid pieces such as nails, studs and buckles to the bone of the surface they sit on, and test them in a fist and a deep bend as well as at rest. In every pose each one should stay within a few millimetres of its surface.
- Give a lining the same weights as the shell over it and set it a few millimetres inside. Two layers with different weights cross as soon as an arm is raised.
- Change the fit of a finished outfit with one function of position that the body and every garment pass through. Layers then keep their order. Moving one layer alone opens gaps where it overlapped another.
- Establish a stable skin-driven outfit before enabling simulation. Fit collision capsules to the exported body. Check cloth in the same pose sequence with simulation off and on. Measure edge stretch against garment rest lengths and inspect slipping, clipping and pins. Include a usable skinned outfit when compute support is unavailable.

## Validate the exported character

1. Start with a neutral turntable, then inspect shoulder raise, elbow flex, fist closure, a walking step and a planted turn. Review the actual exported GLB in the target viewer. Check knees from the side, swing arms against the opposite leg, and follow the support foot through contact and lift.
2. Verify joint names and weights, bind alignment, texture and material assignments, and slot defaults. For a fixed pose identical across versions, compare framing, the face and hands, and garment clearances.
3. Keep the detailed build and make an independently reproducible game mesh. Follow [Humanoid retopology and decimation](references/retopology.md) when reducing a skinned character. It covers the exported pose frame, protected contacts, sample selection and the review of a rejected reduction.
4. Follow [Import and qualify humanoid motion](references/motion.md) for retargeting a motion source to the exported skeleton and reviewing movement, contacts and wardrobe fit on the game character.
5. Follow [Cloth, soft tissue and muscle](references/secondary-motion.md) when the character needs movement on top of its skeleton in a real-time player.

For focused Greenware examples of binding and gait, open `example:surveyor`. Use `greenware-rig-animate` for explicit skinning and motion checks and `greenware-retopologize` for topology and reduction. In the Saltline workshop, `marks.py` defines the joint landmarks, `figure.py` builds the shared rig, and `redline.gw.py` and `afterglow.gw.py` are the individual character entry points.

## Identity, expression and deformation

Use the same neutral identity across roles. Fit shape in several matched views, then reserve
a different view to catch errors. Inspect the eyelid wrapping the eye, iris occlusion, nasal
sill, cheek pad, lip seal and chin profile in matte and shaded renders. Separate a posed smile
from base pigment. Check that cheek, lower lid and mouth corners move together. Judge small
lighting and texture changes in motion. Keep fitted source data and terms with the recipe.

Sweep the arms from carry through front reach, side reach, across the chest and overhead.
Show both armpit folds, clavicle and shoulder cap in clay. Inspect the garment and normals
after applying the same motion. Compare the packed mesh with and without correctives.
Watch for a crease turning into a shelf between two individually clean poses. Exercise
the fallback client. See references/motion.md for the offline SOMA conversion workflow.

## Check against reference views

With permitted references, use matched landmarks across neutral front, three-quarter and profile views. See `docs/landmarks.md` or discover `landmarks`. Mark visible points explicitly and verify the vertex mapping to the template. Use manual measurements or `greenware.measure.landmarks.local_glr` with trusted local files. Keep model files and identifiable inputs out of shared assets. Fit one shape with `python -m greenware.measure.multiview measurements.npz fit.npz` and the runner extra. Check unused anchors, eyelids, nose, ears and jaw under a new camera and expression. A small fit error alone cannot verify anatomy or likeness.

With a registered profile, fit bounded displacement fields to a small silhouette patch using `greenware.measure.silhouette.fit_silhouette`. Check the front and oblique views, return inside the nostrils, and nearby lid or lip motion. Do not let the outer contour drive hidden geometry.

For a local facial or joint defect, record visible surfaces in the exact pose. Trace review pixels with `greenware.measure.picking.pick_surface`, then use `greenware.measure.sculpt.edit_surface` on the same indexed rest mesh with the surrounding loops pinned. Check thickness and collisions at full blink, smile or reach. Preserve the original and compare an unused camera. See `docs/surface-hits.md`.

For repeatable OpenCV checks with the vision extra, use `compare_views` on matched
images or `qa_run` on a `greenware.capture/1` manifest. Include an unlit owner map
to distinguish eyelid from hair or cloth from skin. Inspect crops at native resolution.
Reserve unseen cameras, light and motion for final review. Match camera, frame and
exposure within each pair. A heatmap can reveal a change without proving improvement.

## Hair cards

Block the part, silhouette and face-framing locks with separate open Bézier guides.
Follow the root-to-tip order and preserve the scalp origin when exporting from Blender.
Discover `Blender guides` for the editable workflow. Use `geom.ribbon_guide` with a
scalp-facing outward normal, positive tapered widths and restrained twist in radians.
Inspect the hairline, coverage behind the ears, intersections, backlighting and card
edges through head turns. Confirm the engine handles two-sided shading and alpha.

## Background groups

Use the [crowd workflow](references/crowd.md) to register portrait sheets, place repeatable
instances and verify spacing, appearance and animation at the intended viewing distances.
