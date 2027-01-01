---
name: greenware-humanoid
description: Author a clothed humanoid game character with a skeleton and swappable outfits, and check how its body and clothes move together.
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
- For more than one person, follow [Make many people from one figure](references/figure-families.md) before you add the second. It covers what belongs in the shared base, suggested ranges for the controls, and how to check a finished face.
- Work in metres at the Greenware API boundary. When porting a Z-up model to Three.js, check a known landmark and the facing direction after import. For a Greenware model facing −Y, `(x, y, z)` maps to `(x, z, -y)`. A built GLB already has the basis conversion, so load it in its exported frame.
- Keep the joint hierarchy and humanoid roles stable across variants. Convert geometry into the bind space of the bone it is attached to. Preserve ordered loops on both sides of the shoulder, elbow, hip, knee and wrist. Use a smooth weight ramp around each pivot, with up to four normalized influences per vertex. Keep the left and right limb weights local to their respective chains.

## Fit the visible joins and outfit

- Check jaw, neck and hands under the same exposure and lighting. Trace apparent colour steps through material base colour, vertex colour and normals. Match the neck and hand transition on the underlying meshes before judging any fade over the seam. Use front, profile and three-quarter views.
- Skin fitted garments over the body or bind them with explicit adjacent-joint weights. Keep hard pieces such as buckles on their intended bone. Put each interchangeable group in a slot. When an outfit covers part of the body, hide covered triangles for that outfit and keep the skin exposed by alternate outfits. Check cuffs, hems and collars during a turn and a deep bend.
- Draw hair cards as strips along their own paths with `geom.ribbon_guide`. Start each one just inside the scalp, facing away from the head, and check temples, ears and crown as the head turns. `discover(ids=["geom:guides"])` has the call.
- Follow [Finish the face and the hair](references/face-and-hair.md) for lashes that stay on a moving lid, brows, layers of hair, bare scalp and seams that stay sharp up close.
- Attach small rigid pieces such as nails, studs and buckles to the bone of the surface they sit on, and test them in a fist and a deep bend as well as at rest. In every pose each one should stay within a few millimetres of its surface.
- Give a lining the same weights as the shell over it and set it a few millimetres inside. Two layers with different weights cross as soon as an arm is raised.
- Change the fit of a finished outfit with one function of position that the body and every garment pass through. Layers then keep their order. Moving one layer alone opens gaps where it overlapped another.
- Establish a stable skin-driven outfit before enabling simulation. Fit collision capsules to the exported body. Check cloth in the same pose sequence with simulation off and on. Measure edge stretch against garment rest lengths and inspect slipping, clipping and pins. Include a usable skinned outfit when compute support is unavailable.

## Keep skin and soft tissue natural

Look at the chest, spine, shin, shoulder and ankle from half a metre, in colour and in clay. Shading can hide a ridge or invent one. Compare the lightest and the darkest skin, women and men.

- **No corner at the midline.** A section written in `abs(x)` meets its mirror image at a corner, which shows as a folded line down the breastbone and spine. Round the floor of the fold over about 5 to 12 mm. Smoothing also fills it: on nine women it took away a quarter of the depth between the breasts. Measure the depth before and after and give it back over a wider, rounded dip, so that cleavage stays as noticeable with soft sides. Give clothing over it the same change, pulled a little straighter, then look steeply down the neckline. Skin that ends just under a hem can leave a gap there, so run it further down. For a single hard crease on a finished mesh, `soften_folds` in `greenware.measure.patch` opens it.
- **No flat-sided limbs.** Around a shin the surface should turn steadily. On 18 fighters, 31 to 37 degrees of turn within 12 degrees of bearing read as a ridge from knee to ankle, and 21 to 27 did not.
- **Relief at its real size.** Skin furrows are [0.005 to 0.1 mm deep](https://pmc.ncbi.nlm.nih.gov/articles/PMC9838641). A colour patch used as height, or a pore map stretched over a body, reads as dents. Let patches change colour only.
- **Sweat as a film.** Small mirror-smooth beads turn black where they do not face a light and look like pits on dark skin. Vary the roughness gently instead.
- **Shade from shape.** Work out how much light a fold loses from how deep it lies. Do not paint a line. Use less of it on the darkest skin, where it would hide the form.
- **Hair along the limb.** Lean body hair one way, vary its length, and thin it out up the thigh. Two crossed layers read as scratches.

## Validate the exported character

1. Start with a neutral turntable, then inspect shoulder raise, elbow flex, fist closure, a walking step and a planted turn. Review the actual exported GLB in the target viewer. Check knees from the side, swing arms against the opposite leg, and follow the support foot through contact and lift.
2. Verify joint names and weights, bind alignment, texture and material assignments, and slot defaults. For a fixed pose identical across versions, compare framing, the face and hands, and garment clearances.
3. Keep the detailed build and make an independently reproducible game mesh. Follow [Humanoid retopology and decimation](references/retopology.md) when reducing a skinned character. It covers the exported pose frame, protected contacts, sample selection and the review of a rejected reduction.
4. Import or pose its motion with `greenware-rig-animate`. It can also write a plain walk from the figure's own legs, or fix both hands to an object (`technique:walk-and-hold`). Then follow [Review the dressed character in motion](references/motion.md) for clothes, shoulders and hands.
5. Follow [Cloth, soft tissue and muscle](references/secondary-motion.md) when the character needs movement on top of its skeleton in a real-time player.
6. For many copies in one scene, `discover(ids=["technique:crowds"])` spreads faces, outfits and clip phases so neighbours differ, and chooses each copy's level. For background people that nobody walks up to, start from `example:bystanders`. Its README covers optional pictures of faces and clothes, with or without an image tool.

For focused Greenware examples of binding and gait, open `example:surveyor`. Use `greenware-rig-animate` for explicit skinning and motion checks and `greenware-retopologize` for topology and reduction. In the Saltline workshop, `marks.py` defines the joint landmarks, `figure.py` builds the shared rig, and `redline.gw.py` and `afterglow.gw.py` are the individual character entry points.
