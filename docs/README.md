# Greenware guides

[Try Greenware](installation.md) with your own project or choose a starting point from the [example library](example-library.md). The examples come with both the Python package and the source checkout.

Explore a finished scene, study one component or follow the [optional revision tutorial](../README.md#build-a-bench).

## Choose the next task

For environment checks, compact output and preview commands, see [Check a Greenware client](client-checks.md).
For curved seams, thickness and backing surfaces, see [Fit a trim piece](fitted-openings.md).
For a captured motion on an exported rig, with contacts and events, see [Put a motion on a rig](portable-motion.md).
For a fast move that loses its shape between keys, see
[How many keys a fast move needs](portable-motion.md#how-many-keys-a-fast-move-needs).
For feet that slide, joints that catch and jumps that float, see [Check a clip](motion-checks.md). To write a walk, or
keep both hands on an object, see [Walk and hold](walking-and-holding.md). Both are experimental.
For an eyelid, a ripple or a dent that joints do badly, see [Add shape keys](shape-keys.md).
For lashes on a moving lid, layered hair and seams that stay sharp up close, see
[Lashes, brows, hair and fine marks](lashes-and-hair.md). It is experimental.
To change a mesh at a place you see in a picture, see [Edit a surface from a place you picked](surface-hits.md). For
thin triangles, folds and details from another mesh, see [Repair a patch of a mesh](surface-patches.md). For
creases and squeezed joints in a pose, lost volume, skin that passes through itself and clothes that leave the body, see
[Correct a surface in its poses](pose-correctives.md). All three are experimental.
To compare contact shapes with the drawn surface, clear a door through its whole swing, fit colliders along a bend or
work out a mass, see [Check that things fit](fit-checks.md). It is experimental.
For a room whose lights never move, see [Bake light into a texture](baked-light.md).

| I want to… | Start here | Check before moving on |
| --- | --- | --- |
| Give an agent a brief | [Author a model](authoring.md) | Open the PNGs and compare one measured dimension to the brief. |
| See the shape before painting | [Clay views](authoring.md#inspect-the-shape-in-clay) | Check front, profile, plan and both corners. Replay the same cameras with materials. |
| Find a loose part | [Pipit truck](../examples/pipit/README.md) | Check which surfaces touch and how a wheelbase change affects the cargo point. |
| Connect an agent or move a project | [Workspaces](workspaces.md) | Confirm the active root and targets. Keep local edits when upgrading. |
| Move to a newer Greenware | [Upgrade notes](upgrading.md) | Rebuild one asset the notes name, and look at it under a light. |
| Inspect a received model | [Program trust](program-trust.md) | Use `first_look` on the asset. Decide separately whether to run its code. |
| See what an edit changed | [Compare two pictures](vision.md) | Draw both with one saved camera. Look at more than one angle. |
| Review many views or a motion | [Review a set of captures](qa.md) | Keep some views out of sight while you work, then read those first. |
| Compare GLB files from any program | [Compare two GLB files](studio.md) (experimental) | Move one part, and read which node the changes fall on. |
| Draw an asset from a photo's camera | [Match a camera](landmarks.md) (experimental) | Hold one marked point back and read its error. |
| Make many people from one figure | [Figure families](../src/greenware/guide/skills/greenware-humanoid/references/figure-families.md) | Build one new person. Look at the face from three sides, at least 900 pixels tall. |
| Make a figure walk or carry something | [Walk and hold](walking-and-holding.md) (experimental) | Watch the soles and knees from the side, slowly. Read how far the object had to move. |
| Break a prop in two | [Broken pieces](broken-pieces.md) (experimental) | Look at both broken ends. Check each piece has its own collider. |
| Build a folder of programs | [Build many at once](authoring.md#build-a-folder-of-programs) (experimental) | Read the refused rows. The others are built. |
| Save a version or remix it | [Collections](collections.md) | Record the reviewed generation. Keep its credit through the next edit. |
| Deliver without shipping Python | [Game copies](collections.md) and [engine checks](engines.md) | Give the importer the runtime folder. Retain the author bundle for future revisions. |
| Update an object already in a game | [Rehearse an update](engines.md#rehearse-an-update) | Try a bad revision and a good one. Reopen the saved scene after both. |

## Explore the gallery

Start with the [observatory](../examples/gallery/README.md), the
[ship](../examples/aurelian/README.md) and [anchorage](../examples/berth/README.md),
or the [pump vault](../examples/pumpvault/README.md). Each workshop includes its source
and suggested edits. The figure shown in the vault is fan art of a third-party character.
It is not affiliated with or endorsed by its owner and is not covered by CC0 or Apache 2.0.
Only the vault environment is part of the showcase art. The [site guide](../site/README.md) covers the interactive viewer,
which uses [optimized GLBs](runtime-optimization.md). A viewer download omits the
editable program. Keep the source bundle for revisions.

## Practice a technique

- **Characters and moving props.** [Aurora Pass](../examples/aurora_pass/README.md)
  combines a skinned porter, a wheeled trolley and a shelter with a painted mural.
  Inspect the [behaviours](behaviours.md) the engine must reproduce. Use the
  [surveyor](../examples/surveyor/README.md) for [rigging and animation](rigging.md).
  Check the pose again after [reducing the surface](retopology.md).
- **Manufactured pieces.** [Exact edges](../examples/solid_edges/README.md) covers fillets
  and chamfers. For an organic closed mesh, try the [rock study](fairing.md). A still
  GLB from another tool [becomes a program](external-modeling.md).
- **Materials.** Use [shared dimensions, palettes and textures](family-textures.md) for a
  kit of matching parts. Try the [lantern](glow.md) to inspect a self-lit surface.
- **Landscapes and vegetation.** Build [Ridge Lake](../examples/ridge_lake/README.md),
  [place objects on slopes](terrain.md) and decide which environment settings to apply
  in the game. [Frostwater](../examples/frostwater/README.md) has a water-level change
  to check against the bridge and reeds. [Blend between far levels](level-blends.md) hides
  the change of mesh as the camera moves away. [Ribbons, leaves and hair cards](guides.md)
  follow a path from NumPy or Blender.
- **Crowds.** [Many copies of a few models](instancing.md) covers looks, levels, baked clips and a
  crowd example with its costs. [Generated pictures](generated-crowd-pictures.md) gives background people faces and cloth.

## Choose a destination

The [engine guide](engines.md) covers local setup, supported scene types and what the
readback proves. Each integration has different rules for project-owned work.

| Destination | First handoff |
| --- | --- |
| [three.js](../importers/greenware-three/README.md) | Load a bundle by URL or from game-owned bytes. Check the decoder before choosing a compressed delivery. |
| [Godot](../importers/greenware-godot/README.md) | Use the add-on or scripts. Give scene placements stable keys if they need to survive revisions. |
| [Roblox Studio](../importers/greenware-roblox/README.md) | Use a local place. Test the restore helper after reopening an editable model. |
| [Blender](../importers/greenware-blender/README.md) | Keep a copy of the saved file. Inspect weights and project edits before applying a transfer. |
| [Unity](../importers/greenware-unity/README.md) | Start with one bundle, a placed instance and a project material. |
| [Unreal](../importers/greenware-unreal/README.md) | Check a saved map and remember which placements share a native mesh. |
| [s&box](sbox.md) | Write static ModelDoc sources into a scratch project's Assets folder. [Verify the compiled result](sbox-editor.md). |

## Maintain the tool

Set up a checkout on Windows, macOS or Linux with the [installation guide](installation.md#work-from-a-clone),
then follow [CONTRIBUTING](../CONTRIBUTING.md) for focused checks. See the [operation reference](spec.md) for available commands, the [native wheel guide](native-wheel.md) for the optional compiled extension and [agent client comparisons](harnesses.md) to diagnose a missing tool, reply or image.
