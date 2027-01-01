# Greenware in three.js

Load an asset with its materials, far levels and gameplay data. The [bench](../../examples/trailstop/README.md)
is a small first import. Try [Aurora Pass](../../examples/aurora_pass/README.md) for a rig and moving parts.

## Install and place a model

Use a private local package. Open PowerShell in the checkout and choose a fresh output folder.

```powershell
New-Item -ItemType Directory -Path out/three-package -ErrorAction Stop
npm pack ./importers/greenware-three --ignore-scripts --pack-destination out/three-package
```

If the [import exercise](../../docs/engines.md#read-a-bundle-in-the-game) already created
`delivery/bench`, use it. Otherwise export the original bench once.

```powershell
greenware export --bundle out/bench --out delivery/bench --runtime
```

In the game's project, install `out/three-package/greenware-three-0.0.0.tgz` by local path
beside `three` (at least 0.180.0). Serve the whole exported directory at `/bundles/bench/`.
Use localhost for development and HTTPS for deployment. Keep the trailing slash on its URL.
The first load and every replacement need Web Crypto to check the inventory and the
link from each GLB to its sidecar. Copy the entire exported folder together, including
`bench.files.json`. A plain HTTP address on another computer lacks this check.

```js
import { Group } from "three";
import { loadBundle } from "greenware-three";

const holder = new Group();
scene.add(holder);
const folder = new URL("/bundles/bench/", location.href);
const roles = {}; // Add a project material here, for example { frame: paintedMetal }.
let asset = await loadBundle(folder, "bench.gw.json", { roles });
holder.add(asset);
```

Move the holder in game coordinates. Add game-owned children such as interaction prompts
there. Keep the reader's root for its far-level selection, skeleton and material bindings.
See `asset.userData.greenware` for the sidecar and `asset.userData.greenwareLoaded` for the
loaded GLBs. The [matrix](../../docs/engines.md) checks these against the expected bytes.

## Revise an asset

Build and export under the same asset name to a separate folder. Load the replacement before
detaching the old object. Passing `previous` restores compatible material choices, clothing
visibility, joint poses and the selected damage state. Keep gameplay state and placement on the holder.
Inspect the new object before making it active. If any chosen material has no unique matching
surface, the load rejects. Keep the original and load a separate copy without `previous`
to decide where that paint belongs.

```js
const revised = new URL("/bundles/bench-v2/", location.href);
const next = await loadBundle(revised, "bench.gw.json", { roles, previous: asset });
holder.add(next);
holder.remove(asset);
asset = next;
holder.updateMatrixWorld(true);
```

A rejected promise leaves the first object in place. On `FAILED_BUNDLE` inspect the missed
target with `picture` or `measure` and rebuild. Renaming a failed folder cannot make it a
delivery. For `BAD_BUNDLE` recover all the files of one revision together.

## Blend between far levels

Build with `levels(..., blend=True)` and call `blendLevels` before each render. Each level then slides
into the next one as the camera moves away, so the change between them does not show.

```js
import { blendLevels } from "greenware-three";

function frame() {
  blendLevels(asset, camera);
  renderer.render(scene, camera);
}
```

It blends over the last 35% of each level's distance. Pass `{ over: 0.2 }` for a shorter blend.
Without the call the levels change at once, as before.

The blend is one ordinary morph target on each mesh, so shadows and skinned meshes follow it. A
textured built-in material such as `MeshStandardMaterial` also has its texture coordinates moved,
through `onBeforeCompile`. `WebGPURenderer`, node materials and your own `ShaderMaterial` do not get
that step, so a texture can slide a little on the surface there. See
[level blends](../../docs/level-blends.md) for what is exact and what is not.

## Pose a moving part

Use the stable key in `asset.userData.greenware.joints`. For the
[Pipit truck](../../examples/pipit/README.md) this lowers the tailgate halfway.

```js
import { setJoint } from "greenware-three";
const levelsMoved = setJoint(asset, "tailgate", -45);
```

Use absolute degrees for hinges and metres for slides. Zero restores the imported
pose. Repeating a value has no extra effect. A call checks the travel limits and
the joint on every level before moving any of them, including the hidden ones.
The full-detail sockets and collision objects move with their parent.

Call `holder.updateMatrixWorld(true)` after posing and before saving, especially when
the renderer has yet to run. Save the holder with `toJSON()` and reopen it with
`ObjectLoader`. On revision
the same value applies around the new pivot. A narrower limit, a changed axis
on a posed joint or a manual transform that disagrees with the saved pose stops the
replacement. Keep the old object or choose an explicit value on it with `setJoint`
before retrying. A placement made before the reader recorded rest poses cannot
recover or detect hand edits to joints. Import alongside it and compare first.
Give moving parents and children explicit keys. Keep game children on the holder and reconnect
any socket attachments after replacing the asset.

## Figures that move

three.js measures a skinned figure once, in the pose it first draws. A clip that carries the figure away from there
makes it vanish in the middle of the view, and a click on it misses. The importer makes each figure's bounds follow its
bones instead. This covers the bundle's clips, your own clips, bones you pose in code, a character moved through its
placement in a scene and copies from `SkeletonUtils.clone`. Figures outside the view are still skipped.

You do not need to set `frustumCulled = false`. To use bounds of your own, set the mesh's `boundingSphere`. Set it to
`null` to follow the bones again.

An `ObjectLoader` copy comes back as plain three.js objects. Call `followFigures` on it once:

```js
import { ObjectLoader } from "three";
import { followFigures } from "greenware-three";

const reopened = followFigures(new ObjectLoader().parse(saved));
```

## Load an asset from a game's content store

If the game already keeps approved bytes, pass a function that reads by file name. It
may return an ArrayBuffer or typed array, directly or as a promise. Keep the original
`.gw.json` sidecar, `.files.json` inventory and every level GLB. This example reads a Map named `approved`.

```js
import { loadBundleBytes } from "greenware-three";

const plant = await loadBundleBytes(name => approved.get(name), "potted.gw.json", { roles });
holder.add(plant);
```

On a revision use the new Map with `{ roles, previous: plant }` and the same replacement
sequence. SHA-256 requires a secure context. The byte reader checks the inventory and each
GLB's link to the sidecar before parsing the model. It refuses external references and
unrecognized required extensions. It supports Greenware's meshopt web copy. A digest
catches mixed files. The game still decides which sources to trust. Use URLs for scenes.

## Check normal and occlusion maps

On the imported `MeshStandardMaterial`, inspect `normalMap`, `normalScale`,
`aoMap` and `aoMapIntensity`. The normal map uses the mesh's tangents.
Occlusion reads red and can use the same image as roughness and metalness.
The matrix reads these live bindings and their pixel sizes. A project edit
with different X and Y normal strengths has no single glTF scale.

## Use your own materials

Call `bindRoles(asset, roles)` after editing the role table. Pass a three.js material for
each exact, case-sensitive name. The importer lists missing names in the console and in
`asset.userData.greenwareUnmapped`. The original materials remain on those parts.

- For two-sided sheets, use the full name such as `leaf_TwoSided` and `THREE.DoubleSide`.
- To change one instance, assign its mesh's `material` directly. Binding again keeps that choice.
  Use a separate material. Changing a shared material in place affects every user of it.
  To clear a choice, set the mesh's `material` to `undefined` and call `bindRoles` again.
- Removing a role and binding again restores the original. For an ObjectLoader copy, keep
  the source asset loaded until the change is complete or reload the source.
- On a dressed character, `setSlotVisible(asset, "coat", false)` hides that slot at every
  distance. Pass `true` to show it. The return value counts matching meshes. Two garments
  can share a role and still have independent overrides.
- For a model with `gameplay.damage`, `setDamage(asset, name)` displays that named state
  on all levels. An unknown name throws. Attached Greenware props keep their own state.
  The game controls collision and damage rules.

Import these functions from `greenware-three`. For animated materials see
[behaviours](../../docs/behaviours.md).

## Load a scene

Serve the scene folder over localhost or HTTPS. Call
`await loadBundle(folderURL, "ridge_lake.scene.gw.json")` with its own sidecar name.
Add the returned root to your scene. Placement roots carry
`userData.greenwarePlacement` with `index`, `asset` and `bundle`. Each copy has its
own transform and skeleton where applicable. Repeated placements share geometry.
The scene holds full detail at rest. Load a bundle from `assets/` directly for far
levels, a test clip or an individual revision. Loading a new scene creates a new root.
For a dressed character, the skinned objects are siblings of the placement root. Their
`userData.greenwareSkinFor` equals the root's `userData.greenwareNode`. A garment also has
`userData.greenwareSwapSlot` with its name and placement index. Hide that object to change
one outfit. Move or pose the character through its placement root and skeleton.

For a static scene, give every placement a unique `key` in Python. Keep the root returned by
`loadBundle`. To revise it after placement or an ObjectLoader save, call
`await updateScene(root, revisedFolderURL, "ridge_lake.scene.gw.json")`. It checks the new bundle
and existing mesh layout before editing the original objects. Project transforms, visibility,
attached children and replacement materials stay. Use a separate project material for texture
edits. The comparison checks bindings and repeat settings. It cannot detect a change to the pixels
of the same texture. Move a retired placement outside the root before updating. The helper refuses
a conflicting name or changed geometry. Load moving or skinned revisions separately.

`sceneEnvironment(root)` returns null or a detached suggestion with `background`, `fog` and
`lights`. To use all of it in a new THREE.Scene called `game`, assign `game.background` and
`game.fog` and call `game.add(proposal.lights)`. The project chooses its shadow camera. Import
and update leave existing project settings alone. See [Ridge Lake](../../docs/terrain.md).

## Size-sensitive web games

Start with an ordinary runtime copy. For a separate web copy, run
`greenware export --bundle out/character --out game-web --runtime --compress meshopt`.
The asset and scene loaders install three.js's MeshoptDecoder when the copy requires it.
An application's own GLTFLoader must call `loader.setMeshoptDecoder(MeshoptDecoder)`.
For a bundled application, include the three.js decoder module with the game. A loader
with no decoder cannot read this copy. To share with other engines, leave off
`--compress meshopt` and use the ordinary GLBs.

The encoder uses Node and the pinned meshoptimizer 1.1.1 archive. Run `npm ci` at the
Greenware checkout before exporting. Compare the export's byte totals. Texture bytes
are unchanged and small assets can grow. Greenware checks that decompression reproduces
each source buffer view byte for byte.
