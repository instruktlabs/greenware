# Greenware in Unreal Engine

Use editor Python to import a bundle into a local project. For a single prop, start
with the [bench](../../examples/trailstop/README.md). For a landscape, use the
[static scene workflow](#place-a-static-scene-in-the-open-map).

## Import one asset

1. Run `greenware importers --all-helpers --out out/importers`. Copy the generated
   `greenware-unreal/greenware_unreal` package into the project's `Content/Python`
   directory, or put the parent `greenware-unreal` folder on Python's import path.
2. Enable **Python Editor Script Plugin**, **Editor Scripting Utilities** and
   **Geometry Script** in the scratch project. Restart the editor if prompted.
3. Pass the absolute directory that contains `bench.gw.json` in Unreal's Python console.
   Replace the sample path with your own.

```python
from greenware_unreal.importer import import_bundle
model, metadata = import_bundle(r"D:/project/out/bench")
print(metadata["asset"], model.get_path_name())
```

Keep the file inventory (`bench.files.json`), sidecar and **all** GLBs together.
An uncompressed runtime copy works too. Before creating or changing an asset,
Unreal checks each level and the sidecar against the inventory and checks that
each GLB names that exact sidecar. If you see `BAD_BUNDLE`, rebuild or recopy
the complete folder and try again.

For a skinned build with named clips, read the saved sequences by their
authored names, independent of the order Unreal returned them.

```python
from greenware_unreal.importer import animation_clips, import_bundle
body, metadata = import_bundle(r"D:/project/out/performer")
actions = animation_clips(body)
print(list(actions))
```

The generated `test` action is a diagnostic. Pick an authored sequence
for play. The versioned importer checks the saved links, their skeleton
and the complete set of names before reusing a build. If an existing
folder is incomplete, keep that folder and choose a new destination.
An older unversioned build without saved action links returns an empty
mapping. Inspect its single test sequence in the editor.

For a static asset, place the generated mesh in the open level. For an assembly
or a model with damage states, place its Blueprint. For a skinned asset, use
[place_character](#reuse-a-dressed-character). Set a project material on the placed
component, move the actor, save the packages and level, then reopen to inspect both.
Preserve the original delivery and project before attempting a revision.

### When a small part changes detail late

The [Pipit truck](../../examples/pipit/README.md) has steering spindles much
smaller than its body. Unreal separates neighbouring screen thresholds by at
least 0.0001. For a small mesh in an assembly this can delay a change of detail.
Greenware adds symmetric padding to that mesh's culling bounds only when it
needs more room between thresholds. The vertices, pivot and collision stay put.
The matrix checks the resulting distances from the native sphere and thresholds
for every component.

On reimport Greenware removes the previous padding if the bounds still match
the values it wrote. If you changed the extensions, it uses your settings as
the starting point. A failed mesh save restores that mesh's previous settings.
Keep the [saved placement workflow](#update-a-saved-placement) for project
changes that span several meshes.

### Read the comparison pictures

The large preview uses the editor’s lighting. The front, right and top views
use the comparison sheet’s sun and six broad lights for the sky.

For assets with a glowing material, Unreal captures linear HDR so the lamp and
the surrounding paint share the sheet’s display curve. In this mode Greenware
uses the six lights for diffuse colour and samples 40 directions in the sky
for reflections. On 256-pixel HDR tiles, a two-by-two grid of native samples
per pixel keeps thin trim visible. Larger scene views keep their original resolution.

The native receipt records the lighting and sample counts under `sheet_light`.
These lights exist only during the matrix check. Inspect the asset again in
the game’s lighting, especially where you see a glossy surface edge on.

## Update a saved placement

Use a separate output directory outside the Unreal project. Keep the **full author
bundles** for both versions. Giving `update` a runtime export returns `RUNTIME_ONLY`.
The [bench revision](../../README.md#make-a-second-version) widens the seat from 1.4 m
in `out/bench` to 1.8 m in `studies/bench`. Supply the exact actor label and the
package name of the saved map. This example assumes a label of `TrailBench`.

```powershell
greenware update --engine unreal --scene Game/Game.uproject --map-path /Game/Maps/Workshop --placement TrailBench --bundle studies/bench --original out/bench --out review/bench-v2
```

Greenware copies the project, applies the change there and verifies the saved native
state in a second editor. Inspect the project under `review/bench-v2/project`.
Use the old bundle to recover earlier contract names. Keep material roles, attachment
names, pivots and state names stable. A shared mesh can affect other uses. Check them
before accepting the revision. For characters and complete layouts, use the separate
import paths below. See [engine setup and recovery](../../docs/engines.md).

## Reuse a dressed character

Greenware gives Interchange a checked copy under `Intermediate/Greenware`.
Unreal 5.9 reads asset extras as text. Only this copy stores the sidecar link
as JSON text. The original bundle keeps its structured link and the import
receipt records the original file hashes.
To load a new revision, run `import_bundle` on its bundle folder. Unreal's
Reimport command can still point to the earlier copy.

For characters with swap slots, Interchange reads the meshes, material slot names,
skeleton and animation. Greenware binds each named slot to a role material and
imports its embedded maps directly. This avoids a second set of textures in the
character folder and lets you use maps with non-power-of-two dimensions.
The project's default Interchange settings stay unchanged.

Import `place_character` from `greenware_unreal.importer`.
Pass the first return value of the character import to `place_character(model)`. A new revision gets its own folder. Placed characters
continue to use their saved meshes. Repeating an import reuses a complete matching character,
including project changes. A damaged or unrecognized folder stops the import. Preserve that folder
and use `import_bundle(bundle_dir, destination="/Game/RecoveredCharacters")` to make a fresh copy.
Unreal needs one body mesh outside the slots for the skeleton and animation. Keep a body part
and at least one part in each slot at every level. Drop small trim first. To hide the whole
garment, set visibility on its component.

## Damage states

Use the Blueprint, including for a crate with no moving joints. Call
`greenware_unreal.importer.set_damage(actor, "broken")` or select the component with the matching
`greenware_damage:` tag and switch its visibility and hidden-in-game settings together. Collision
stays on the shared frame. If every mesh is a state, the first state in alphabetical order
holds the mass override, surfaces and project data. That mesh is visual only. To simulate a
shared physical body, include a rigid frame with its own collision. When updating a placement,
keep state names and the frame. Import a renamed state set as a separate asset.

## Place a static scene in the open map

Keep the scene folder and its `assets` folder together. Pass the directory with
`ridge_lake.scene.gw.json` to Unreal's Python console.

```python
from greenware_unreal.scene import import_scene, inspect_scene
lake = import_scene(r"D:/project/out/ridge_lake")
print(inspect_scene(lake)["instances"])
```

Save your level in the editor. The actor holds an instanced static mesh component for each
distinct asset, including parameter variants. The instances use centimetres and the level-zero
pose from the scene GLB. Geometry, sockets, collision, materials and far levels come from the
individual bundles. Names and counts are those of the original placements. Keep the instance
order if you use `inspect_scene` to match them back to the program.

Each call adds a new actor and a fresh folder under `/Game/Greenware/Scenes`. An interrupted
import can leave unused mesh or material packages. The importer does not replace existing
actors, clear the level or save over a map. To try a revision, place it separately and keep
your edits on the first actor. Import a moving assembly or a character with `import_bundle`
on its own folder under `assets`. An instanced mesh cannot give each copy its own skeleton.

Run `greenware matrix --bundle out/ridge_lake --engines unreal` to check a disposable
map. The second editor measures each saved component, transform and shared mesh and renders
the full-detail views. The matrix folder retains the before and after reports and images.
The scratch map itself is temporary.

## Use your own materials

For detailed roles, look for `NormalMap` and `NormalScale`, or
`OcclusionMap` and `OcclusionStrength`, on the generated instance.
These roles use separate parents so an older project keeps its existing
shader graphs. The normal uses linear normal-map compression. The graph
scales its tangent X and Y before normalization. Static meshes rebuild
their tangent basis in Unreal, which reads green as down the picture. The
texture therefore has **Flip Green Channel** on, and its name ends in
`_normal_up`. Greenware 0.1.7 and earlier left it off, which lit a map
upside down. Import such an asset again to get the corrected texture and
material. Assets already placed keep the old ones. Ambient occlusion blends white with the
linear red channel and feeds **Ambient Occlusion**. Green and blue of a
shared image can still supply roughness and metal. The receipt reads
the instance, bound pictures and parent connections. The lighting setup
determines how much of this occlusion contributes to the scene.

For a front-facing reference panel under the deferred renderer, set
`GREENWARE_UNREAL_NORMAL_PROBE=1` on a single receipt run. Its extra
33 × 33 capture reads the centre pixel of `SCS_NORMAL`. The raw signed
world vector is in `normal_probe.world` in Unreal axes, viewed from +Y.
The ordinary receipt skips this capture.

When two bundles give the same role different defaults, a generated material stays available to
the original mesh. Greenware saves the new settings under `Roles/Variants/<digest>/` and binds
the revised mesh there. The digest includes the embedded maps. A failed update can leave an unused
variant in that folder. The previous mesh continues to use its original material. A project material
under the role's own name takes precedence over these defaults.

Greenware preserves existing normal and packed mask images. If reusing one would require
changing its linear sampling, compression or normal orientation, the import stops.
Keep artist edits on a separately named copy or supply a project role instance.
A bind or save failure discards just the newly constructed role instance. If Unreal
cannot discard it, inspect the reported path before trying again.

Create a material instance named `MI_<role>` under `/Game/Greenware/Roles` with
your material as the parent. For a character enable **Used with Skeletal Mesh** in
the parent. Import the bundle.

- A missing role gets the generated material. To override one placement, set the
  material on its component. Keep character choices in project role instances or
  on the placed component since a fresh character import binds its own slots.
- Name a two-sided leaf role `MI_leaf_TwoSided` and enable **Two Sided**.
  Unreal names ignore case. Avoid role names that differ only in capitalization.
- A moved or renamed instance stays on existing assets. Future imports look for
  its original name. Restore the name or import again to use the generated material.
- Instances created before Greenware started marking its own on 30 November 2026
  look project-owned. Preserve a copy and inspect it before moving it aside to
  regenerate the default. A matrix with no role mapping can flag that legacy binding.

## Inspect a placed skeletal mesh

For a skinned asset, `greenware matrix` installs a matching local build of Greenware Skin Probe into its scratch editor project. The receipt samples the native clip on the placed skeletal mesh component. `USkinnedMeshComponent::GetCPUSkinnedVertices` returns each level’s render vertices in component-space centimetres. The receipt records the reader and the positions at every clip sample.

For new imports the importer gives every authored sequence and the generated test clip a bitwise animation codec to retain the rotation keys. A bundle with any 16-bit authored weight rows requests high-precision skin weights on the body and every slot at each level. A saved 16-bit version missing either the high-precision mesh settings or the Greenware clip codec is left untouched and refused. Import to a new destination to compare it before moving placements. See the [two-layer playback probe](../../docs/playback.md).

The placed component plays that saved clip with its authored rotation keys. Bone heads, attached markers and collision poses also come from the placed component.

The wheel ships the probe source. Run `greenware importers --all-helpers --out out/importers` to
write it to `out/importers/greenware-unreal/GreenwareSkinProbe`. Build it with your
editor's RunUAT and an empty output directory. Replace both paths with absolute
paths for your machine.

```text
RunUAT BuildPlugin -Plugin=<source>/GreenwareSkinProbe.uplugin -Package=<output> -NoTargetPlatforms
```

To use the probe in your own project, close the editor and run the following
from Greenware's Python environment. Installation checks the editor's build ID
and preserves existing project files. An editable checkout can also use its
matching local build.

```text
python -m greenware.unreal_probe --project Game.uproject --editor <editor> --built <output>
```

Set `GREENWARE_UNREAL_PROBE` to the built output directory to use it in the matrix. The packaged source directory is available as `greenware.unreal_probe.PACKAGE`. After reopening the editor, its Python API exposes `unreal.GreenwareSkinProbeLibrary.read_skin_vertices(component)`.
