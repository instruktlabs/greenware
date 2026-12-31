# Greenware in Blender

## Install and inspect

1. From the Greenware checkout run `greenware importers --out out/importers`.
   In Blender Preferences, install `out/importers/greenware-blender.zip` from disk
   and enable Greenware. Keep the bundled Python helpers in the ZIP.
2. Choose **File → Import → Greenware bundle**. For the [first exercise](../../README.md#build-a-bench)
   select `bench.gw.json`. Keep the whole delivery beside your project for later revisions.
3. Move the object, change a material in its existing role slot, save and reopen.
   Run `greenware matrix --bundle out/bench --engines blender` for a separate
   [import check](../../docs/engines.md).

Each import creates a new collection. The menu and the Python `import_bundle` helper
both check the inventory, the sidecar and every far level before creating it. Keep
`bench.files.json` with the GLBs. On failure the importer removes new objects,
meshes, collections, materials, node groups, images, armatures and actions.
For a model with `gameplay.damage`, call `set_damage(collection, state)` from
`greenware_blender.importer`. The selected piece changes on every level. Hidden levels
stay hidden. An unknown name raises `ValueError` before changing any piece.

An asset with bones arrives with a vertex group per bone and an Armature modifier. Every level and
garment uses the same armature, `<asset>_rig`, a child of the asset's object. Play its action,
`<asset>_test`, from the scene's start frame to see the joints bend. Keep the original bundle
beside a saved project. Use the saved character workflow below for revisions.

## Play an authored animation

Each authored take imports as an editable Action. Select the armature and choose one in
the **Dope Sheet → Action Editor**, or use the Blender Python Console with the rig selected.

```python
from greenware_blender.performance import actions, play
arm = bpy.context.object
takes = actions(arm)
print(list(takes))
clip = play(arm, "signal_up")  # choose a name printed above
bpy.context.scene.frame_set(int(clip.frame_range[0]))
```

The original names still select the correct Actions after you rename them or reopen the file.
Keys start at the scene's start frame using its frame rate at import. Rotations follow the
shorter arc. The importer samples wide turns between source keys so linear quaternion curves
approximate spherical interpolation. When switching between takes, a rest key clears any
bone property animated only in another take. The importer leaves the scene's playback range alone.

## Open a scene

In **File → Import → Greenware bundle** choose `<scene>.scene.gw.json`. Keep its
`assets/` folder beside the scene. Each placement has its own collection, transform and
skeleton where applicable. Repeated placements share mesh data, so edits to that mesh
affect its copies. The scene opens at full detail and at rest. Each rig has its own authored
Actions, so two placements can play different takes. For far levels, a test clip, or
**Update placed asset**, import the individual bundle from `assets/` separately.
Reimporting a whole scene makes a new collection. A garment has a `greenware_slot` property
and an Armature modifier pointing at its own placement's rig. Hide the object on just that
copy to change one outfit.

## Use your own materials

Before importing, create materials named for the exact roles, such as `frame` or
`cedar`. Enable **Fake User** (the shield) so Blender keeps them until the first
import. Missing roles use the generated materials. You can change them later.

- For two-sided leaf sheets, name the material `leaf_TwoSided` and turn off **Backface Culling**.
- Case matters. `leaf` and `Leaf` are distinct.
- To customize one object, change its material in the existing slot. **Update placed asset**
  keeps that choice. Keep authored face assignments intact.

### Inspect surface detail

In the Shader Editor, follow **Normal** on the Principled shader to the
tangent-space Normal Map. It uses `UV0` and packed **Non-Color** image data.
Set the **Normal Scale** value node to change relief. The graph scales
the X and Y deviations before normalization. Blender rebuilds the tangent
basis from the UV layer. Green above the middle leans up the picture, as
in glTF. A material made by Greenware 0.1.7 or earlier turns green over, and
stays as it is until you import its asset again. Keep the Normal Map node at unit **Strength**
for glTF scaling. The receipt flags a second strength adjustment as unreadable.

The **glTF Material Output** group stores ambient occlusion. Its input
mixes white with the linear red channel by the authored strength. When
the same image holds roughness and metal, the three channels share a
single packed Blender image. The matrix reads the connection and strength
from these nodes. Principled has no ambient occlusion input, so the extra
texture stays separate from lighting and Base Color. A project shader can
connect this signal to its own indirect lighting.

Importing a changed material as a new asset keeps previous placements and
their edited nodes. The importer compares image bytes and control values
when deciding whether two defaults can share the same generated material.

## Revise an installed asset

Try widening the original 1.4 m bench. Keep the program's paint unchanged.
A material you assigned in Blender to an existing role stays on the placement.
Changing properties or textures in the authored materials stops this update.
Use **File → Import** for the [blue study](../../README.md#make-a-second-version).

```powershell
greenware build --program examples/trailstop/bench.gw.py --params '{"width":1.8}' --out width-only
greenware check --bundle width-only/bench --against out/bench
```

1. Locate the new sidecar, here `width-only/bench/bench.gw.json`.
2. In Blender **Object Mode**, select an object belonging to the installed asset. A project object parented to its socket also identifies the placement. Keep the selection within one installation.
3. Choose **Object → Update placed asset**, or search for **Update placed asset** with F3. Select the revised bundle's `.gw.json`. For an older placement, also enter the original installed revision's `.gw.json` under **Original bundle (older placements)** in the file browser options. Greenware checks it against the saved sidecar and the installed meshes. Later updates use the baseline saved on each placed mesh object.
4. Inspect the result and save the Blender file normally.

From Blender Python, with the same selection, call `bpy.ops.import_scene.greenware_update(filepath=...)` with the full sidecar path. Successful calls return `{'FINISHED'}`. Blender reports a rejected revision with an error. The action leaves file saving to the caller.

For a legacy project's first change, supply both paths with `bpy.ops.import_scene.greenware_update(filepath=revised_sidecar, original_filepath=original_sidecar)`. If the original is unavailable, keep the older installation and its edits. The action refuses changes it cannot verify.

The update checks a fingerprint of the geometry Greenware placed before replacing it inside the existing native mesh datablocks. Edits made in Edit Mode, Apply Scale and changes to authored UVs or face assignments cause a refusal. Object transforms, constraints, socket children and project materials bound to the original role slots keep their identities. Revised polygon assignments follow their roles even if the incoming slot order differs. Applying the same revision twice is supported. A failed write restores the previous mesh data and collection metadata.

The bundle must identify the same asset, far levels, moving parts, attachment frames and material roles. An unrelated authoring change that renumbers a moving part can be rejected. Keep the existing identifiers for this workflow. Older saved files use the import metadata and original moving-node names for the first match. If the child's original rest frame cannot be verified, restore the closed pose before updating. New imports record that frame.

The action refuses changes that would affect another placement or discard unsupported project mesh data, including shared or instanced placements, shape keys, vertex groups and additional project mesh attributes. Keeping a finished asset in its own collection makes the intended target clear.

**Shade Smooth** changes face shading data. If a customer applies it to a placed mesh, Greenware treats that as a local mesh edit and refuses the update. A material assigned to an existing role slot can still be customized independently.

## Revise a saved character

Save the file at a pose that exposes the changed area. For the display form in
`tests/fixtures/outerwear.gw.py`, a useful edit is to change the jacket's width and panel count.
Keep the original author bundle in `A/outerwear` and build the revision in `B/outerwear`.
Both inputs to `greenware update` need the full records. A runtime export gives `RUNTIME_ONLY`.

```text
greenware update --engine blender --scene store.blend --placement outerwear --original A/outerwear --bundle B/outerwear --out review --preview
```

Look at `review/before.png` and `review/after.png`. The first panel shows the evaluated outfit,
followed by changed meshes separately, including hidden far levels. Blue marks clothing and
ochre marks the body. The panel order and affected vertex indices are in `review/transfer.json`.
The preview leaves the scene untouched. Stop here to cancel.

After the artist approves, repeat the command with a new `--out`, omit `--preview` and pass
`--approval` with the printed token. In the SDK and MCP use `approval` from `changes.rig.approval`.
The approval covers the saved file, placement, revision, posed rig and weights. Any change calls for
a fresh preview. Open the revised file in the new folder. Use its installed bundle as the original
on the next edit.

For matching procedural vertices, `update` can also run directly. It preserves all painted groups,
including project masks. Ambiguous vertices require review of a transfer from the closest surface
on their own part. Give repeated parts durable keys. Keep the original rig, animation keys, levels,
slots, attachments, materials and gameplay data. Shared mesh data, shape keys, custom attributes
and direct edits to authored geometry can prevent an update. Keep those files and import the new
asset in a separate collection when you need to reconcile such changes. A geometry update
retains your edited Actions. If a take changes in the program, import a second collection
to compare its Actions before choosing which to keep.
