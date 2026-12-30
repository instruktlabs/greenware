# External modeling and static GLB import

For editable curve families, tapered profiles and topology-preserving local deformation, see [Geometry Nodes workflows](geometry-nodes.md).

Build a solid with [Sculta](https://github.com/wrong-nebula/sculta), repeat it in an editable [Blender Geometry Nodes](https://docs.blender.org/manual/en/latest/modeling/geometry_nodes/index.html) graph and turn its evaluated geometry into a Greenware asset program. This works for vents, light fixtures, clasps, architectural bays and similar manufactured parts. Use just the import step for an existing compatible GLB.

For a visual inspection before conversion, [draw matched GLB cameras](studio.md) with `greenware qa run --asset source.glb --out review`. Use `--reference source.glb` on the exported revision to compare the same world coordinates.

## Reproduce the grille

From a source checkout with Greenware installed, use a trusted, fresh scratch folder. These optional tools run offline once installed. The example used Node 24, Blender 5.2 LTS and the versions below. Supply your own local Blender executable. The seven packages together occupied about 8.2 MiB of files here. No game dependency changes are required.

```sh
npm install --prefix out/external-tools --no-audit --ignore-scripts --no-fund --no-save --package-lock=false sculta-3d@0.6.0 @gltf-transform/core@4.5.1 @gltf-transform/extensions@4.5.1 meshoptimizer@1.1.1 gltf-validator@2.0.0-dev.3.10
node out/external-tools/node_modules/sculta-3d/bin/sculta.mjs eval --strict --unit m --out out/external-tools/vent.glb --render out/external-tools/vent.png --size 360 --view iso tools/vent.sculta
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python tools/blender_array.py -- out/external-tools/vent.glb out/gn-vents --count 6 --offset .54 0 0
node tools/glb_bridge.mjs out/external-tools out/gn-vents/array.glb --inspect
node tools/glb_bridge.mjs out/external-tools out/gn-vents/array.glb out/ext-array vents
python -m greenware build --program out/ext-array/vents.gw.py --out out/ext-delivery --no-pictures
```

Change cut dimensions in [vent.sculta](../tools/vent.sculta) and regenerate. For spacing or count, reopen `array.blend` and edit **Copies** and **Offset** on the modifier. Offset is a step in Blender metres (Z up) after applying rotation and scale. The original origin is retained. The example has five slots and four mounting holes per plate. Six 0.48 m plates on 0.54 m centers span 3.18 m. The array tool expects a single static mesh and 1–512 copies. It saves the live modifier before exporting a realized GLB. Realization spends triangles on each copy. Prefer [instancing](instancing.md) for large or moving sets.

The bridge uses [glTF Transform](https://gltf-transform.dev/) and the [Khronos validator](https://github.com/KhronosGroup/glTF-Validator). It generates declared program inputs `parts.json` (source hash, material settings, transforms and stream locations) and `arrays.bin` (typed arrays and embedded PNG bytes), plus a fixed Python template. Preserve all three alongside the upstream editable design and attribution. The bridge never imports code from mesh names or metadata. Use trusted local assets and tools only. These readers are not sandboxes. Supply a new output folder for each design and a lowercase identifier of up to 40 letters, digits or underscores starting with a letter.

## Boundaries

- Supply one self-contained GLB 2.0 scene with static triangles. Conversion flattens mesh placements into named parts, from glTF (x,y,z) to Greenware (x,−z,y) in metres. It transforms normals by the inverse transpose and reverses reflected winding. Resolve singular transforms upstream.
- Import positions, optional normals, UV0 and color. Standard material factors, alpha, double-sidedness and repeat-wrapped embedded PNG base, metallic-roughness, occlusion and normal maps on UV0 are supported. Explicit filtering and source hierarchy are not preserved. Inspect normal maps and seams after export.
- Bake unsupported extensions and extra vertex channels upstream. Meshopt compression and mesh quantization are accepted. Keep skeletons, morphs, clips, tangents and advanced materials on their dedicated paths. Split large inputs before conversion. Limits are 500,000 vertices per primitive and 64 MiB of output array data.
- The Blender example also performs a glTF round trip. Check the intermediate GLB against the design, especially materials, units and pivots.

## Audit delivery separately

For skinned designs, animated shapes, PBR textures and metadata, use
[GLB receipts and revision comparisons](glb-receipts.md). The same optional
reader checks both types of design. Conversion stays limited to static inputs.

```sh
python -m greenware.optimize --bundle out/ext-delivery/vents --out out/ext-vents-optimized --profile exact --omit-test
node tools/glb_bridge.mjs out/external-tools out/ext-delivery/vents/vents.glb --inspect
node tools/glb_bridge.mjs out/external-tools out/ext-vents-optimized/vents.glb --inspect
```

Compare `geometry`, `streams`, warning counts and byte sizes. The independent decoder hashes raw attribute arrays and ordered triangle indices, allowing cyclic rotations within each face. A match covers these streams only. Inspect textures, materials, transforms and actual target loading separately. The example uses a static mesh and an independent decoder check. Keep the regular optimizer checks and test the target loader for production. Consumers must support `EXT_meshopt_compression`.

| Rebuilt sample | Triangles | Plain GLB bytes | Exact GLB bytes |
| --- | ---: | ---: | ---: |
| One grille | 640 | 35,412 | 16,068 |
| Six grilles | 3,840 | 205,028 | 83,564 |

[Meshoptimizer](https://github.com/zeux/meshoptimizer) decoders 1.1.1 and 1.3.0 matched both originals with zero validator warnings in the tested versions. These savings apply to file transfer. The six-panel mesh still draws 3,840 triangles. For an independent check, use the optional dependencies in [visual QA](qa.md) and run `python tools/geometry_capture.py out/gn-vents/array.glb out/ext-delivery/vents/vents.glb out/gn-vents-check --size 384`. Check the two matched views in `inspection/index.html`.

To run the integration tests, set `GREENWARE_GLTF_TOOLS` to the absolute tool directory containing `node_modules` and `GREENWARE_BLENDER` to the Blender 5.2 executable. Run `python -m pytest tests/test_external_modeling.py -q`. The tests include a fresh Blender process that reopens the file, edits the modifier and verifies the evaluated polygon count.
