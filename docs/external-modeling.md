# Bring in a still mesh from another tool

Greenware's own shapes, [exact edges](../examples/solid_edges/README.md) and `mesh()` cover most work. When a part already exists
as a GLB, or another modeller suits it better, a script in a source checkout turns the GLB into a program. From then on the
part builds, gets levels and reaches the engines like any other asset.

The script reads GLB files only. Use files you trust and have the right to use.

## Prepare the tools once

The script needs Node and a few open-source packages that Greenware does not include. This downloads them into a folder of
their own:

```sh
npm install --prefix out/gltf-tools --ignore-scripts --no-save --package-lock=false @gltf-transform/core@4.5.1 @gltf-transform/extensions@4.5.1 meshoptimizer@1.1.1 gltf-validator@2.0.0-dev.3.10 sculta-3d@0.6.0
```

`sculta-3d` is only for the example below. It is the code-based solid modeller [Sculta](https://github.com/wrong-nebula/sculta).

## Turn a GLB into a program

The [vent](../tools/vent.sculta) is a plate with five slots and four screw holes:

```sh
node out/gltf-tools/node_modules/sculta-3d/bin/sculta.mjs eval --strict --unit m --out out/vent.glb tools/vent.sculta
node tools/glb_bridge.mjs out/gltf-tools out/vent.glb out/vent-program vent
greenware build --program out/vent-program/vent.gw.py
```

The [bridge](../tools/glb_bridge.mjs) writes a new folder with `vent.gw.py`, `parts.json` (materials, placements and the source's
SHA-256) and `arrays.bin` (the numbers and pictures). Keep the three together, and keep the original design and its license
beside them. To change the shape, change the design and run the bridge into a new folder.

## Repeat it in Blender first

The [array script](../tools/blender_array.py) was tested with Blender 5.2. It repeats one still mesh with Geometry Nodes:

```sh
blender --background --factory-startup --python-exit-code 1 --python tools/blender_array.py -- out/vent.glb out/vent-array --count 6 --offset .54 0 0
node tools/glb_bridge.mjs out/gltf-tools out/vent-array/array.glb out/vents-program vents
greenware build --program out/vents-program/vents.gw.py
```

`out/vent-array/array.blend` keeps **Copies** and **Offset** on the modifier. The offset is in metres, +Z up. `array.glb` holds every
copy as triangles, so six vents cost six times one. For many copies, place [instances](instancing.md) instead.

## What comes across

- **Kept.** Triangles, normals, the first UV set, one vertex color, and the standard material: color, metal, roughness, alpha,
  two-sidedness, glow, and PNG maps for color, metal and roughness, normals and occlusion. Each primitive becomes a part in its
  own group, placed where it was. Mirrored parts keep their outside out.
- **Read.** Mesh compression with `EXT_meshopt_compression` and `KHR_mesh_quantization`.
- **Refused, with the reason.** Skeletons, clips, shape keys, a second UV set, stored tangents, emissive maps, maps that do not
  repeat, other extensions, files with outside data, and more than 64 MiB of decoded data.
- **Lost.** The names of nodes and materials in the asset itself. The nodes' names stay in `parts.json`.

Look at the built asset from both sides, and check its size against the design.

## Compare two GLB files

`--inspect` prints the counts, the validator's warnings and a hash of every decoded stream:

```sh
python -m greenware.optimize --bundle out/vent --out out/vent-small --profile exact --omit-test
node tools/glb_bridge.mjs out/gltf-tools out/vent/vent.glb --inspect
node tools/glb_bridge.mjs out/gltf-tools out/vent-small/vent.glb --inspect
```

Equal `geometry` means the same vertices and triangles in the same order, read by a decoder that is not Greenware's own. It says
nothing about materials or pictures.

## Run the tests

`tests/test_external_modeling.py` runs these steps when `GREENWARE_GLTF_TOOLS` holds the full path of `out/gltf-tools`.
`tests/engines/test_blender_array.py` needs only Blender and runs with the [engine checks](engines.md).
