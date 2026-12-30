# Inspect a GLB and compare revisions

Use [the existing bridge](../tools/glb_bridge.mjs) to record a reviewed GLB before optimizing it, changing suppliers or opening it in another tool. Run this optional reader from a Greenware source checkout on trusted, self-contained GLB 2.0 files. It uses Khronos glTF Validator, glTF Transform and meshoptimizer. It reads static and animated assets. The separate [conversion path](external-modeling.md) accepts static designs only.

## Try it on a panel

Use Node 24, a little-endian host and a new output folder. The [panel example](morph-targets.md) uses Greenware's Python environment. Only the first command needs network access.

```sh
npm install --prefix out/external-tools --no-audit --ignore-scripts --no-fund --no-save --package-lock=false @gltf-transform/core@4.5.1 @gltf-transform/extensions@4.5.1 meshoptimizer@1.1.1 gltf-validator@2.0.0-dev.3.10
python tools/morph_panel.py out/sign
node tools/glb_bridge.mjs out/external-tools out/sign/base.glb --receipt > out/sign/base.json
node tools/glb_bridge.mjs out/external-tools out/sign/signal.glb --compare out/sign/base.json
node tools/glb_bridge.mjs out/external-tools out/sign/signal.glb --receipt > out/sign/approved.json
node tools/glb_bridge.mjs out/external-tools out/sign/signal.glb --compare out/sign/approved.json --strict
```

The first comparison shows a mesh copy for the active instance and two named, animated shape keys. The final comparison has an empty `changed` list. Keep one UTF-8 receipt per approved revision. In Windows PowerShell 5.1 pipe JSON to `Set-Content -Encoding utf8` instead of using its default UTF-16 redirection. The commands produce JSON on standard output. Conversion and the original compact `--inspect` output remain unchanged.

- `--receipt` emits `greenware.glb-receipt/1`. Include the receipt schema when storing results.
- `--compare FILE` accepts a previous receipt and emits `greenware.glb-comparison/1`. Each changed section has a count and up to eight JSON pointer examples. Added and removed values omit the absent side. Compound values in examples are represented by hashes. Compare the full receipts to inspect additional differences.
- `--strict` with `--compare` exits 2 for **any** difference, including changed packaging or metadata. Without this flag a completed comparison exits 0. A bad input, failed validation or incompatible baseline raises an error. Save the receipt before modifying the source file. Avoid redirecting output back over a baseline.
- `sameBytes` compares the entire GLB SHA-256. `sameDecodedSections` compares every recorded section except `storage`, including identity and warning counts. For example, changing a dense shape to a sparse shape with the exact same deltas changes storage alone. A delivery tool that removes a sidecar reference also changes identity.

## Read the receipt

| Section | What to check |
|---|---|
| `storage`, `validation` | File bytes, SHA-256, required and used extensions, sparse accessor count and validator error/warning counts. Confirm the runtime has every required decoder. |
| `identity` | Generator, glTF version, linked sidecar and digest. Optional metadata adds a versioned rig or the declared bundle level. |
| `frame`, `scene`, `skins` | glTF metres, right-handed +Y up and +Z front, local transforms, joint order, parents, world origins, transformed local X/Y/Z axes, inverse bind hashes and rest residual. Parents use node indices. World axes retain scale and reflection. |
| `geometry`, `influences` | Primitive order, typed decoded vertex streams including custom attributes, normalized flags, ordered topology, skin influences per vertex, highest active joint index and weight sum error. Multiple numbered weight sets are included. |
| `pbr` | Primitive material assignments, metallic-roughness factors, emissive, alpha, double-sidedness, texture coordinates, normal and occlusion settings, image byte hashes, samplers and material extensions. A runtime shader may use additional maps or inputs. |
| `morphs` | Column order from `mesh.extras.targetNames`, default weights, semantic streams and decoded deltas per target. The `named` flag requires distinct case-insensitive labels. Node overrides are in `scene`. |
| `animations` | Clip and node bindings, interpolation, clock and output stream hashes, keyed weight ranges, embedded rig, named contacts, controls, phase coverage, event count and a digest over all Greenware performance metadata. |

The world bind residual is the largest absolute component of `jointWorld × inverseBind − identity`. A nonzero residual can be intentional if the displayed rest differs from the bind pose. Check the supplier's units and transforms before retargeting. These conventions describe the file frame. An artist may have posed a model facing any direction. Greenware author points `(x, y, z)` become glTF `(x, z, −y)`. See [portable motion](portable-motion.md) for local xyzw rotations and source binding.

### Check world axes after a round trip

`jointDrift` pairs skins by index. Within a pair it matches explicit roles and helpers when both sides have a declaration. It uses an explicit rig first, then the first annotated clip for that skin. Other joints match by unique case-sensitive name. Review unmatched counts and zero-length axes before relying on the maxima. World axes include parent transforms, and the largest axis angle is in degrees. Up to eight changed origins include `xyzMm`, the new position minus the old position in glTF world axes. A change to joint order still appears even if every world frame matches.

The optional Blender 5.2 LTS test imports the same oblique two-joint signal three times and exports each rest pose back to glTF. All three runs reordered both joints while keeping their origins within 0.00013 mm. The choice of bone heuristic changed the rest axes.

| Blender glTF import heuristic | Largest axis change |
|---|---:|
| BLENDER | 0.000021° |
| TEMPERANCE | 90.000021° |
| FORTUNE | 82.954065° |

Use the BLENDER setting first when preserving existing local curves. Compare your own rig before rebinding. All three exports in this fixture placed the skinned mesh below another node. Khronos reported one `NODE_SKINNED_MESH_NON_ROOT` warning per export and zero errors. Check the mesh placement in the intended engine. A rest-pose match alone cannot verify an animation.

## Attach a declaration only when you have one

For a GLB with a named single-root rig, use the [existing binding API](portable-motion.md) to record the roles you actually checked. Replace the example names with the model's exact names. A helper is optional.

```python
from pathlib import Path
from greenware.motion.interchange import bind_rig

source = Path("camera.glb")
rig = bind_rig(
    source.read_bytes(), asset="railcam", revision="02", rest_pose="parked",
    roles={"root": "pod", "head": "lens"}, helpers={"roll": "pivot"},
    controls=["focus"], lod=1, provenance={"method": "authored"},
)
Path("camera.rig.json").write_text(rig.model_dump_json(indent=2), encoding="utf8")
```

```sh
node tools/glb_bridge.mjs out/external-tools camera.glb --receipt --metadata camera.rig.json
```

The explicit `greenware.rig/1` declaration must match the input byte hash, joint order, local pose, hierarchy and role mapping constraints. Preserve the old declaration and rebind a changed source after review. A `greenware.motion/1` animation carries its original rig automatically. The embedded source hash describes the original input. Its derivative has a separate file hash. The reader checks the annotated clock, rest hierarchy and named weight columns. Use Python's `read_performance` for the full motion checks and sample-level readback.

For a Greenware bundle, supply its explicitly chosen `.gw.json` as `--metadata` instead. The reader requires the linked filename, exact sidecar SHA-256 and a unique matching GLB name in the levels array. This gives the zero-based level. It never follows a suggested path automatically. Use the normal Greenware bundle checks to verify complete inventory membership. The standalone metadata check alone cannot establish authorship or licence.

### Independent static example

After building the [six-grille example](external-modeling.md), run these commands.

```sh
node tools/glb_bridge.mjs out/external-tools out/ext-delivery/vents/vents.glb --receipt --metadata out/ext-delivery/vents/vents.gw.json > out/vents.json
node tools/glb_bridge.mjs out/external-tools out/ext-vents-optimized/vents.glb --compare out/vents.json
```

In the reviewed example, exact meshopt packing reduced 205,028 bytes to 83,564. Geometry, PBR and scene matched. The report correctly flagged `storage` and `identity`, since this optimized copy also omitted the source sidecar reference.

## Limits and regression tests

The receipt is a local change detector. A matching result does not guarantee appearance, scale intent, licensed use, physical plausibility or target-engine playback. Compare matched [captures](studio.md) and try the intended importer. Vertex order, component types and encoded image bytes matter. Index comparison permits cyclic first-corner changes within triangles while preserving winding and face order. Cubic weight ranges use keyed values, excluding tangents and between-key overshoot. Arbitrary extras, cameras, lights, custom extensions and external runtime assets have no exhaustive semantic comparison. Their in-file byte changes still affect `storage`. Sparse arrays may expand in memory. Keep trusted files within workstation limits.

Receipts can contain asset and node names, material details, custom extension data and sidecar names. Review before sharing. The reader hashes free-form rig provenance and does not export raw vertex or animation arrays. No external resources are loaded from a GLB. Set `GREENWARE_GLTF_TOOLS` to the absolute prepared npm prefix. For the optional round trip also set `GREENWARE_BLENDER` to a local Blender 5.2 executable. Run `python -m pytest -q -s tests/test_glb_receipt.py`.
