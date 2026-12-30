# Add shape keys and animated weights to a GLB

Use this after finalizing each level's topology and vertex order. Typical uses include a hinge flexing under load, wind moving a leaf, a fold in cloth or an eyelid closing. The input is a valid self-contained glTF 2.0 binary and authored **deltas** for one mesh node. The writer adds ordinary glTF morph targets with default weights of zero. It can also write a standard linear `weights` animation channel. The only additional runtime requirement is a loader with morph support.

## Try the shared signal panel

From a source checkout with Greenware installed, use a new output directory. The second command uses the checkout's pinned npm development packages for an independent check.

```sh
python tools/morph_panel.py out/panel
node tools/check_morph_panel.mjs out/panel/signal.glb
```

[The example](../tools/morph_panel.py) makes two signs from one mesh. Each has a panel and a stationary bar. On one sign the outer edge swings inward, lifts and returns to rest. Only the mesh definition needs a private copy. The original geometry and materials remain shared. This illustrates interpolation of endpoint displacements. Use a joint for an exact rigid rotation.

[The check](../tools/check_morph_panel.mjs) runs Khronos glTF Validator, loads the result with Three.js and uses the animation mixer at six times. In the local test the validator reported zero errors and warnings. Its eight informational notes concerned unused base UVs and tangents on the two untextured signs. At 1.5 s the active corner was at approximately (0.933013, 0.05, −0.25), both weights were 0.5 and the bar and duplicate sign were stationary. Three r188 consumes position and normal morphs. It does not use tangent morphs, so check tangent deltas with a supporting engine if your material relies on them.

## Apply your own deltas

```python
from greenware.motion.morphs import add_morphs

# Both arrays here are (vertex_count, 3) on the first primitive.
receipt = add_morphs(
    "approved.glb", "derivatives/flex.glb",
    source_sha256=approved_sha256,
    node="Panel",
    targets={"flex": [{"POSITION": displacement, "NORMAL": normal_change}, None]},
    clip="Flex", times=[0, .3, .8], tracks={"flex": [0, 1, 0]},
)
```

* Use the unique, case-exact node name or zero-based node index. A mesh can have multiple primitives. Supply one entry per primitive in file order, including `None` where it should stay fixed. A target needs at least one active entry. A supplied entry must have `POSITION`. Optional `NORMAL` and `TANGENT` require matching base attributes. Each delta has three finite components for each **accessor vertex**, including duplicates across seams. The tangent's handedness stays on the base VEC4.
* The mapping's insertion order becomes `mesh.extras.targetNames` and defines the weight columns. Names must be distinct ignoring case. An implicit zero accessor fills untouched parts and missing per-target attributes, which prevents a reader from substituting the base normal. Zero accessors take no vertex payload in the file, but a runtime may still allocate their full size.
* Omit `clip`, `times` and `tracks` together for manual control. For animation supply all three, with exactly one finite scalar track per name. Values can be signed. Choose ranges the target runtime supports. Samples start at zero seconds and increase strictly in float32 with at least two keys. glTF stores the output as time-major SCALAR data, one value per target per sample. The order of the track dictionary does not matter.
* A new clip follows Greenware clip naming rules. A case-exact existing name appends a channel only if every sampler has the same dense float32 clock, compared sample by sample. Existing curves and metadata survive. Ambiguous names, resampling and overwrites of existing target sets or weight channels are refused.

The receipt includes input and output SHA-256, path, bytes, node, names, clip and frame count. Supply a SHA-256 recorded when the deltas were authored to catch the wrong revision, including a vertex reorder with identical counts. Paths are created exclusively. Keep derivatives outside verified bundle directories.

## Store local edits efficiently

Pass `sparse=True` to `morphed_glb` or `add_morphs` when only part of a mesh moves. Each displacement, normal or tangent stream independently uses a standard glTF sparse accessor if its nonzero rows and aligned index bytes take less binary space. The smallest unsigned index type that fits the last changed vertex is chosen. An all-zero stream shares the implicit zero accessor. Every nonzero float32 change survives, including tiny corrections around thin triangles. The default keeps explicit streams dense.

The source mesh still requires dense base attributes. Animation tracks and clocks stay dense. The existing size limit also counts supplied shape arrays before sparse encoding. Extra JSON metadata may outweigh the binary savings on small meshes. Test your target loader with both encodings. A reader may expand arrays while loading, so file savings alone cannot predict memory use or playback cost.

The hinge on the shared signal panel moves just two of four vertices. The independent playback test runs both encodings through Khronos glTF Validator and the Three.js animation mixer.

## Transfer signed animation to tools with bounded sliders

Valid signed glTF weights can be clamped during authoring. For example, a Blender 5.2 import with the default shape slider minimum dropped negative keys in a local playback check. Compare evaluated positions at the negative and positive peaks after import. A file validator alone cannot catch this.

```python
from greenware.motion.morphs import add_morphs, unit_morphs

# Keep the original curve in your source file.
shapes, bounded, ranges = unit_morphs(
    {"flex": [{"POSITION": displacement}, None]},
    {"flex": [-0.5, 0, 1.5]},
)
receipt = add_morphs(
    "approved.glb", "derivatives/authoring.glb",
    node="Panel", targets=shapes, clip="Flex",
    times=[0, .3, .8], tracks=bounded, sparse=True,
)
```

`unit_morphs` returns new targets and tracks for a single animation. It leaves tracks already inside [0, 1] unchanged. For each changed track it reports the original range `(lo, hi)`, expanded to include zero. The new weight is `(w - lo) / (hi - lo)`. Each delta is scaled by that span. When any weight is negative, one additional target named `morphOrigin` carries the sum of the shifts across all shapes and fields. Set `offset="anotherName"` to avoid a name collision.

The new weights and deltas give the same linearly interpolated displacement up to floating point rounding. The default all-zero weights still show the original rest geometry. Play from the first key, including the constant origin weight of 1. For manual edits, hold that weight at 1 and convert each original weight using its range, including neutral zero. To return to the base mesh, clear **all** weights together.

Keep the ranges with your authoring data. For a combined skeletal take, put every returned weight track into the declared rig controls before writing the animation. Preserve any signed controls with physical meaning under separate names so downstream tools still receive the original units. Check the converted result in the target application, especially near zero on very wide ranges where cancellation can affect precision.

## Combine with a rig or another shape set

```python
from greenware.motion.morphs import morphed_glb

# "take" and "animated" were verified in the portable motion workflow.
result = animated
for node, shapes in shapes_by_node.items():
    result = morphed_glb(
        result, node=node, targets=shapes, times=take.times, clip=take.name,
        tracks={name: take.controls[name] for name in shapes},
    )
with open("actuated.glb", "xb") as stream:
    stream.write(result)
```

Use [portable motion](portable-motion.md) to write and read back the skeletal take first. Preserve that take separately. On combined performances, `read_performance(result, take.name)` checks the weights against matching declared controls and the shared clock. A separate shape-only clip has no Greenware performance metadata. Validate playback in a glTF player as well. Each call takes bytes and returns new bytes. If checking a digest on a later call use the immediately preceding revision. Multiple calls may address different nodes on the same skin. Combine all shapes for each node in a single call.

## Coordinates and compression

Use glTF mesh-local axes, after accessor normalization and before node transforms, dequantization transforms and skinning. Subtract the base from the desired endpoint in that same frame. For a conventional metre-scale glTF with no scale correction, a +0.002 X displacement is two millimetres. A world displacement on an unskinned mesh must be converted through the inverse linear part of its world transform. Ignore translation for a difference vector. For skinned geometry author in bind space.

`KHR_mesh_quantization` can apply to only some attributes. Inspect the actual accessor. A normalized unsigned integer becomes its value divided by the largest representable value. A normalized signed integer becomes `max(-1, value / positive_max)`. Unnormalized integers retain their numeric values. Scale and offset from the node or inverse bind matrices still apply downstream. For example a signed normalized 16-bit position under a 3× Z scale needs a local −0.5 Z delta for a −1.5 world change. The writer stores −0.5 directly as float32. It never divides an authored delta by 32767. Normal and tangent endpoints should be unit vectors in the local basis before subtraction.

The derivative preserves source buffer views, indices, hierarchy, skins, materials, existing animation channels and original binary bytes. Appended streams use float32. Dense `EXT_meshopt_compression` geometry can stay packed. Embedding into a compressed clock needs Greenware's existing local, digest-checked meshoptimizer decoder and Node. Only the clock is decoded. Use a fresh clip to avoid that dependency. A compressed clock must use unfiltered ATTRIBUTES with a four-byte stride.

This is a derivative writer for validated local assets. It checks the selected layouts and bounds, and caps the resulting binary buffer at 256 MiB. It refuses external URIs, extra chunks, sparse base geometry, instanced mesh nodes and Draco on the selected geometry. Decode and re-author against stable vertex order when necessary. It cannot infer correspondence, detect a swapped pair of equal-sized parts or assess aesthetic quality. Check the rest state, individual extremes, combinations and in-between frames under matched cameras with [capture QA](qa.md). Review an independent view before replacing any production artifact.

For narrow triangles with unexpected normal flips, try
[`stabilize_offsets`](pose-correctives.md#stabilize-thin-triangles-before-baking-a-shape)
on the position deltas before computing normal deltas. Recheck after decoding.
