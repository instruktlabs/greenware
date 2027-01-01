# Reduce a download without losing a working build

Start with a finished [asset](authoring.md) or a complete scene. Keep its normal bundle for
editing, game updates and engine helpers. The viewer copy is one self-contained GLB. It has
no recipe, program, material source files, history or reference to the private sidecar.
The local report contains revision identifiers and credits. Only send the GLB to a public
viewer when you have permission and can meet the licensing terms. Node, material and action
names are still visible, as are the meshes and textures themselves.

## Pick a destination

| Need | Use |
| --- | --- |
| Import or update a game project | `greenware export --bundle out/hero --out delivery --runtime` |
| Keep the Greenware runtime contract and all levels with lossless mesh compression | Add `--compress meshopt` to the previous command for a compatible web helper |
| A viewer that loads one glTF file directly | `python -m greenware.optimize --bundle out/hero --out web --omit-test` |
| Hard budget for a particular file | Add `--max-bytes 10000000` to the viewer command. This is an example limit. No default limit is imposed. |

Use a new folder outside the build. If the input changed or a limit is missed, the operation
leaves the previous delivery alone. It reads one verified generation without executing author
code. The viewer copy can only be made from the full build. Use `--level 1` to select a
prebuilt far level of an asset. A scene exports the assembled level. Only the diagnostic
`test` animation is removable, and only on request. Gameplay clips stay.

```python
from greenware.optimize import optimize

receipt = optimize("out/hero", "web-compact", profile="compact", omit_test=True)
print(receipt["file"], receipt["required"], receipt["animations"])
print(receipt["output_bytes"], receipt["rgba_mip_bytes"])
for image in sorted(receipt["images"], key=lambda row: -row["output_bytes"])[:3]:
    print(image["roles"], image["codec"], image["output_bytes"])
```

The matching CLI option `--json` writes the complete report to standard output. The default
mesh encoder uses Node on PATH and the copy of meshoptimizer supplied with the Python package.
Use `--no-meshopt` if Node or a mesh decoder is unavailable. For a plain GLB with the
original PNGs, use the ordinary runtime export. The standalone profiles may use WebP when
Pillow supports it. PNGs stay when conversion fails the quality checks or would grow a map.

## Choose a quality level

| Profile | Textures | Geometry |
| --- | --- | --- |
| `exact` | Reuse identical images and keep all decoded pixels | Lossless streams |
| `balanced` (default) | Measure the changes to each image as described below | Lossless streams |
| `compact` | Same checks as balanced | Also round surface shading within the bounds below |

Every profile keeps indices, positions, UVs, skin weights, bone indices, bind matrices and
animation samples bit for bit. Identical animation data can share an accessor. An image shared
by material roles is encoded once. If roles disagree about colour space, only an exact encoding
is considered. Dimensions stay fixed. The encoder transcodes 8-bit RGB and RGBA up to 16 megapixels.
Larger images, 16-bit images and those with PNG colour keys, profiles or explicit gamma
stay in their original PNG form.

- Colour and emissive maps can use quality 92 WebP when the decoded RGB error has a 99th
  percentile of at most 18 and a root mean square of at most 6 on the 0–255 scale.
  Check lettering and decals in the viewer even if these aggregate numbers look good.
- Normal and packed occlusion, roughness and metal maps use lossless coding after optional
  component rounding. The worst allowed component change is 3. Normal deviations in tangent space
  must stay within 1.65° at the 99th percentile and 2.5° everywhere, both at unit strength
  and at every normal scale that references the map. The alpha channel must be exact in all profiles.
- Compact directions stay within 0.004° at the vertices. Tangent handedness stays exact.
  Opaque or binary-alpha vertex colours in range can use normalized 16-bit channels, with
  a maximum linear error of half a step. Varying alpha stays in its original representation.
  Compact keeps standard glTF attribute types. Flat-shaded edges stay split.

## Leave out UV sets that no map reads

Greenware stores [named values](behaviours.md) in the UV sets after the first. No glTF material reads those, and a
viewer copy has no sidecar to say what they mean. A material without any map has no use for its first set either.
`--omit-unused-uvs`, or `omit_unused_uvs=True`, leaves out every set after the last one that a primitive's own
material reads. It is off unless you ask, and the usual copy is then byte for byte what it was.

Measured with the balanced profile, mesh compression and `--omit-test`:

| Example | Usual copy | Without unused sets | |
| --- | ---: | ---: | ---: |
| Mallotus | 175,588 bytes | 116,504 bytes | −34% |
| Pipit truck | 297,668 bytes | 216,404 bytes | −27% |
| Surveyor | 913,788 bytes | 764,928 bytes | −16% |
| Shelter, most of it a painted map | 1,632,092 bytes | 1,551,672 bytes | −5% |

The decoded mesh shrinks too, by 16 to 41% in these four, which is memory on the graphics card. `omitted_uvs` in the
report says how many primitives lost each set.

Leave the option off when something outside the glTF material reads a set: wind, a part number or a value of your own
in a shader, or a set for [baked light](baked-light.md) that no material names. A model without its first set cannot
be given a texture later. Make another copy from the bundle then.

## Give shadows a mesh of their own

A shadow shows an outline, not seams and buttons, so a much smaller mesh can cast it. The eye never sees that mesh,
and the detailed one stops casting. It pays when shadows draw a large share of the triangles, as with close figures
and several shadow-casting lights. To find the most it can save, turn shadows off for a moment and time that first.

It can also save nothing you would notice. In one fighting game, two figures' shadow triangles went from 918,954 to
48,284. This is the game's own measurement of one pair, at 1440 × 810 with WebGPU on a laptop graphics card:

| Time on the graphics card | Detailed shadows | Small shadow meshes |
| --- | ---: | ---: |
| Standing still, median | 2.82 ms | 2.10 ms |
| Standing still, 95th percentile | 3.47 ms | 4.06 ms |
| A moving exchange, median | 2.82 ms | 2.82 ms |
| A moving exchange, 95th percentile | 4.26 ms | 4.13 ms |

**In the moving exchange the median did not change**, with 95% fewer shadow triangles. Time your own busiest scene, in
[both orders](qa.md#before-you-trust-a-difference), before keeping a second mesh up to date.

In three.js 0.188, put the small mesh on a layer that only the light's camera sees, and let it share the skeleton. In
older versions the WebGL renderer looked at the viewing camera's layers instead, so check yours:

```js
caster.bind(body.skeleton, body.bindMatrix)
caster.layers.set(1)
light.shadow.camera.layers.enable(1)
caster.castShadow = true
body.castShadow = false
```

Then check that it does not break through. Where the small mesh stands outside the one you see, its shadow falls on the
figure as a dark patch. Pose both, and measure how far the small one is outside. This goes on from the sleeve in
[Measure how far a reduced skin drifts](retopology.md#measure-how-far-a-reduced-skin-drifts):

```python
def outside(small, degrees):
    """Metres the small mesh stands out from the full one: at its corners, and at the middles of its triangles."""
    seen, caster = posed(full, degrees), posed(small, degrees)
    a, b, c = seen[full[1]].transpose(1, 0, 2)
    normals = np.zeros_like(seen)
    for k in range(3):
        np.add.at(normals, full[1][:, k], np.cross(b - a, c - a))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    found = []
    for points in (caster, caster[small[1]].mean(axis=1)):
        hit = project_surface(seen, full[1], points, max_distance=.1)
        found.append(((points - hit.positions) * hit.sample(normals, unit=True)).sum(axis=1).max())
    return found

small = sleeve([0, .2, .25, .3, .35, .4, .6], 24)
print(outside(small, 45))
thinner = (small[0] * [.9, .9, 1], *small[1:])
print(outside(thinner, 45))
```

At 45 degrees the corners stand out by 0.0 mm and the middles of the triangles by 3.5 mm, so corners alone would have
passed it. The same mesh 10% thinner stays 0.9 mm inside. Keep what is left well below the light's shadow bias, over the
widest poses of the game, and look at the figure under a low light. A mesh that is too thin lets light through where two
parts meet.

## Verify in the destination

Load the file using a WebP-capable glTF loader. For three.js, provide the mesh decoder if
`EXT_meshopt_compression` is in `required`. When `EXT_texture_webp` is listed, the loader and
browser must support it. Bundling both dependencies locally avoids a third-party network request.

```js
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js'

const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder)
const { scene, animations } = await loader.loadAsync('/models/hero.glb')
```

Compare the same camera and frame. Inspect specular edges, decals and seams at more than one
distance, then sweep the action through floor contacts and maximum bends. Load the original
and web file separately. A validator may report an unsupported extension as informational.
It cannot prove that your game loaded the decoder, drew a texture correctly or played a clip.

Read the numbers with their units. `output_bytes` is file size before transport encoding.
`rgba_mip_bytes` estimates the complete RGBA8 mip chain for unique images. Actual resident
cost also depends on sampler reuse, upload format and caches. `triangles` includes placements.
`draws` counts placed primitives before instancing, culling, shadows and other renderer passes.
Read the actual renderer counters after drawing. To lower a draw count, merge compatible
[material strips](atlas-strips.md) or instance repeated geometry. Keep independent slots and
animated joints separate. For stubborn weight or silhouette errors see [rigging](rigging.md).

## What informed these choices

The December 2026 review used [glTF Transform](https://gltf-transform.dev/cli) and
[meshoptimizer](https://github.com/zeux/meshoptimizer/releases/tag/v1.3) as references for
pruning and compression. Greenware uses its pinned local codec so that it can check each
stream and preserve weight precision. Compare quantized output by decoding it. A smaller
file with fewer effective weight bits can deform differently.

For reducing texture residency, compare [Basis Universal](https://github.com/BinomialLLC/basis_universal/releases/tag/v2_50)
and [KTX2](https://github.khronos.org/KTX-Software/ktxtools/ktx_create.html) on actual target
GPUs. A normal map and a colour map need different settings. For a game with long motion
libraries, [ACL](https://github.com/nfrechette/acl/releases/tag/v2.2.0) is a reference for
measuring animation compression in object space. These are separate runtime decisions.

[NVIDIA RTXNTC](https://github.com/NVIDIA-RTX/RTXNTC/releases/tag/v0.10.1-beta),
[Intel TSNC](https://github.com/intel/tsnc), [NNTC](https://github.com/richgel999/nntc),
[Greybrick](https://github.com/HenryBao912/greybrick) and
[three-ntc](https://github.com/bhouston/three-ntc) are useful comparisons for texture coding
and sampling. None is required here. Before adopting a custom decoder, test how it filters
under motion, what it costs on the least capable target and whether all game helpers can
consume the fallback. Repository examples alone do not establish those results.
