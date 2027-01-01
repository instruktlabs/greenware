---
name: greenware-retopologize
description: Retopologize, decimate or optimize a Greenware mesh or GLB for delivery. Check seams, bends, triangle count, draws and texture size.
metadata:
  tool: greenware
  stage: topology
---

# Rebuild a surface and reduce it for play

## Confirm the workspace

Call `discover(capabilities=True)` or run `greenware discover --capabilities`. Check that the root in
`workspace` is this project. If another project or nothing answers over MCP, tell the user and use
the command line from this folder. Stop before editing if both routes are unavailable.
If Greenware gives a wrong result or no usable next step, record the command, expected and actual
results in `.greenware/notes.md`, tell the user and try another route if possible.

## Try a reduction you can inspect

Find `example:frostwater/pioneer` in `greenware examples --tag technique`. From a fresh
folder run `greenware examples --copy example:frostwater/pioneer --out examples`.
The included workshop README shows how a tree keeps its outline with fewer leaves. Compare near and
far levels at their intended screen sizes from all four sides. Change the seed and
repeat to see whether a gap is tied to one arrangement.

For skinned practice, copy `example:surveyor` and make your own reduced version.
Keep the vest on both builds. Compare its anchors and the swinging badge in a
bend you held out of the reduction. On a detailed character also inspect eyelids,
knuckles, shoulder folds and material edges up close. For a model with far levels,
cross each boundary in both directions during one action. Match the action time
between versions. Compare silhouettes, attachments and draw calls in the engine.
If the swap itself shows, `levels(..., blend=True)` lets an engine slide between levels.

## Decide which problem you have

Save the detailed source, its camera, an untextured turn and the most difficult bend. Count triangles,
vertices, material primitives and wardrobe slots separately. A high draw count usually calls for
material or slot changes. A dent at a hinge calls for different edge flow or weights. An overly dense
flat patch is a candidate for decimation. Keep independent high and runtime programs or parameters.

## Replace the flow

- Pick ordered, closed cross-sections. Start each on the same landmark and walk the same way as seen
  from the end. Remove a repeated last point. Place sections at the crease and on either side of it,
  then thin the straighter region. Leave the contact boundary unchanged where parts must meet.
- Keep vertex zero at the seam. Pin panel corners and ridges. Resample by arc length. The returned
  `pins` are offsets into the new loop starting with zero. Pair the remaining offsets for bridging.
  Equal counts between pins give split quads. Let density change away from a bend. Inspect both sides
  and reverse the whole strip with `flip=True` only if its outside faces inward.
- Carry a continuous channel with `lower.sample(values)` or a normal with `unit=True`. Interpolate one
  weight column per name. Never interpolate joint numbers. Recheck the four-influence bound and sums.
  Split chart borders explicitly and copy the skin on each duplicate.

Save this open cuff as `programs/cuff.gw.py`. It keeps four landmarks while removing eight samples
around the smaller end. Closed solids also need carefully wound caps.

```python
import numpy as np
from greenware import Asset, mesh
from greenware.retopology import bridge_loops, resample_loop


def build(p):
    a = Asset("cuff")
    angle = np.arange(40) * (2 * np.pi / 40)
    ring = np.column_stack((.08 * np.cos(angle), .06 * np.sin(angle), np.zeros(40)))
    lower = resample_loop(ring, 20, pins=[10, 20, 30])
    upper = resample_loop(ring * .8 + [0., 0., .09], 12, pins=[10, 20, 30])
    pairs = np.column_stack((lower.pins, upper.pins))
    faces = bridge_loops(range(20), range(20, 32), pins=pairs[1:])
    points = np.vstack((lower.positions, upper.positions))
    band = mesh(points, faces, two_sided=True)
    a.part(band, key="outer", group="sleeve", material="cloth")
    return a
```

```sh
greenware build --program programs/cuff.gw.py
greenware picture --bundle out/cuff --clay
```

For an unrelated replacement mesh, select **one** nearby source patch. Use
`greenware.retopology.project_surface(positions, indices, targets, max_distance=.002)` with the
optional skin extra for a two-millimetre limit. Inspect `distance_m` and the new points before using
`sample`. Project one layer and chart at a time. The nearest triangle could belong to the other side
of a thin object. A transfer can carry weights or tint. Fine relief needs a separate bake.

## Decimate after the bend works

1. Use the standard far-level simplification for ordinary rigid geometry. For a weighted surface
   collect representative bent transforms with `greenware-rig-animate`. Hold at least one pose out.
2. Run `from greenware.levels.guided import guided_reduce` in a separate preparation script. The
   reducer uses the local meshoptimizer archive and Node. Call
   `r = guided_reduce(xyz, faces, normals=n, uv0=uv, joints=j, weights=w, poses=poses, fraction=.5)`.
   Supply any colors and named values too. Arrays use one row per vertex. Each pose is a stack of
   rigid 4 by 4 bind-to-posed matrices in the same frame as the input metres. Each joint ID selects
   one matrix. Pass `pinned=[7, 13]` to preserve triangles touching those source vertices and all
   exact seam copies. Check each shell. Try `local_retries=4` for a local fold or UV failure.
   Use `guided_reduce_many` with a list of keyword dictionaries for independent patches.
3. Select **every** original vertex array with `r.vertex_ids`, and use `r.indices` on the smaller
   arrays. Keep `r.original_indices` only for untouched source arrays. Record `r.attempts` and
   `r.fraction`. A result may preserve the entire surface. `error_m` includes attribute costs and
   cannot predict the worst posed distance. Measure it on actual surfaces separately.
4. Rebuild and compare at matched scale in clay and with a checker. Look at the joint from the side,
   the outline at distance, gaps, flipped faces, blurring and material boundaries. Test the held-out
   pose and contact with adjacent pieces after weight packing. If a collapse fails, restore the
   affected patch, move the transition or keep more triangles. Reimport and verify switches and edits.
5. For a rig with actions, use `from greenware.retopology import audit_motion`. With
   `built = greenware.read(folder, level=i)`, check `audit_motion(built)` on every level. It
   samples keys and midpoints. Inspect each problem at `peak_s` and
   its neighbouring poses. Locate triangles with `built.part(p.part_id).indices[list(p.faces)]`.
   Check contacts separately. Repeat after fixing weights, pinning a patch or retaining more faces.
6. Report the measured saving, visible trade-offs and any missed budget. Give actual engine counts
   where available. A material primitive count estimates draws for one pass. Shadows and extra passes
   can increase the measured draw count. Keep a reproducible high-detail source.

## Reduce the download after modeling

Save the working bundle. For the ordinary game helpers use
`greenware export --bundle out/cuff --out play --runtime`.
For a single browser GLB run `python -m greenware.optimize --bundle out/cuff --out web`
in the same environment. The new folder holds one GLB and a local `report.json`.
Keep the report and source private. Check the licence and give any required credit.

- Compare `--profile exact`, the default `balanced` and `--profile compact` in separate folders.
  Exact keeps decoded pixels. Balanced measures each map after encoding. Compact also rounds
  vertex colours and directions. All preserve positions, UVs, joints, weights and authored keys.
- Read `required`. Supply MeshoptDecoder when listed, or try `--no-meshopt` without Node.
  A WebP texture requires support in the loader and browser. Use `--omit-test` to leave the
  default diagnostic sweep out of the viewer. `--omit-unused-uvs` also leaves out UV sets that no map
  reads. Keep them if your own shader uses a named value. Use `--level 1` for an existing asset far level.
- Compare `output_bytes` with `rgba_mip_bytes` and inspect the largest `images` rows.
  Check highlights, seams and silhouettes up close and moving away. Play each action in the
  destination, including between contact keys. Compare render calls there. A smaller file
  can require the same draw count and texture memory.
- Set `--max-bytes` for a hard transfer limit. A miss gives the byte count and leaves the
  destination untouched. Rebuild just the costly maps or choose another complete level.
  Never replace a working build with a viewer GLB.
- To see what the smaller file changed, compare it with the full GLB from the same cameras.
  `discover(ids=["technique:studio"])` has the experimental Python call.
