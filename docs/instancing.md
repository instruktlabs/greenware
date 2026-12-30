# Instanced animation and projected detail

Repeated machinery, vegetation and crowds can share a mesh, material and clock. Keep position, orientation, size, appearance and phase in per-instance records. A batch typically costs at least one draw per geometry, level, material and pass. Measure the actual backend. Many visually unique instances can share one draw.

## Place and switch

```python
from greenware.crowd import assign, select_lods

seats = [(i % 40, i // 40, 0.) for i in range(2000)]
cast = assign(seats, faces=range(24), outfits=range(10), repeat_m=1.5, seed=20)
levels = select_lods([115, 87, 33], thresholds=[100, 40])
next_levels = select_lods([97, 103, 41], [100, 40], previous=levels, hysteresis=.1)
```

Supply positions in metres. For people, keep compatible clothing and face pools separate. `assign` reports combinations and minimum same-face spacing. The humanoid skill covers `portrait_uv` and atlas margins. For other populations the same IDs can represent species and paint.

Estimate vertical pixels at camera-space depth z with `image_height * object_height / (2*z*tan(vertical_fov_radians/2))`. Prefer projected bounds when an object spans a large depth range. Pass nonnegative heights and strictly descending pixel thresholds. Level zero has the most detail. A 100-pixel boundary with 10% hysteresis retains the finer shape down to 90 pixels, and retains the coarse one until 110. Preserve stable instance order across frames. Test the crossing in both directions. Hysteresis reduces repeated switching, while matching silhouettes and shading addresses the visible jump.

## Bake a local clip for Three.js

The optional [three-vat](https://github.com/MikeFernandez-Pro/three-vat) tool supports a texture of rig transforms or vertex deltas. For rigid or skeletal motion start with automatic encoding. Vertex deltas can retain more general deformation, at a cost proportional to vertex count times sampled frames.

In a source checkout with Node available, run the [wind vane](../tools/wind_vane.gw.py) example and [offline adapter](../tools/bake_instances.py). The adapter accepts trusted self-contained GLB files with named clips and a local CLI. The npm installation step uses the network. After installation the bake runs locally. Use fresh destinations.

```sh
npm install --prefix out/vat-tools --no-save --ignore-scripts --no-audit --no-fund three@0.188.0 three-vat@5.0.2
greenware build --program tools/wind_vane.gw.py --out out/workshop --no-pictures
python tools/bake_instances.py out/workshop/wind_vane/wind_vane.glb out/rig.glb --clip turn --cli out/vat-tools/node_modules/three-vat/dist/bin.js
python tools/bake_instances.py out/workshop/wind_vane/wind_vane.glb out/delta.glb --clip turn --encoding delta --cli out/vat-tools/node_modules/three-vat/dist/bin.js
```

The one-second example at 30 Hz with 224 merged vertices produced 1,984 bytes of rig data or 67,200 bytes of vertex and normal data. These measurements cover animation textures. Budget the original geometry, material textures, draw groups, per-instance data, render targets, shader resources and upload buffers separately. Set `--max-side` and `--max-bytes` for the target. Repeat `--clip` for additional clips. To run the optional adapter test set `GREENWARE_THREE_VAT_CLI` to the absolute path of the installed CLI.

The original GLB remains the editable master. The derivative contains `THREEVAT_vat` data. Use a compatible decoder and its matching vertex ordering. The [library guide](https://github.com/MikeFernandez-Pro/three-vat#readme) covers `loadVAT`, `createVATMesh` and TSL. Verify playback, normals, action latency, loop joins and culling in the target client. The baker test checks the derivative and texture budget only. The sampled external versions use MIT licenses. Keep the required notices and clear source asset rights separately.

## Prove the budget

Record dimensions, adapter, backend, refresh cap, camera, warmup, animation triggers and run order. Report submitted instances separately from visible objects. Use a depth-tested, unfiltered ID pass with the same motion outside the timed interval. Count IDs contributing pixels and compare a close crop with the nearest geometry. Time real animation frames separately from offscreen throughput and capture overhead. Compare moving and still cameras, include the full client, and inspect the same boundaries under multiple lights with [capture QA](qa.md).
