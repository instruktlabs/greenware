# Transfer local relief without remeshing a receiver

When a donor has a useful detail but different triangles, sample the detail on the receiver. Good fits include a knob, a stamped panel, a leaf ridge or a small facial surface. Run `python tools/transfer_relief.py` from a checkout with the runner extra. It writes two OBJ surfaces to `out/relief/`. The 51-sample outer ring remains in place. Inspect both grazing and straight views.

1. Choose a connected, orientable disk on each mesh. `greenware.measure.patch.extract_patch(v, f, selected)` takes a boolean vertex mask, filters to complete triangles, drops smaller disconnected islands and returns local points, local faces and original vertex IDs.
2. Give `disk_chart(local, triangles, projection)` a 2D reference plane centered inside the boundary. Use the same directions on both surfaces. A folded interior is allowed. A cut with holes, open edges through the interior, a flipped chart or a missed center needs a new selection. A real hole may be capped on a separate donor copy if the cap is meaningful for the attribute.
3. Inspect the two disks. Align corresponding feature points inside the disks before transfer where needed. The chart follows boundary directions and a harmonic interior. It does not infer semantic alignment. Check apex, corners, seams and UV orientation.
4. Use `mapping = sample_chart(donor_uv, donor_faces, receiver_uv)` and `mapping.interpolate(donor_values)`. Values may be scalar, colour, displacement vectors or positions. Sampling uses the donor's actual triangles and returns the supporting vertex indices, barycentric weights and a coverage mask. Uncovered rows default to NaN. Do not substitute a zero position for a missing point.
5. Fade changes smoothly to zero in a guard band around the boundary. Write changes using the original IDs. For absolute positions first align the donor's scale and frame. For normals, renormalize and compare with actual face directions. Recompute occlusion and test the complete deformed surface whenever position changes.

The receiver keeps its vertex order, UVs, weights and connectivity. Measure non-adjacent crossings, small triangle areas, sharp changes in neighbouring normals and local UV stretch. Look for a double edge caused by old painted shading, normals or a second corrective. Keep independent views and animated poses out of the fit. See [camera registration](landmarks.md), [registered textures](transfer.md) and [QA captures](qa.md).

## Catch a speck at the edge of a warp

A smooth silhouette can conceal a reversed shading normal. A common cause is a displacement function that replaces another contribution inside a mask. At the mask boundary the position jumps, and a finite difference can reverse the normal even though the rendered triangles still face out. Inspect the result after decoding the exported asset.

```python
import numpy as np
from greenware.measure.patch import normal_agreement

# Inspect a selection with the entire triangle fan at each selected vertex.
near = faces[roi[faces].any(axis=1)]
check = normal_agreement(points, near, shading_normals)
bad = check.opposed[roi[check.opposed]]
unresolved = check.unresolved[roi[check.unresolved]]
print("Reversed", bad, "missing or ambiguous", unresolved)
print("Typical and worst angles", np.nanpercentile(check.angle_deg[roi], [50, 99, 100]))
```

Use a Boolean `roi` with one entry per vertex. Keep the winding, points and normals in one coordinate frame. Undo an image-space Y reflection before testing a model-space normal. `opposed_corners` lists face and corner indices within the supplied triangle array. Inspect these separately from `opposed`, which compares the vertex normal to the angle-weighted fan. Hard edges with distinct indices stay distinct. Single-sided cutouts, deliberate stylization and degenerate triangles need individual review. Prefer correcting the source field. Blindly rebuilding normals can erase intended hard edges.

## Soften only unwanted folds

On a connected disk patch use `soften_folds(v, f, movable, angle_deg=42, distance=0.0005)` from the same module. These example controls allow half a millimetre on a mesh in metres. Use a Boolean array to protect creases, edges, attachment points and fine relief. The boundary stays fixed. Compare `peak_before`, `peak_after`, `max_move` and `steps` on the result. The local optimizer can stop above the requested angle. Insert `result.positions` back at the original indices, recompute affected surface attributes and measure the joint with the surrounding mesh. Inspect nearby parts and self-contact again through the full motion.
