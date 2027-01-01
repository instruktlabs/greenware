# Retopology and decimation

Rebuild an area when the flow is wrong. Simplify it when the flow is sound and the area is too
dense. Neither process has to disturb the detailed source. Use a separate program or parameter
for the derived mesh. Keep anchor positions, part keys, material names, wardrobe and sockets stable.

## Rebuild a band

The [retopology skill](../src/greenware/guide/skills/greenware-retopologize/SKILL.md) builds a cuff
from two different contour densities. The base helpers require NumPy. They are explicit tools for
ordered loops and patches. They cannot design arbitrary all-quad topology for a scanned body.

```python
import numpy as np
from greenware.retopology import resample_loop, bridge_loops

a = np.arange(64) * np.pi / 32
p = np.column_stack((.055 * np.cos(a), .065 * np.sin(a), .0 * a))
lower = resample_loop(p, 32, pins=[16, 32, 48])
upper = resample_loop(.8 * p + [0, 0, .12], 20, pins=[16, 32, 48])
xyz = np.vstack([lower.positions, upper.positions])
pairs = np.column_stack((lower.pins, upper.pins))
faces = bridge_loops(range(32), range(32, 52), pins=pairs[1:])
```

Do not repeat the first point. Zero fixes the seam. Additional pins preserve the vertices at
construction landmarks, here the four principal axes. Each arc gets at least one edge. Extra edges
go to the longest remaining sampled interval. New vertices lie on the original polygonal segments.
Sample the original surface more densely first if its outline is too coarse.

Both loops wind in the same direction. Seen from the far end, a counterclockwise first loop gives
outward-facing triangles. Bridge pins are **offsets in each loop**, starting after zero. Paired
offsets force a connecting edge. Equal counts between successive pairs give a run of split quads.
Vary density away from the deepest bend. End caps, sharp edges and chart cuts remain explicit.
Inspect the side view for crossing strips. The helper only knows the order of the indices.

## Transfer and bake

For the loop example, `lower.sample(p)` reproduces its positions. `lower.sample(normals, unit=True)`
renormalizes interpolated vectors. To map a replacement patch to an independently sampled original
use the optional `skin` extra and select one surface on one side of a seam. A practical positive
tolerance avoids failing an exact hit because of floating point roundoff.

```python
from greenware.retopology import project_surface

# Find a test patch half a millimetre above the source.
test = xyz + [0., 0., .0005]
hit = project_surface(xyz, faces, test, max_distance=.001)
print(hit.distance_m.max())
height_tint = hit.sample(xyz[:, 2] / .12)
```

The result exposes `source_ids` and `fractions`. The mesh is untouched. Decide whether to adopt
`hit.positions` or keep the new points and transfer only continuous fields. A nearest face can
belong to a neighbouring fold. Exclude other layers first. Missing or unstable hits should stop
the transfer. Never interpolate joint IDs. Interpolate separate named columns, reduce to at most
four, renormalize and compare the deformed seam. Copy identical results onto split vertices.
For fine relief bake the difference in the destination tangent frame and examine the seam in light
from both directions. Vertex interpolation alone cannot reproduce pores or a woven pattern.

## Choose collapses on a moving surface

For a static mesh start with the ordinary `simplify` rule. For an indexed skin use representative
poses in a **preparation script**. These functions invoke the same Node and meshoptimizer archive
as Greenware's simplifier. Keep the collector separate from the modeling program. The script below
assumes a delivered part with weights and a list of [pose matrices](rigging.md).

```python
from greenware.levels.guided import guided_reduce

def reduced(part, poses):
    r = guided_reduce(part.positions, part.indices, normals=part.normals, uv0=part.uv0,
                      joints=part.joints, weights=part.weights, poses=poses, fraction=.5)
    print(r.fraction, r.attempts, r.error_m)
    return part.positions[r.vertex_ids], r.indices, r.vertex_ids
```

Pass `colors` and `values` when the source has them. Every vertex array including UVs, normals,
colors, per-bone shares and measurements must use the returned `vertex_ids` in the same order.
`indices` addresses the subset. `original_indices` addresses the original arrays. Use
`guided_reduce_many` with a sequence of argument dictionaries for a batch of independent patches.

Transforms have shape (poses, bones, 4, 4) or (poses, bones, 3, 4). They map bind to posed points in
metres in the **same space** as the vertices. The 32 attribute channels include five for surface
directions and UVs, three for every pose and any colors or named values. The error setting is
relative to the mesh. The returned cost in metres includes attributes. It does not bound the
actual separation at a knee.

For a cuff, fastener or other contact, [pin the contact patch](component-reduction.md)
with `pinned=[...]` using source vertex indices. Try `local_retries=4` to keep more faces near a
detected fault while allowing the rest of the patch to shrink. Verify each separate shell.

Check `attempts` for rejected candidates or a retained original. The target fraction is a request.
Compare the two surfaces at common scale in a pose that was **not** supplied. Check area, chart
edges, facing, separation, silhouette and clipping with other parts. Repeat at the switch distance.
Report requested and achieved triangles alongside vertices, material primitives, skin influences,
map memory and draw counts in the target. Consolidate compatible materials if draws dominate.
Do not merge away an independently replaceable layer to meet an arbitrary number.

## Measure how far a reduced skin drifts

A reduced figure can match the original at rest and leave it in a bend. Pose both, then measure from each original
vertex to the nearest reduced triangle. This sleeve has a joint halfway, and both reduced versions have the same 168
vertices:

```python
import numpy as np
from greenware.motion import Skeleton, deform, rotate
from greenware.retopology import project_surface

rig = Skeleton(("upper", "lower"), (None, "upper"), [[0, 0, 0], [0, 0, .3]])

def sleeve(heights, sides):
    z, turn = np.meshgrid(heights, np.arange(sides) * 2 * np.pi / sides, indexing="ij")
    points = np.column_stack((.05 * np.cos(turn.ravel()), .05 * np.sin(turn.ravel()), z.ravel()))
    k = np.arange((len(heights) - 1) * sides)
    side = k // sides * sides + (k + 1) % sides
    lower = np.clip((points[:, 2] - .25) / .1, 0, 1)
    faces = np.vstack((np.column_stack((k, side, side + sides)), np.column_stack((k, side + sides, k + sides))))
    return points, faces, np.column_stack((1 - lower, lower))

def posed(part, degrees):
    points, _, weights = part
    return deform(points, np.tile([0, 1], (len(points), 1)), weights, rig.pose({"lower": rotate([1, 0, 0], degrees)}))

full = sleeve(np.linspace(0, .6, 61), 48)
for name, heights in (("even", np.linspace(0, .6, 7)), ("at the bend", [0, .2, .25, .3, .35, .4, .6])):
    small = sleeve(heights, 24)
    for degrees in (0, 45, 90):
        drift = project_surface(posed(small, degrees), small[1], posed(full, degrees), max_distance=.1).distance_m
        print(name, degrees, f"{drift.max() * 1000:.1f} mm")
```

| Rings | At rest | 45 degrees | 90 degrees |
| --- | ---: | ---: | ---: |
| Evenly spaced | 0.4 mm | 6.6 mm | 16.1 mm |
| Close together at the bend | 0.4 mm | 4.8 mm | 8.0 mm |

The pose at rest cannot tell the two apart. Use the part's own joints, weights and furthest poses, and look at the worst
vertex and where it is, not only at an average.

**If more poses do not help, pin points.** In a fighting game, one figure's reduced mesh was 10.0 mm out at the upper
arm in an uppercut. Giving the simplifier more punches left that as it was. Keeping 112 more points around the
shoulder and upper arm brought it to 4.4 mm. `guided_reduce` takes such points as `pinned=`. Both distances are the
game's own measurements, at the original vertices.

This measures one way only. A reduced triangle that bulges out between the original vertices is missed, so swap the
two meshes and measure again. `project_surface` needs the `skin` extra, and refuses if any point is further than
`max_distance`. The nearest surface can also be another layer, such as the body under a sleeve. Measure one shell at a
time.

## Check the delivered animation between keys

A safe rest shape can still fold during a bend, even when the faces at both endpoint keys pass.
Read each actual bundle level, including the near one, and run the check after weight packing.

```python
import greenware
from greenware.retopology import audit_motion

folder = "out/ribbon"
for level in range(greenware.read(folder).levels):
    built = greenware.read(folder, level=level)
    report = audit_motion(built)
    print(level, report.failed_poses, "of", report.poses, "poses")
    for p in report.problems:
        part = built.part(p.part_id)
        print(p.clip, p.group, p.first_s, p.peak_s, p.peak_faces)
        print(part.indices[list(p.faces)][:3])  # first three affected triangles
```

The default checks each authored key and each midpoint. Use `substeps=4` for quarter steps
or `substeps=1` for keys alone. Limit a follow-up to `clips=["nod"]` or `parts=[0, 3]`.
A group name can stand for a part number only where it identifies one part.
A failure means the triangle contracted to zero or no longer cleared Greenware's facing
margin against the sum of its posed corner normals. Inspect the pose and its neighbours.
Each row covers a clip and a part. Times are in seconds. Face numbers are the union across
the sampled poses of that row and only refer to that level of this build. The first worst pose
sets `peak_s`. Multiple failing parts count once in the overall count for that pose.

Check nearby joints, very thin triangles and weights before changing the reduction ratio.
Restore the affected patch or pin contact vertices and rebuild. A clean result covers sampled
linear blend skinning with float32 arithmetic. Inspect self-contact, clipping, volume, motion
between samples and the actual engine's weight conversion separately.
