# Pose correctives and local deformation measurements

Use `greenware.motion.correctives` to evaluate a skin, garment, soft prop or
other deforming triangle mesh in an offline authoring loop. These functions
use NumPy. They require no model weights, renderer, network or GPU.

## Keep pose and material correspondence

1. Save bind positions, triangle indices and stable landmark regions.
2. Evaluate the same bone transforms with the correction off and on. Keep
   simulation history and timestep identical. Report any differences in the
   control transforms separately.
3. Remove root travel and turn using a rigid reference frame, such as the
   rib cage for an arm or the pelvis for a thigh. Use the same coordinate
   convention for the centres and the bind mesh.
4. Compare complete clips frame by frame. Include starts, reversals,
   transitions and extreme rotations. Keep at least one character and
   action separate from tuning.

## Measure what changed

```python
import numpy as np
from greenware.motion.correctives import (
    area_change, principal_stretches, regional_residuals, signed_volume,
)

# Positions in metres, indices into the same vertex array at every sample.
ratios = principal_stretches(bind, after, faces)
print(np.nanpercentile(ratios[:, 0], 5), np.nanpercentile(ratios[:, 1], 95))
area = area_change(bind, after, faces)
np.testing.assert_allclose(np.prod(ratios, axis=1), area, atol=1e-8, equal_nan=True)

# A region follows the bind vertices even after they move past a neighbour.
offset, count = regional_residuals(bind, before, after, centres, radius=.035)
print(count, 1000 * offset)  # component-wise median in millimetres

# A closed, consistently oriented shell has one signed volume per frame.
volume = signed_volume(np.stack([bind, before, after]), closed_faces)
if np.any(volume <= 0):
    raise ValueError("Check winding, degeneracy and self-intersection")
print(100 * (volume[1:] / volume[0] - 1))
```

Principal stretches are the two length ratios measured in the most
compressed and most stretched directions of a triangle. Their product is
the area ratio. Stretching twice as far along one axis while halving the
other leaves area unchanged. Both ratios ignore rigid rotation. Check
dihedral angles, orientation and triangle intersections separately.
Keep the excluded degenerate-face count with the percentiles.

The residual estimator expects correspondence *within* one mesh. Compare
two different topologies by placing equivalent landmarks on each and
evaluating their samples independently. Normalize lengths for scale and
record the number of contributing vertices. A missing region yields NaNs.
The median is vertex-weighted, so check the influence of uneven tessellation.

### Volume and closure

`signed_volume` checks that every edge is present exactly twice, in
opposing directions. It integrates signed tetrahedra using a local origin
to reduce translation error. Outward winding gives a positive result.
Crossing surfaces can cancel, and overlapping components can double-count.
Verify intersections and component orientation before using this as a
physical volume. Degenerate geometry can have zero volume.

For an open region, identify material boundary loops in bind space. Choose
and document a closing surface for each loop. Preserve the face selection
and boundary vertex indices through the clip. A centroid fan is suitable
only for simple, approximately planar, star-shaped loops. Inspect the caps
for crossings and repeat with a second cut. Report a capped region as an
estimate sensitive to the cut. Area ratio, projected silhouette and a
convex hull answer different questions.

### Cross-sections through a moving part

A squeezed tube can lose depth even if it spreads sideways and keeps the
same total volume. Use the same stations along a shaft, grip or limb to
track the outline of the posed surface independently of any caps.

```python
from greenware.motion.correctives import cross_sections

# X follows the moving part. Y and Z are orthonormal transverse axes.
# Recompute the rigid frame for every pose. Stations and points use metres.
local = (points - pivot) @ np.stack([along, across, depth], axis=1)
samples = cross_sections(local, faces, [-.06, 0., .06], minimum_edges=6)
area, perimeter, compactness, width, thickness, centre_y, centre_z = samples.T
print(np.count_nonzero(np.isfinite(area)), "valid stations")
```

The sampler connects plane intersections by shared mesh edges. It takes
the largest closed loop around the local X axis. Area uses square input
units. Compactness is `4π × area / perimeter²` and reaches one for a
circle. Missing, open, branched or under-sampled contours yield NaNs.
A UV split may require welding positions first. Check for overlapping
surfaces and avoid planes exactly on faces. Nested holes are included
in outline area. A folded part can cross the same plane twice, so inspect
large jumps and report coverage with any comparison.

## Drive an authored correction

```python
from greenware.motion.correctives import corrective_weights

# Directions relative to a rigid parent. Include neutral with zero residual.
examples = np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., 1.]])
delta = np.stack([np.zeros_like(bind), lowered_delta, forward_delta])
weights = corrective_weights(direction, examples, radius=1.25)
corrected = posed + np.einsum("m,mnk->nk", weights, delta)
```

The residual arrays in this example are expressed in the posed parent
frame. A pre-skin morph requires displacements expressed in bind space.
Apply the matching normal correction. Weights have finite support, are
exact at a distinct exemplar and sum to at most one. Any remainder goes
to neutral. Use pose directions, joint rotations and contact conditions as
features. When directions coincide but twist differs, include a second
axis to describe roll and calibrate the feature scales.

Compare the runtime with the offline prediction on held-out poses. Check
the garment, both sides of each compressed fold, controls, intervening
frames and lighting normals. A volume win can accompany a worse visible
crease. Keep matched views and record that tradeoff.

## Bake a one-dimensional response

A hinge, bent hose or folding seam can have a repeatable surface response
as one angle changes. Evaluate the expensive solver first. Record offsets
in metres in a common local frame with identical vertex order. Keep
off-axis, twisted, reversing and contact-changing poses for validation.
If two poses have the same driver and different offsets, split the cases
or retain the full solver in those regions.

```python
from greenware.motion.correctives import (
    deformation_error, reduce_corrective, sample_corrective,
)

# Monotonically increasing calibration angles, one array of offsets per angle.
angles = np.linspace(0, 150, 151)
offsets = np.stack([solve_at_angle(a) for a in angles])
ids = reduce_corrective(angles, offsets, tolerance=.0002)
keys = angles[ids]
table = offsets[ids].astype(np.float32)

# Check the table as stored, including the effect of quantizing to float32.
between = (angles[1:] + angles[:-1]) / 2
truth = np.stack([solve_at_angle(a) for a in between])
prediction = sample_corrective(between, keys, table)
error = deformation_error(truth, prediction)
print(len(keys), table.nbytes, 1000 * error["maximum"], error["frame"], error["vertex"])
```

The reducer greedily keeps the largest offending sample in each interval
until the maximum Euclidean vertex error at calibration angles meets the
specified tolerance. It returns sample indices, so preserve endpoints and
actual driver values when exporting. Interpolation accepts one value or a
vector of in-range values and raises on extrapolation. Compare RMS, the
95th percentile and the worst frame/vertex on independent motion. A small
error can still turn a narrow gap into a contact. Check intersections,
seams, normals, temporal continuity and the transition to the full solve.
For uniform steps, direct array indexing can save a search in the renderer.

## Fit a timed blend for short clips

Use `fit_envelope` to blend a proposed secondary response with the original
pose. A cable bounce, fabric ripple, handoff or physical hit can all have
a limited time to read before the next authored event. Supply corresponding
positions sampled at a constant cadence, in one shared coordinate frame.
A true value in `pinned` locks the reference at that tick. The first and
last frames are always locked. Include an extra sample before and after
a protected transition to constrain acceleration there.

```python
from greenware.motion.correctives import fit_envelope

# Each array has shape (frames, markers, 3) and is measured in metres.
pins = np.zeros(len(reference), bool)
pins[[contact_frame, return_frame]] = True
gain = fit_envelope(reference, candidate, pinned=pins,
                    weights=[1., .3, .3], fidelity=.5, smoothness=.004)
estimate = reference + gain[:, None, None]*(candidate-reference)
```

The fitter minimizes squared second differences of the estimated marker
paths, squared distance to the proposed response scaled by `fidelity`,
and squared frame-to-frame changes in gain scaled by `smoothness`.
Weights multiply marker residuals before squaring. The optional smoothing
scale uses the same length unit as the positions. Adjust both scales when
changing cadence. A bounded gain from zero to one is shared by all markers
at each frame. The solution uses a five-diagonal system and projected
coordinate updates in NumPy. No physics engine is required.

This is an offline fit. It can use future frames and has no guarantee on
peak acceleration, impacts, contacts or visibility. For rigs, apply the
gain to the local rotation differences using spherical interpolation,
recompute the forward pose and recheck the actual markers. Measure every
locked sample, high-percentile excursions, contact clearance and the
fraction of proposed movement retained. A very small gain can be evidence
that the proposed response is unsuitable for that take.

## Stabilize thin triangles before baking a shape

On a long, narrow triangle one vertex can travel only a few micrometres
and rotate the shading normal through a right angle. Inspect the raw
extremes as well as area-weighted percentiles. An image comparison at one
distance can miss the problem.

```python
import numpy as np
from greenware.motion.stability import stabilize_offsets
from greenware.motion.correctives import area_change, principal_stretches

# Start from the decoded vertices in metres. Remove skeletal rotations first.
trial = stabilize_offsets(bind, target - bind, faces)
if trial.remaining or trial.degenerate or trial.max_edit > artist_budget_m:
    raise ValueError("Inspect the triangle fan and pins")
for weight in np.linspace(0, 1, 9):
    posed = bind + weight * trial.offsets
    print(weight, np.nanmin(area_change(bind, posed, faces)),
          np.nanmax(principal_stretches(bind, posed, faces)))
```

The offline filter selects triangles by altitude divided by longest side
(default below 0.06). It compares the tip's displacement to the linear
interpolation of the opposite edge's displacements at the perpendicular
foot. A projection shares excess error among the free corners. Pass
`movable=mask` to specify one boolean per vertex. With no mask, exact zero
displacements stay attached. The default maximum residual is 0.14 times
the bind altitude. Translation does not consume that budget.

Use this on relative correctives such as a folding bellows, cloth seam or
facial motion. Exclude intentionally sharp hinges. An intentional local
rotation can also exceed the limit. Small angular change does not
guarantee good displacement, texture alignment or closed seams. Report
`peak_before`, `peak_after`, `remaining` and the number of edited vertices.
An infeasible pin set leaves a nonzero residual. Degenerate triangles
need an independent repair. Rebuild normal deltas, check winding and
intersections at mixed weights, then retest the decoded [morph targets](morph-targets.md).
Quantization can consume the entire margin on a thin triangle.

## Improve a thin rest mesh without changing topology

Use `greenware.measure.slivers.condition_slivers` when a bevel, crease
or dense-to-coarse transition contains nearly collinear triangles before
animation. An almost straight edge can swing its normal by a large angle
after a tiny quantization error. Remeshing can break correspondence with
joint weights, UVs, anchors and exported morph targets.

```python
from greenware.measure.slivers import condition_slivers

# positions are in metres. Include an oriented ring around the selection.
fit = condition_slivers(
    positions, triangles, movable, ratio=0.05, height=0.00004,
    distance=0.000055,
)
short = fit.selected & (fit.after < fit.requested - 1e-6)
print("Selected and short of target", fit.selected.sum(), short.sum())
candidate = fit.positions
```

A triangle of initial longest side L has a target altitude of
`min(height, ratio * L)`. Clearance uses the signed area projected onto
the area-weighted corner fans, divided by L. A backfolded sliver can
return to the surrounding orientation. Keep hard edges and thin design
features out of the editable region. Pin boundaries and both sides of
attribute seams. Rebuild affected normals and check UV stretch, face
orientation, self-intersections and quantized export before baking
animation. A feasible altitude alone says little about a moving surface.

## Limit a fold through motion

For a sharp fold that appears only when several controls are combined,
`greenware.motion.folds.fit_fold_limits` from the `runner` extra fits
the same additive keys to several measured poses. The example uses a
small flexible flap with a fixed attachment edge. It calibrates on both
extremes and neutral, leaving two intermediate samples for inspection.

```python
import numpy as np
from greenware.motion.folds import fit_fold_limits

v = np.array([[0.,0.,0.],[1.,0.,0.],[.5,1.,0.],[.5,-.65,0.]]) * .01
poses = np.tile(v, (5,1,1))
weights = np.linspace(-1., 1., 5)[:, None]
poses[:, 3, 2] = weights[:, 0] * .01
faces = np.array([[0,1,2], [1,0,3]])
free = np.array([False,False,False,True])
fit = fit_fold_limits(
    poses[::2], faces, weights[::2], free,
    angle_deg=31., distance=.00339,
)
posed = poses + np.einsum("ik,knd->ind", weights, fit.offsets)
assert np.array_equal(posed[:, ~free], poses[:, ~free])
assert np.array_equal(posed[2], poses[2])
print("Train peak in degrees", fit.before.max(), fit.after.max())
def angles(series):
    a, b, c = series[:, faces].transpose(2, 0, 1, 3)
    raw = np.cross(b-a, c-a)
    n = raw / np.linalg.norm(raw, axis=-1, keepdims=True)
    return np.degrees(np.arccos((n[:, 0] * n[:, 1]).sum(-1).clip(-1,1)))
assert np.all(angles(posed[1::2]) < angles(poses[1::2]))
```

Each row of `weights` describes how to apply the keys in that pose. For
a moving seal, useful columns include closure t, the mid-travel arc
`4*t*(1-t)` and a constant bind offset. A Boolean array shaped
`(keys, vertices, 3)` can lock individual axes for each key. Keep fixed
contacts, intended seams and attachment vertices pinned. Supply points
in a common local frame. Separate gross rigid motion first.

Check `fit.minimum_area_ratio` and `fit.max_edit` along with the angles.
The angle is an objective, and the returned fit can miss it. Its displacement
budget applies at the supplied samples. Resample the complete clip after
packing and decoding. Check for crossings, accidental holes and newly
visible interiors at grazing angles. Use the same loader and deformation
path as the target application.

## Bend a flexible guide on two keys

A soft brush, a feather, a card or an eyelash can change apparent length
when the endpoints of a rotation are interpolated linearly. The NumPy
helper fits two relative fields for the existing sample order. Work in a
rigid frame attached to the base of the guide.

```python
from greenware.motion.guides import fit_guide_bend
import numpy as np

# A spring tip under a deflecting load. Coordinates are in metres.
guide = np.array([[0.,0.,0.], [0.,.018,.046], [.01,.049,.084], [.022,.092,.111]])
bend = fit_guide_bend(
    guide, [0.,-.027,-.056,-.109],
    direction=[0,1,0], forward=[0,0,1],
)
samples = bend.pose(np.linspace(0.,1.,101))
def lengths(points):
    return np.linalg.norm(np.diff(points,axis=-2),axis=-1)
assert np.allclose(lengths(samples[-1]), lengths(guide))
assert np.max(abs(lengths(samples)/lengths(guide) - 1)) < .04
```

Each segment must move monotonically along the chosen forward axis
in the rest pose. Displacement at full bend is specified along the
perpendicular direction. The solver reconstructs endpoint depths from
the individual segment lengths, then fits intermediate depths at four
fractions. Lateral coordinates stay fixed.

Use `bend.travel` and `bend.arc` as additive offsets with weights t and
`4*t*(1-t)`. For glTF linear interpolation between keys, sample both
weights densely enough to represent the second curve. Confirm the
decoded lengths of individual segments and the entire centreline. A
smooth curve can still intersect a neighbour or turn back on itself in
a camera view. Check the actual folded end and the intermediate states
before accepting a bend. Use separate guide pieces at depth reversals.
