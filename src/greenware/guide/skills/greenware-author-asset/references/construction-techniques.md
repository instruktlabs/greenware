# Construction Techniques

Pick techniques from what the brief's geometry and behaviour need. Every program here builds as written. Where a
`discover` entry holds a section's rules, the section names it; curved forms and soft forms have no entry of their
own beyond their `kind:` signatures, so their facts are here.

## Cavities, Booleans and Clearances

`discover(ids=["technique:cavities-and-clearances", "kind:cut"])` holds the overshoot, flush-face and clearance
rules, what a cut takes, and that a ribbon is refused; the refusal's loft and the nested naming below are only here.

- `cut(base, *tools)` makes real openings, recesses, slots and hollow shells.
- A tool that ends flush with an outer face leaves a float32 skin: overshoot it 1-2 mm.
- `join(*shapes)` fuses overlapping closed solids into one watertight shell with no inner faces; `intersect(*shapes)`
  keeps what they share.
- All three take any closed shape, a stem, a tube or another Boolean included: `cut(join(a, b), intersect(c, d))`.
  A ribbon is an open sheet and is refused; the refusal gives the thin loft to use instead. A refusal inside a nest
  names each shape on the way in: `shape 2 of the join, a cut: shape 1 of the cut, a mesh: ...`.
- `flush_faces` in `measure()` (coplanar faces of distinct parts facing the same way) z-fight in engines: move one
  part 2 mm or more along its normal, or `join()` them.
- `measure(bundle, gap=["0", "2"])` gives a clearance in metres. A group name works only when it names one part in
  the whole asset, so use part id strings for a group of several, at a level where both are drawn.

### Joining equal tubes

Overlap the solids at the joint with their faces outward. A grazing joint of equal tubes can be refused; turning
one tube about its axis by half a facet clears it (for 32 sides along X, `turn=(5.625, 0, 0)`). Measure closedness
after the join.

```python
from greenware import Asset, cylinder, join

PARAMS = {}


def build(p):
    a = Asset("tube_joint")
    a.material("steel", base_color=(0.42, 0.52, 0.58), metallic=0.58, roughness=0.35)
    upright = cylinder(0.011, 0.18, sides=32)
    branch = cylinder(0.011, 0.10, axis="+x", sides=32, at=(-0.10, 0, 0.08), turn=(5.625, 0, 0))
    a.part(join(upright, branch), group="tube", material="steel")
    return a
```

## Bevelled Edges

A real edge is never perfectly sharp, and a narrow bevel catches the light along it, so `bevel(shape, width)` suits
anything made and seen close up; on small or distant parts it only costs triangles. Widths, `edges`, `angle`,
`segments` and bevels over Booleans are in `discover(ids=["kind:bevel"])`.

```python
from greenware import Asset, bevel, box, cylinder

PARAMS = {"edge": 0.008}


def build(p):
    a = Asset("bevelled_crate")
    a.material("oak", base_color=(0.45, 0.29, 0.15), roughness=0.55)
    body = a.part(bevel(box(0.6, 0.4, 0.3), p.edge), group="body", material="oak", at=(0, 0, 0.15))
    a.part(bevel(cylinder(0.03, 0.02), 0.004, edges="top"), group="stud", material="metal", on=body, at=(0, 0, 0.15))
    a.levels(count=3)
    return a
```

Level 0 has two strips on each of the crate's edges, level 1 one, and level 2 is the plain box.

## Curved Forms and Sweeps

- `sphere`, `ellipsoid`, `capsule`, `revolve` and `sweep` make curved geometry from a few numbers: a shorter route
  than raw triangles.
- `sweep(outline, path)` pairs with `geom.profile_rect`, `profile_rounded_rect` or `profile_circle` and a path from
  `geom.catmull_rom`, `geom.bezier` or `geom.arc`; `samples=` sets the path's points, as in
  `geom.arc(0.2, 0, 180, samples=24, plane="xz")`.
- Bent tubing: `geom.rounded_path(points, radius)` rounds the centreline, and `sweep(..., crease_deg=45)` shades a
  16-sided section smoothly. The bend radius must be larger than the section's reach toward the inside of the bend,
  or the inside passes through itself; a radius that overlaps the next bend is refused.
- `twist` is total degrees spread along a sweep, or one absolute angle per path point. A closed path must end at a
  turn that lands the outline on itself (90 degrees apart for a square). The last angle holds on the closing
  segment; to twist there too, repeat the first path point with the final angle.
- A limb: `scale=` gives a `(width, depth)` pair at each path point, `round_ends=` rounds its ends, and
  `fold=True` lets a bend tighter than it is wide crease. For a boot, or any part whose outline itself changes,
  give one outline for each path point with `outline=` in place of `scale`.
- `revolve(profile)` takes points with `r >= 0`, at least one `r > 0`; `capsule(radius, length)` needs
  `length >= 2 * radius`.

A closed tube with a 0.12 m centreline radius at each bend:

```python
from greenware import Asset, geom, sweep

PARAMS = {}


def build(p):
    a = Asset("bent_frame")
    a.material("steel", base_color=(0.25, 0.4, 0.48), metallic=0.55, roughness=0.32)
    corners = [(0, 0, 0.15), (0.8, 0, 0.15), (0.8, 0, 0.7), (0, 0, 0.7)]
    path = geom.rounded_path(corners, radius=0.12, closed=True)
    outline = geom.profile_circle(0.025, sides=16)
    a.part(sweep(outline, path, closed=True, crease_deg=45), group="frame", material="steel")
    return a
```

A leg bent past 90 degrees, in one sweep. The path is rounded a little at the knee, so the kneecap is round,
and the back of the knee folds into a crease. `crease_deg` is under the bend's angle, so the crease stays sharp.

```python
import math

import numpy as np

from greenware import Asset, geom, sweep

PARAMS = {"bend": 110}


def build(p):
    a = Asset("bent_leg")
    a.material("denim", base_color=(0.10, 0.16, 0.28), roughness=0.85)
    turn, knee = math.radians(p.bend), np.array([0, 0, 0.3])
    thigh, shin = np.array([0, 0, 1]), np.array([0, math.sin(turn), -math.cos(turn)])
    path = geom.rounded_path([knee + 0.40 * thigh, knee, knee + 0.38 * shin], 0.035)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    along = np.r_[0, np.cumsum(steps)] / steps.sum()
    width = np.interp(along, [0, 0.5, 1], [1.0, 0.75, 0.5])
    depth = np.interp(along, [0, 0.5, 1], [1.1, 0.8, 0.5])
    outline = geom.profile_circle(0.08, sides=20)
    a.part(sweep(outline, path, scale=np.column_stack([width, depth]), round_ends=(0.04, 0.02), crease_deg=45,
                 fold=True), group="leg", material="denim")
    return a
```

## External solids and repeated parts

Retain the source design, dimensions, rights and tool versions. In a source checkout,
use `tools/vent.sculta` and `tools/blender_array.py` as a deterministic example for
perforated panels, facade bays or equipment. Run `tools/glb_bridge.mjs` on a trusted,
embedded, static GLB to create a Greenware program with declared local inputs.
See `docs/external-modeling.md` for the supported
PBR subset and commands. Confirm dimensions, compare fixed camera views and check
the optimized copy with its decoder. Keep rigged assets on the animation path.

## Open guides for leaves, hair and trim

For a thin surface, resample a named root-to-tip guide and build a strip. Use
`path = geom.resample_guide(points, 32)` and
`pos, faces, uv = geom.ribbon_guide(path, (0, -1, 0), half_width=.012)`, then
`mesh(pos, faces, uv0=uv, two_sided=True)`. The root normal must have a component
across the first tangent. Use positive half widths in metres and twist in radians,
each constant or per station. Check for folds at tight bends. Discover `Blender guides`
for the editable Bézier workflow in `docs/guides.md` and the plant example.

## Soft Forms

- Drive adjoining surfaces from the same profile. For a curved opening, use its rim points
  again for the liner. If the cavity has a back, connect the liner to it. Inspect the gap
  from below and across the opening while keeping clearance for moving parts.
- For a custom mesh, sample more densely where curvature changes. On a ring with shared vertices, sample
  once around without repeating the first point and wrap the last face back to the first.
  Keep neighboring rings in the same order. A twisted strip can reverse just a few faces.

- `box(x, y, z, radius=...)` is a soft-edged block of exact overall size; the radius rounds every edge and corner,
  up to half the shortest side.
- For a form that changes section or direction, `loft` takes one rounded outline per 3D `path` point, each with the
  same corner count. `crease_deg` smooths the joins between faces but changes only shading, so a silhouette that
  needs a gentler curve needs more stations or outline points.

```python
from greenware import Asset, box, geom, loft

PARAMS = {}


def build(p):
    a = Asset("soft_form")
    a.material("cloth", base_color=(0.28, 0.17, 0.35), roughness=0.85)
    a.part(box(0.68, 0.52, 0.16, radius=0.06, at=(-0.34, 0, 0.08)),
           group="rounded", material="cloth")
    path = [(0.18, -0.22, 0.11), (0.26, -0.14, 0.14), (0.3, 0, 0.16),
            (0.26, 0.14, 0.14), (0.18, 0.22, 0.11)]
    outlines = [geom.profile_circle(r, sides=24) for r in (0.04, 0.072, 0.094, 0.072, 0.04)]
    a.part(loft(outlines, path=path, crease_deg=55), group="lofted", material="cloth")
    return a
```

## Freeform NumPy Meshes

`mesh(positions, indices, ...)` takes sculpted or procedural surfaces made with NumPy; its winding, mirroring and
crease rules are in `discover(ids=["technique:freeform-numpy-meshes"])`. Beyond them:
- `geom.transform_mesh(pos, idx, at=..., turn=..., scale_by=...)` moves, turns and sizes arrays, and
  `geom.place_copies(pos, idx, at=path, frames=geom.parallel_frames(path))` (or `geom.circle_frames(radius, count)`)
  puts many copies in one mesh, such as bolts on a flange. `geom.box_project_uv(pos, nrm)` gives UVs when none are
  authored.
- `mesh(..., orient="outward")` repairs uncertain winding on a closed mesh, each closed piece facing out; an open
  surface takes no `orient`. Supplied normals stay as authored, so ones opposing the repaired winding are replaced or
  left out for Greenware to compute.

```python
import numpy as np

from greenware import Asset, mesh

PARAMS = {}


def build(p):
    a = Asset("oriented_mesh")
    a.material("stone", base_color=(0.51, 0.39, 0.29), roughness=0.82)
    corners = np.array([[0, 0, 0], [0.42, 0, 0], [0, 0.32, 0], [0, 0, 0.34]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    points = np.vstack([corners, corners + [0.56, 0.04, 0]])
    # The second closed piece starts with reversed winding.
    triangles = np.vstack([faces, faces[:, ::-1] + len(corners)])
    a.part(mesh(points, triangles, orient="outward", crease_deg=35), group="solid", material="stone")
    return a
```

## Joints, Skeletons and Materials

- **Joints:** `moves=hinge(axis, (lo, hi))` in degrees or `moves=slide(axis, (lo, hi))` in metres, with a range that
  holds 0, the rest pose (`discover(ids=["api:moves"])`). `technique:kinematic-joints` holds the rest: a hinge turns
  about its part's origin, moving parts in shared groups take a durable `key=`, a handle placed `on=moving_part`
  rides with its joint, and `asset.attach("name", ...)` makes the socket `socket_<name>` in every engine.
- **Skeletons:** `technique:skeletons-and-skinning`: every part of a skeletal asset sits on a bone, and `role=` is for
  humanoids only. A sweep bends well at one joint: put it on the upper bone and give the lower
  bone a part about as thick there, such as a kneecap; past more joints, end the sweep at each and start another
  on the next bone (`kind:sweep` says what the build poses and what it does not). For left and right, write the
  skeleton as dicts of `bone()`'s arguments, names ending `_L`, and add `geom.mirror_bones(skeleton)` (its `on` is
  a name: look it up; `geom:bones` has the loop). A part on a mirrored bone takes
  `geom.mirror_mesh(pos, idx, axis="x")` and its `at` with x negated. To pose the mirror, a turn about the bone's own
  axis (x, y, z) becomes (x, -y, -z), same angle: a bend about its own X is the same on both sides.
  Clothing a game swaps, such as two jackets of one material, goes in swap slots (`api:slot`).
  `asset.slot("jacket_a", groups=[...])` makes it its own skinned mesh, named for the slot, on the same skeleton.
  The body keeps its own weights. Each garment's smooth solve uses only its own geometry.
  One `mesh()` skin over several joints (a whole leg) takes `asset.skin("leg", smooth=True)`, with rings along it;
  hard gear takes `asset.skin("boot_L", rigid=foot_l)`, one group per bone (`api:skin`; smooth needs libigl:
  `uv pip install --python "<the Python that runs Greenware>" "libigl>=2.6"`).
  For a sleeve try `asset.skin("jacket", over="arms")` (also needs libigl) and
  `asset.inside("arms", "jacket", fit="worn")`. Use a separate group for each garment.
  Measure show-through in the test poses. Leave room to fold at the elbow and check unmatched
  pieces in `skeleton.weights.groups` before adjusting the cut. Transfer changes weights only.
- **Materials:** `technique:materials-and-textures` and `api:material`: each material on a node is one draw, and
  the map formats. One fact neither holds: a group slot (`merge="group"`) is overridden in Blender under
  **Material Properties → Greenware Group Slots**, with **Object** as the link for a placed copy, and in Unreal as
  the material override on the placed mesh component.

## Far Levels and Wind

`discover(ids=["api:levels", "technique:far-levels-and-wind"])` holds the level rules, `block`'s 85% and the wind
opt-in; the stand-in example below is only here.

- An authored far stand-in: the detailed group `drop(1)`, the stand-in `show_from(1)`. If level 1 changes nothing,
  Greenware stops there and refuses rules planned for later levels.
- `block(1)` suits dense, static repeats that fill at least 85% of their box (the occupied union, so overlaps count
  once). Sparse posts, moving parts and gaps that matter to the look need an authored stand-in with `show_from(1)`.

```python
from greenware import Asset, block, box

PARAMS = {}


def build(p):
    a = Asset("board_deck")
    a.material("wood", base_color=(0.54, 0.32, 0.17), roughness=0.78)
    a.parts(box(0.25, 1, 0.10), at=[(i * 0.25, 0, 0.05) for i in range(5)], group="deck", material="wood")
    a.levels(count=2, deck=block(1))
    return a
```

The deck draws 60 triangles at level 0 and 12 at level 1 with the same bounds: `measure(bundle=...)` compares the
levels, and `picture(bundle=..., kind="orbit", level=1)` shows the far box.

- `asset.behaviour("wind", reference_height=...)` belongs on wind-animated foliage only: it adds the `phase` and
  `kind` channels and `wind.png`, which other assets do without.
