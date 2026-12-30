# Bind a motion to a GLB and keep its clock

Use this workflow for authored and captured rigs such as a vehicle suspension, a quadruped or a humanoid. The input is an editable, self-contained GLB 2.0 with a named, single-root skin. Keep the original and transfer any motion into its rest frame first. A game running only standard glTF understands the skeletal animation. Contact-aware tools can also read the extra data on the same animation.

## Two entry points

* In an author program, use `asset.clip` with **deltas** in the Greenware program frame. It applies the bone basis change on export.
* For an exported skin, `greenware.motion.interchange` uses the GLB's **absolute** local rotations and translations. A parent's local animation affects its children by normal forward kinematics. Coordinates are in metres, right-handed, Y up, front +Z. Greenware author point (x, y, z) maps to (x, z, −y). Rotations use xyzw, with the first sign canonicalized and subsequent signs chosen on the nearer hemisphere. An existing animation channel takes precedence over the rest TRS of that joint for that path.

The example uses a camera moving on a rail. Replace the two node names with the unique skin joint names from the source. Use a unique animation name, since an existing clip is never replaced.

```python
from pathlib import Path
import numpy as np
from greenware.motion.interchange import bind_rig, performance, animated_glb, read_performance

data = Path("camera.glb").read_bytes()
rig = bind_rig(data, asset="railcam", revision="02", rest_pose="parked",
               roles={"root": "pod", "head": "lens"}, controls=["focus"],
               provenance={"owner": "studio", "method": "authored"})
base = next(b for b in rig.joints if b.name == "pod")
t = np.arange(61) / 60
positions = np.array(base.translation) + t[:, None] * [0., 0., 1.2]
track = performance(rig, "Dolly", hz=60,
                    rotations={"pod": [base.rotation]*61},
                    translations={"pod": positions},
                    center=positions + [0., .25, 0.],
                    controls={"focus": t.tolist()},
                    contacts={"rail": [1.]*61},
                    events=[{"tick": 30, "kind": "focus_mark"}])
out = animated_glb(data, track)
take = read_performance(out, "Dolly")
assert take.at(30)["events"][0]["kind"] == "focus_mark"
Path("dolly.glb").write_bytes(out)
Path("dolly.motion.json").write_text(track.model_dump_json(), encoding="utf8")
```

Bind after the last mesh reduction and compression step. The SHA-256 covers all original GLB bytes, so rebind and explicitly review changes to an input. The derivative uses existing Greenware GLB writers to append tightly packed linear animation channels at float32 times. Mesh buffers, joint order, names, weights, PBR materials, morph targets, existing clips and extension declarations are retained. Other tools sometimes strip extras, auxiliary controls or unreferenced channels. Keep the JSON and verify the final file. Do not replace a verified Greenware bundle member in place.

## Contract

Use `Rig.model_json_schema()` and `Performance.model_json_schema()` for the current machine-readable schemas. Parse with `Performance.model_validate_json(text)`. Both records reject additional fields. The Python validators also check hierarchy, timing, unit quaternion, range and track invariants that JSON Schema alone cannot express.

* **greenware.rig/1** binds asset, revision, level of detail, source SHA-256, skin number, rest pose label, frame, provenance and joint list in the source skin order. Roles map semantic keys to distinct named joints. The only required role is `root`. A biped can use `left_foot`, `right_foot`, `left_eye`, `right_eye` and `jaw`. Supply `helpers` for scapula, twist, stabilization or soft-tissue bones. Parent joints must belong to this skin, with an identity container above its root. Bake matrix and scaled bind nodes to unit-scale TRS first.
* **greenware.motion/1** contains the rig, clip name, integer `hz`, local `rotations` and `translations` keyed by joint, and world-space `center` in metres. Velocity uses centred differences in m/s with one-sided endpoints. Describe how the center was estimated in `retarget`. The root requires both orientation and translation. All tracks have the same N ≥ 2 samples. They run from tick 0 to tick N−1 inclusive, for a duration of (N−1)/hz. There is no implied loop or extra sample.
* Per-contact confidence belongs in `contacts`, for example keys `left` and `right` with values between 0 and 1. Define heel and toe separately if needed. A gait `phase` value between 0 and 1 can be null during rest, traversal or a turn without a valid cycle. Record explicit `plant` and `release` events when needed. An event has integer `tick`, `kind`, optional `target` and optional JSON `data`. Preserve the order of simultaneous events. The current tick has no lookahead.
* `controls` are application-defined scalar tracks declared by the rig. Examples include eyelid closure, pupil aim, expression weights, focus and actuator position. A host can route these to its existing morph, bone or shader mechanism. The writer does not synthesize facial geometry. Place rig role correspondences, method and calibration metadata in `retarget`. Exclude private paths or identity data from a file intended for release.
* `animations[i].extras.greenware` contains the same metadata except the two skeletal channel dictionaries. The joint tracks are stored once, as standard glTF animation samplers. `read_performance` checks the bind pose and actual clip timestamps after readback. Sampling via `at(integer_tick)` is deterministic. Host-side interpolation must advance events on the integer clock.

## Standard shape animation on that clock

Declare a scalar lane per named shape in `bind_rig(..., controls=[...])` and
include its samples in `performance(..., controls=...)`. See the
[shape writer](morph-targets.md) for the required primitive order, delta
coordinates and handling of compressed inputs.

```python
from greenware.motion.morphs import morphed_glb

played = animated_glb(source, take)
result = morphed_glb(played, node="housing", targets=targets,
                     times=take.times, clip=take.name,
                     tracks={k: take.controls[k] for k in targets})
checked = read_performance(result, take.name)
```

Here `targets` maps each name to a list in primitive order. For an iris,
several panels can carry the same aperture control. Each animated mesh
must map its weights to named lanes, in the order stored in
`mesh.extras.targetNames`. A repeated lane on another node must agree
exactly at float32 precision. The reader checks the actual weights against
the metadata and requires the skeletal time accessor with linear interpolation.
An unknown target, unsynchronized sampler or changed sample fails readback.
Other scalar lanes, for example gaze offsets for a custom eye shader, can
remain solely in the performance metadata.

## Selecting and joining motion

`greenware.motion.transitions.match` takes named (candidate, dimension) feature matrices and a query vector per block. Build trajectory samples in the candidate's initial heading frame. Include both contact effectors and velocities, and reject candidates near clip boundaries or with incompatible required supports via `allowed`. Standardization uses only the eligible rows. Supply `weights` per block and request several candidates with `count`. Each result records its original row, total cost and individual terms. It performs an exhaustive search suitable for small and medium offline libraries.

When adjacent frames from one take dominate a shortlist, pass `groups` with one integer or nonblank string per database row. The same option can diversify by source asset, performer or capture session. Filtering with `allowed` happens first. Costs and normalization still use all eligible rows. Only the cheapest row of each group can appear, with ties resolved in database order. Requesting more results than eligible groups raises `ValueError`. Omit `groups` to rank individual rows as usual.

```python
from greenware.motion.transitions import match

hits = match(
    {"speed": [[1.3], [1.25], [1.1], [1.6]]}, {"speed": [1.25]},
    groups=["take-A", "take-A", "take-B", "take-C"], count=2,
)
assert [hit.row for hit in hits] == [1, 2]
```

Group labels only diversify results. To evaluate on unseen sources, exclude every row of the held-out groups through `allowed`. Recheck contact and temporal behavior after retargeting any match.

`join(history, destination, frames=8, method="inertial")` fits a finite residual from the two final history keys. `method="dead"` extrapolates a decaying velocity from the outgoing pose and fades that prediction onto the destination. Set `rotations=True` for xyzw tracks and install the runner extra for SciPy. History and destination share the seam tick. Both variants preserve the destination's length. Restrict joins to presentation tracks. Verify actual foot or wheel contacts, grippers, stop positions and bounded velocities at full speed. A smooth root curve can hide a slipping contact.

For a provider rig with different axes, first read `greenware.motion.soma` and its T-pose checks. Verify hand, foot and gaze directions, joint world deltas, root scale and time base on an asymmetric motion. Provider-specific models, motions and licenses stay separate from this contract.
