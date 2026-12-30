# Import and qualify humanoid motion

Retarget recorded or generated motion on the exported, clothed character. Use repeatable input clips to compare motion, skin deformation and wardrobe fit between builds.

## Establish a motion contract

- Record the source skeleton, rest pose, frame interval, up and forward directions, and position units. For Kimodo SOMA, use the standard T-pose BVH export (`--bvh --bvh_standard_tpose`). It uses centimetres, +Y up and +Z forward. glTF uses metres in the same frame for a Greenware character originally facing −Y.
- For MotionBricks SOMA, record the generated local transforms, valid frame count, source hierarchy, reference local transforms and engine model-to-runtime transform. The source reference is Y up but the engine can emit a Z-up root. Undo that change of basis and remove the source reference world rotation after composing each frame's local transforms. This preserves the motion when the source and target bone axes differ.
- Map humanoid roles by joint name and hierarchy. Apply source rotations through their complete parent chains, including any joints omitted from the target. For example, use the composed SOMA Spine2 and Neck2 world rotations to drive a compact rig with one spine and one neck joint. Check the mapping on both sides of the body.
- Compute world rotation deltas relative to the bind pose. In a shared canonical T-pose, those deltas can be applied to the target's bind rotations and offsets. Read the target proportions from the exported GLB. Scale the pelvis trajectory by the ratio of target and source neutral pelvis heights. Recompute all child positions from the target's own bone offsets.
- A runtime clip can store timestamps, pelvis positions and unit quaternions in the skin joint order. Ensure quaternion sign continuity for smooth interpolation. Interpolate rotations with slerp and root positions linearly at the current playback time.

Check a zero-rotation T-pose first. It should reproduce the character's neutral pose and pelvis height. Then check a clip with a combined torso turn and asymmetric limb motion. It should preserve the source's facing, handedness and rotation through the shoulder, elbow, hip and knee.

## Review on the game character

Review neutral standing, walk, a directional turn, run, low crouch, jump and land. Include a tested action at the extremes of arm and leg movement relevant to the character. Examine front, side and three-quarter views on each exported proportion. Look for:

- Support foot contact and travel. Check for skating, toe or heel penetration, excessive hip height, and knee snaps. A different target leg length or stance can require a contact-aware pelvis or leg adjustment after rotation transfer.
- Shoulder and elbow silhouette, wrist orientation and spacing between the hand and chest. Check preserved motion through the intervening spine and neck joints.
- Garment seams, sleeves, lower hems, waistbands, and areas close to moving limbs. Measure cloth edge stretch and compare the skinned and simulated versions of the same pose sequence.
- Smooth playback, supported skeleton names and bind alignment. Check the transition into and out of a clip, and loop closure when the clip will repeat. Observe both compute-enabled and skinned fallback playback.

Record the source and settings for each approved clip. Retain the source motion and the exact GLB used for retargeting so comparisons can be reproduced. Confirm motion assets' redistribution terms before embedding them in a distributed example or game.

## Pose the clips by hand when the set is small

A short list of moves for one player often comes out better as key poses written in code than as generated motion. Generated clips can carry natural weight, but their feet may travel while planted, and that has to be corrected for each figure. Compare both on the same character before choosing.

- Write each clip as a few named poses with times, and compile them to sampled joint rotations and pelvis positions. Keep the poses as the source, so timing can change without editing samples.
- Let the hips and ribcage lead a strike and let the hand arrive last. A punch thrown from the arm alone reads as weightless.
- Put the contact window in the clip, and test that the move table and the clip agree on it.
- Pin a planted foot to the ground in the player and solve the leg to it. Measure how far each planted foot slides, in metres per second.
- Blend by carrying over the pose and speed at the moment of the change and fading that difference out. Measure the largest one-frame change in joint speed at every change of clip and compare it with the sharpest moment inside either clip.
- Let the chest carry a guarding hand. A hand held at a fixed place in front of the figure ends up inside the jacket, or behind the back, when a punch or kick turns the chest.
- Check guard and block poses against the dressed figure from both sides. A hand that rests inside the chest or jaw is a fault in the pose, so correct the keys first. Then add a runtime step that measures the clothed trunk and the head once and moves forearms and hands out of them, for blends and hits that no key covers.
- A turn on the spot needs steps. A stop needs a last step, and no travel once both feet are down.
- When a figure is struck, move the head and chest first, away from the blow, then the feet. Scale the push by the strength of the strike.

## Convert an external take with Python

Install the optional runner extra in the authoring environment for SciPy. Keep model inference
in a separate process. Use original or cleared inputs. Record the source hash, provider, model
revision, rest convention and permissions alongside the take. An example motion may have
different terms from a generator. Keep test-only material out of distributed examples.

~~~python
from greenware.motion import Skeleton
from greenware.motion.soma import kimodo, motionbricks

# target is a pelvis-rooted Skeleton in the same T pose. Pass the full
# target-to-source map for delivery. This fragment tests the upper body.
take = kimodo("carry.bvh")
roles = {"hips": "Hips", "chest": "Chest", "left_arm": "LeftArm"}
keys = take.channels(target, roles)
a.clip("carry", **keys)
~~~

The names on the left must exist in the target rig. Unmapped joints inherit their parents.
The importer composes skipped source ancestors before calculating target parent-relative
turns. Target pivots are in metres above a ground plane through zero. If the author uses
Z up, pass basis=[[1,0,0],[0,0,-1],[0,1,0]] to channels. This maps source +Z to target −Y.
For a non-T pose, align the bind first. The adapter does not infer a rest shape from frame one.

Use motionbricks("carry.npz") instead for a numeric archive containing joint_names
(Unicode), parent_indices (signed, root −1), reference_local_transforms (J by 7),
model_to_runtime (7), poses (F by J by 7) and sample_rate in Hz. Transforms are
xyz metres then xyzw rotation. Trim to valid frames before saving. Optional foot_contacts
must have four values per frame. The reader keeps them on take.contacts for review.
Contacts do not automatically pin feet. Use visible sole and palm offsets on the target
and test the exported clip with the intended footwear and prop.

## Review a weighted carry

Inspect a step on either side of heel contact. Track knee flexion and forward speed,
pelvis height, rib pitch and toe release. A still heel and an accurate grip can coexist
with a frozen knee or a wide elbow flare. Compare a filmed carry at the same speed
and view. Watch normal speed before slow motion. Separate timing changes from pose changes.

Put sockets on one rigid object. Animate its path, then solve the arms. In the chest
frame with Y up and +Z forward, a pole proportional to (0, −reach.z, reach.y) rotates
from below a forward reach to in front of an overhead reach. Blend in a signed outward
component, keep a stable fallback for a lateral reach and check pole continuity.
Measure elbow span, wrist angle and shoulder elevation on the way up and down. Inspect
the side view for face clearance and test random seeks as well as continuous playback.
