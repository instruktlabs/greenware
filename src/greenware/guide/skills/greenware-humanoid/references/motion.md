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

To keep an approved clip in the GLB with its contacts and events, use `greenware.motion.interchange`. Call `discover(ids=["technique:portable-motion"])` for the calls and their frame.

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
