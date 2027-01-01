# Import motion, or pose it by hand

Retarget recorded or generated motion onto the exported character, or write a short list of moves as key poses. Use repeatable input clips to compare builds. For how clothes, shoulders and hands hold up, use `greenware-humanoid`.

## Establish a motion contract

- Record the source skeleton, rest pose, frame interval, up and forward directions, and position units. For Kimodo SOMA, use the standard T-pose BVH export (`--bvh --bvh_standard_tpose`). It uses centimetres, +Y up and +Z forward. glTF uses metres in the same frame for a Greenware character originally facing −Y.
- For MotionBricks SOMA, record the generated local transforms, valid frame count, source hierarchy, reference local transforms and engine model-to-runtime transform. The source reference is Y up but the engine can emit a Z-up root. Undo that change of basis and remove the source reference world rotation after composing each frame's local transforms. This preserves the motion when the source and target bone axes differ.
- Map humanoid roles by joint name and hierarchy. Apply source rotations through their complete parent chains, including any joints omitted from the target. For example, use the composed SOMA Spine2 and Neck2 world rotations to drive a compact rig with one spine and one neck joint. Check the mapping on both sides of the body.
- Compute world rotation deltas relative to the bind pose. In a shared canonical T-pose, those deltas can be applied to the target's bind rotations and offsets. Read the target proportions from the exported GLB. Scale the pelvis trajectory by the ratio of target and source neutral pelvis heights. Recompute all child positions from the target's own bone offsets.
- A runtime clip can store timestamps, pelvis positions and unit quaternions in the skin joint order. Ensure quaternion sign continuity for smooth interpolation. Interpolate rotations with slerp and root positions linearly at the current playback time.

Check a zero-rotation T-pose first. It should reproduce the character's neutral pose and pelvis height. Then check a clip with a combined torso turn and asymmetric limb motion. It should preserve the source's facing, handedness and rotation through the shoulder, elbow, hip and knee.

## Review the motion on its new skeleton

Review neutral standing, walk, a directional turn, run, low crouch, jump and land. Include a tested action at the extremes of arm and leg movement relevant to the character. Examine front, side and three-quarter views on each exported proportion. Look for:

- Support foot contact and travel. Measure each stance in millimetres, as [below](#measure-the-clip). Check for skating, toe or heel penetration, excessive hip height, and knee snaps. A different target leg length or stance can require a contact-aware pelvis or leg adjustment after rotation transfer.
- Smooth playback, supported skeleton names and bind alignment. Check the transition into and out of a clip, and loop closure when the clip will repeat.
- Preserved motion through the spine and neck joints between the hips and the shoulders.

### Measure the clip

`greenware.motion.review` is experimental. It reads the same times and poses for every check, and never changes the clip. For a take on a GLB, `rig, times, poses = from_take(take)` gives them, and each check then needs `up=(0, 1, 0)`. For a built asset use `Skeleton.from_built(asset)` and `asset.pose(clip, t)`.

- **Feet.** `foot_travel(times, carried(rig, poses, soles))` gives millimetres of travel for each stance. Look at any stance of 10 mm or more. Do not rely on a speed: a foot that drifts at 3 cm a second is slow, and slides 2 cm in a stance of 0.7 seconds. Follow the same sole points throughout, because the lowest point of each frame runs along the shoe as the foot rolls.
- **Catches.** `catches(times, turns(rig, poses))` names the joint and the time. A `blip` or a `jump` comes and goes in one frame, with no build-up, and is nearly always a fault. A `snap` is a sudden change of speed: a strike that lands makes one. Name the landings you meant in `leave_out=`, then explain or mend the rest.
- **Push-off.** `rebends` finds a walking knee that bends, straightens and bends again before the swing. Roll the foot later, or release the ball of the foot more gradually.
- **Jumps.** `free_fall` compares the body's centre with a true fall while no foot touches. Use `body_centre`, not the pelvis: in a full tuck the pelvis of a true jump is about 8 cm off the arc.
- **A neutral walk.** `beside_walk(walk_measures(...))` names what few people do. It is a guide, never a pass mark for a style.

Mend the source of a fault, then run every check again. Pinning a foot can move the catch to the knee.

To keep an approved clip in the GLB with its contacts and events, use `greenware.motion.interchange`. Call `discover(ids=["technique:portable-motion"])` for the calls and their frame.

Record the source and settings for each approved clip. Retain the source motion and the exact GLB used for retargeting so comparisons can be reproduced. Confirm motion assets' redistribution terms before embedding them in a distributed example or game.

## Pose the clips by hand when the set is small

A short list of moves for one player often comes out better as key poses written in code than as generated motion. Generated clips can carry natural weight, but their feet may travel while planted, and that has to be corrected for each figure. Compare both on the same character before choosing.

- Write each clip as a few named poses with times, and compile them to sampled joint rotations and pelvis positions. Keep the poses as the source, so timing can change without editing samples.
- Let the hips and ribcage lead a strike and let the hand arrive last. A punch thrown from the arm alone reads as weightless.
- Put the contact window in the clip, and test that the move table and the clip agree on it.
- Pin a planted foot to the ground in the player and solve the leg to it. [Measure](#measure-the-clip) how far each planted foot travels in a whole stance, in millimetres, as well as its speed.
- Give a foot that is still high time to come down. Limit that step to a speed in metres a second, about 3.6 for a kick, and not to a distance per frame, which changes with the frame rate. Start it from where the foot was last drawn. Then turn the helper, roll and surface bones, because the leg has a new bend.
- Test moves that the game breaks off, such as a kick blocked from too close, on the pose as it is drawn. The clip alone never shows these faults.
- Blend by carrying over the pose and speed at the moment of the change and fading that difference out. Measure the largest one-frame change in joint speed at every change of clip and compare it with the sharpest moment inside either clip.
- A turn on the spot needs steps. A stop needs a last step, and no travel once both feet are down.
- When a figure is struck, move the head and chest first, away from the blow, then the feet. Scale the push by the strength of the strike.
