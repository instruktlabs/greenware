# Review the dressed character in motion

Bring motion in, or pose it by hand, with `greenware-rig-animate`. Its imported motion guide covers the source, retargeting, timing and planted feet. This page covers what a dressed character adds.

## Watch the clothes and the hands

Play neutral standing, walk, a directional turn, run, low crouch, jump and land, and the moves with the widest arm and leg reach. Break some moves off too: a strike blocked from too close, or a hit in the middle of a kick. Look from the front, side and three-quarter view, on each exported proportion and in each outfit. Look for:

- Shoulder and elbow silhouette, wrist orientation and spacing between the hand and chest.
- Garment seams, sleeves, lower hems, waistbands, and areas close to moving limbs. Measure cloth edge stretch and compare the skinned and simulated versions of the same pose sequence.
- The same clips with compute support and in the skinned fallback.

## Check the pose first

Most of what looks like bad skinning in a kick, a deep crouch or a wide step is the pose. `discover(ids=["technique:joint-pose"])` gives the calls.

- **Twisted thigh.** Look at the groove down the back of the thigh, or a painted line. If it runs straight at rest and winds round the leg in the move, the thigh bone is rolled away from its own knee. `hip_angles(...).slack` gives the amount. Pass `hinge` to `two_bone`, or add a surface bone that follows the knee. Weights cannot mend it.
- **Thigh bent off its bone.** If that lasts a few frames after a landing or a blocked kick, the game solved the leg again and left the helper or surface bones at the old bend. Turn them after the last correction.
- **Impossible hip.** `past_range` warns past about 25 degrees behind, 50 out and 40 of turn. A level pelvis forces a kick into one hip, so open the pelvis into the move and hold the foot and chest in place.
- **Every body.** A foot path drawn for one figure opens shorter legs further. Scale it to the leg, then check the shortest, the longest and the heaviest body, women and men.
- **Every correction.** When the pose changes, compare each tuck, lag or swelling with none at all. One that hid the old fault can be the new fault.

## Keep hips, elbows and ankles full

`discover(ids=["technique:helper-bones"])` gives the bones, the shares and their motion. A dressed character needs more:

- **Every layer.** Skin, shorts, piping, shadow mesh and footwear that cross a joint need the same helpers and the same shares at the same place. Most bad faults come from correcting the skin alone. Average the shares of overlapping panels, within about 14 mm, and let a coarse shadow mesh follow them without adding to the average.
- **Hips.** Share the swing of the thigh and its twist separately. Swing shares of 1/3 and 2/3 with twist shares of .12 and .45 kept the seat full in a front kick, because the seat barely follows a twist. Then stop the inner thighs at the midline and press the thigh in a little where it meets the belly.
- **Shorts.** A thigh that seems to swell under loose shorts is often the cloth, folded in under the belt with a shelf below. Hide the shorts and look at the skin in the same pose before you slim the leg. Then hand the front of the cloth to the thigh sooner, and measure the fold at several bends. `discover(ids=["technique:posed-surface"])` names the guide.
- **Shoulders.** The skin should pass from the collarbone to the arm at the joint. If it does so further out, the cap keeps its arms-out height when the arm comes down and sits beside the neck like a separate part. Move the change in towards the joint across the top and front, and compare the back on its own. Judge it with the arms down, in a guard and with the arm across the body, not in the T-pose. Moved too far, it presses a dimple into the top of the shoulder. Weight the front and back walls of the armpit by one rule of place, never by which wall a point is on, or they tear where they meet. Let the collarbone follow a raised arm a little, about a fifth of the way, and solve the arm again from there.
- **Elbows.** If the crease runs out to the outline, a tight guard shows a sharp point. Give the sides of the elbow part of the wide fold at its back, so that the crease ends inside the outline.
- **Footwear.** Give a boot collar the ankle's own shares, easing in from the stiff heel. Left on the raw shin and foot bones, it cuts into the leg.

Check the deepest kick, crouch and guard, and a kick that swings back while it twists. If that last one shows more inside-out cloth with helpers than without, go back to the pose. Measure the distance kept from the joint, inside-out surface that a camera sees, compressed triangles, outline width from many views, and how far each clothing point moves from the skin point it was nearest at rest. `greenware.measure.posed` has `inside_out`, `cloth_drift` and `new_crossings` for this. One can improve while another gets worse. Keep a check that fails on the old rig.

## Keep hands out of the body

- Let the chest carry a guarding hand. A hand held at a fixed place in front of the figure ends up inside the jacket, or behind the back, when a punch or kick turns the chest.
- Check guard and block poses against the dressed figure from both sides. A hand that rests inside the chest or jaw is a fault in the pose, so correct the keys first. Then add a runtime step that measures the clothed trunk and the head once and moves forearms and hands out of them, for blends and hits that no key covers.
