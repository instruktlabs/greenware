# Review the dressed character in motion

Bring motion in, or pose it by hand, with `greenware-rig-animate`. Its imported motion guide covers the source, retargeting, timing and planted feet. This page covers what a dressed character adds.

## Watch the clothes and the hands

Play neutral standing, walk, a directional turn, run, low crouch, jump and land, and the moves with the widest arm and leg reach. Look from the front, side and three-quarter view, on each exported proportion and in each outfit. Look for:

- Shoulder and elbow silhouette, wrist orientation and spacing between the hand and chest.
- Garment seams, sleeves, lower hems, waistbands, and areas close to moving limbs. Measure cloth edge stretch and compare the skinned and simulated versions of the same pose sequence.
- The same clips with compute support and in the skinned fallback.

## Keep hips, elbows and ankles full

`discover(ids=["technique:helper-bones"])` gives the bones, the shares and their motion. A dressed character needs more:

- **Every layer.** Skin, shorts, piping, shadow mesh and footwear that cross a joint need the same helpers and the same shares at the same place. Most bad faults come from correcting the skin alone. Average the shares of overlapping panels, within about 14 mm, and let a coarse shadow mesh follow them without adding to the average.
- **Hips.** Share the swing of the thigh and its twist separately. Swing shares of 1/3 and 2/3 with twist shares of .12 and .45 kept the seat full in a front kick, because the seat barely follows a twist. Then stop the inner thighs at the midline and press the thigh in a little where it meets the belly.
- **Elbows.** If the crease runs out to the outline, a tight guard shows a sharp point. Give the sides of the elbow part of the wide fold at its back, so that the crease ends inside the outline.
- **Footwear.** Give a boot collar the ankle's own shares, easing in from the stiff heel. Left on the raw shin and foot bones, it cuts into the leg.
- **The pose.** Helpers change only the surface. If a knee or hip folds further than a real one, correct the keys.

Check the deepest kick, crouch and guard, and a kick that swings back while it twists. That last one can show more inside-out cloth with helpers than without. Measure the distance kept from the joint, inside-out surface that a camera sees, compressed triangles, outline width from many views, and how far each clothing point moves from the skin point it was nearest at rest. One can improve while another gets worse. Keep a check that fails on the old rig.

## Keep hands out of the body

- Let the chest carry a guarding hand. A hand held at a fixed place in front of the figure ends up inside the jacket, or behind the back, when a punch or kick turns the chest.
- Check guard and block poses against the dressed figure from both sides. A hand that rests inside the chest or jaw is a fault in the pose, so correct the keys first. Then add a runtime step that measures the clothed trunk and the head once and moves forearms and hands out of them, for blends and hits that no key covers.
