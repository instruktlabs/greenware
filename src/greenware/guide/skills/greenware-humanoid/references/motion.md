# Review the dressed character in motion

Bring motion in, or pose it by hand, with `greenware-rig-animate`. Its imported motion guide covers the source, retargeting, timing and planted feet. This page covers what a dressed character adds.

## Watch the clothes and the hands

Play neutral standing, walk, a directional turn, run, low crouch, jump and land, and the moves with the widest arm and leg reach. Look from the front, side and three-quarter view, on each exported proportion and in each outfit. Look for:

- Shoulder and elbow silhouette, wrist orientation and spacing between the hand and chest.
- Garment seams, sleeves, lower hems, waistbands, and areas close to moving limbs. Measure cloth edge stretch and compare the skinned and simulated versions of the same pose sequence.
- The same clips with compute support and in the skinned fallback.

## Keep hands out of the body

- Let the chest carry a guarding hand. A hand held at a fixed place in front of the figure ends up inside the jacket, or behind the back, when a punch or kick turns the chest.
- Check guard and block poses against the dressed figure from both sides. A hand that rests inside the chest or jaw is a fault in the pose, so correct the keys first. Then add a runtime step that measures the clothed trunk and the head once and moves forearms and hands out of them, for blends and hits that no key covers.
