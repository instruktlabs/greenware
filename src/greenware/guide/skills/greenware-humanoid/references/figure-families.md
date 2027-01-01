# Make many people from one figure

One program can give a whole cast, as long as what is right about the figure lives in the figure. Most faults in a new
person come from corrections that were made for an earlier one, by name, and never reached the base.

## Put each correction where it belongs

- **Correct the base, never a person.** Before you add anyone, look for code and data chosen by a name or an ID. Turn it
  off and look at the bare base. What you then see is what every new person starts from, so move that correction into
  the base.
- **Measure everything a correction does.** Several steps often add up: the program, a fit, a patch and a shader. Take
  the difference between the finished person and the same person without any of them, vertex by vertex, and store that.
  It transfers by vertex index to everyone who shares the base's topology.
- **Keep a good feature whole.** The average of two good noses can be a bad one, because their folds lie in different
  places. Average two people only where they already agree. Keep the rest as complete choices, and let a new person take
  one.
- **Place details by landmarks.** A fold, a shadow or a hairline that is placed in metres from the crown misses on the
  next head. Measure from the nostril, the lip corner or the hairline of the head it is on.
- **Make colours relative.** Store lips, brows, roots and irises as a ratio to the skin or hair they were painted for, so
  that the first person's ratio is exactly 1. Start each new person from the painted map nearest their own skin.
- **Hold shared edges still.** The neck ring, the eyelids and any seam to another mesh must not move with the face.
- **Test the new path with a known person.** Build someone who already looks right through the base's correction instead
  of their own. If they look worse, the base is not ready for anyone new.

## Say what usually looks right, without forbidding the rest

Give each control a hard range for what the program can build and a suggested one for what usually looks right. A value
outside `suggest` builds as given, with a warning.

```python
import numpy as np
from greenware import Asset, declare, mesh

PARAMS = {
    "nose": declare.number(1.0, 0.5, 1.8, suggest=(0.8, 1.25), describe="length of the nose, 1 as in the base"),
    "cheek": declare.number(0.0, -0.01, 0.012, unit="m", suggest=(-0.004, 0.004), describe="fullness of the cheeks"),
}


def build(p):
    a = Asset("mask")
    x, z = (v.ravel() for v in np.meshgrid(np.linspace(-.07, .07, 71), np.linspace(-.1, .1, 101)))

    def soft(at, size):
        return np.exp(-((x - at[0]) / size[0]) ** 2 - ((z - at[1]) / size[1]) ** 2)

    brow, tip = .025, .025 - .045 * p.nose  # the landmarks: what follows is placed from them
    along = np.clip((brow - z) / (brow - tip), 0, 1)
    under = 1 / (1 + np.exp((tip - .004 - z) / .0025))
    depth = .06 * np.sqrt(1 - (x / .11) ** 2 - (z / .15) ** 2)
    depth += .02 * along * under * np.exp(-(x / (.005 + .007 * along)) ** 2)
    depth += p.cheek * (soft((-.036, tip + .004), (.018, .022)) + soft((.036, tip + .004), (.018, .022)))
    depth += .005 * soft((0, tip - .026), (.02, .007)) - .006 * (soft((-.03, brow), (.014, .009)) + soft((.03, brow), (.014, .009)))
    k = (np.arange(100)[:, None] * 71 + np.arange(70)).ravel()
    faces = np.vstack((np.column_stack((k, k + 1, k + 72)), np.column_stack((k, k + 72, k + 71))))
    a.material("clay", base_color="#B98A70", roughness=.7)
    a.part(mesh(np.column_stack((x, -depth, z)), faces), group="face", material="clay")
    return a
```

## Find the controls that matter

Do not guess the suggested ranges, and do not limit every control. Move one control at a time to both ends, build, and
measure the finished shape against a person who looks right. Usually a few controls cause every fold, and the rest can
stay free. Run this as a script beside `programs/`:

```
import greenware
from greenware.measure.patch import region_bends


def bends(**params):
    answer = greenware.build(program="programs/mask.gw.py", params=params, out="studies", pictures=False)
    part = greenware.read(answer.bundle).parts[0]
    x, _, z = part.positions.T
    tip = .025 - .045 * params.get("nose", 1)  # a region follows its landmark too
    return region_bends(part.positions, part.indices, height=.0002, regions={
        "nose": (abs(x) < .018) & (abs(z - tip) < .02), "cheek": (abs(abs(x) - .036) < .015) & (abs(z - tip) < .02)})


good = bends()
for name, values in {"nose": (.5, .8, 1.25, 1.8), "cheek": (-.01, -.004, .004, .012)}.items():
    for value in values:
        made = bends(**{name: value})
        print(name, value, {k: round(made[k].bend_deg - good[k].bend_deg, 1) for k in good})
```

- `bend_deg` is how sharply neighbouring triangles turn, with one stray edge in a hundred left out. Compare it with the
  same region of a person you have looked at closely. It is not a score on its own: lips and eyelids are meant to bend.
- It finds folds, not bad likenesses. Here the longest nose is the smoothest, and still a caricature. Look as well.
- `height` leaves out hair-thin triangles. Their direction is rounding noise, and they report huge bends on a smooth cheek.
- Controls can be fine alone and fold together. Measure each finished person as well, in the program's own tests, and
  prove the test on a build that you know is bad.

## Give each person a body that fits their numbers

- Declare height, mass, and the shares of fat and muscle, and let limb and trunk sizes follow from them. Then measure the
  closed body's volume. Around a litre for each kilogram is right for a person, so a large difference means the numbers
  and the shape disagree.
- Change several proportions together: shoulder and hip width, limb length, limb girth, and where fat lies. Scaling one
  figure gives the same person at another size.
- Fit joints, collision shapes and clothes again for each body. Take contact sizes from the built mesh, not from the
  first person's constants.

## Build one before the rest

1. Build one new person. Look at the face from the front, the side and three quarters, in the light of the game, with the
   head at least 900 pixels tall. Small pictures hide folds under the nose, ridges on the jaw and pale patches.
2. Then build the heaviest and the lightest. They reach the ends of the most controls.
3. Build the whole cast last, and put the heads side by side. Equal faces with different hair are a fault as well.

| What you see | Look first at |
| --- | --- |
| A fold under the nose, or a nostril with a hard line | A correction that only the first people have, or an average of two noses |
| A notch or a ridge along the jaw | A lower face that is shorter or wider than the skin map was painted for |
| Pale or orange patches at the hairline and nose | Map colours that are absolute, or a map painted for much lighter or darker skin |
| A ragged hairline | Scalp geometry and the painted roots that start at different heights |
| Shading that cuts across the nose | A detail map that is placed by a fixed height. Move it with the nostril |
