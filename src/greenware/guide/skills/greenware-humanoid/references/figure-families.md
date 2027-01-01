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

Do not guess the suggested ranges, and do not limit every control. `extremes` builds every control alone at its limits
and at the ends you suggest, with one sheet to look at. Measure each of those builds against a person who looks right.
Usually a few controls cause every fold, and the rest can stay free. Run this as a script beside `programs/`:

```
import greenware
from greenware.measure.bends import region_bends


def bends(bundle, nose=1.0):
    part = greenware.read(bundle).parts[0]
    x, _, z = part.positions.T
    tip = .025 - .045 * nose  # a region follows its landmark too
    return region_bends(part.positions, part.indices, height=.0002, regions={
        "nose": (abs(x) < .018) & (abs(z - tip) < .02), "cheek": (abs(abs(x) - .036) < .015) & (abs(z - tip) < .02)})


sweep = greenware.build(program="programs/mask.gw.py", extremes=12, out="studies")
print(sweep.pictures[0])
made = {row.build: bends(row.bundle, row.value if row.param == "nose" else 1.0) for row in sweep.builds}
for name, found in made.items():
    print(name, {k: round(found[k].bend_deg - made["default"][k].bend_deg, 1) for k in found})
```

- `bend_deg` is how sharply neighbouring triangles turn, with one stray edge in a hundred left out. Compare it with the
  same region of a person you have looked at closely. It is not a score on its own: lips and eyelids are meant to bend.
- It finds folds, not bad likenesses. Here the longest nose is the smoothest, and still a caricature. Look as well.
- `height` leaves out hair-thin triangles. Their direction is rounding noise, and they report huge bends on a smooth cheek.
- Controls can be fine alone and fold together. Measure each finished person as well, in the program's own tests, and
  prove the test on a build that you know is bad.

## Give each person a body that fits their numbers

- Declare height, mass, and the shares of fat and muscle, and let limb and trunk sizes follow from them. Then measure the
  closed body's volume, without clothes. Around a litre for each kilogram is right for a person, so a large difference
  means the numbers and the shape disagree. Measure before you take away the skin that clothes hide or cut openings in
  it: volume needs the whole surface, and a girth needs a closed ring of skin at that height.
- Measure the waist, neck, thigh and upper arm as a tape would, and hold them against a real person of that height and
  weight. Take the point from the middle of the trunk or from the bone.
- Change several proportions together: shoulder and hip width, limb length, limb girth, and where fat lies. Scaling one
  figure gives the same person at another size.
- Fit joints, collision shapes and clothes again for each body. Take contact sizes from the built mesh, not from the
  first person's constants.

```
import greenware
from greenware.measure.proportions import enclosed_volume, girth

body = next(part for part in greenware.read("out/person").parts if part.group == "body")
print("litres", 1000 * enclosed_volume(body.positions, body.indices))
print("waist, cm", 100 * girth(body.positions, body.indices, at=(0, 0, 1.02), along=(0, 0, 1)).tape)
```

## Build one before the rest

1. Build one new person. Look at the face from the front, the side and three quarters, in the light of the game, with the
   head at least 900 pixels tall. Small pictures hide folds under the nose, ridges on the jaw and pale patches.
2. Then build the heaviest and the lightest. They reach the ends of the most controls.
3. Build the whole cast last, and [put the heads side by side](#put-the-cast-side-by-side). Equal faces with different
   hair are a fault as well.

| What you see | Look first at |
| --- | --- |
| A fold under the nose, or a nostril with a hard line | A correction that only the first people have, or an average of two noses |
| A notch or a ridge along the jaw | A lower face that is shorter or wider than the skin map was painted for |
| Pale or orange patches at the hairline and nose | Map colours that are absolute, or a map painted for much lighter or darker skin |
| A ragged hairline | Scalp geometry and the painted roots that start at different heights |
| Shading that cuts across the nose | A detail map that is placed by a fixed height. Move it with the nostril |

Look for pale patches, a ragged hairline and misplaced shading yourself, because no measure here finds them. A trial
compared skin with the skin around it in pictures of seven faces, before and after their patches were mended. The mended
faces scored no better: a nostril or a highlight differs from its surroundings more than a pale patch does.

## Put the cast side by side

A scene draws everyone in one light, and a shared `ortho_height` draws them at one size. Save this as
`programs/cast.scene.gw.py`, with the values you build each person with. People from other programs can stand in it too.

```python
from greenware import Scene

CAST = {"first": {}, "long_nose": {"nose": 1.25}, "full_cheeks": {"cheek": 0.004}}


def build(p):
    scene = Scene("cast")
    for n, (who, values) in enumerate(CAST.items()):
        scene.place(scene.asset("mask.gw.py"), at=(2.0 * n, 0, 0), key=who, params=values)
    return scene
```

```
import greenware

cast = ("first", "long_nose", "full_cheeks")
greenware.build(program="programs/cast.scene.gw.py")
greenware.picture("out/cast", name="faces", grid=[2, 3], views=[
    {"at": who, "from": side, "distance": 1, "ortho_height": .26, "size": 512, "label": f"{who}, {side}"}
    for side in ("front", "front_right") for who in cast])
```

- Stand them further apart than `distance`, so that nobody is between a neighbour and the camera.
- `at` aims at the middle of the whole person. For the heads, place each person lower by the height of their own eyes,
  `at=(2.0 * n, 0, -eyes)`, and aim with `"eye": [2.0 * n, -1, 0], "target": [2.0 * n, 0, 0]` instead.
- One picture takes up to nine views. Draw it again with `clay=True`: folds show best in clay, patches only in colour.
