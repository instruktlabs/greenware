# Check that things fit

Experimental: names and results may change between releases.

Four questions come up before a model goes into a game. Do its contact shapes match what is drawn? Does a moving part
clear its surroundings all the way? Which few shapes follow a bent part? What does it weigh? These Python functions
answer them. They have no command and no MCP tool, they change nothing, and a build calls none of them.

| Question | Function in `greenware.measure` |
| --- | --- |
| How far are the contact shapes from the drawn surface? | `fit.collider_fit` |
| What is the least gap over a whole swing or slide? | `fit.joint_clearance`, `fit.travel_clearance` |
| Which few shapes follow this part? | `colliders.fit_capsules`, `colliders.fit_boxes`, `colliders.fill_outline` |
| What does it weigh? | `fit.asset_mass`, `fit.part_mass` |

Lengths are in metres and angles in degrees.

## Fit a few shapes along a bent part

`asset.collision()` puts one shape round a whole group. Round a bent handle, one box also fills the space a hand goes
through. `fit_capsules` takes the path and the radius you already gave `sweep()`, and finds the fewest capsules whose
middle stays within a distance of that path.

```python
import numpy as np
from greenware import Asset, draw, sweep
from greenware.geom import profile_circle
from greenware.measure.colliders import fit_capsules

turn = np.radians(np.linspace(0, 180, 37))
path = np.column_stack((.1 * np.cos(turn), np.zeros(37), .1 * np.sin(turn)))    # half a ring, 20 cm across
bar = sweep(profile_circle(.01), path)

asset = Asset("handle")
handle = asset.part(bar, group="handle", material="steel")
pieces = fit_capsules(path, .01, within=.003)
for k, piece in enumerate(pieces):
    asset.collider(**piece, name=f"handle_{k}", on=handle)
print(len(pieces), "capsules")      # 8
```

- `within` is the trade. Here 6 mm takes 6 capsules, 3 mm takes 8 and 1 mm takes 12.
- A piece runs from one point of the path to another. Give a curve enough points, or it cannot be followed closely.
- `radius` can have a number for each point, for a horn or a tail. Fit a sudden step in two goes.
- The tips stop at the ends of the path. So the rim of a flat end stays bare by up to 0.41 of the radius. Use
  `round_ends=True` for a bar with round ends.
- `fit_boxes(path, (width, height), within=...)` does the same for a strap, a curb or an arch. Give it the `up` and
  `closed` you gave `sweep()`. It knows nothing of `twist=` or `turn=`. For `scale=`, give a size for each point.
- `fill_outline(outline, thickness, within=..., axis="+z")` fills a flat plate that
  `loft([outline], thickness, axis=...)` draws. An L takes two boxes and a U three. It finds few boxes, though not
  always the fewest. It knows no holes.

The pieces can change between releases. To keep your asset as it is, print them once and write the numbers in your
program.

## Compare contact shapes with the drawn surface

Carry on with the handle:

```python
from greenware.measure.fit import collider_fit

made = draw(bar)
got = collider_fit(pieces, made.positions, made.indices)
print(max(shape.out for shape in got.shapes), got.off, got.worst, got.place, got.nearest)
```

It looks both ways, because each way misses what the other finds:

- **The shape past the surface.** `out` says how far each shape stands out of what is drawn, and `place` says where. A
  player bumps into air there.
- **The surface past the shapes.** `off` is the distance that 97 % of the drawn area keeps within, and `worst` is the
  longest, at `place`, from the shape called `nearest`. A hand goes through the surface there.

Nothing here fails. A box round a whole chair is a fair choice, and it has a large `out`. `beyond` tells you which kind
you have: it counts only what passes the convex hull round everything drawn. A shape with an `out` and no `beyond`
fills a hollow. Ask whether the player needs to reach into it. A shape with both is too big or in the wrong place.

For a built asset, read everything back:

```python
import greenware
from greenware.geom import merge_meshes

built = greenware.read("out/crate")
surface = merge_meshes(*((p.positions, p.indices) for p in built.parts))
for shape in collider_fit(built.colliders, *surface).shapes:
    print(shape.name, round(shape.out, 3), round(shape.beyond, 3), shape.place.round(2))
```

Leave leaves, glass or loose trim out of `surface` if nothing should touch them.

What it does not catch:

- Each shape is looked at in 12 spaces along its longest side. A hollow narrower than one space can be missed.
- Everything is at rest. A door's shape that was not placed `on=` the door fits here, and stays behind when it opens.
- A part with no underside is open there, so a shape reads as standing out near the opening.

`measure()` already warns of a shape that passes the asset's bounds or touches nothing.

## Measure a door through its whole swing

`measure(gap=["door", "body"])` measures where the parts rest. A latch can clear its catch when shut, and hit it half a
degree later. `joint_clearance` takes a moving part's node and measures its whole travel, with everything that rides on
it, against the rest of the asset.

```sh
greenware build --program tests/programs/cabinet.gw.py
```

```python
from greenware.measure.fit import joint_clearance

got = joint_clearance("out/cabinet", "door")
print(got.gap, got.at, got.moving, got.fixed)       # 0.0, 0.3, door, body
print(joint_clearance("out/cabinet", "door", travel=(-110, 0)).gap)     # 0.002
```

This door may turn from -110 to 12 degrees. It hangs 2 mm in front of the cabinet, and clears it all the way out. Turned
the other way, it meets the cabinet at 0.3 degrees. So its limit should be 0.

- `gap` is the least gap found, and `at` the position. Where the parts touch, `at` is where they first meet on the way
  out from rest, to 1/4096 of the way. `moving_place` and `fixed_place` are the two places.
- `bound` is a distance they are never nearer than, at any position. So you need not trust that the right moment was
  sampled: between two positions, no point moves farther than its distance from the hinge allows. The true least gap
  lies between `bound` and `gap`. They end up within `tolerance`, 0.1 mm unless you say otherwise. A `bound` above 0
  means that the parts never touch.
- Parts that are meant to touch read 0. Name them in `without=`, such as a hinge pin, or start the travel after the
  contact: `travel=(5, 110)` for a lid that rests on its rim.

`travel_clearance(moving, fixed, moves, pivot=...)` does the same for two `(positions, triangles)` pairs, before you
build. `moves` is the `hinge()` or `slide()` you will give the part.

What it does not catch: other joints stay at rest, so two doors that hit each other only when both are open need a pose
of their own. It measures drawn surfaces and not contact shapes. It says nothing of play, bending or force.

## Work out the mass

`gameplay(mass_kg=)` takes a number. This one comes from the volume of each part and the densities you look up.

```python
from greenware.measure.fit import asset_mass

built = greenware.read("out/cabinet")
mass = asset_mass(built.parts, {"wood": 700, "metal": 7800})     # round numbers for this example, in kg per cubic metre
print(round(mass.kg), {name: round(kg, 1) for name, kg in mass.groups.items()})
```

The cabinet's body is one solid block, so it weighs 227 kg. Real cabinets are boards. Give a part that is hollow, though
only its outside is drawn, its wall thickness:

```python
print(round(asset_mass(built.parts, {"wood": 700, "metal": 7800}, walls={"body": .018}).groups["body"], 1))
```

- Greenware has no densities of its own. Take them from your material's data sheet.
- `walls` multiplies the drawn area by the thickness. It counts the corners twice, so it reads a little high: 5 % for a
  40 cm cube with 1 cm walls, and 11 % for a ball 20 cm across. It never gives more than the solid part.
- A sheet with no thickness drawn, such as a flag, needs a wall too. Without one, an open surface is refused.
- Where parts overlap, the shared space counts twice. A part cut hollow needs no wall: its inside is drawn.
