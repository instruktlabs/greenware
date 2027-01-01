# Put a motion on a rig you already exported

`asset.clip` is the way to add an action [while you write an asset](rigging.md#export-a-named-action). Use this page when the
skinned GLB already exists and the motion comes from somewhere else: a capture, a solver or another tool. The result is
an ordinary glTF animation that any player can run. The contacts, events and other tracks a game needs travel with it.

Retarget the motion to the rig first. Nothing here moves a motion from one skeleton to another.

## Add a take

Build the `ribbon` program from the [rigging skill](../src/greenware/guide/skills/greenware-rig-animate/SKILL.md#try-one-bend),
then run this beside its `out` folder. It slides the ribbon 40 cm forward in one second.

```python
from pathlib import Path

import numpy as np
from greenware.motion.interchange import animated_glb, bind_rig, performance, read_performance

source = Path("out/ribbon/ribbon.glb").read_bytes()
rig = bind_rig(source, asset="ribbon", revision="1", rest_pose="upright", roles={"head": "tip"}, controls=["glow"])
stem = next(joint for joint in rig.joints if joint.name == "stem")

ticks = 61  # 0 to 60: one second at 60 Hz
ahead = np.linspace(0, .4, ticks)[:, None] * [0, 0, 1]
take = performance(
    rig, "slide", hz=60,
    rotations={"stem": [stem.rotation] * ticks},
    translations={"stem": ahead + stem.translation},
    center=ahead + [0, .3, 0],
    contacts={"floor": np.ones(ticks)},
    controls={"glow": np.linspace(0, 1, ticks)},
    events=[{"tick": 30, "kind": "halfway"}],
    notes={"made": "by hand"})

out = animated_glb(source, take)
Path("slide.glb").write_bytes(out)
Path("slide.motion.json").write_text(take.model_dump_json(), encoding="utf-8")
assert read_performance(out, "slide").at(30)["events"][0]["kind"] == "halfway"
```

`animated_glb` returns a new file. The meshes, materials, skins and clips of the source keep their numbers and their
bytes, compressed or not. Keep the new file beside the bundle, not in it: `check` reports a bundle whose files changed.
Each far level is a GLB of its own, so bind and write each one the game loads.

## Which frame the numbers are in

| | `asset.clip` | `performance` |
| --- | --- | --- |
| Axes | The program's: +Z up, front −Y | The GLB's: +Y up, front +Z |
| Rotations | A turn away from the rest pose | The joint's whole rotation, relative to its parent joint |
| Translations | A shift away from the rest pose | The joint's whole position, relative to its parent joint |

A program point (x, y, z) is (x, z, −y) in the GLB. Both use metres and xyzw quaternions. `rig.joints` gives each joint's rest
rotation and translation. A joint without a track stays at rest, and the root needs both tracks.

Quaternions are normalized, and their signs are made continuous so a player turns the short way.

## What a take holds

Every track has one value per tick, from tick 0. N ticks at `hz` last (N − 1) / `hz` seconds. No loop is implied.

- **`center`** is the body's center in the world, in metres. `take.velocity` is worked out from it.
- **`contacts`** say how surely each named point is planted, from 0 to 1. Name a heel and a toe apart if both matter.
- **`phase`** is the place in a repeating cycle, from 0 to 1, or `None` on a tick outside any cycle.
- **`events`** have a tick, a `kind` and, if useful, a `target` and `data`. Two on one tick keep their order. Advance them on
  whole ticks, even if the game blends the poses between.
- **`controls`** are numbers the rig declares, such as a dial or an eyelid. Greenware stores them and the game applies them.
- **`notes`** hold anything else, such as how the motion was retargeted. Leave out private paths and names of people.

Joint tracks are stored once, as the animation's own samplers. The rest is in `animations[i].extras.greenware`. Some
tools drop extras when they save a GLB, so keep the JSON too.

`Rig.model_json_schema()` and `Performance.model_json_schema()` describe the two records, `greenware.rig/1` and
`greenware.motion/1`. `Performance.model_validate_json(text)` reads one back and checks what a schema cannot: the clock, the
hierarchy, unit quaternions and the order of events.

## What is refused

The rig holds the source's SHA-256. After any change to the asset, bind it again and look at the take on the new one before
writing it. A skin needs one root joint, a different name for each joint, no scale or matrix on a joint and no moved node
above the root. Bake those in the source first. An animation of the same name is never replaced.

Never scale a parent bone unevenly, even in a player that allows it. Stretch a parent to `s` times its length, and a
limb that hangs from it grows by `sqrt(s² cos² a + sin² a)` at an angle `a` to that stretch. With `s` at 1.2, a limb
is 20% longer in line with the parent, 5.4% longer at 60 degrees and its own length at 90, so it changes length as it
turns.

`read_performance` compares the record with the file's own joints and keys, so a file edited on one side only is refused.

## How many keys a fast move needs

A player goes straight from one key to the next, so a fast curve loses its corners. Over a gap `dt`, a path with an
acceleration `a` strays from the straight line by up to `a dt² / 8`, halfway. At `r` keys a second that is:

    error = a / (8 r²)        keys a second = sqrt(a / (8 × error))

That comes from a steady acceleration, which draws a parabola. Its middle lies `a (dt/2)² / 2` from the line between
its ends, and `dt` is `1 / r`. Twice the keys give a quarter of the error. This invented kick is a 45 cm thigh and a
50 cm shin, with its keys on the joints' turns:

```python
import numpy as np

def ease(t, start, length):
    s = np.clip((t - start) / length, 0, 1)
    return s**3 * (10 - 15 * s + 6 * s * s)

def joints(t):  # hip and knee, in radians: the thigh swings up while the shin folds, then snaps out
    hip = np.radians(100) * ease(t, 0, .3)
    return hip, hip - np.radians(95) * ease(t, 0, .18) + np.radians(90) * ease(t, .14, .16)

def foot(hip, shin):  # a 45 cm thigh and a 50 cm shin
    return np.column_stack((.45 * np.sin(hip) + .5 * np.sin(shin), -.45 * np.cos(hip) - .5 * np.cos(shin)))

t = np.linspace(0, .36, 36001)
path = foot(*joints(t))
speed = np.gradient(path, t, axis=0)
peak = np.linalg.norm(np.gradient(speed, t, axis=0), axis=1)[2:-2].max()
print(f"{np.linalg.norm(speed, axis=1).max():.1f} m/s, {peak:.0f} m/s2")
for rate in (15, 30, 60, 120):
    worst = 0
    for shift in np.arange(64) / 64:  # the keys can fall anywhere on the kick
        keys = (np.arange(-1, .36 * rate + 2) + shift) / rate
        played = foot(*(np.interp(t, keys, turn) for turn in joints(keys)))
        worst = max(worst, np.linalg.norm(played - path, axis=1).max())
    print(rate, f"{worst * 1000:.1f} mm, rule {peak / 8 / rate**2 * 1000:.1f} mm")
```

Its foot reaches 14.8 m/s and 308 m/s². The furthest it got from its true path, wherever the keys fell, was:

| Keys a second | Measured | The rule |
| ---: | ---: | ---: |
| 15 | 132.8 mm | 170.9 mm |
| 30 | 35.9 mm | 42.7 mm |
| 60 | 9.2 mm | 10.7 mm |
| 120 | 2.3 mm | 2.7 mm |

The rule reads a little high here because a joint that turns steadily between two keys follows its curve exactly. To
keep this foot within 5 mm takes `sqrt(308 / (8 × .005))`, or 88 keys a second.

- The rule needs the acceleration of the real move. Take it from a track with many more keys than you mean to keep. One
  read from the sparse keys is too low.
- Noise in a capture looks like a large acceleration. Smooth it first, or the rule asks for far too many keys.
- The error is nothing at a key, so put one on the moment of contact.
- It measures the path only. Timing, blending and the game's own frame rate are separate.

## Choose the next take and join it

`match` finds the moment in a library that fits best. Describe each moment with blocks of numbers in the body's own heading
frame, such as foot positions, foot speeds and the path ahead. It compares every row, which suits an offline library.

```python
from greenware.motion.transitions import join, match

library = {"speed": [[1.3], [1.25], [1.1], [1.6]], "left_foot": [[.1, .3], [.1, .2], [.1, .2], [0., .1]]}
now = {"speed": [1.25], "left_foot": [.1, .2]}
hits = match(library, now, weights={"speed": 2}, groups=["walk", "walk", "stroll", "run"], count=2)
assert [hit.row for hit in hits] == [1, 2]
```

Each block is measured in its own spread, so metres and metres a second need no scaling. Read `hit.terms` to see which
block decided. `allowed` leaves rows out, such as those too near the end of a take. `groups` gives at most one row per
label, which stops neighbouring ticks of one take from filling the list.

`join` enters the new take from the pose and speed the old one ends with.

```python
import numpy as np

old = np.array([[0., 0., -.02], [0., 0., 0.]])
new = np.column_stack((np.full(30, .05), np.zeros(30), .03 * np.arange(30)))
path = join(old, new, frames=12)
assert (path[0] == old[-1]).all() and (path[12:] == new[12:]).all()
```

The last tick of the old track and the first of the new one are the same moment. The result has as many ticks as the new
track, so its events stay on their ticks. Pass `rotations=True` for quaternion tracks. A long join carries a large
difference in speed further before it fades, so plot the result. Joining moves planted feet: solve them to their contacts
afterwards, and check them at full speed.
