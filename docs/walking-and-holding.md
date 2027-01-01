# Walk, and hold something with both hands

Use this page to write a walk for a figure with two legs, and to keep one or two hands fixed to a pole, a crate or a
bat. Both work out every bone turn while your program runs. The game plays ordinary clips and needs no solver. The
functions are experimental, so their names and results may change between releases.

- `greenware.motion.walk` writes one loop of two steps. Each foot lands on its heel, lies flat, lifts its heel and
  leaves from its toe. The point it rolls about stays on its mark.
- `greenware.motion.holds` starts from the object. The object's path decides where both wrists go, and each arm is
  solved to its own grip. When an arm cannot reach, the object or the chest gives way. The hand does not slide.

## A complete example

Save this as `porter.gw.py` and run `greenware build --program porter.gw.py`. It is a plain jointed figure with three
clips: a walk, the same walk with a pole in both hands, and a pole that goes from two hands to one.

```python
import numpy as np
from greenware import Asset, box, sweep
from greenware.motion import Skeleton, rotate
from greenware.motion.holds import Arm, Grip, hold, release
from greenware.motion.walk import Leg, walk

# Each bone's parent, and the place it turns about in metres. The figure stands on z = 0 and faces -Y.
BONES = {"hips": (None, (0, 0, .95)), "chest": ("hips", (0, .01, 1.12)), "head": ("chest", (0, 0, 1.5))}
LEGS, ARMS, PALMS = {}, {}, {}
for side, s in (("left", 1), ("right", -1)):
    thigh, shin, foot, toes, upper, lower, hand = (
        f"{side}_{name}" for name in ("thigh", "shin", "foot", "toes", "upper", "lower", "hand"))
    BONES |= {thigh: ("hips", (.09 * s, 0, .92)), shin: (thigh, (.09 * s, -.01, .49)), foot: (shin, (.09 * s, 0, .08)),
              toes: (foot, (.09 * s, -.13, .02)), upper: ("chest", (.18 * s, 0, 1.42)),
              lower: (upper, (.21 * s, .01, 1.13)), hand: (lower, (.23 * s, 0, .87))}
    LEGS[side] = Leg(thigh, shin, foot, heel=(.09 * s, .05, 0), toe=(.09 * s, -.2, 0), toes=toes)
    ARMS[side], PALMS[side] = Arm(upper, lower, hand), (.21 * s, 0, .79)
BONES["pole"] = ("hips", (0, -.33, 1.12))
RIG = Skeleton(tuple(BONES), tuple(parent for parent, _ in BONES.values()), [at for _, at in BONES.values()])

# One fist above the other round the pole. At rest the fingers hang down, so turn them to point ahead.
AHEAD = rotate((1, 0, 0), -90)
GRIPS = {"left": Grip(PALMS["left"], at=(0, 0, .13), turn=AHEAD),
         "right": Grip(PALMS["right"], at=(0, 0, -.13), turn=AHEAD)}


def places(points, degrees):
    """One 4 by 4 matrix per tick: where the middle of the pole is, and how far its top leans to the figure's left."""
    out = np.tile(np.eye(4), (len(points), 1, 1))
    out[:, :3, 3] = points
    out[:, :3, :3] = [rotate((0, 1, 0), angle) for angle in degrees]
    return out


def stroll():
    """Walk, with each arm swinging against the leg on its own side."""
    steps = walk(RIG, pelvis="hips", trunk="chest", **LEGS)
    for side, s in (("left", 1), ("right", -1)):
        half = np.radians(22 * s * np.cos(2 * np.pi * steps.phase)) / 2
        steps.rotations[f"{side}_upper"] = np.column_stack((np.sin(half), 0 * half, 0 * half, np.cos(half)))
    return steps


def carry(steps):
    """The same walk with the pole in both hands. The chest carries the pole's path."""
    count = len(steps.times)
    path = places(np.tile((0, -.33, 1.12), (count, 1)), np.full(count, 25))
    return hold(RIG, path, on="chest", chest="chest", arms=ARMS, grips=GRIPS, prop="pole",
                rotations=steps.rotations, translations=steps.translations)


def hand_over(count=91):
    """Take the pole out to the left. The right hand lets go on the way, and hangs."""
    u = np.clip((np.arange(count) - 15) / 60, 0, 1)
    ease = u ** 3 * (10 - 15 * u + 6 * u ** 2)
    path = places((0, -.33, 1.12) + ease[:, None] * (.5, -.1, .1), 25 * (1 - ease))
    return hold(RIG, path, chest="chest", arms=ARMS, grips=GRIPS, prop="pole",
                held={"right": release(count, start=15, frames=30)})


def build(p):
    a = Asset("porter")
    a.material("leather", base_color=(.16, .08, .04), roughness=.7)
    bones = {}
    for name, (parent, at) in BONES.items():
        bones[name] = a.bone(name, on=bones.get(parent), at=np.subtract(at, BONES[parent][1] if parent else 0))

    def limb(name, end, width, material="cloth"):
        line = [(0, 0, 0), np.subtract(end, BONES[name][1])]
        a.part(sweep((width, width), line), on=bones[name], group=name, material=material)

    limb("hips", (0, .01, 1.12), .2)
    limb("chest", (0, 0, 1.45), .24)
    limb("head", (0, 0, 1.72), .15, "skin")
    for side in LEGS:
        for name, end, width in (("thigh", "shin", .11), ("shin", "foot", .08), ("upper", "lower", .07),
                                 ("lower", "hand", .06)):
            limb(f"{side}_{name}", BONES[f"{side}_{end}"][1], width)
        for name, size, at in (("foot", (.09, .18, .085), (0, -.04, -.0375)), ("toes", (.08, .07, .04), (0, -.035, 0)),
                               ("hand", (.03, .08, .13), (0, 0, -.065))):
            a.part(box(*size, at=at), on=bones[f"{side}_{name}"], group=f"{side}_{name}", material="leather")
    a.part(sweep((.03, .03), [(0, 0, -.8), (0, 0, .8)]), on=bones["pole"], group="pole", material="wood")

    steps = stroll()
    a.clip("walk", times=steps.times, rotations=steps.rotations, translations=steps.translations)
    held = carry(steps)
    a.clip("carry", times=steps.times, rotations=held.rotations, translations=held.translations)
    passed = hand_over()
    a.clip("hand_over", times=np.arange(91) / 60, rotations=passed.rotations, translations=passed.translations)
    return a
```

Play each clip slowly and look from the side and the front. Numbers do not show a stiff or a limping walk. In `walk`
the pole stands in the air ahead of the figure, because no hand holds it there.

## The walk

`Leg` names the bones and gives two points of the sole at rest: the back of the heel, and the front point the foot rolls
over. With a `toes` bone the foot rolls over that bone's pivot and the toes stay flat, and `toe` is their tip. Without
one the foot is stiff. Stand the figure with both soles flat on one floor. Feet that turn out a little keep doing so.

Everything else has a default that follows from the legs. Change these first:

| Control | What it does | Default |
| --- | --- | --- |
| `step` | Metres from one heel strike to the other foot's. | 0.7 of the height of the hips |
| `pace` | Steps a minute. | 110 for hips at 0.93 m, faster for short legs |
| `width` | Metres between the lines the two ankles follow. | 0.6 of the distance between the hips |
| `sway` | How far the pelvis moves over the loaded foot. | 0.2 of `width` |
| `drop`, `turn` | Degrees the free hip falls and the leading hip goes forward. | 4 and 5 |
| `bend` | The least bend a knee keeps, in degrees. | 6 |
| `strike`, `push` | Degrees the toe is up at landing and the heel is up at the end. | 18 and 56, less for short steps |

The defaults are choices that give a plain walk, not measurements. The one borrowed fact is the timing: a foot is
down for about 60% of its cycle, and both feet are down for about 10% at a time
([Pirker and Katzenschlager, 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5318488/)).

**The pelvis follows both legs.** Its height is the highest one where neither leg gets straighter than `bend`. Long
steps therefore make the figure sink. `sink` says how far the hips are below a straight leg at their lowest. For the
figure above:

| `step` | Speed | `sink` | Deepest knee bend |
| --- | --- | --- | --- |
| 0.30 m | 0.55 m/s | 10 mm | 56 degrees |
| 0.50 m | 0.91 m/s | 20 mm | 56 degrees |
| 0.70 m | 1.27 m/s | 41 mm | 62 degrees |
| 0.73 m | 1.33 m/s | 45 mm | 64 degrees |

For this figure the longest step is 0.73 m, or 0.8 of the height of its hips. In a longer one the leg is so straight as
its toe leaves that the knee has to jerk to bring the foot through. Such a step is refused, and so is one that would
sink the hips by more than a tenth of their height. The message gives the longest step that works. A knee that is
allowed to go straight snaps, because a small move of the hip then swings it through a large angle. Lower `bend` a
little at a time and look at the knee.

**The free foot tips on a little, then levels.** After its toe leaves, the heel rises by up to 20 degrees more than
`push`. The toes straighten as the foot comes forward, and the toe is highest just before the heel lands, up to 10
degrees past the default `strike`. The knee folds about 56 degrees, or more when the sole needs it to clear the floor.
A higher `lift` folds it further.

**Move the figure with the clip.** It walks on the spot. Move it by `travel` once a loop, or at `speed` metres a second.
Any other speed makes the feet slide. To walk a little faster, play the clip faster and move the figure faster by the
same factor. For a longer step, write another walk and blend the two at the same `phase`.

`contacts` has a track for each heel and each toe, and `phase` runs from 0 at the left heel strike to 1. Use them for
footsteps and for blending. The last sample is the first one again, so the clip loops without a seam.

## Two hands on one object

- **`path`** is one 4 by 4 matrix per tick, in the rig's space. With `on="chest"` it is in the chest's resting axes, so
  the chest carries it.
- **`Grip`** ties a point of the resting hand, `palm`, to a point of the object, `at`. `turn` is the hand's turn from
  rest while the object is not turned.
- **`prop`** gives tracks to the object's own bone. Put that bone's pivot at the object's origin, and hang it from the
  hips or the chest. On a hand, a later blend of that arm would take it away from the other hand.
- **`elbow`** on an `Arm` is the way the elbow points while the arm reaches ahead. The direction swings round with the
  arm. A fixed point below and behind the elbow would make it flip when the hand goes overhead.

### When an arm cannot reach

This goes below the example. It holds the pole further and further ahead:

```python
for ahead in (.35, .45, .55, .65):
    for give in ("object", "chest"):
        held = hold(RIG, places([(0, -ahead, 1.12)], [25]), chest="chest", arms=ARMS, grips=GRIPS, give=give)
        print(ahead, give, round(1000 * held.moved[0]), "mm", round(held.lean[0], 1), "degrees",
              round(held.elbows["right"][0]))
```

| Pole ahead | `give="object"` moves it | `give="chest"` leans | and still moves it |
| --- | --- | --- | --- |
| 0.35 m | 0 mm | 0 degrees | 0 mm |
| 0.45 m | 19 mm | 7.6 degrees | 0 mm |
| 0.55 m | 86 mm | 19.4 degrees | 0 mm |
| 0.65 m | 162 mm | 23.0 degrees | 38 mm |

While both arms reach easily, nothing moves at all. The object starts to give way 20 degrees before an elbow comes to
its least `bend`, so the start does not show. Grips too far apart for both arms are refused, with the tick. So is an
object more than an arm's length out of reach.

Read `moved` and `lean` before you accept a take. A pole that had to move 86 mm is not where you put it. Bring the path
nearer, step closer or choose other grips. `elbows` near 0 means an arm is almost straight. `wrists` is the bend of
each wrist and `rolls` its turn about the forearm. If a wrist looks broken, change `turn` on its grip.

### From two hands to one

`held` gives a hand's share at each tick, and `release` makes one that eases from 1 to 0. Use `1 - release(...)` to take
hold. As its share falls, the hand pulls less on the object and the chest, and the arm's joints turn towards that
arm's own motion in `rotations`, or towards rest. One hand must hold fully at every tick. To pass an object across, let
the second hand finish taking hold before the first starts to let go.

## On a rig you already exported

`joint_tracks` turns these results into what a [performance](portable-motion.md) holds. Here `rig` comes from `bind_rig`
and `steps` from `walk`:

```python
from greenware.motion.interchange import performance
from greenware.motion.walk import joint_tracks

tracks = joint_tracks(rig, steps.rotations, steps.translations)
take = performance(rig, "walk", **tracks, center=tracks["translations"]["hips"], contacts=steps.contacts,
                   phase=steps.phase.tolist())
```

The hips stand in for the centre of mass here. Give a better one if the game uses it. The take walks on the spot, so
move it by `steps.travel` a loop as well. Both functions use 60 samples a second unless you give another `hz`, and it
must be the same for both. `joint_tracks` takes any motion written for `asset.clip`, with one sample per tick.

## Make it look alive

These came from comparing takes in a fighting game. Greenware does the first four for you.

- **Lift the heel late.** A heel that rises early lets the knee straighten twice in one step.
- **Change the point the foot rolls about only while the sole is flat.** At any other angle the foot jumps.
- **Stop the free foot from tipping over.** A foot that keeps its push-off speed in the air turns its sole to the sky.
  It is smooth, so a check for jerks does not find it. Look from the side just after the toe leaves.
- **Move the free foot in one arc.** Do not hold it level in mid-air, and do not steer it by whichever sole point is
  lowest.
- **Let the chest answer late.** Ribs and arms that turn a moment after the pelvis look less like clockwork. `trunk`
  only cancels the pelvis, so add this yourself.
- **Watch what peaks together.** Hips, chest and arms that all rise at once make a carried object surge twice a loop.
- **Turn from the top.** Look first, then the shoulders, then the hips. The first foot to leave the floor takes the new
  direction. Do not spin a shoe that carries weight.
- **Keep the old foot loaded until the new heel has settled.** This matters most in starts, stops and side steps.
- **Share the roll of the forearm.** Give part of `rolls` to a
  [helper bone](rigging.md#keep-a-deep-bend-full-with-helper-bones) along the forearm, or the sleeve wrings at the hand.
- **Close the fingers one after another,** with the thumb last. Open them the same way.
- **Bring a hand back another way than it went.**

## What this does not check

- Two thighs, two shoes, the object and the body can pass through each other. A narrow `width` lets the shoes touch.
- It does not know balance, or the weight of the object. Lean the body yourself for something heavy.
- The walk is for level ground at a steady speed. It has no stairs, slopes, turns, starts, stops or runs.
- The soles are two points and the line between them. Look closely at a high heel, or a sole that curves up at the toe.
- An arm that reaches straight back has no best side for its elbow. Keep the path away from there.
- `review.catches` compares one sample with the next, so a quick step with few samples can be listed without a real
  jerk. Short legs step quickly. Write the walk again with `hz=120`, and trust what is still listed there.
- The feet keep their marks at the samples. Between them a player blends the turns, and a planted sole drifts by up to
  0.6 mm at 60 samples a second and 2.2 mm at 30, on a short, a middling and a tall figure. Look again after the game
  compresses its clips.
