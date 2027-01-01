# Check a clip for slides, catches and floating

**Experimental.** Names and results can change in a later version. These are Python functions in
`greenware.motion.review`, with no command and no MCP tool. They read a sampled clip and never change it.

| Look for | Function | It tells you |
| --- | --- | --- |
| A planted foot that moves | `foot_travel` | Millimetres of travel in each stance, and the fastest moment |
| A pop, a stutter or a sudden stop | `catches` | The joint, the time and which of the three it is |
| A knee that straightens again at push-off | `rebends` | The time and the size of the false start |
| A jump that floats, drops or steers | `free_fall` | The pull the path shows, and how far it strays from a true arc |
| A plain walk that looks odd | `walk_measures`, `beside_walk` | Which numbers few people have |

Numbers do not replace looking. Play the clip at full speed first, then use these to find the frame and the joint.

## Measure a foot and find a catch

This leg stands for a second while the hips pass over it. The foot creeps back at 3 cm a second, and at the middle
sample the shin is 4 degrees off.

```python
import numpy as np
from greenware.motion import Skeleton, rotate, two_bone
from greenware.motion.review import carried, catches, foot_travel, turns

leg = Skeleton(("hips", "thigh", "shin", "foot"), (None, "hips", "thigh", "shin"),
               [[0, 0, 1], [.1, 0, .92], [.1, -.02, .5], [.1, 0, .08]])  # a left leg that faces -Y
SOLE = {"foot": [[.1, .07, 0], [.1, -.12, 0], [.1, -.19, 0]]}  # the heel, the ball and the tip, at rest

def stand(t, slip=0):
    hips = np.array([0, .12 - .24 * t, -.04])
    ankle = leg.pivots[3] + [0, .03 * t, 0] - hips
    bend = two_bone(*leg.pivots[1:], target=ankle, pole=[.1, -2, .5])
    return leg.pose({"thigh": bend.upper, "shin": bend.lower @ rotate([1, 0, 0], slip),
                     "foot": (bend.upper @ bend.lower).T}, {"hips": hips})

times = np.arange(61) / 60
foot, = foot_travel(times, carried(leg, [stand(t) for t in times], SOLE))
print(round(foot.travel_mm, 1), "mm in", foot.end - foot.start, "s, at most", round(foot.fastest, 3), "m/s")

poses = [stand(t, slip=4 * (k == 30)) for k, t in enumerate(times)]
print(*catches(times, turns(leg, poses)), sep="\n")
```

```text
30.0 mm in 1.0 s, at most 0.03 m/s
shin at 0.500 s: blip of 3.99 deg
```

A limit of 0.1 m/s would pass that foot. Over the whole stance it has slid 3 cm, which anyone can see.

## Get your clip into these shapes

Every check takes the seconds of the samples and the places or turns at each. Sample at the rate the game draws: a catch
of one frame falls between the samples of a slower clock.

| Your clip | The rig | The poses |
| --- | --- | --- |
| A clip in `asset = greenware.read(bundle)` | `Skeleton.from_built(asset)` | `[asset.pose("walk", t) for t in times]` |
| A [take on a GLB](portable-motion.md) | `rig, times, poses = from_take(take)` | the same call, then `up=(0, 1, 0)` |
| Your own solver | `Skeleton(names, parents, pivots)` | one `rig.pose(...)` for each sample |
| World positions only | none needed | give them straight to the checks, as (samples, points, 3) |

- `carried(rig, poses, points)` gives the path of points fixed to a bone, such as the sole.
- `places(rig, poses)` gives the path of each joint, and `turns(rig, poses)` each bone's turn from its parent.
- `joint_bend(hip, knee, ankle)` gives the angle of a knee or an elbow. 0 is straight.

## Feet: travel in each stance

A speed limit misses a slow drift. Following the lowest point of each frame is worse: when a foot rolls from heel to
toe that point runs the length of the shoe, and on a flat foot it swaps from one place to another for no reason. So
`foot_travel` keeps the same sole points throughout. While the same ones stay down, each keeps its own total, and the
least of them counts.

| What the foot does | `travel_mm` | `most_mm` | `net_mm` |
| --- | --- | --- | --- |
| Stands, or rolls from heel to toe | 0 | near 0 | 0 |
| Turns on the ball | 0 | large | 0 |
| Slides | large | the same | the same |
| Trembles, as captured motion does | grows with the time | the same | near 0 |

- Give at least the heel, the ball and the tip of the toes. Put the ball and the tip on the toe bone, if there is one.
- A stance starts when the lowest point comes within `clearance` of the floor, which is 5 mm unless you say. If
  `fastest` is high and `at` is at either end, that is the last of the swing. Lower `clearance`, or give `planted` from
  your own contact track.
- Look at `gap_mm` and `sink_mm` as well. A foot can hold still in the air.
- Two stances in one place, a frame or two apart, are one that the clip's noise has cut. Raise `clearance` or give
  `planted`, or a long drift is shared out between them.
- A clip that walks in place needs `velocity`, the metres a second at which the game carries it. If you do not know it,
  measure how fast the sole moves back in the middle of a stance, while the foot is flat.
- Start by looking at any stance that travels 10 mm or more. That is a place to start, not a standard: a wide camera
  forgives more, and a close shot of a shoe less.

One fighting game measured this over 36 scripted drills, as the path of the toe joint of a loaded foot at 60 Hz. Its
worst stance went from 30.8 to 4.8 mm when the foot contacts were corrected. We read those two numbers in the game's
own results and did not measure them again. They follow one joint, not the sole, so yours can read differently.

## Catches: a fault, or a hit?

A strike that lands is sharp on purpose. What tells them apart is the build-up. A real move gathers speed over several
frames and may lose it in one. A fault gains and loses its speed inside a single step.

| Kind | What happened | Usually |
| --- | --- | --- |
| `blip` | One frame is off the line of its neighbours, and the next is back | A fault. A row of them: held frames |
| `jump` | A new place within one step, with no build-up | A fault: a solver that switched sides, or a bad cut |
| `snap` | The speed changes within one step and stays changed | A landing or a hit. Elsewhere, a badly joined clip |

`snap` is the third difference of the turn over one frame, which is the change of speed in degrees a second. It reads
about the same at 60 and 120 samples a second.

Name the moments you meant, and read what is left: `catches(times, tracks, leave_out=[.5, (1.2, 1.3)])`. Two or three
frames on each side go unread too. At 30 frames a second a punch that builds up in under three frames looks like a
`jump`, so sample fast moves at 60 or more. Several joints at one time are usually one event.

The first and last two steps have too few neighbours to judge. To check the seam of a loop, give two cycles one after
the other, with the shared frame once.

`rebends` reads the knee of a walk. Once the heel lifts, the knee should bend without a pause until the middle of the
swing. A poor foot roll bends it, straightens it as the hips pass over the shoe and bends it again. That can be smooth
enough for `catches` to stay silent, and still read as a hitch in every step. Leave it out for jumps and crouches.

## Bring a raised foot down

A game can break a move off at any moment: a kick is blocked from too close, or a hit lands first. The foot may then be
a metre up, and the step that plants feet wants it on the floor. Closing the whole gap at once folds the leg in a
single frame. Let the foot fall instead, no faster than a speed in metres a second:

```python
def come_down(height, hz, top=3.6, gather=43.):
    """The height of a foot in each picture drawn, from the moment the move breaks off."""
    heights, speed = [height], 0.
    while heights[-1] > 0:
        speed = min(top, speed + gather / hz)
        heights.append(max(0., heights[-1] - speed / hz))
    return np.array(heights)

for name, fall in (("at once:", [0.]), ("at 3.6 m/s:", come_down(.9, 60)[1:])):
    height = np.concatenate((np.full(18, .9), fall, np.zeros(18)))
    path = np.column_stack((0 * height, 0 * height, height))
    print(name, *catches(np.arange(len(path)) / 60, {"foot": path}))
```

```text
at once: foot at 0.300 s: jump of 900 mm
at 3.6 m/s: foot at 0.567 s: snap of 3.55e+03 mm/s
```

The `jump` is the fault. The `snap` that is left is the foot meeting the floor.

- **Count time, not pictures.** A limit of 6 cm a picture works out about the same at 60 pictures a second, and nowhere else:

  | Pictures a second | 0.9 m at 6 cm a picture | 0.9 m at 3.6 m/s |
  | --- | --- | --- |
  | 20 | 0.75 s | 0.30 s |
  | 60 | 0.25 s | 0.30 s |
  | 144 | 0.10 s | 0.29 s |

- **Start each step from where the foot was last drawn.** If a second step takes over and starts from the clip's foot,
  the foot pops back up. In the game these numbers come from, that was 12 to 15 cm.
- **Choose your own speed.** 3.6 m/s and 43 m/s² suited kicks in one fighting game. A tired or careful figure is slower.
- Then [turn the helper bones](rigging.md#turn-the-added-bones-last), since the leg has a new bend.

## Jumps: does the body fall?

While nothing touches the ground, the centre of the body moves at a steady speed over the ground and falls at 9.81
metres a second squared. Arms and legs can do what they like around it.

```python
import numpy as np
from greenware.motion.review import body_centre, free_fall, touching

def jump(times, joints, left_sole, right_sole):
    """`joints` is keyed by humanoid role, as places(rig, poses, names={"left_foot": "foot_L", ...}) gives."""
    return free_fall(times, body_centre(joints), ~(touching(left_sole) | touching(right_sole)))

t = np.arange(37) / 60
up = np.clip(t - .05, 0, .5)
centre = np.column_stack((0 * t, -1.5 * t, 1 + 2.5 * up * (.5 - up)))  # half a second in the air, at half of gravity
flight, = free_fall(t, centre, (t > .051) & (t < .549))
print(round(flight.acceleration, 2), "m/s2,", round(flight.off_mm), "mm off the arc")
```

```text
5.0 m/s2, 84 mm off the arc
```

**Use the centre of mass, not the pelvis.** `body_centre` adds up 14 parts by their share of an average adult's mass. We
moved a simple figure so that its true centre fell freely for half a second, and read its pelvis instead:

| In the air | Pelvis off the arc | Pull it shows |
| --- | --- | --- |
| Arms raised overhead | 32 mm | 7.6 m/s² |
| Knees drawn up a little, hips at 20 degrees | 14 mm | 9.5 |
| Hips at 45 degrees | 36 mm | 8.7 |
| A full tuck, hips at 100 degrees | 79 mm | 5.5 |
| A full tuck with the arms overhead | 108 mm | 3.3 |

It goes wrong the other way too: a clip whose pelvis follows a perfect arc while the legs fold has a centre that does
not. The shares are only an average, but that matters much less. With the legs a fifth too heavy or too light, the same
full tuck reads about 3 mm off.

- A short hop shows little. In 0.1 seconds a true arc rises 12 mm, so look at `off_mm` and read `per_mm` before you
  trust `acceleration`: it says how much one millimetre of error in one sample would change it.
- `take_off` and `landing` are the samples with a foot down on each side, so each is right to within one sample.
- For a jump of `T` seconds the centre should rise 9.81 × T² ÷ 8 metres. That is 31 cm in half a second. A game that
  wants a higher or a longer jump can choose its own `gravity`. The path should still fit it.
- Count a hand on a wall or a wire as a touch. Add a heavy weapon to `parts`.

## A neutral walk, beside 138 people

`walk_measures` takes one leg's stances and knee, and both hips. `beside_walk` names the numbers that lie outside the
middle 80 of 100 people. **It is a guide for a neutral walk, never a pass mark.** A tired, proud, armoured or frightened
walk should lie outside it, and so do children, runs, stairs and turns.

| Measure | 10 in 100 are below | Middle | 10 in 100 are above |
| --- | --- | --- | --- |
| `stride_s`, one foot's landing to its next | 0.97 | 1.06 | 1.16 |
| `stance_pct`, share of the stride on the ground | 59.0 | 60.7 | 62.9 |
| `stride_m` | 1.10 | 1.28 | 1.45 |
| `speed_mps` | 1.03 | 1.18 | 1.44 |
| `knee_peak_deg`, deepest bend in the swing | 50.7 | 58.5 | 65.3 |
| `knee_peak_pct`, when in the stride | 69.3 | 71.2 | 73.2 |
| `hip_side_mm`, sway from side to side | 27.9 | 37.4 | 46.2 |
| `hip_height_mm`, rise and fall | 29.3 | 37.1 | 50.0 |
| `hip_turn_deg`, whole range | 5.6 | 9.3 | 15.4 |
| `shoulder_turn_deg`, whole range | 5.3 | 8.2 | 11.4 |

- **Who.** 138 adults without walking problems, aged 21 to 86, 65 men and 73 women. They walked barefoot along 12 metres
  at the speed they chose. Nothing here covers shoes, slopes, children or a chosen fast or slow pace.
- **From where.** Van Criekinge and others, [3D gait recordings of 138 able-bodied
  adults](https://doi.org/10.6084/m9.figshare.24192480.v1), 2023, CC0. Their
  [paper](https://doi.org/10.1038/s41597-023-02767-y) describes the recording. Greenware holds only the 30 numbers above
  and none of the recordings.
- **How.** 1,632 strides were kept, of 0.78 to 1.38 seconds and 0.72 to 1.85 metres, with the foot down for 50 to 70% of
  each, so unusual steps are missing. Each person counts once, by their own middle value. The table was worked out once,
  in December 2026, and was not worked out again for this page.
- **What differs on a rig.** The hips were marked on the front of the pelvis, and the knee angle came from a clinical
  marker model. Yours come from joint centres, so a few degrees or millimetres mean nothing. Sizes were not scaled to
  height: a short or a giant figure has other strides.
- One ordinary person in five is outside on any one line. Look when several are, or when one is far out.

## What these do not catch

- A foot that goes through a step or a prop. `floor` takes a height for each sample or point, and no shape.
- What the game adds. Blends, planted feet and landings come after the clip. Record the pose as it is drawn and check
  that too, at a slow and a fast picture rate. Break moves off as well: a strike blocked from too close, a hit in the
  middle of a kick, a landing cut short. Clips played to their end never show those faults.
- Skin. A joint can be still while the surface over it pops. See
  [check the pose before the skin](rigging.md#check-the-pose-before-the-skin).
- A motion that is smooth, planted and lifeless. Balance, weight and timing still need your eye.
- Anything between two samples.

The shares in `BODY_PARTS` are from Winter's *Biomechanics and Motor Control of Human Movement*, after Dempster (1955),
as [listed by BMClab](https://github.com/BMClab/BMC/blob/master/data/BSP_DempsterWinter.txt). The trunk there runs from
the hip joints to the shoulder joints. We take the head's centre at the head joint and the hand's at the wrist. They are
cited as published measurements, and nothing else of that project is used.
