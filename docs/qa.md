# Review a set of captures

`qa_run` reviews many matched pictures in one go: every view of an asset, scene or game before a change and after it, still or in motion. Your engine or exporter saves the pictures, and a JSON manifest beside them says which belong together. `qa_run` compares each pair as [`compare_views`](vision.md) does. It can also say which object, depth or surface direction changed, whether a motion now sticks, and where bright specks flash. It draws nothing and reads no bundle.

For one or a few pairs, `compare_views` needs no manifest.

## Run it

Save the pictures below one folder with this file as `captures.json`:

```json
{
  "schema": "greenware.capture/1",
  "asset": "cabinet",
  "views": [
    {"name": "front", "before": "before/front.png", "after": "after/front.png",
     "camera": "front", "light": "day", "regions": {"hinge": [45, 30, 60, 48]}},
    {"name": "side at dusk", "before": "before/side.png", "after": "after/side.png",
     "camera": "side", "light": "dusk", "split": "holdout"}
  ]
}
```

```sh
greenware qa_run --manifest captures/captures.json --out reviews/cabinet
```

In Python it is `greenware.qa_run("captures/captures.json", "reviews/cabinet")`, and over MCP the tool `qa_run`, which returns the overview as an image. The output folder must be new, and a refused review leaves nothing in it.

Start with the lines marked `look:` in the answer. Then open `index.html`, where a slider uncovers the picture after over the one before, and `qa.json` for every number.

Draw both sides with the same camera, lens, light, exposure, pose, moment and size. Wait until textures have loaded and effects that build up over several frames have settled. Use PNG.

## Describe a view

Only `name`, `before` and `after` are needed. File names start at the manifest's folder and cannot leave it.

| Field | Meaning |
| --- | --- |
| `regions`, `threshold`, `matte` | As in [`compare_views`](vision.md) |
| `alpha`, `background` with `tolerance`, or `masks` | What is foreground, as in [`compare_views`](vision.md#choose-what-counts) |
| `camera`, `light`, `pose` | Your names for the conditions. A sequence is measured apart for each camera and light |
| `split` | `"holdout"` for a view kept out of sight while you worked on the change. Otherwise `"train"` |
| `sequence`, `frame` | The name of a motion and this picture's frame number in it |
| `ids` | A PNG of the picture after, where each object has one flat value. Grey, 8-bit or 16-bit, or RGB read as R + 256 G + 65536 B. 0 is background |
| `depth`, `depth_scale`, `depth_threshold` | Two grey PNGs of linear depth. A stored step is worth `depth_scale` (1), and a pixel counts as changed above `depth_threshold` (0) |
| `normals`, `normal_degrees` | Two RGB PNGs of surface directions in one frame, with -1 to 1 stored as 0 to 255. A pixel counts as changed above `normal_degrees` (5) |

At the top, `labels` names IDs, such as `{"2": "door"}`. `asset`, `scene` and `metadata` are copied into the report. Save IDs, depth and normals without anti-aliasing or colour conversion.

## Read the result

- **Changed objects.** With `ids`, each view lists the objects its changes fall on, most changed first, and whether the picture, the depth or the normals changed. The IDs are those of the picture after, so something that was removed counts for whatever is now seen in its place.
- **`detail_kept`** compares fine contrast after with before, for the frame and each region. Below 0.8 the view is named among the lines to look at. A blurred or smaller texture does this, and so does softer light.
- **Held-out views.** `splits` sums them apart from the rest. You are told when one repeats a training picture exactly, or has the same camera, light, pose and sequence as one. Once you use a held-out view to choose the next change, it is no longer held out.

A changed pixel can be what you wanted. Nothing here decides whether the asset is good.

## Check a motion

Give at least two views the same `sequence`, `camera`, `light` and `split`, and evenly spaced `frame` numbers. Each side is measured on its own, every frame against the one before:

- `repeated` lists frames that are identical to the last one, and `new_repeats` those that moved before the change and stand still after it.
- `median_px` and `p90_px` are how far corners in the picture moved. They are empty where fewer than four corners could be followed, as on a plain wall. The camera's own movement counts.
- `sequence-000/before.png` and `after.png` plot both. A region is plotted too if every frame has it at the same place, at least 8 pixels on each side.

`--flow` follows every pixel into the next frame and measures the colour change that is left once movement is taken out: `raw_mean` before and `left_mean` after, over the pixels that could be followed. Flicker shows here, and so do shadows, reflections and wrong matches. Every picture must be at least 32 pixels on each side.

## Find bright specks and streaks

`--sparkles 40` looks for points and thin streaks at least 40 of 255 brighter than what is around them, which an average over the frame hides. For each mark `qa.json` says whether the other picture of the pair has it too (`other_side`), and, inside a sequence, whether it lasts into the frame before or after (`motion`). A mark that is `not there` on the other side and in `one frame only` is worth a look. A real glint can be both.

At most 64 marks are kept for a picture, those missing from the other side first. If more than 65,536 pixels stand out, only the brightest are looked at, and `cutoff` is then above the value you gave.

## Before you trust a difference

**Draw the same moment twice.** Change nothing between the two and compare them. What differs is noise: random
samples, automatic exposure, a texture still loading. A change you want to claim has to be larger than that.
`compare_views` takes this as [a pair named `repeat`](vision.md#test-whether-detail-stays-on-a-surface).

**Then reset the scene and draw it a third time.** Clear everything that remembers earlier frames, such as cloth,
springs, particles and averaging over frames, and go straight to the same moment. If this one differs when the first
two did not, the picture depends on how you got there. Reach that moment the same way before and after the change.

**Time two versions in both orders.** The one that runs second finds a warmer machine. One shader change in a fighting
game was timed three times with WebGPU, as the median of 60 frames:

| Drawn first | Before the change | After it | Seems to cost |
| --- | --- | --- | --- |
| After | 19.9 ms | 17.3 ms | −2.6 ms |
| Before | 15.6 ms | 8.8 ms | −6.8 ms |
| After | 8.4 ms | 8.9 ms | +0.5 ms |

The version that had not changed went from 19.9 to 8.4 ms, more than any effect of the change, so these runs say nothing
about its cost. If the sign changes with the order, report that no difference was measured. Runs that agree can still
share a cause, such as a limit on the frame rate.

**Test the reviewer too.** Give a review agent a version with one fault you planted before you trust its pass.
[Test a reviewer](../src/greenware/guide/skills/greenware-check-asset/references/testing-a-reviewer.md) has the steps.

**And test each check of your own.** Keep two cases beside it: a planted fault that it must flag, and the closest good
case, which it must let through. One that had nothing to look at must say so, not report a clean zero.

```python
import numpy as np

def slide(foot, planted):
    """Metres a foot moved over the ground while planted, or None if it never was."""
    foot, planted = np.asarray(foot, float), np.asarray(planted, bool)
    both = planted[1:] & planted[:-1]
    return float(np.linalg.norm(np.diff(foot, axis=0), axis=1)[both].sum()) if both.any() else None

still, down = np.zeros((10, 2)), np.ones(10, bool)
step = np.column_stack((np.linspace(0, .6, 10), np.zeros(10)))
sliding = step * .02  # the planted fault: 12 mm
assert slide(sliding, down) > .005          # flagged
assert slide(still, down) == 0              # good
assert slide(step, ~down) is None           # a foot in the air was not checked, which is no pass
```

## Limits

| | |
| --- | --- |
| Views in a manifest | 256 |
| All pictures together, masks and data pictures included | 256 million pixels, about 60 pairs of 1920 by 1080 |
| One picture | 16,777,216 pixels |
| Regions in a view | 8 |
| Manifest | 4 MiB |

The total is added up before any picture is decoded. A review of that size took 78 seconds on one laptop, and 197 with `--flow` and `--sparkles`. For a longer motion, give every second frame, smaller pictures, or several manifests.

## Measure a video

`qa_run` takes pictures, not videos. For a video, one Python function measures the motion alone:

```python
from greenware.measure.temporal import review

report = review("shot.mp4", "reviews/shot", start=12, stop=132, regions={"door": [20, 80, 180, 220]})
print(report["regions"]["door"]["repeated"])
```

Frames are counted from 0, and `stop` is the first one left out. It writes `motion.json` and `timeline.png` to a new folder. Give one continuous shot: a cut counts as a large movement. Video compression can change a repeated frame slightly, so that it no longer counts as one. One call reads up to 1,000 million pixels, about 480 frames of 1920 by 1080, counting those before `start`.
