# Compare two pictures

`compare_views` measures what changed between two saved pictures of the same view: a prop before and after an edit, a scene in two engines, a material under two settings. It reads picture files only. It draws nothing, needs no graphics card and changes no bundle, so the pictures can come from Greenware, a game engine or any other program. It uses OpenCV, which is installed with Greenware.

## Compare a pair

Draw the second picture with the first one's saved camera. `--no-follow` keeps the camera still when a part has moved, so the move shows. `--each` writes every view without its title, which would count as a change.

```sh
greenware picture --bundle out/crate --views '[{"eye": [1.2, -2, 0.8], "target": [0, 0, 0.2]}]' --each --name before
# edit and rebuild the asset, then:
greenware picture --bundle out/crate --cameras out/crate/pictures/before.cameras.json --no-follow --each --name after
greenware compare_views --out reviews/crate --before out/crate/pictures/before.1.png --after out/crate/pictures/after.1.png
```

Open `reviews/crate/overview.png`. Over MCP the overview comes back as an image. The answer names, for each view, how many pixels changed, how strongly, and up to five boxes where the change is largest. The output folder must be new, and a refused comparison leaves nothing in it.

Both pictures must have the same size and come from the same camera, with the same lights, exposure and moment in time. Nothing is resized or aligned. To draw from a photo's camera, see [Match a camera](landmarks.md), which is experimental. Use PNG or another lossless format: JPEG adds differences of its own.

## Compare several views

```python
import greenware

result = greenware.compare_views(
    "reviews/door",
    pairs={
        "hinge": {"before": "renders/hinge-a.png", "after": "renders/hinge-b.png",
                  "regions": {"pin": [114, 68, 100, 130]}},
        "overhead": {"before": "renders/top-a.png", "after": "renders/top-b.png",
                     "masks": ["renders/top-a-mask.png", "renders/top-b-mask.png"]},
    },
    options={"threshold": 16},
)
print(result.text())
print(result.views["hinge"]["regions"]["pin"]["changed_px"])
```

`options` holds settings for every pair, and a pair can carry its own. Setting one to `None` in a pair switches the shared one off. On the command line, put the pairs in a file and give `--pairs '@pairs.json'`. For more pairs, data pictures or motion, see [Review a set of captures](qa.md). One call takes up to 16 pairs, 8 regions in each and pictures of up to 16,777,216 pixels. `greenware discover --ids api:compare_views` lists every setting.

## Choose what counts

The whole frame is compared unless you say what is foreground:

- `alpha=True` uses the pictures' own transparency. A pixel at least half opaque is foreground.
- `background=[r, g, b]` leaves out one flat colour, with a `tolerance` of 12 in each channel.
- `masks=[before, after]` gives two black and white pictures, where white is foreground. Masks drawn from object IDs are the most reliable for wires, leaves and hair.

The outlines are then compared too. `silhouette_iou` is the shared area divided by the area either picture covers, so 1 means the same outline. `edge_p95_px` is the distance within which 95% of each outline's edge lies from the other's. Look at `outlines.png` before trusting either number: a background colour that also appears on the object cuts holes in it.

A partly transparent picture is refused without `matte` or `alpha`, because the colours stored under transparency are not what a screen shows. Give `matte=[r, g, b]`, the colour it is displayed over, to compare it as displayed. For layered or filtered pages, capture the screen instead.

## Read the result

| File | Shows |
| --- | --- |
| `overview.png` | Every view: before, after, the outlines where they were compared, and the change |
| `views.json` | All measures, settings, boxes and crop names |
| `view-00/change.png` | The strongest channel difference. Brighter is larger. Pink is covered only before, cyan only after |
| `view-00/outlines.png` | White where both cover, pink only before, cyan only after |
| `view-00/region-0.png`, `change-0.png` | Before, after and change side by side, for each named region and each of the largest changes |

A pixel counts as changed when one of its channels differs by `threshold` or more, 18 of 255 unless you set it. `mean_delta` averages that strongest difference over every compared pixel. `rms` is over all three channels. These are differences between stored display values. They are not a model of what a person would notice.

A large change can be exactly what you wanted, and a small one can be a broken latch. An unchanged outline can hide a change in depth, so compare more than one angle, and use `measure` for clearances and contacts.

## Test whether detail stays on a surface

Noise or shading computed in screen space can look like real texture in a still picture. To tell them apart, freeze the scene, camera, lights and exposure, turn off temporal effects, and draw it again with the camera's window shifted by whole pixels. In three.js that is `camera.setViewOffset(W, H, dx, dy, W, H)`. Do not move the camera or the saved picture.

```python
pairs = {"repeat": {"before": "panel/a.png", "after": "panel/a-again.png"},
         "right": {"before": "panel/a.png", "after": "panel/right-1.png", "sensor_shift": [1, 0]},
         "down": {"before": "panel/a.png", "after": "panel/down-2.png", "sensor_shift": [0, 2]}}
result = greenware.compare_views("reviews/panel", pairs=pairs, options={"threshold": 3})
```

Positive numbers move the window right and down. The two pictures are lined up by copying whole pixels, and only the part both show is compared. Detail that belongs to the surface gives a difference near that of the unshifted repeat. A larger one means something follows the screen, but not what: edges, automatic exposure and random samples do it too.

## If OpenCV does not load

OpenCV is published as four packages that all install the same `cv2` module: `opencv-python-headless`, which Greenware uses, `opencv-python`, `opencv-contrib-python` and `opencv-contrib-python-headless`. Installed together they overwrite each other's files, and removing one breaks the others. `greenware doctor` reports the clash. Uninstall every one it names, then install the one Greenware needs:

```sh
python -m pip uninstall opencv-python opencv-python-headless
python -m pip install "opencv-python-headless>=4.14,<6"
```

A project that needs another of the four, for its windows or its extra modules, should have an environment of its own.
