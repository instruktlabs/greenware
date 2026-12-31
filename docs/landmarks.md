# Match a camera or line up two pictures

**Experimental.** Both functions here can change or go in a later version. They are Python functions, with no command and no MCP tool.

Mark the same points twice, and these find what connects them:

| You have | Function | You get |
| --- | --- | --- |
| Points on an object of known size, and where a photo shows them | `fit_pinhole` | Where the camera stood and faced, so that `picture` can draw your asset from there |
| Points in two flat pictures of the same thing | `similarity` | The move, turn and scale that lay one over the other |

You mark the points yourself, in any image editor. Nothing here finds them for you. Both functions count pixels from the picture's top left corner, x to the right and y down.

## Match the camera of a photo

Measure the real object, or take the sizes from your program, and list at least six points that the photo shows clearly. They must not all lie in one plane: use the front and the back of a box, not only its front. Then list where the photo shows each one, in the same order.

This example is a crate 0.6 m wide, 0.4 m deep and 0.35 m high in a photo of 1600 by 1200 pixels. One corner is hidden, so seven are marked.

```python
import numpy as np
from greenware.measure.resection import fit_pinhole

corners = [[-.3, -.2, 0], [-.3, -.2, .35], [-.3, .2, .35], [.3, -.2, 0], [.3, -.2, .35], [.3, .2, 0], [.3, .2, .35]]
marks = [[462, 739], [444, 423], [662, 337], [969, 873], [980, 521], [1132, 721], [1150, 411]]
width, height, focal = 1600, 1200, 2239

camera = fit_pinhole(corners, marks, focal=focal, principal=(width / 2, height / 2))
print(np.round(camera.center, 2))
print(np.linalg.norm(camera.residuals, axis=1).round(1))
```

`camera.center` is where the photographer stood, in metres in the asset's frame. `camera.residuals` says how many pixels each mark is from where the fitted camera sees its point. Then draw your asset from the same place. A picture is at most 1024 pixels on a side, so give the photo's shape at a smaller size:

```python
import math

view = {"eye": camera.center.tolist(), "target": (camera.center + camera.rotation[2]).tolist(),
        "up": (-camera.rotation[1]).tolist(), "fov_deg": math.degrees(2 * math.atan(height / 2 / focal)),
        "size": [width // 2, height // 2]}
```

Give `view` to `picture(bundle="out/crate", views=[view], each=True)`. To measure the drawing against the photo, reduce the photo to that size and use [`compare_views`](vision.md) with a mask for each.

What to check before you trust it:

- **The focal length.** You give it in pixels, and it is taken as true. A photo's data often holds the focal length for a 35 mm frame: multiply that by the picture's diagonal in pixels and divide by 43.3. A wrong focal length gives a wrong distance, and the points can still fit closely.
- **The lens's centre.** It is the middle of an uncropped photo. For a crop, subtract the crop's corner from it. `picture` always looks through the middle, so it can only repeat an uncropped view.
- **Bent straight lines.** Wide lenses bend them. Remove the lens distortion first.
- **A point you held back.** Give one a `confidence` of 0. It then has no part in the fit, and its residual tests it. Small residuals on the points that were fitted prove less.
- **Swapped points.** One wrong mark counts for less than the others, and `camera.weights` shows which. Several can still give a wrong camera.

## Line up two flat pictures

`similarity` finds the move, turn and single scale between two pictures of one flat thing seen square on: a label and its scan, or two versions of a texture. It corrects no perspective, and it never mirrors or bends.

```python
from greenware.measure.landmarks import similarity

old = [[10, 10], [110, 10], [110, 60], [10, 60]]
new = [[35, 20], [235, 20], [235, 120], [35, 120]]
fit = similarity(old, new)
print(fit.scale, fit.matrix[:, 2])

picture = np.zeros((80, 130, 3), np.uint8)
picture[10:60, 10:110] = [200, 60, 40]
moved = fit.warp(picture, (300, 160))
```

`fit.warp` redraws the first picture in the second one's place, at the size you give as width and height. What it does not cover is 0. Use `nearest=True` for a mask or a picture of IDs, so that no in-between values appear. Reduce a picture with your image editor first if the fit's scale is far below 1.

Mark more than two points, spread out, and look at `fit.residuals`. A warped picture has been changed to agree. When you compare it, keep the unaligned pair as well, or a part that really moved can go unseen.
