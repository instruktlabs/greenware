# Compare Saved Pictures

Use `compare_views` when the question is what changed between two pictures of the same view: before and after an
edit, two engines, or two settings of a material. It reads picture files from any program and draws nothing.

1. Draw the first picture with `each=True` and a name, and keep it. `before.1.png` is then the first view without its
   title, which would itself count as a change.
2. Rebuild, then draw the second with that camera held still:

```sh
greenware picture --bundle out/<asset> --cameras out/<asset>/pictures/before.cameras.json --no-follow --each --name after
greenware compare_views --out reviews/<asset> --before out/<asset>/pictures/before.1.png --after out/<asset>/pictures/after.1.png
```

3. Look at `overview.png` before reading numbers. MCP returns it as an image. `largest_changes` gives the boxes to
   look at closely, and each has a crop in the view's folder with before, after and change side by side.

- Both pictures need the same size, camera, lights and moment. Nothing is resized or aligned, so a camera that moved
  by a pixel shows as change along every edge.
- Name the part you care about with `regions`, such as `{"hinge": [40, 60, 80, 120]}` in pixels from the top left.
  A small part can break without moving the whole view's numbers.
- To compare outlines, say what is foreground: `alpha=True`, `background=[r, g, b]` or `masks=[before, after]`.
  `silhouette_iou` of 1 is the same outline.
- For several angles, give `pairs` by name in one call, up to 16. An unchanged front view can hide a change in depth.
- For more than 16 views, a motion, or object ID, depth and normal pictures from an engine, use `qa_run` with a JSON
  manifest: `discover(ids=["api:qa_run"])` has its fields. Read its warnings first.
- Report a change with its picture. The numbers do not say whether it was intended, and no value of them means
  that an asset is right: `measure`, `check` and `matrix` answer that.

## Is the Difference Real?

- Draw the same moment twice with nothing changed, and compare those first. That is the noise, and a real change is
  larger. If two Greenware pictures of one build differ, find out why before going on.
- In a game, also reset the scene and go straight to the same moment. If that picture differs, cloth, springs,
  particles or averaging over frames depend on what came before. Reach the moment the same way both times.
- If the pictures before and after an edit are exactly alike, first check that the game loaded the edit. A server that
  does not watch your folder goes on serving the old code. Read the file it serves, or change something loud, such as
  a colour.
- Time two versions in both orders. If the sign of the difference changes with the order, none was measured.

A pass from a reviewer counts once that reviewer has found a fault you planted: [Test a
reviewer](testing-a-reviewer.md).

To compare a render with a photo, find where the photo was taken from first, with
`discover(ids=["technique:camera-match"])`. To compare two GLB files instead of pictures, such as before and after
another tool changed one, `discover(ids=["technique:studio"])` draws both from the same cameras under one light.
Both are experimental Python functions, with no MCP tool.

`discover(ids=["api:compare_views"])` lists every setting. `greenware doctor` explains an OpenCV that does not load.
