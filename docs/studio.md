# Compare two GLB files

The studio draws two GLB files from the same cameras under the same light, and reviews what changed. The files can come from any program. Use it to see whether a new export, a lighter copy or a rebuilt part still looks like the one it replaces, and to find the triangle behind a pixel that does not.

It is experimental: names and results may change between releases. It runs in Python and from the command line. For two builds of one Greenware asset, [`check --against`](collections.md) says what differs in the program and the file. For pictures from your own engine, use [`qa_run`](qa.md).

## Run it

```sh
python -m greenware.measure.studio new.glb --reference old.glb --out studies/radio
```

```python
from greenware.measure.studio import study

result = study("new.glb", "studies/radio", reference="old.glb")
print(result.text())
```

Open `studies/radio/review/index.html` and slide between the two. `review/qa.json` lists for each view the nodes and materials its changes fall on, most changed first. [Review a set of captures](qa.md) explains every number. The output folder must be new, and a refused study leaves nothing in it.

Leave the reference out to compare a file with itself in plain clay. Then you see what the shape does and what only the paint does.

Both files must stand in the same place at the same scale. Nothing is moved to fit.

## Choose the views

The front, both front corners and one back corner are drawn unless you give `views`, up to nine, as [`picture`](../README.md) takes them: metres, Z up, front toward -Y. `at` can name a node of either file:

```python
study("new.glb", "studies/dial", reference="old.glb", size=768,
      views=[{"at": "dial", "from": "front", "fit": True}],
      held_back=[{"at": "asset:all", "from": "back_left", "fit": True}])
```

- `held_back` takes views to look at once, when the work is done. The review counts them apart. Once one of them guides a change, it is no longer independent.
- `turn` turns both files under the sun, and the cameras with them. The sun stands to the front left, so `turn=180` lights the backs. On the command line it is `--turn 180`.
- `hide` names materials to leave out, such as a shadow proxy. On the command line it is `--hide proxy`.

## Find the triangle behind a pixel

```python
from greenware.measure.studio import pick

for file in ("old.glb", "new.glb"):
    print(pick(file, "studies/radio", 1, [[430, 200], [350, 180]]))
```

The view is its number in the study, from 1, and a pixel is `[column, row]` from the top left. Each answer names the `node`, `mesh`, `primitive`, `material` and `triangle` by their numbers in the file, with the place on the triangle, in the scene and on the first UV set. If the first UV set has the same place in both files, look at the texture. If the node differs, a part has moved. A pixel of the background has only its `pixel`.

To change the surface at that place, see [Edit a surface from a place you picked](surface-hits.md).

## What it does not show

- **Motion.** A rig stands as its file leaves it. Clips and shape keys do not play. Save frames from your engine and use [`qa_run`](qa.md).
- **Your engine's light.** One sun and one sky are used, with Greenware's own renderer.
- **Some materials.** Glow maps, clear coats and textures on other UV sets are left out. `left_out` in `capture/captures.json` lists what was. Glass and cut-out textures look right, but a change behind either is listed under the surface in front.

It refuses what it cannot read, such as Draco compression, instancing and triangle strips, and says how to export the file instead.
