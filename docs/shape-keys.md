# Add shape keys to a finished GLB

A shape key, or morph target, stores how far each vertex moves from the base mesh. A weight then blends it in: 0 is the
base and 1 is the whole change. Use shape keys for what joints do badly, such as an eyelid, a cloth ripple or a dent. Use a
[joint](rigging.md) for a stiff part that turns.

Finish the model first. Any change to its triangles or its vertex order makes the changes land on the wrong vertices.

## Ripple a flag

Save this as `flag.gw.py`:

```python
import numpy as np
from greenware import Asset, box, mesh


def build(p):
    a = Asset("flag")
    u, v = (x.ravel() for x in np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, .6, 7), indexing="ij"))
    corner = (np.arange(12)[:, None] * 7 + np.arange(6)).ravel()
    faces = np.concatenate([np.c_[corner, corner + 7, corner + 8], np.c_[corner, corner + 8, corner + 1]])
    a.part(mesh(np.c_[u, 0 * u, v], faces, uv0=np.c_[u, v / .6]), group="cloth", material="cloth", at=(0, 0, 1))
    a.part(box(.04, .04, 1.7), group="pole", material="metal", at=(-.02, 0, .85))
    return a
```

Build it with `greenware build --program flag.gw.py`, then run this beside its `out` folder:

```python
from pathlib import Path

import numpy as np
from greenware.bundle.read import accessor, parse_glb
from greenware.motion.morphs import morphed_glb

source = Path("out/flag/flag.glb").read_bytes()
doc, binary = parse_glb(source)
cloth, pole = doc["meshes"][0]["primitives"]  # one primitive per material, in the file's order
out_from_pole, up, _ = accessor(doc, binary, cloth["attributes"]["POSITION"]).T

ripple = np.zeros((len(up), 3))
ripple[:, 2] = .1 * out_from_pole * np.sin(9 * out_from_pole)  # +Z is the front in a GLB

result = morphed_glb(source, node="flag", targets={"ripple": [{"POSITION": ripple}, None]},
                     clip="Wave", times=[0, .5, 1], tracks={"ripple": [0, 1, 0]})
Path("flag_wave.glb").write_bytes(result)
```

`morphed_glb` returns a new file. Everything in the source keeps its bytes. Keep the new file beside the bundle, not in it:
`check` reports a bundle whose files changed.

## Give the changes

- **`node`** is the name or the index of one mesh node. If another node shares the mesh, that one keeps its shape.
- **`targets`** maps each name to a list with one entry per primitive. Use `None` where nothing moves.
- **`POSITION`** has one row for every vertex in the GLB, in its order. A vertex on a seam or a hard edge is there more than
  once, so move all its copies.
- **`NORMAL`** and **`TANGENT`** are optional changes too: the new direction minus the old one. Without a `NORMAL`, a
  large change keeps the old shading.
- The numbers are in the GLB's axes (+Y up, +Z front), in the node's own frame. On a skinned mesh they apply before the
  joints move it.
- **`sparse=True`** stores only the vertices that move, where that is smaller. Try it in your engine first.

## Drive the weights

Give `clip`, `times` and `tracks` together, with one weight for each target at each time. Leave all three out and the game sets
the weights itself. A clip that the GLB already has gains the weights if its times are the same.

To add shape keys to a [take with controls](portable-motion.md), write the take first, then use its clock and its values:

```python
result = morphed_glb(animated, node="face", targets=shapes, clip=take.name, times=take.times,
                     tracks={name: take.controls[name] for name in shapes})
```

`read_performance` then checks that each weight still follows the control of the same name.

## When a tool stops at 0 and 1

glTF allows a weight below 0 or above 1. Some tools do not. Blender's sliders stop at 0 and 1 by default, so an imported
clip loses the rest. `unit_morphs` gives the same motion with every weight in that range:

```python
targets, tracks, ranges = unit_morphs(targets, tracks)
```

`ranges` lists the lowest and highest weight of each track that changed. If any weight was below 0, there is one more target,
`morphOrigin`, whose weight stays at 1 through the clip. Set all the weights to 0 together to return to the base mesh.

## Check the result

Look at each target alone at its largest weight, then together, and at the moments between. A straight blend of a turn cuts
the corner: halfway, the part is smaller than it should be. Add a second target for the middle if it shows.

These are refused:

- a mesh that already has shape keys. Start from the GLB without them and give every target in one call
- a level built with `levels(..., blend=True)`, because the next level has no shape keys to blend into. Build without it
- a mesh packed with Draco, which can reorder vertices
- weights for a clip that is compressed. Add them first, then compress

Each far level is a GLB of its own. Add the shape keys to every level the game loads, or keep them for close views.
