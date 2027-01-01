# Example workshop

Search the [catalog](index.json) from the checkout or a local Greenware installation.
Copy an example to get the whole workshop, including the Python helpers its scene uses.

```sh
greenware examples --query bench
greenware examples --tag scene
greenware examples --copy example:trailstop/bench --out programs
greenware build --program programs/trailstop/bench.gw.py --out studies
```

### Choose by purpose

**Showcase** programs are the visual references. Start with [Gallery of Tides](gallery/README.md),
[Aurelian](aurelian/README.md) and its [berth](berth/README.md), or [the Pump Vault](pumpvault/README.md).
The vault is the environment only. Its character is a separate optimized model.

[Saltline](saltline/README.md) is the largest workshop: a town, its harbour and two characters.

**Technique** examples keep a task easy to follow. Use the surveyor to learn a costume swap,
the truck to revise wheel clearance and the bench to check a first build. Use them for the
implementation detail they teach.

**Components** belong to larger scenes. Search for a single part, then look at the whole
workshop to see its attachment, material and placement. A plain listing leaves this long
inventory out of the way. Search it with `greenware examples --tag component`.

Each copy needs a fresh workshop folder. An existing `programs` folder can hold several
workshops. [The library guide](../docs/example-library.md) covers the SDK, agent discovery,
build requirements and how to keep several revisions. From the checkout, read the
[setup guide](../README.md#build-a-bench) and activate its environment first.

| Start with | Learn by changing |
|---|---|
| [Trail stop](trailstop/README.md) | Seat width, spacing, material roles and a triangle budget |
| [Solid edges](solid_edges/README.md) | A machined work light or a station wall with rounded edges |
| [Ridge Lake](ridge_lake/README.md) | A hillside, foundation, path, water and a grove from a height field |
| [Pipit](pipit/README.md) | Steer a mail truck, revise its wheelbase, check what touches and compare the clay and paint |
| [Aurora Pass](aurora_pass/README.md) | A painted shelter, rigged porter and rolling luggage trolley at a winter station |
| [Frostwater](frostwater/README.md) | A footbridge, two tree colours and a reed bed that follows the water level |
| [Gallery of Tides](gallery/README.md) | An armillary clock, carved lions and bronze griffins in a vaulted gallery |
| [The Pump Vault](pumpvault/README.md) | Repeat a brick arch, bridge and iron pump over a tidal channel |
| [Aurelian](aurelian/aurelian.gw.py) | Hull curves, illuminated spars and a skyline on an open-frame starship |
| [Meridian Anchorage](berth/README.md) | Orbital docking cradles, passage clearances and navigation gates |
| [Dove Wash](dove/README.md) | A desert wash with Joshua trees, a culvert, a steel bridge and a motorcycle |
| [Saltline](saltline/README.md) | A seaside town with a working harbour and two clothed characters with swappable outfits |
| [Bystanders](bystanders/README.md) | Twelve low-cost background adults for a crowd that sways, claps and cheers in a few draws |
| [Surveyor](surveyor/README.md) | Change a worker's stride, removable clothing and signal animation |
| [Cast emblem](mark/emblem.gw.py) | Shape the curved strokes and rolled edges of a green badge |

The first three make good starting points for short edits. The others are longer modeling
exercises. Their geometry, textures and placement logic are all here in Python. The first
build does more work. Start with one component to shorten the loop.

## What changes where

- Edit `*.gw.py` to change an asset and `*.scene.gw.py` to change a layout. Run `build` again.
- Pass `--params` to try a variation without editing the file. Use `--out` to keep alternatives.
- See `sheet.png` in an asset bundle. For a scene, request `picture` explicitly. The standard
  review light keeps comparisons consistent. The [environment helpers](../docs/terrain.md)
  let the game use the authored sky, sun and fog.
- Use `check` to rebuild a trusted result, then an [importer](../docs/engines.md) to check the
  copy the game uses. Try a second revision in a disposable project before updating a live game.

Generated bundles, renders and private editor projects stay out of version control.
